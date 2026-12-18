"""Physics-informed neural networks for coupled neurons.

mode = 'hybrid' (default, scales to 20-100 neurons)
    The observed voltage is used directly.  One small MLP per time window maps the
    normalised time tau in [0, 1] to the unobserved states of all neurons: the intrinsic
    hidden variables h (FHN w; HH m, h, n) and the synaptic gates s.  Loss:
        v-residual  : dV_obs/dt - F(V_obs, h) - sum_j W_ij s_j (E_ij - V_obs,i) - b_i
        h-residual  : dh/dt  - g(V_obs, h)
        s-residual  : ds/dt  - alpha release(V_obs)(1 - s) + beta s
        anchor      : weak pull of h, s at the window start towards the ODE reconstruction
    Time derivatives of the network are exact (forward-mode autodiff, jax.jvp).

mode = 'full' (handbook Part IV.2; for small N)
    The network also outputs v; a data term fits v to V_obs and the v-residual uses the
    network's own v and dv/dt.

Design choices that fix documented PINN failure modes: Fourier features of time (spectral
bias), physics warm-up (trivial solutions), windowing (long horizons), per-term
normalisation (loss imbalance), W = w_scale * U with U >= 0 projection + L1 (exact zeros,
Dale's principle through E_j by construction).
"""
from __future__ import annotations

import time

import numpy as np

from ..models import reconstruct_gates, reconstruct_hidden
from ..preprocess import to_model_units
from .base import Path
from .diffsim import W_SCALE, _jax


def _init_mlp(rng, sizes, n_models):
    ps = []
    for m, n in zip(sizes[:-1], sizes[1:]):
        Wl = rng.normal(size=(n_models, m, n)) * np.sqrt(1.0 / m)
        ps.append((Wl, np.zeros((n_models, n))))
    return ps


def fit(rec, model="fhn", model_params=None, mode="hybrid", window=50.0, n_freq=16, hidden=64,
        lambdas=None, n_lambdas=8, lambda_hi=0.3, lambda_ratio=1e-3, steps_first=3000,
        steps_per_lambda=500, warmup=1000, lr=2e-3, w_phys=1.0, w_anchor=0.1, w_data=10.0,
        batch_windows=16, n_col=128, spike_mode="samples", heldout_frac=0.2, seed=0,
        pretrain_steps=1500, lr_w=0.05,
        time_scale=None, obs=None, verbose=False, x64=False, smooth=1.0):
    jax, jnp, optax = _jax(x64)
    t0 = time.time()
    if obs is None:
        obs = to_model_units(rec, model, model_params, time_scale, smooth=smooth)
    m = obs.model
    V = obs.V
    n, N = V.shape
    rng = np.random.default_rng(seed)
    Lw = max(int(round(window / obs.dt)), 8)
    starts = np.arange(1, n - Lw - 1, Lw)
    nw = len(starts)
    perm = rng.permutation(nw)
    n_tr = max(int(round(nw * (1 - heldout_frac))), 1)
    tr_idx, te_idx = np.sort(perm[:n_tr]), np.sort(perm[n_tr:])

    hid = reconstruct_hidden(m, V, obs.dt)
    nh = len(hid)
    alpha, beta, _ = m.kinetics(obs.is_exc)
    gates = reconstruct_gates(m, V, obs.dt, alpha, beta)
    dV = (V[2:] - V[:-2]) / (2 * obs.dt)                    # central difference at samples 1..n-2
    Vw = np.stack([V[s0:s0 + Lw] for s0 in starts])          # (nw, Lw, N)
    dVw = np.stack([dV[s0 - 1:s0 - 1 + Lw] for s0 in starts])
    okw = np.stack([~obs.mask[s0:s0 + Lw] for s0 in starts]).astype(float)
    if spike_mode == "include":
        okw = np.ones_like(okw)
    h0 = np.stack([np.stack([h[s0] for h in hid]) for s0 in starts])      # (nw, nh, N)
    hW = np.stack([np.stack([h[s0:s0 + Lw] for h in hid], 1) for s0 in starts])   # (nw, Lw, nh, N)
    gW = np.stack([gates[s0:s0 + Lw] for s0 in starts])                         # (nw, Lw, N)
    g0 = gates[starts]                                                      # (nw, N)
    Emat = np.where(obs.is_exc[None, :], obs.E_exc_i[:, None], obs.E_inh_i[:, None])
    var_v = np.var(dV, 0) + 1e-12
    T_w = Lw * obs.dt

    n_out = (nh + 1) * N + (N if mode == "full" else 0)
    B = np.linspace(1.0, 2 * np.pi * Lw / 8.0, n_freq) if n_freq else np.array([])
    sizes = [2 * n_freq + 1, hidden, hidden, n_out]
    mlp = _init_mlp(rng, sizes, nw)
    mlp = [(jnp.asarray(a), jnp.asarray(b)) for a, b in mlp]
    ws = W_SCALE.get(m.name, 0.05)
    eye = jnp.eye(N)
    U = jnp.full((N, N), 0.05) * (1 - eye)
    bias = jnp.zeros(N)
    Bj = jnp.asarray(B)
    J = {k: jnp.asarray(v) for k, v in dict(Vw=Vw, dVw=dVw, okw=okw, h0=h0, g0=g0, hW=hW, gW=gW).items()}
    Emat_j, alpha_j, beta_j = jnp.asarray(Emat), jnp.asarray(alpha), jnp.asarray(beta)
    inv_var = jnp.asarray(1.0 / var_v)
    v_scale = float(np.std(V)) + 1e-12

    def net(p, tau):
        x = jnp.concatenate([jnp.sin(Bj * tau), jnp.cos(Bj * tau), jnp.array([tau])])
        for Wl, bl in p[:-1]:
            x = jnp.tanh(x @ Wl + bl)
        Wl, bl = p[-1]
        return x @ Wl + bl

    def unpack(out, h0w, g0w):
        # outputs are offsets from the window-start reconstruction (good initialisation)
        hh = out[: nh * N].reshape(nh, N) * 0.1 + h0w
        s = jax.nn.sigmoid(out[nh * N:(nh + 1) * N] + jnp.log((g0w + 1e-3) / (1 - g0w + 1e-3)))
        v = out[(nh + 1) * N:] if mode == "full" else None
        return hh, s, v

    def window_loss(p, U, bias, k_idx, Vw_, dVw_, okw_, h0w, g0w, w_ph):
        tau = k_idx / Lw
        def f(t):
            return net(p, t)
        out, dout = jax.vmap(lambda t: jax.jvp(f, (t,), (1.0,)))(tau)        # (K, n_out)
        d_dt = 1.0 / T_w
        hh, s, v = jax.vmap(lambda o: unpack(o, h0w, g0w))(out)
        dh = dout[:, : nh * N].reshape(-1, nh, N) * 0.1 * d_dt
        z = out[:, nh * N:(nh + 1) * N] + jnp.log((g0w + 1e-3) / (1 - g0w + 1e-3))
        ds = jax.nn.sigmoid(z) * (1 - jax.nn.sigmoid(z)) * dout[:, nh * N:(nh + 1) * N] * d_dt
        Vk = Vw_[k_idx]
        if mode == "full":
            v = v_scale * v + Vk.mean(0)
            dv = v_scale * dout[:, (nh + 1) * N:] * d_dt
            Vuse, dVuse = v, dv
            data = jnp.mean((v - Vk) ** 2) / v_scale ** 2
        else:
            Vuse, dVuse = Vk, dVw_[k_idx]
            data = 0.0
        W = ws * U * (1 - eye)
        Isyn = jnp.einsum("ij,kj,kij->ki", W, s, Emat_j[None] - Vuse[:, :, None])
        Fv = jax.vmap(lambda vv, hk: m.F(vv, list(hk), jnp))(Vuse, hh)
        r_v = (dVuse - Fv - Isyn - bias[None]) ** 2 * inv_var[None] * okw_[k_idx]
        g_h = jax.vmap(lambda vv, hk: jnp.stack(m.hidden_rhs(vv, list(hk), jnp)))(Vuse, hh)
        r_h = ((dh - g_h) ** 2).mean()
        rel = alpha_j[None] * m.release(Vuse, jnp)
        r_s = ((ds - (rel * (1 - s) - beta_j[None] * s)) ** 2).mean()
        o0 = net(p, 0.0)
        h_0, s_0, _ = unpack(o0, h0w, g0w)
        anchor = ((h_0 - h0w) ** 2).mean() + ((s_0 - g0w) ** 2).mean()
        r_v = r_v.sum() / jnp.maximum(okw_[k_idx].sum(), 1.0)
        return w_ph * r_v + w_phys * (r_h + r_s) * 100.0 + w_anchor * anchor + w_data * data, r_v

    def batch_loss(params, lam, widx, k_idx, w_ph):
        mlp_, U, bias = params
        def one(w):
            p = [(a[w], b[w]) for a, b in mlp_]
            return window_loss(p, U, bias, k_idx, J["Vw"][w], J["dVw"][w], J["okw"][w],
                               J["h0"][w], J["g0"][w], w_ph)
        tot, rv = jax.vmap(one)(widx)
        return tot.mean() + lam * U.sum() / N, rv.mean()

    # held-out score: v-residual on unseen windows with h, s from the ODE reconstruction
    te_rows = np.concatenate([np.arange(starts[w], starts[w] + Lw) for w in te_idx]) if len(te_idx) else None

    def _heldout(b, Wk):
        r = te_rows
        Vt, dVt = V[r], dV[r - 1]
        Ft = m.F(Vt, [h[r] for h in hid])
        st = gates[r]
        Isyn = np.einsum("ij,tj,tij->ti", Wk, st, Emat[None] - Vt[:, :, None])
        res = (dVt - Ft - Isyn - b[None]) ** 2 / var_v[None]
        ok = ~obs.mask[r]
        return float((res * ok).sum() / max(ok.sum(), 1))

    # supervised pretraining: every window network first reproduces the ODE reconstruction
    # of h and s (driven by the observed V), so physics training starts from the
    # residual-regression solution instead of a flat trajectory
    h_sd = jnp.asarray(np.std(np.stack(hid), axis=(1, 2)) + 1e-6)

    def pre_loss(mlp_, widx, k_idx):
        def one(w):
            p = [(a[w], b[w]) for a, b in mlp_]
            out = jax.vmap(lambda t: net(p, t))(k_idx / Lw)
            hh, s, _ = jax.vmap(lambda o: unpack(o, J["h0"][w], J["g0"][w]))(out)
            eh = (((hh - J["hW"][w][k_idx]) / h_sd[None, :, None]) ** 2).mean()
            es = ((s - J["gW"][w][k_idx]) ** 2).mean() / (jnp.var(J["gW"][w]) + 1e-6)
            return eh + es
        return jax.vmap(one)(widx).mean()

    pre_grad = jax.jit(jax.value_and_grad(pre_loss))
    popt = optax.adam(lr * 2)
    pstate = popt.init(mlp)
    for it in range(pretrain_steps):
        widx = jnp.asarray(rng.choice(nw, min(batch_windows * 2, nw), replace=False))
        k_idx = jnp.asarray(np.sort(rng.choice(Lw, min(n_col, Lw), replace=False)))
        pv, g = pre_grad(mlp, widx, k_idx)
        upd, pstate = popt.update(g, pstate, mlp)
        mlp = optax.apply_updates(mlp, upd)
    if verbose and pretrain_steps:
        print(f"  pretrain loss={float(pv):.4g}")

    grad_fn = jax.jit(jax.value_and_grad(batch_loss, has_aux=True))
    params = (mlp, U, bias)
    # W and bias need much larger steps than the network weights
    labels_tree = (jax.tree_util.tree_map(lambda _: "net", mlp), "w", "w")
    opt = optax.multi_transform({"net": optax.adam(lr), "w": optax.adam(lr_w)}, labels_tree)
    state = opt.init(params)
    if lambdas is None:
        lambdas = lambda_hi * np.logspace(0, np.log10(lambda_ratio), n_lambdas)
    lambdas = np.sort(np.asarray(lambdas, float))           # ascending (see diffsim)
    SE, SI, held = [], [], []
    step = 0
    for li, lam in enumerate(lambdas):
        n_steps = steps_first if li == 0 else steps_per_lambda
        for it in range(n_steps):
            widx = jnp.asarray(rng.choice(tr_idx, min(batch_windows, len(tr_idx)), replace=False))
            k_idx = jnp.asarray(np.sort(rng.choice(Lw, min(n_col, Lw), replace=False)))
            w_ph = float(min(1.0, step / max(warmup, 1)))
            (val, rv), g = grad_fn(params, lam, widx, k_idx, w_ph)
            upd, state = opt.update(g, state, params)
            params = optax.apply_updates(params, upd)
            params = (params[0], jnp.maximum(params[1], 0.0) * (1 - eye), params[2])
            step += 1
        Wk = np.array(params[1]) * ws
        SE.append(Wk * obs.is_exc[None, :])
        SI.append(Wk * (~obs.is_exc)[None, :])
        if len(te_idx):
            held.append(_heldout(np.array(params[2]), Wk))
        if verbose:
            print(f"  lambda={lam:.3g} loss={float(val):.4g} r_v={float(rv):.4g} links={(Wk > 1e-9).sum()}")
    o = np.argsort(lambdas)[::-1]
    return Path(f"pinn_{mode}_{m.name}", lambdas[o], np.array(SE)[o], np.array(SI)[o], thr=1e-9,
                heldout=np.array(held)[o] if held else None,
                extra=dict(n_windows=nw, info=obs.info), runtime_s=time.time() - t0)
