"""Differentiable simulation (output-error estimator) with multiple shooting.

The recording is cut into short windows.  In each window the model network is integrated
from a starting state taken from the data (V observed; hidden variables and synaptic
gates reconstructed by integrating their ODEs from the observed voltage, as in the
residual regression), and W is learned by backpropagating the voltage mismatch through
the solver (jax.lax.scan).  Constraints and sparsity:

    W = w_scale * U,   U >= 0 by projection after every Adam step,
    penalty lambda * sum(U)   (= L1 because U >= 0)  -> exact zeros via the projection.

presyn = 'simulated' : the fully coupled network is simulated (true output error)
         'observed'  : presynaptic gates are taken from the data (teacher forcing); the
                       neurons decouple, which is cheaper and better conditioned.
"""
from __future__ import annotations

import time

import numpy as np

from ..models import reconstruct_gates, reconstruct_hidden
from ..preprocess import to_model_units
from .base import Path

W_SCALE = {"fhn": 0.05, "hh": 0.05}


def _jax(x64=False):
    """float32 is enough for training (handbook Part V); use x64 for gradient checks."""
    import jax
    import jax.numpy as jnp
    import optax
    if x64:
        jax.config.update("jax_enable_x64", True)
    return jax, jnp, optax


def prepare(obs, window, labels="known"):
    """Window start states and targets.  window: length in model time units."""
    model = obs.model
    V = obs.V
    n, N = V.shape
    L = max(int(round(window / obs.dt)), 2)
    starts = np.arange(0, n - L - 1, L)
    hid = reconstruct_hidden(model, V, obs.dt)
    types = ("known",) if labels == "known" else (True, False)
    gates = {}
    for typ in types:
        ie = obs.is_exc if typ == "known" else np.full(N, typ)
        a, b, _ = model.kinetics(ie)
        gates[typ] = reconstruct_gates(model, V, obs.dt, a, b)
    tgt = np.stack([V[s0 + 1:s0 + 1 + L] for s0 in starts])                        # (nw, L, N)
    msk = np.stack([~obs.mask[s0 + 1:s0 + 1 + L] for s0 in starts]).astype(float)
    # whole-window mask: a neuron that spikes anywhere in a window is not scored there,
    # because a few-ms spike-time error would dominate the loss for the rest of the window
    wmask = np.stack([np.repeat((~obs.mask[s0:s0 + 1 + L]).all(0, keepdims=True), L, 0)
                      for s0 in starts]).astype(float)
    v0 = V[starts]
    h0 = np.stack([np.stack([h[s0] for h in hid]) for s0 in starts])                 # (nw, nh, N)
    g0 = np.stack([np.stack([gates[t][s0] for t in types]) for s0 in starts])        # (nw, ng, N)
    gseq = np.stack([np.stack([gates[t][s0:s0 + L] for t in types], 1) for s0 in starts])  # (nw,L,ng,N)
    return dict(L=L, starts=starts, tgt=tgt, msk=msk, wmask=wmask, v0=v0, h0=h0, g0=g0, gseq=gseq, types=types)


def fit(rec, model="fhn", model_params=None, labels="known", window=5.0, substeps=None,
        presyn="observed", lambdas=None, n_lambdas=10, lambda_hi=0.3, lambda_ratio=1e-3,
        steps_first=1500, steps_per_lambda=300, lr=0.05, heldout_frac=0.2, spike_mode="window",
        learn_bias=True, batch_windows=256, init_U=0.05, init_W=None, seed=0, time_scale=None, obs=None,
        verbose=False, x64=False, smooth=1.0):
    jax, jnp, optax = _jax(x64)
    t0 = time.time()
    if obs is None:
        obs = to_model_units(rec, model, model_params, time_scale, smooth=smooth)
    m = obs.model
    N = obs.V.shape[1]
    if substeps is None:              # forward Euler for V must resolve the HH spike upstroke
        substeps = max(1, int(np.ceil(obs.dt / 0.025))) if m.name == "hh" else 1
    P = prepare(obs, window, labels)
    nw = len(P["starts"])
    n_tr = int(round(nw * (1 - heldout_frac)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(nw)                               # random (not last-block) split of windows
    tr_idx, te_idx = np.sort(perm[:n_tr]), np.sort(perm[n_tr:])
    var = np.var(obs.V, 0) + 1e-12
    msk = {"include": np.ones_like(P["msk"]), "samples": P["msk"], "window": P["wmask"]}[spike_mode]

    ws = W_SCALE.get(m.name, 0.05)
    types = P["types"]
    is_exc = jnp.asarray(obs.is_exc)
    if labels == "known":
        alpha, beta, _ = m.kinetics(obs.is_exc)
        kin = [(jnp.asarray(alpha), jnp.asarray(beta))]
        Emats = [jnp.where(is_exc[None, :], jnp.asarray(obs.E_exc_i)[:, None], jnp.asarray(obs.E_inh_i)[:, None])]
    else:
        kin, Emats = [], []
        for typ in (True, False):
            a, b, _ = m.kinetics(np.full(N, typ))
            kin.append((jnp.asarray(a), jnp.asarray(b)))
            Emats.append(jnp.broadcast_to(jnp.asarray(obs.E_exc_i if typ else obs.E_inh_i)[:, None], (N, N)))
    ng = len(types)
    dt_s = obs.dt / substeps
    eye = jnp.eye(N)

    def step(state, gobs, U, bias):
        v, h, g = state
        G = gobs if presyn == "observed" else g
        c1, c2 = 0.0, 0.0                       # I_syn = c1 - v * c2  (conductance form)
        for k in range(ng):
            Ak = ws * U[k] * (1 - eye) * G[k][None, :]
            c1 = c1 + (Ak * Emats[k]).sum(1)
            c2 = c2 + Ak.sum(1)
        for _ in range(substeps):
            v_new = v + dt_s * (m.F(v, list(h), jnp) + c1 - v * c2 + bias)
            h = jnp.stack(m.hidden_step(v, list(h), dt_s, jnp))
            if presyn == "simulated":
                gs = []
                for k in range(ng):
                    a, b = kin[k]
                    r = a * m.release(v, jnp)
                    tot = r + b
                    s_inf = r / tot
                    gs.append(s_inf + (g[k] - s_inf) * jnp.exp(-tot * dt_s))
                g = jnp.stack(gs)
            v = v_new
        return (v, h, g), v

    def simulate_window(v0, h0, g0, gseq, U, bias):
        def body(state, gobs):
            return step(state, gobs, U, bias)
        _, vs = jax.lax.scan(body, (v0, h0, g0), gseq)
        return vs                                                     # (L, N)

    sim_all = jax.vmap(simulate_window, in_axes=(0, 0, 0, 0, None, None))
    data = {k: jnp.asarray(P[k]) for k in ("v0", "h0", "g0", "gseq", "tgt")}
    data["msk"] = jnp.asarray(msk)
    inv_var = jnp.asarray(1.0 / var)

    def mse(U, bias, idx):
        pred = sim_all(data["v0"][idx], data["h0"][idx], data["g0"][idx], data["gseq"][idx], U, bias)
        err = (pred - data["tgt"][idx]) ** 2 * inv_var[None, None, :] * data["msk"][idx]
        return err.sum() / jnp.maximum(data["msk"][idx].sum(), 1.0)

    def loss(params, lam, idx):
        U, bias = params
        return mse(U, bias, idx) + lam * U.sum() / N

    grad_fn = jax.jit(jax.value_and_grad(loss))
    mse_jit = jax.jit(mse)
    opt = optax.adam(lr)
    U = jnp.full((ng, N, N), init_U) * (1 - eye)[None]
    if init_W is not None:            # warm start, e.g. from the residual regression (N, N)
        W0 = np.asarray(init_W) / ws
        U = jnp.asarray(np.stack([W0] * ng) if labels == "known" else
                        np.stack([W0 * obs.is_exc[None, :], W0 * (~obs.is_exc)[None, :]]))
    bias = jnp.zeros(N)
    params = (U, bias)
    state = opt.init(params)
    if lambdas is None:
        lambdas = lambda_hi * np.logspace(0, np.log10(lambda_ratio), n_lambdas)
    # ascending path: converge once at the dense end, then let L1 prune with warm starts
    lambdas = np.sort(np.asarray(lambdas, float))
    tr_j, te_j = jnp.asarray(tr_idx), jnp.asarray(te_idx)
    SE, SI, held, losses = [], [], [], []
    val = float("nan")
    for li, lam in enumerate(lambdas):
        n_steps = steps_first if li == 0 else steps_per_lambda
        for it in range(n_steps):
            idx = tr_j
            if batch_windows and batch_windows < len(tr_idx):
                idx = jnp.asarray(rng.choice(tr_idx, batch_windows, replace=False))
            val, g = grad_fn(params, lam, idx)
            if not learn_bias:
                g = (g[0], jnp.zeros_like(g[1]))
            upd, state = opt.update(g, state, params)
            params = optax.apply_updates(params, upd)
            params = (jnp.maximum(params[0], 0.0) * (1 - eye)[None], params[1])   # projection
        losses.append(float(val))
        Wk = np.array(params[0]) * ws
        if labels == "known":
            se, si = Wk[0] * obs.is_exc[None, :], Wk[0] * (~obs.is_exc)[None, :]
        else:
            typ = Wk[0].sum(0) >= Wk[1].sum(0)
            se, si = Wk[0] * typ[None, :], Wk[1] * (~typ)[None, :]
        SE.append(se)
        SI.append(si)
        held.append(float(mse_jit(params[0], params[1], te_j)) if len(te_idx) else np.nan)
        if verbose:
            print(f"  lambda={lam:.3g} train={val:.4g} held={held[-1]:.4g} links={(se + si > 1e-9).sum()}")
    o = np.argsort(lambdas)[::-1]                    # store large -> small like the other methods
    return Path(f"diffsim_{m.name}_{presyn}", lambdas[o], np.array(SE)[o], np.array(SI)[o], thr=1e-9,
                heldout=np.array(held)[o], extra=dict(train_loss=list(np.array(losses)[o]), n_windows=nw,
                                                     info=obs.info),
                runtime_s=time.time() - t0)
