"""Event-level data for MCLRL (Nieus et al. 2022, Sec. 2.4).

x[t, j] = 1 if neuron j spiked in bin t                      (external process)
y[t, i] = +1 EPSP onset / -1 IPSP onset / 0 none in bin t    (internal process)

Ground-truth mode (the paper's protocol: "we skip the detection phase and extract all
events directly from the simulations"): every presynaptic spike in bin t puts a PSP of the
presynaptic type in every target at bin t+1, and every background Poisson event is an EPSP.

Detected mode: a simple derivative-threshold detector applied to the voltage, so that
MCLRL can also be run on raw membrane potentials (e.g. with measurement noise).
"""
from __future__ import annotations

import numpy as np

from ..recording import spike_mask


def bin_spikes(spike_t, spike_id, N, n_bins, bin_w):
    X = np.zeros((n_bins, N), np.int8)
    k = np.floor(spike_t / bin_w).astype(int)
    ok = (k >= 0) & (k < n_bins)
    X[k[ok], spike_id[ok]] = 1
    return X


def ground_truth_events(rec, bin_ms=1.0, delay_bins=1, include_background=True):
    bin_w = bin_ms / rec.t_unit_ms
    n_bins = int(np.floor(rec.T / bin_w))
    N = rec.N
    X = bin_spikes(rec.spike_t, rec.spike_id, N, n_bins, bin_w)
    Y = np.zeros((n_bins, N), np.int8)
    if include_background and rec.bg_t is not None:
        k = np.floor(rec.bg_t / bin_w).astype(int)
        ok = k < n_bins
        Y[k[ok], rec.bg_id[ok]] = 1
    A = rec.A
    exc_src = rec.is_exc
    # excitatory first, inhibitory overwrite (IPSPs are rarer; keep them)
    for typ, val in ((True, 1), (False, -1)):
        Xt = X[:, exc_src == typ].astype(np.int32)
        At = A[:, exc_src == typ].T.astype(np.int32)       # (n_src, N)
        hit = (Xt @ At) > 0                                 # (n_bins, N): some source fired
        hit = np.vstack([np.zeros((delay_bins, N), bool), hit[:-delay_bins]]) if delay_bins else hit
        Y[hit] = val
    return dict(X=X, Y=Y, bin_ms=bin_ms, bin_w=bin_w)


def add_instrumental_noise(ev, k_exc, k_inh, base_rate_hz=30.0, seed=0):
    """Flip 'no PSP' bins into fake EPSPs / IPSPs at k * base_rate (paper's nu_strum)."""
    rng = np.random.default_rng(seed)
    Y = ev["Y"].copy()
    p_bin = base_rate_hz * ev["bin_ms"] / 1000.0
    empty = Y == 0
    fe = empty & (rng.random(Y.shape) < k_exc * p_bin)
    Y[fe] = 1
    empty &= ~fe
    fi = empty & (rng.random(Y.shape) < k_inh * p_bin)
    Y[fi] = -1
    return dict(ev, Y=Y)


def misclassify_ipsps(ev, frac, seed=0):
    """Relabel a fraction of IPSPs as EPSPs (paper Sec. 3.2, Fig. 3C-D)."""
    if frac <= 0:
        return ev
    rng = np.random.default_rng(seed)
    Y = ev["Y"].copy()
    ii = np.flatnonzero(Y.ravel() == -1)
    flip = ii[rng.random(ii.size) < frac]
    Y.ravel()[flip] = 1
    return dict(ev, Y=Y)


def detect_events_from_voltage(rec, bin_ms=1.0, k_mad=4.0, smooth_ms=0.5, refractory_ms=2.0):
    """Derivative-threshold PSP onset detector (a stand-in for the Perona-Malik pipeline).

    Onsets are bins where the smoothed dV/dt exceeds +k*MAD (EPSP) or falls below -k*MAD
    (IPSP), outside spike windows.  Spikes are taken from rec (spike detection is easy)."""
    bin_w = bin_ms / rec.t_unit_ms
    n_bins = int(np.floor(rec.T / bin_w))
    X = bin_spikes(rec.spike_t, rec.spike_id, rec.N, n_bins, bin_w)
    V = rec.V.astype(float)
    w = max(int(round(smooth_ms / rec.t_unit_ms / rec.dt)), 1)
    if w > 1:
        ker = np.ones(w) / w
        V = np.apply_along_axis(lambda x: np.convolve(x, ker, mode="same"), 0, V)
    dV = np.gradient(V, rec.dt, axis=0)
    mask = spike_mask(rec, rec.meta.get("spike_pad", 5.0))
    Y = np.zeros((n_bins, rec.N), np.int8)
    ref = max(int(round(refractory_ms / rec.t_unit_ms / rec.dt)), 1)
    for i in range(rec.N):
        d = dV[:, i]
        good = ~mask[:, i]
        med = np.median(d[good])
        mad = 1.4826 * np.median(np.abs(d[good] - med)) + 1e-12
        for sign in (1, -1):
            above = good & (sign * (d - med) > k_mad * mad)
            on = np.flatnonzero(above[1:] & ~above[:-1]) + 1
            last = -10 ** 9
            for o in on:
                if o - last < ref:
                    continue
                last = o
                b = int(o * rec.dt / bin_w)
                if b < n_bins and Y[b, i] == 0:
                    Y[b, i] = sign
    return dict(X=X, Y=Y, bin_ms=bin_ms, bin_w=bin_w)


def event_stats(ev):
    Y = ev["Y"]
    T_s = Y.shape[0] * ev["bin_ms"] / 1000.0
    return dict(epsp_hz=float((Y == 1).sum(0).mean() / T_s), ipsp_hz=float((Y == -1).sum(0).mean() / T_s),
                spike_hz=float(ev["X"].sum(0).mean() / T_s))


# ------------------------------------------------------------------ template matching
def psp_template(dt, tau_rise, tau_decay, length=None):
    """Double-exponential PSP shape (peak normalised to 1), sampled every dt."""
    if length is None:
        length = 5.0 * tau_decay
    t = np.arange(0.0, length, dt)
    T = (1.0 - np.exp(-t / tau_rise)) * np.exp(-t / tau_decay)
    return T / T.max()


def _sliding_sum(x, L):
    c = np.concatenate([[0.0], np.cumsum(x)])
    return c[L:] - c[:-L]


def clements_bekkers(v, T):
    """Clements & Bekkers (1997, Biophys J 73:220) detection criterion.

    At every start position t the segment v[t:t+L] is fitted as  scale * T + offset  by
    least squares; the criterion is scale / (standard error of the fit).  Large positive
    values = an upward PSP-shaped deflection starting at t; large negative = downward.
    All positions are computed at once with sliding sums and one cross-correlation."""
    from scipy.signal import correlate
    L = len(T)
    sT, sT2 = T.sum(), (T ** 2).sum()
    sD = _sliding_sum(v, L)
    sD2 = _sliding_sum(v ** 2, L)
    sTD = correlate(v, T, mode="valid", method="fft")
    denom = sT2 - sT ** 2 / L
    a = (sTD - sT * sD / L) / denom
    c = (sD - a * sT) / L
    sse = sD2 + a ** 2 * sT2 + L * c ** 2 - 2 * a * sTD - 2 * c * sD + 2 * a * c * sT
    se = np.sqrt(np.maximum(sse, 1e-30) / (L - 1))
    return a / se


TEMPLATE_DEFAULTS = {          # rise / decay time constants in model time units (ms)
    # starting shapes; `calibrate=True` refines them from the data itself
    "fhn": dict(tau_rise=1.5, tau_decay_exc=5.0, tau_decay_inh=10.0, thresh=3.5, post_spike=20.0),
    "hh": dict(tau_rise=0.7, tau_decay_exc=3.0, tau_decay_inh=4.0, thresh=3.5, post_spike=8.0),
    "ht": dict(tau_rise=0.5, tau_decay_exc=3.0, tau_decay_inh=7.0, thresh=3.5, post_spike=8.0),
}


def detect_events_template(rec, bin_ms=1.0, tau_rise=None, tau_decay_exc=None, tau_decay_inh=None,
                           thresh=None, post_spike=None, min_sep_ms=None, smooth_ms=0.5,
                           calibrate=True, _return_onsets=False):
    """PSP onset detection by template matching (Clements & Bekkers 1997), a standard,
    model-free electrophysiology method -- unlike the physics methods it uses only the
    expected PSP *shape*, not the neuron equations.

    For every neuron: criterion trace for an excitatory and an inhibitory template; onsets
    are local maxima of |criterion| above `thresh`, at least `min_sep_ms` apart, outside a
    window around the neuron's own spikes (spike + `post_spike` recovery).  Each onset is
    assigned to the class with the larger criterion."""
    d = TEMPLATE_DEFAULTS.get(rec.meta.get("model", "fhn"), TEMPLATE_DEFAULTS["fhn"])
    tr = tau_rise if tau_rise is not None else d["tau_rise"]
    tde = tau_decay_exc if tau_decay_exc is not None else d["tau_decay_exc"]
    tdi = tau_decay_inh if tau_decay_inh is not None else d["tau_decay_inh"]
    thr = thresh if thresh is not None else d["thresh"]
    post = post_spike if post_spike is not None else d["post_spike"]
    sep = int(round((min_sep_ms if min_sep_ms is not None else 2.0 * tr + 1.0) / rec.t_unit_ms / rec.dt))
    sep = max(sep, 1)
    bin_w = bin_ms / rec.t_unit_ms
    n_bins = int(np.floor(rec.T / bin_w))
    X = bin_spikes(rec.spike_t, rec.spike_id, rec.N, n_bins, bin_w)
    Y = np.zeros((n_bins, rec.N), np.int8)
    V = rec.V.astype(float)
    w = max(int(round(smooth_ms / rec.t_unit_ms / rec.dt)), 1)
    if w > 1:
        ker = np.ones(w) / w
        V = np.apply_along_axis(lambda x: np.convolve(x, ker, mode="same"), 0, V)
    if calibrate:
        # one refinement pass: detect with the starting shapes, average the detected events
        # of each class, fit a double exponential to each average, detect again
        on = detect_events_template(rec, bin_ms, tr, tde, tdi, thr, post, min_sep_ms, smooth_ms,
                                    calibrate=False, _return_onsets=True)
        fits = {}
        for c, td0 in ((1, tde), (-1, tdi)):
            fits[c] = _fit_shape(rec, on, c, rec.dt, tr, td0)
        tr = 0.5 * (fits[1][0] + fits[-1][0])
        tde, tdi = fits[1][1], fits[-1][1]
    Te = psp_template(rec.dt, tr, tde)
    Ti = psp_template(rec.dt, tr, tdi)
    onsets = []
    # exclusion zone: from shortly before each own spike to `post` after it
    n = V.shape[0]
    excl = np.zeros((n, rec.N), bool)
    lo, hi = int(np.ceil(2.0 / rec.dt)), int(np.ceil(post / rec.dt))
    for kk, j in zip(np.round(rec.spike_t / rec.dt).astype(int), rec.spike_id):
        excl[max(kk - lo, 0):min(kk + hi + 1, n), j] = True
    for i in range(rec.N):
        ce = clements_bekkers(V[:, i], Te)
        ci = -clements_bekkers(V[:, i], Ti)                  # inhibitory: downward deflection
        m = min(len(ce), len(ci))
        ce, ci = ce[:m], ci[:m]
        score = np.maximum(ce, ci)
        cls = np.where(ce >= ci, 1, -1)
        ok = (score > thr) & ~excl[:m, i]
        # local maxima of the score inside the accepted region, at least `sep` apart
        cand = np.flatnonzero(ok)
        if cand.size == 0:
            continue
        order = cand[np.argsort(-score[cand])]
        taken = np.zeros(m, bool)
        for t in order:
            if taken[max(t - sep, 0):t + sep + 1].any():
                continue
            taken[t] = True
            onsets.append((i, t, cls[t]))
            b = int(t * rec.dt / bin_w)
            if b < n_bins:
                Y[b, i] = cls[t]
    if _return_onsets:
        return onsets
    return dict(X=X, Y=Y, bin_ms=bin_ms, bin_w=bin_w,
                template=dict(tau_rise=tr, tau_decay_exc=tde, tau_decay_inh=tdi, thresh=thr))


def _fit_shape(rec, onsets, c, dt, tr0, td0):
    """Average the detected events of class c and fit (tau_rise, tau_decay) by grid search."""
    L = int(round(6 * td0 / dt))
    V = rec.V.astype(float)
    segs = []
    for i, t, cc in onsets:
        if cc != c or t + L >= V.shape[0]:
            continue
        seg = V[t:t + L, i] - V[t, i]
        segs.append(c * seg)
    if len(segs) < 20:
        return tr0, td0
    avg = np.mean(segs, 0)
    if avg.max() <= 0:
        return tr0, td0
    avg = avg / avg.max()
    best = (np.inf, tr0, td0)
    for tr in tr0 * np.array([0.5, 0.75, 1.0, 1.5, 2.0]):
        for td in td0 * np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0]):
            if td <= tr:
                continue
            T = psp_template(dt, tr, td, length=L * dt)[:L]
            err = np.sum((avg[:len(T)] - T) ** 2)
            if err < best[0]:
                best = (err, tr, td)
    return best[1], best[2]


def widen_lags(ev, lags, lag_min=1):
    """MCLRL links y^t to x^{t-1}.  Detected onsets are shifted and jittered relative to the
    true ones, so x^{t-1} can be replaced by 'spiked in any bin from t-lag_max to t-lag_min'.
    `lags` is either an int (window 1..lags, lags=1 = the paper's model) or a (min, max) pair.
    Because _Problem pairs X[t-1] with Y[t], the window is built on the shifted X."""
    lo, hi = (lag_min, lags) if np.isscalar(lags) else (int(lags[0]), int(lags[1]))
    if lo == 1 and hi <= 1:
        return ev
    X = ev["X"].astype(bool)
    Xw = np.zeros_like(X)
    # Xw[t-1] must mean "spike in [t-hi, t-lo]"  ->  Xw[u] = OR_{k=lo-1..hi-1} X[u-k]
    for k in range(lo - 1, hi):
        if k >= 0:
            Xw[k:] |= X[:X.shape[0] - k] if k > 0 else X
        else:                                    # k = -1: spike in the same bin as the event
            Xw[:-1] |= X[1:]
    return dict(ev, X=Xw.astype(np.int8), lags=(lo, hi))


def auto_lags(ev, max_lag=12, baseline=(15, 30), frac=0.5):
    """Choose the MCLRL look-back window blindly: the pooled cross-correlogram between all
    spikes and all detected PSP onsets of OTHER neurons peaks at the typical spike-to-onset
    delay.  Lags whose excess over the far-lag baseline is >= frac x peak form the window.
    Uses no ground truth."""
    X = ev["X"].astype(float)
    Ya = (ev["Y"] != 0).astype(float)
    tot_x = X.sum(1)
    c = []
    for L in range(0, baseline[1] + 1):
        # sum_t sum_{i != j} X[t-L, j] * Ya[t, i]
        a = (X[:X.shape[0] - L] @ np.ones(X.shape[1])) if L >= 0 else None
        num = (tot_x[:len(tot_x) - L] * Ya[L:].sum(1)).sum() - (X[:X.shape[0] - L] * Ya[L:]).sum()
        c.append(num)
    c = np.array(c)
    base = np.median(c[baseline[0]:baseline[1] + 1])
    ex = c[:max_lag + 1] - base
    if ex.max() <= 0:
        return (1, 1)
    good = np.flatnonzero(ex >= frac * ex.max())
    lo, hi = int(good.min()), int(good.max())
    return (max(lo, 0), max(hi, max(lo, 1)))


def detection_quality(ev_det, ev_true, tol_bins=2):
    """Precision / recall of detected PSP onsets against the simulator's ground truth,
    per class; a detection matches a true event of the same class within +-tol_bins."""
    out = {}
    from scipy.ndimage import binary_dilation
    for name, c in (("exc", 1), ("inh", -1)):
        D = ev_det["Y"] == c
        Tt = ev_true["Y"] == c
        st = np.ones((2 * tol_bins + 1, 1), bool)
        Td = binary_dilation(Tt, structure=st)
        Dd = binary_dilation(D, structure=st)
        tp_d = int((D & Td).sum())
        tp_t = int((Tt & Dd).sum())
        out[f"precision_{name}"] = tp_d / max(int(D.sum()), 1)
        out[f"recall_{name}"] = tp_t / max(int(Tt.sum()), 1)
        out[f"n_det_{name}"] = int(D.sum())
        out[f"n_true_{name}"] = int(Tt.sum())
    return out


def detect_events_deconv(rec, bin_ms=1.0, tau_rise=None, tau_decay_exc=None, tau_decay_inh=None,
                         k_mad=3.5, post_spike=None, smooth_ms=0.5, fmax_frac=0.25):
    """Deconvolution detector (Pernia-Andrade et al. 2012, Biophys J 103:1429): the voltage
    is deconvolved with the PSP template in the Fourier domain (low-pass limited to keep
    noise in check), turning overlapping PSPs into separate sharp peaks; peaks beyond
    k_mad robust SDs are onsets.  Separate passes with the excitatory and inhibitory
    templates; each onset takes the sign of its peak."""
    d = TEMPLATE_DEFAULTS.get(rec.meta.get("model", "fhn"), TEMPLATE_DEFAULTS["fhn"])
    tr = tau_rise if tau_rise is not None else d["tau_rise"]
    tde = tau_decay_exc if tau_decay_exc is not None else d["tau_decay_exc"]
    tdi = tau_decay_inh if tau_decay_inh is not None else d["tau_decay_inh"]
    post = post_spike if post_spike is not None else d["post_spike"]
    bin_w = bin_ms / rec.t_unit_ms
    n_bins = int(np.floor(rec.T / bin_w))
    X = bin_spikes(rec.spike_t, rec.spike_id, rec.N, n_bins, bin_w)
    Y = np.zeros((n_bins, rec.N), np.int8)
    V = rec.V.astype(float)
    n = V.shape[0]
    excl = np.zeros((n, rec.N), bool)
    lo, hi = int(np.ceil(2.0 / rec.dt)), int(np.ceil(post / rec.dt))
    for kk, j in zip(np.round(rec.spike_t / rec.dt).astype(int), rec.spike_id):
        excl[max(kk - lo, 0):min(kk + hi + 1, n), j] = True
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    f = np.fft.rfftfreq(nfft)
    lowpass = np.exp(-(f / (fmax_frac * 0.5)) ** 2)          # Gaussian low-pass on the deconvolution
    sep = max(int(round((2 * tr + 1) / rec.dt)), 1)
    for i in range(rec.N):
        v = V[:, i].copy()
        good = ~excl[:, i]
        v[~good] = np.median(v[good]) if good.any() else 0.0  # neutralise spike windows
        v = v - np.median(v)
        Fv = np.fft.rfft(v, nfft)
        best = np.zeros(n)
        sign = np.zeros(n, np.int8)
        for c, td in ((1, tde), (-1, tdi)):
            T = psp_template(rec.dt, tr, td)
            FT = np.fft.rfft(T, nfft)
            dcv = np.fft.irfft(Fv / (FT + 1e-3 * np.abs(FT).max()) * lowpass, nfft)[:n]
            z = c * dcv
            med = np.median(z[good])
            mad = 1.4826 * np.median(np.abs(z[good] - med)) + 1e-12
            z = (z - med) / mad
            upd = z > best
            best[upd] = z[upd]
            sign[upd] = c
        ok = (best > k_mad) & good
        cand = np.flatnonzero(ok)
        order = cand[np.argsort(-best[cand])]
        taken = np.zeros(n, bool)
        for t in order:
            if taken[max(t - sep, 0):t + sep + 1].any():
                continue
            taken[t] = True
            b = int(t * rec.dt / bin_w)
            if b < n_bins:
                Y[b, i] = sign[t]
    return dict(X=X, Y=Y, bin_ms=bin_ms, bin_w=bin_w)
