"""Aggregate benchmark results, run the statistics, draw the figures.

Statistics follow handbook Part VI:
  * the experimental unit is the NETWORK: repetitions are averaged within a network first
  * paired Wilcoxon signed-rank test of each method against the reference (MCLRL)
    on per-network MCC, Holm-Bonferroni correction over all tests of an experiment
  * medians with IQR and bootstrap 95% CIs over networks
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

# fixed categorical order (reference palette, light mode); colour follows the method
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def _cond_label(cond, factors):
    return ", ".join(f"{k}={cond.get(k)}" for k in factors) if factors else "all"


def load_rows(out_dir):
    rows = []
    for fn in sorted(glob.glob(os.path.join(out_dir, "rows", "*.json"))):
        with open(fn) as f:
            rows.append(json.load(f))
    return rows


def long_table(rows, factors):
    rec = []
    for r in rows:
        base = dict(job_id=r["job_id"], network=r["network"], rep=r["rep"], cond_idx=r["cond_idx"],
                    N_obs=r["N_obs"], n_links=r["n_links"], rate_hz=r["rate_hz"], corr_mean=r["corr_mean"])
        for k in factors:
            v = r["cond"].get(k)
            base[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
        base["condition"] = _cond_label(r["cond"], factors)
        for m, res in r["methods"].items():
            if "error" in res:
                rec.append(dict(base, method=m, rule="error", error=res["error"]))
                continue
            o = res["oracle"]
            rec.append(dict(base, method=m, rule="oracle", mcc_all=o["oracle_mcc_all"],
                            mcc_exc=o["oracle_mcc_exc"], mcc_inh=o["oracle_mcc_inh"],
                            sign_err=res["oracle_row"].get("sign_err"), n_pred=res["oracle_row"].get("n_pred"),
                            w_corr=res["oracle_row"].get("w_corr"), pauc=res["pauc"],
                            plateau=o["plateau_decades"], runtime_s=res["runtime_s"]))
            for rule, sc in res["select"].items():
                if "error" in sc:
                    continue
                rec.append(dict(base, method=m, rule=rule, mcc_all=sc["mcc_all"], mcc_exc=sc["mcc_exc"],
                                mcc_inh=sc["mcc_inh"], sign_err=sc["sign_err"], n_pred=sc["n_pred"],
                                runtime_s=res["runtime_s"]))
    return pd.DataFrame(rec)


def per_network(df):
    keys = [c for c in df.columns if c not in ("job_id", "rep", "error", "mcc_all", "mcc_exc", "mcc_inh",
                                                 "sign_err", "n_pred", "w_corr", "pauc", "plateau",
                                                 "runtime_s", "rate_hz", "corr_mean", "N_obs", "n_links")]
    num = ["mcc_all", "mcc_exc", "mcc_inh", "sign_err", "n_pred", "w_corr", "pauc", "plateau", "runtime_s",
           "rate_hz", "corr_mean"]
    num = [c for c in num if c in df.columns]
    d = df[df.rule != "error"]
    return d.groupby(keys, dropna=False)[num].mean().reset_index()


def _boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = np.median(rng.choice(x, (n, x.size)), axis=1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def summary(net):
    g = net.groupby(["condition", "method", "rule"])
    out = []
    for (c, m, r), d in g:
        x = d["mcc_all"].values
        lo, hi = _boot_ci(x)
        out.append(dict(condition=c, method=m, rule=r, n_networks=len(d), mcc_median=np.median(x),
                        mcc_q25=np.percentile(x, 25), mcc_q75=np.percentile(x, 75), ci_lo=lo, ci_hi=hi,
                        mcc_exc=d["mcc_exc"].median(), mcc_inh=d["mcc_inh"].median(),
                        sign_err=d["sign_err"].median(), runtime_s=d["runtime_s"].median()))
    return pd.DataFrame(out)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def paired_tests(net, references=("mclrl",), blind=None, primary=None):
    """Compare each method with each reference on per-network MCC(all):
    oracle vs oracle, and each method's blind rule vs the reference's blind rule.

    Multiple-comparison control: tests are split into a CONFIRMATORY family (methods and
    kinds listed under analysis.primary in the config, fixed before seeing results) and an
    EXPLORATORY family (everything else); Holm is applied within each family separately.
    Report p_holm of the confirmatory family as the paper's evidence."""
    from scipy.stats import wilcoxon
    if isinstance(references, str):
        references = [references]
    blind = blind or {}
    primary = primary or {}
    p_methods, p_kinds = set(primary.get("methods", [])), set(primary.get("kinds", ["blind"]))
    out = []
    for reference in references:
        if reference not in set(net.method):
            continue
        methods = [m for m in net.method.unique() if m not in references]
        for cond, d in net.groupby("condition"):
            for m in methods:
                for kind in ("oracle", "blind"):
                    rm = "oracle" if kind == "oracle" else blind.get(m, "gap")
                    rr = "oracle" if kind == "oracle" else blind.get(reference, "dale")
                    a = d[(d.method == m) & (d.rule == rm)].set_index("network")["mcc_all"]
                    b = d[(d.method == reference) & (d.rule == rr)].set_index("network")["mcc_all"]
                    common = a.index.intersection(b.index)
                    if len(common) < 2:
                        continue
                    diff = a[common].values - b[common].values
                    if len(common) >= 5 and np.any(diff != 0):
                        p = wilcoxon(a[common].values, b[common].values, zero_method="zsplit").pvalue
                    else:
                        p = np.nan
                    fam = "confirmatory" if (m in p_methods and kind in p_kinds) else "exploratory"
                    out.append(dict(family=fam, condition=cond, method=m, reference=reference, kind=kind,
                                    rule=rm, ref_rule=rr, n=len(common), median_diff=float(np.median(diff)),
                                    wins=int((diff > 0).sum()), losses=int((diff < 0).sum()), p=p))
    res = pd.DataFrame(out)
    if len(res):
        res["p_holm"] = np.nan
        for fam in res.family.unique():
            ok = res.p.notna() & (res.family == fam)
            if ok.any():
                res.loc[ok, "p_holm"] = holm(res.loc[ok, "p"].values)
        res = res.sort_values(["family", "condition", "method"]).reset_index(drop=True)
    return res


# -------------------------------------------------------------------- figures
def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def method_colors(methods):
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(methods)}


def fig_curves(rows, out_png, methods_order, network=None, cond_idx=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if cond_idx is None:            # default: the last condition of the grid (usually most data)
        cond_idx = max(r["cond_idx"] for r in rows)
    sel = [r for r in rows if r["cond_idx"] == cond_idx and r["rep"] == 0 and
           (network is None or r["network"] == network)]
    if not sel:
        return
    r = sel[0]
    ms = [m for m in methods_order if m in r["methods"] and "curve" in r["methods"][m]]
    cols = method_colors(methods_order)
    fig, axes = plt.subplots(1, len(ms), figsize=(3.2 * len(ms), 2.8), squeeze=False, facecolor=SURFACE)
    for ax, m in zip(axes[0], ms):
        c = r["methods"][m]["curve"]
        lam = np.array(c["lam"])
        for key, ls, lab in (("mcc_all", "-", "all"), ("mcc_exc", "--", "exc"), ("mcc_inh", ":", "inh")):
            ax.plot(lam, c[key], ls, color=cols[m] if key == "mcc_all" else INK2, lw=2 if key == "mcc_all" else 1.2,
                    marker="o" if key == "mcc_all" else None, ms=3, label=lab)
        ax.set_xscale("log")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"{m}  ({r['cond'] and ', '.join(f'{k}={v}' for k, v in r['cond'].items() if v not in (None, 0, 0.0, 1.0, [0, 0], 'random'))})",
                     fontsize=8, color=INK)
        ax.set_xlabel("λ (method units)", fontsize=8, color=INK2)
        _style(ax)
    axes[0][0].set_ylabel("MCC", fontsize=8, color=INK2)
    axes[0][-1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_factor(net, factor, out_png, methods_order, rules=("oracle",), facet=None, blind=None):
    """Median (IQR band) MCC(all) across networks vs the levels of one factor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blind = blind or {}
    cols = method_colors(methods_order)
    facets = [None] if facet is None else list(net[facet].dropna().unique())
    kinds = ["oracle", "blind"] if "blind" in rules else ["oracle"]
    fig, axes = plt.subplots(len(kinds), len(facets), figsize=(3.6 * len(facets), 2.9 * len(kinds)),
                             squeeze=False, facecolor=SURFACE)
    for ki, kind in enumerate(kinds):
        for fi, fv in enumerate(facets):
            ax = axes[ki][fi]
            d = net if fv is None else net[net[facet] == fv]
            levels = list(dict.fromkeys(d[factor].tolist()))
            x = np.arange(len(levels))
            for m in methods_order:
                rule = "oracle" if kind == "oracle" else blind.get(m, "gap")
                dm = d[(d.method == m) & (d.rule == rule)]
                if dm.empty:
                    continue
                med = [dm[dm[factor] == lv]["mcc_all"].median() for lv in levels]
                q1 = [dm[dm[factor] == lv]["mcc_all"].quantile(0.25) for lv in levels]
                q3 = [dm[dm[factor] == lv]["mcc_all"].quantile(0.75) for lv in levels]
                ax.fill_between(x, q1, q3, color=cols[m], alpha=0.15, lw=0)
                ax.plot(x, med, "-o", color=cols[m], lw=2, ms=4, label=f"{m}" + ("" if kind == "oracle" else f" [{rule}]"))
            ax.set_xticks(x)
            ax.set_xticklabels([str(l) for l in levels], fontsize=8)
            ax.set_xlabel(factor, fontsize=8, color=INK2)
            ax.set_ylabel(f"MCC(all), {kind} λ", fontsize=8, color=INK2)
            ax.set_ylim(min(0.0, ax.get_ylim()[0]), 1.02)
            if fv is not None:
                ax.set_title(f"{facet}={fv}", fontsize=9, color=INK)
            _style(ax)
            ax.legend(fontsize=6.5, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_bias(rows, out_png, methods_order, blind=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blind = blind or {}
    cols = method_colors(methods_order)
    fig, ax = plt.subplots(figsize=(4.2, 3.0), facecolor=SURFACE)
    for m in methods_order:
        fp = None
        n = None
        for r in rows:
            res = r["methods"].get(m)
            if not res or "bias" not in res:
                continue
            b = res["bias"].get(blind.get(m, "gap")) or res["bias"].get("oracle")
            f = np.array([x["fp"] for x in b], float)
            nn = np.array([x["n"] for x in b], float)
            fp = f if fp is None else fp + f
            n = nn if n is None else n + nn
        if fp is None:
            continue
        ax.plot(np.arange(1, len(fp) + 1), fp / np.maximum(n, 1), "-o", color=cols[m], lw=2, ms=4, label=m)
    ax.set_xlabel("|voltage correlation| quartile of unconnected pairs", fontsize=8, color=INK2)
    ax.set_ylabel("false-positive rate", fontsize=8, color=INK2)
    _style(ax)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_runtime(net, out_png, methods_order):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = method_colors(methods_order)
    d = net[net.rule == "oracle"]
    ms = [m for m in methods_order if m in d.method.values]
    vals = [d[d.method == m]["runtime_s"].median() for m in ms]
    fig, ax = plt.subplots(figsize=(4.2, 0.45 * len(ms) + 1.0), facecolor=SURFACE)
    ax.barh(range(len(ms)), vals, color=[cols[m] for m in ms], height=0.6)
    for i, v in enumerate(vals):
        ax.text(v, i, f"  {v:.0f} s", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(ms)))
    ax.set_yticklabels(ms, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("median runtime per fit (s, log scale)", fontsize=8, color=INK2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def analyze(out_dir, cfg):
    rows = load_rows(out_dir)
    if not rows:
        raise SystemExit(f"no results in {out_dir}")
    factors = list(cfg.get("factors", {}).keys())
    an = cfg.get("analysis", {})
    references = an.get("references", [an.get("reference", "mclrl")])
    blind = {m: (an.get("blind", {}).get(m) or mc.get("select", ["gap"])[0]) for m, mc in cfg["methods"].items()}
    methods_order = list(cfg["methods"].keys())
    adir = os.path.join(out_dir, "analysis")
    os.makedirs(adir, exist_ok=True)
    df = long_table(rows, factors)
    df = df[df.method.isin(list(cfg["methods"]))]        # ignore results of methods no longer in the config
    df.to_csv(os.path.join(adir, "long.csv"), index=False)
    errs = df[df.rule == "error"]
    if len(errs):
        errs.to_csv(os.path.join(adir, "errors.csv"), index=False)
    net = per_network(df)
    net.to_csv(os.path.join(adir, "per_network.csv"), index=False)
    summ = summary(net)
    summ.to_csv(os.path.join(adir, "summary.csv"), index=False)
    tests = pd.DataFrame()
    if any(r in net.method.values for r in references):
        tests = paired_tests(net, references, blind, an.get("primary"))
        tests.to_csv(os.path.join(adir, "tests.csv"), index=False)
    # LaTeX table: oracle and blind MCC per condition x method
    tab = []
    for (c, m), d in summ.groupby(["condition", "method"]):
        o = d[d.rule == "oracle"]
        b = d[d.rule == blind.get(m, "gap")]
        fmt = lambda x: "--" if x.empty else f"{x.mcc_median.iloc[0]:.3f} [{x.mcc_q25.iloc[0]:.2f}, {x.mcc_q75.iloc[0]:.2f}]"
        tab.append(dict(condition=c, method=m, oracle=fmt(o), blind=fmt(b), rule=blind.get(m, "gap")))
    tab = pd.DataFrame(tab)
    with open(os.path.join(adir, "table.tex"), "w") as f:
        f.write(tab.to_latex(index=False, escape=True))
    # figures
    fig_curves(rows, os.path.join(adir, "fig_mcc_vs_lambda.png"), methods_order)
    for i, fac in enumerate(factors):
        others = [f for f in factors if f != fac]
        facet = others[0] if others else None
        fig_factor(net, fac, os.path.join(adir, f"fig_factor_{fac.replace('.', '_')}.png"), methods_order,
                   rules=("oracle", "blind"), facet=facet, blind=blind)
    fig_bias(rows, os.path.join(adir, "fig_correlation_bias.png"), methods_order, blind)
    fig_runtime(net, os.path.join(adir, "fig_runtime.png"), methods_order)
    return dict(df=df, net=net, summary=summ, tests=tests, adir=adir)
