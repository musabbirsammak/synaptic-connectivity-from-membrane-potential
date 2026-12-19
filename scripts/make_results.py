#!/usr/bin/env python
"""Re-analyse every experiment reported in the paper and write all result tables
and figures in one go.

  python scripts/make_results.py              # re-runs the analysis, then tables + figures
  python scripts/make_results.py --no-analyze # only rebuild tables + figures from existing CSVs

Inputs : configs/<exp>.yaml and results/<exp>/rows/*.json  (or results/<exp>/analysis/*.csv)
Outputs: paper/tables/*.tex      LaTeX tables (booktabs), included by paper/results.tex
         paper/figures/*.pdf     figures (a .png copy of each is written too)
         paper/results_numbers.md every number shown in the tables, in plain text

The blind lambda rule of each method is the one fixed in the config before the runs
(analysis.blind, otherwise the first entry of the method's `select` list), so the tables
report exactly the rules that the confirmatory tests use.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

from synconn.bench import load_config  # noqa: E402

# ---------------------------------------------------------------- experiments ---------
EXPERIMENTS = [
    dict(name="01b_reproduce_mclrl_fhn", kind="repro",
         title="Reproduction of MCLRL under instrumental noise and IPSP misclassification"),
    dict(name="04_noise", factors=["obs_noise"],
         title="Observation noise"),
    dict(name="06_recording_length", factors=["record_length"],
         title="Recording length"),
    dict(name="07_synchrony", factors=["data.sim.shared_rate", "data.coupling_gain"],
         title="Shared input and coupling strength"),
    dict(name="08_subsampling", factors=["observed_frac", "subsample_mode"],
         title="Partial observation of the network"),
    dict(name="10_mismatch_hh", factors=["record_length", "obs_noise"],
         title="Model mismatch (HH data, FHN model)"),
]

# order and labels of methods (methods absent from an experiment are skipped)
METHODS = [
    ("mclrl", r"MCLRL\textsubscript{true}", "MCLRL, true events"),
    ("mclrl_template", r"MCLRL\textsubscript{tmpl}", "MCLRL, template-detected events"),
    ("mclrl_detected", r"MCLRL\textsubscript{deriv}", "MCLRL, derivative-detected events"),
    ("residual_fhn", r"Res\textsubscript{FHN}", "Residual regression, FHN"),
    ("residual_fhn_raw", r"Res\textsubscript{FHN,raw}", "Residual regression, FHN, no smoothing"),
    ("residual_inf", r"Res\textsubscript{FHN,E/I}", "Residual regression, FHN, inferred E/I"),
    ("residual_hh", r"Res\textsubscript{HH}", "Residual regression, HH (matched)"),
    ("residual_fhn_mm", r"Res\textsubscript{FHN}", "Residual regression, FHN (mismatched)"),
    ("residual_fhn_mm_inf", r"Res\textsubscript{FHN,E/I}", "Residual regression, FHN (mismatched), inferred E/I"),
    ("diffsim_fhn_mm", r"DiffSim\textsubscript{FHN}", "Differentiable simulation, FHN (mismatched)"),
]
TEX = {m: t for m, t, _ in METHODS}
LONG = {m: l for m, _, l in METHODS}
ORDER = [m for m, _, _ in METHODS]

FACTOR_LABEL = {
    "obs_noise": "Noise (SD units)",
    "record_length": "Length (s)",
    "data.sim.shared_rate": "Shared input",
    "data.coupling_gain": "Coupling gain",
    "observed_frac": "Observed fraction",
    "subsample_mode": "Subset",
    "event_noise": "Instrumental noise",
    "misclass": "Misclassified IPSPs",
}
MODE_ORDER = {"all": -1, "random": 0, "less": 1, "most": 2}
MODE_LABEL = {"all": "all", "random": "random", "less": "least connected", "most": "most connected"}

COLORS = {"mclrl": "#444444", "mclrl_template": "#d1495b", "mclrl_detected": "#edae49",
          "residual_fhn": "#00798c", "residual_fhn_mm": "#00798c", "residual_fhn_raw": "#8ecae6",
          "residual_inf": "#30638e", "residual_fhn_mm_inf": "#30638e", "residual_hh": "#2a9d8f",
          "diffsim_fhn_mm": "#6a4c93"}


# ---------------------------------------------------------------- helpers -------------
def parse_condition(s):
    """'a=1, b=[0, 1]' -> {'a': '1', 'b': '[0, 1]'} (list values may contain commas)."""
    return {k: v.strip() for k, v in re.findall(r"([\w.]+)=(\[[^\]]*\]|[^,]+)", s)}


def as_value(k, v):
    if k == "subsample_mode":
        return v
    if v.startswith("["):
        return tuple(json.loads(v))
    return float(v)


def sort_key(k, v):
    if k == "subsample_mode":
        return MODE_ORDER.get(v, 9)
    if k == "observed_frac":
        return -v
    return v


def show(k, v):
    if k == "record_length":
        s = v / 1000.0
        return f"{s:g}"
    if k == "subsample_mode":
        return MODE_LABEL.get(v, v)
    if k == "misclass":
        return f"{int(round(v * 100))}\\%"
    if isinstance(v, tuple):
        return "(" + ", ".join(str(int(x)) for x in v) + ")"
    return f"{v:g}"


def fmt_p(p):
    if not np.isfinite(p):
        return "--"
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def blind_rules(cfg, methods):
    an = cfg.get("analysis", {})
    b = dict(an.get("blind", {}))
    out = {}
    for m in methods:
        if m in b:
            out[m] = b[m]
        elif m in cfg.get("methods", {}):
            out[m] = cfg["methods"][m].get("select", ["gap"])[0]
        else:
            out[m] = "dale" if m.startswith("mclrl") else "gap"
    return out


def read_csv(path):
    """Read a CSV; None if it is missing or empty (e.g. tests.csv of a single-method experiment)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    try:
        d = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    return d if len(d) else None


def load_experiment(exp, analyze_first):
    cfg_path = os.path.join(ROOT, "configs", exp["name"] + ".yaml")
    cfg = load_config(cfg_path)
    out = cfg["out"] if os.path.isabs(cfg["out"]) else os.path.join(ROOT, cfg["out"])
    adir = os.path.join(out, "analysis")
    if analyze_first and glob.glob(os.path.join(out, "rows", "*.json")):
        from synconn.analysis import analyze
        print(f"  analysing {exp['name']} ...")
        analyze(out, cfg)
    summ_f = os.path.join(adir, "summary.csv")
    if not os.path.exists(summ_f):
        print(f"  skip {exp['name']}: no {summ_f}")
        return None
    s = read_csv(summ_f)
    t = read_csv(os.path.join(adir, "tests.csv"))
    pn = read_csv(os.path.join(adir, "per_network.csv"))
    factors = exp.get("factors") or list(cfg.get("factors", {}).keys())
    for frame in [x for x in (s, t, pn) if x is not None]:
        parsed = frame["condition"].map(parse_condition)
        for k in factors:
            frame[k] = parsed.map(lambda d, k=k: as_value(k, d[k]) if k in d else np.nan)
    if "observed_frac" in factors and "subsample_mode" in factors:
        # with every neuron observed the three subset modes are the same recording: keep one row
        def collapse(frame):
            if frame is None:
                return None
            frame = frame[(frame.observed_frac < 1.0) | (frame.subsample_mode == "random")].copy()
            frame.loc[frame.observed_frac >= 1.0, "subsample_mode"] = "all"
            return frame
        s, t, pn = collapse(s), collapse(t), collapse(pn)
    methods = [m for m in ORDER if m in set(s.method)] + sorted(set(s.method) - set(ORDER))
    return dict(cfg=cfg, summary=s, tests=t, per_network=pn, factors=factors, methods=methods,
                blind=blind_rules(cfg, methods))


def condition_order(df, factors):
    keys = df[factors].drop_duplicates().values.tolist()
    return sorted(keys, key=lambda row: tuple(sort_key(k, v) for k, v in zip(factors, row)))


def cell(s, m, rule, cond, factors):
    sel = (s.method == m) & (s.rule == rule)
    for k, v in zip(factors, cond):
        sel &= s[k] == v
    d = s[sel]
    if not len(d):
        return None
    return d.iloc[0]


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


# ---------------------------------------------------------------- tables --------------
def table_mcc(name, E, caption, label):
    s, factors, methods, blind = E["summary"], E["factors"], E["methods"], E["blind"]
    conds = condition_order(s, factors)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{" + "l" * len(factors) + "c" * len(methods) + "}", r"\toprule"]
    head = [FACTOR_LABEL.get(k, k) for k in factors] + [f"{TEX.get(m, m)} ({blind[m]})" for m in methods]
    lines.append(" & ".join(head) + r" \\")
    lines.append(r"\midrule")
    md = []
    for cond in conds:
        row = [show(k, v) for k, v in zip(factors, cond)]
        vals = {}
        for m in methods:
            r = cell(s, m, blind[m], cond, factors)
            vals[m] = None if r is None else r.mcc_median
            row.append("--" if r is None else
                       f"{r.mcc_median:.3f} {{\\scriptsize [{r.mcc_q25:.2f}, {r.mcc_q75:.2f}]}}")
        best = max((v for v in vals.values() if v is not None), default=None)
        for i, m in enumerate(methods):
            if vals[m] is not None and best is not None and abs(vals[m] - best) < 5e-4:
                j = len(factors) + i
                row[j] = r"\textbf{" + row[j].split(" {")[0] + "}" + " {" + row[j].split(" {", 1)[1]
        lines.append(" & ".join(row) + r" \\")
        md.append("| " + " | ".join([show(k, v).replace("\\%", "%") for k, v in zip(factors, cond)] +
                                    ["--" if vals[m] is None else f"{vals[m]:.3f}" for m in methods]) + " |")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    write(os.path.join(TABDIR, f"{name}_mcc.tex"), "\n".join(lines))
    hdr = "| " + " | ".join([FACTOR_LABEL.get(k, k) for k in factors] +
                            [f"{m} ({blind[m]})" for m in methods]) + " |"
    return [hdr, "|" + "---|" * (len(factors) + len(methods))] + md


def table_tests(name, E, caption, label):
    t, factors = E["tests"], E["factors"]
    if t is None or not len(t):
        return []
    t = t[t.family == "confirmatory"]
    if not len(t):
        return []
    refs = [r for r in ("mclrl_template", "mclrl") if r in set(t.reference)]
    conds = condition_order(t, factors)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\begin{tabular}{" + "l" * len(factors) + "rrr" * len(refs) + "}", r"\toprule"]
    top = [""] * len(factors) + [f"\\multicolumn{{3}}{{c}}{{vs {TEX.get(r, r)}}}" for r in refs]
    lines.append(" & ".join(top) + r" \\")
    rules = []
    for i in range(len(refs)):
        a = len(factors) + 3 * i + 1
        rules.append(f"\\cmidrule(lr){{{a}-{a + 2}}}")
    lines.append(" ".join(rules))
    lines.append(" & ".join([FACTOR_LABEL.get(k, k) for k in factors] +
                            [r"$\Delta$MCC", "W/L", r"$p_{\mathrm{Holm}}$"] * len(refs)) + r" \\")
    lines.append(r"\midrule")
    md = ["| condition | reference | median diff | wins/losses | p_holm |", "|---|---|---|---|---|"]
    for cond in conds:
        row = [show(k, v) for k, v in zip(factors, cond)]
        for r in refs:
            sel = (t.reference == r)
            for k, v in zip(factors, cond):
                sel &= t[k] == v
            d = t[sel]
            if not len(d):
                row += ["--"] * 3
                continue
            d = d.iloc[0]
            row += [f"{d.median_diff:+.3f}".replace("-", "$-$"), f"{int(d.wins)}/{int(d.losses)}", fmt_p(d.p_holm)]
            md.append(f"| {d.condition} | {r} | {d.median_diff:+.3f} | {int(d.wins)}/{int(d.losses)} | "
                      f"{d.p_holm:.2e} |")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write(os.path.join(TABDIR, f"{name}_tests.tex"), "\n".join(lines))
    return md


def table_repro(name, E, caption, label):
    s = E["summary"]
    factors = ["event_noise", "misclass"]
    conds = condition_order(s, factors)
    rules = [("oracle", "peak"), ("dale", "Dale's rule"), ("gap", "gap rule")]
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\begin{tabular}{llccc}", r"\toprule",
             " & ".join([FACTOR_LABEL[k] for k in factors] + [lab for _, lab in rules]) + r" \\",
             r"\midrule"]
    md = ["| instrumental noise | misclassified | peak | Dale | gap |", "|---|---|---|---|---|"]
    for cond in conds:
        row = [show(k, v) for k, v in zip(factors, cond)]
        nums = []
        for rule, _ in rules:
            r = cell(s, "mclrl", rule, cond, factors)
            row.append("--" if r is None else
                       f"{r.mcc_median:.3f} {{\\scriptsize [{r.mcc_q25:.2f}, {r.mcc_q75:.2f}]}}")
            nums.append("--" if r is None else f"{r.mcc_median:.3f}")
        lines.append(" & ".join(row) + r" \\")
        md.append("| " + " | ".join([show(k, v).replace("\\%", "%") for k, v in zip(factors, cond)] + nums) + " |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write(os.path.join(TABDIR, f"{name}_mcc.tex"), "\n".join(lines))
    return md


def table_simulation(all_E):
    rows = []
    for name, E in all_E.items():
        pn = E["per_network"]
        if pn is None or "rate_hz" not in pn:
            continue
        first = pn[pn.condition == pn.condition.iloc[0]].drop_duplicates("network")
        net = pn.groupby("network")[["rate_hz", "corr_mean"]].mean()
        cfg = E["cfg"]
        d = cfg.get("data", {})
        rows.append(dict(exp=name, model=str(d.get("model", "")).upper(), N=d.get("N", ""),
                         nets=len(net), rate=net.rate_hz.mean(), rate_sd=net.rate_hz.std(ddof=0),
                         corr=first.corr_mean.mean(), corr_sd=first.corr_mean.std(ddof=0)))
    if not rows:
        return []
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{Activity of the simulated networks. Firing rate averaged over all conditions of an "
             r"experiment; membrane-potential correlation (mean absolute pairwise correlation) for the "
             r"first condition. Values are mean $\pm$ SD over networks.}",
             r"\label{tab:simulation}", r"\begin{tabular}{llrrcc}", r"\toprule",
             r"Experiment & Model & $N$ & Networks & Firing rate (Hz) & Correlation \\", r"\midrule"]
    md = ["| experiment | model | N | networks | rate (Hz) | correlation |", "|---|---|---|---|---|---|"]
    for r in rows:
        ex = r["exp"].replace("_", r"\_")
        lines.append(f"{ex} & {r['model']} & {r['N']} & {r['nets']} & ${r['rate']:.2f} \\pm {r['rate_sd']:.2f}$ & "
                     f"${r['corr']:.2f} \\pm {r['corr_sd']:.2f}$ \\\\")
        md.append(f"| {r['exp']} | {r['model']} | {r['N']} | {r['nets']} | {r['rate']:.2f} ± {r['rate_sd']:.2f} | "
                  f"{r['corr']:.2f} ± {r['corr_sd']:.2f} |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write(os.path.join(TABDIR, "simulation_stats.tex"), "\n".join(lines))
    return md


# ---------------------------------------------------------------- figures -------------
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(FIGDIR, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGDIR, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_lines(ax, s, methods, blind, x, fixed=None, logx=False):
    for m in methods:
        d = s[(s.method == m) & (s.rule == blind[m])]
        for k, v in (fixed or {}).items():
            d = d[d[k] == v]
        if not len(d):
            continue
        d = d.sort_values(x)
        xs = d[x].values / (1000.0 if x == "record_length" else 1.0)
        ls = "--" if m.startswith("mclrl") else "-"
        ax.plot(xs, d.mcc_median, ls, marker="o", ms=3.5, lw=1.6, color=COLORS.get(m, None), label=LONG.get(m, m))
        ax.fill_between(xs, d.mcc_q25, d.mcc_q75, color=COLORS.get(m, None), alpha=0.12, lw=0)
    if logx:
        ax.set_xscale("log")
        ticks = sorted(set(np.round(s[x].dropna().unique() / (1000.0 if x == "record_length" else 1.0), 6)))
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(-0.05, 1.03)
    style(ax)


def figure_1d(name, E):
    s, (x,) = E["summary"], E["factors"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    plot_lines(ax, s, E["methods"], E["blind"], x, logx=(x == "record_length"))
    ax.set_xlabel(FACTOR_LABEL.get(x, x))
    ax.set_ylabel("MCC (blind rule)")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, name)


def figure_2d(name, E):
    s, (x, p) = E["summary"], E["factors"]
    panels = sorted(s[p].dropna().unique(), key=lambda v: sort_key(p, v))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, v in zip(axes, panels):
        plot_lines(ax, s, E["methods"], E["blind"], x, fixed={p: v}, logx=(x == "record_length"))
        ax.set_title(f"{FACTOR_LABEL.get(p, p)} = {show(p, v).replace(chr(92) + '%', '%')}", fontsize=9)
        ax.set_xlabel(FACTOR_LABEL.get(x, x))
    axes[0].set_ylabel("MCC (blind rule)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, name)


def figure_subsampling(name, E):
    s, methods, blind = E["summary"], E["methods"], E["blind"]
    fracs = sorted(s.observed_frac.unique(), reverse=True)
    modes = sorted(s.subsample_mode.unique(), key=lambda v: MODE_ORDER.get(v, 9))
    groups = [(1.0, "all")] + [(f, md) for f in fracs if f < 1.0 for md in modes if md != "all"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        med, lo, hi = [], [], []
        for f, md in groups:
            r = cell(s, m, blind[m], (f, md), ["observed_frac", "subsample_mode"])
            med.append(np.nan if r is None else r.mcc_median)
            lo.append(0 if r is None else r.mcc_median - r.mcc_q25)
            hi.append(0 if r is None else r.mcc_q75 - r.mcc_median)
        xs = np.arange(len(groups)) + (i - (len(methods) - 1) / 2) * w
        ax.bar(xs, med, w, yerr=[lo, hi], color=COLORS.get(m), label=LONG.get(m, m),
               hatch="//" if m.startswith("mclrl") else None, edgecolor="white", lw=0.4,
               error_kw=dict(lw=0.8, capsize=1.5))
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(["100%\n(all)" if f == 1.0 else f"{int(f * 100)}%\n{MODE_LABEL[md]}" for f, md in groups],
                       fontsize=7.5)
    ax.set_ylabel("MCC (blind rule)")
    ax.set_ylim(-0.1, 1.03)
    style(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, name)


def figure_repro(name, E):
    s = E["summary"]
    factors = ["event_noise", "misclass"]
    noises = sorted(s.event_noise.unique())
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=True)
    for ax, (rule, lab) in zip(axes, [("oracle", "peak (best $\\lambda$)"), ("dale", "Dale's rule"),
                                      ("gap", "gap rule")]):
        for mc, col in zip(sorted(s.misclass.unique()), ["#00798c", "#edae49", "#d1495b"]):
            med = [cell(s, "mclrl", rule, (n, mc), factors) for n in noises]
            ax.plot(range(len(noises)), [r.mcc_median for r in med], "-o", ms=3.5, color=col,
                    label=f"{int(mc * 100)}% IPSPs misclassified")
            ax.fill_between(range(len(noises)), [r.mcc_q25 for r in med], [r.mcc_q75 for r in med],
                            color=col, alpha=0.12, lw=0)
        ax.set_xticks(range(len(noises)))
        ax.set_xticklabels([show("event_noise", n) for n in noises], fontsize=8)
        ax.set_xlabel("Instrumental noise (exc, inh)")
        ax.set_title(lab, fontsize=9)
        ax.set_ylim(-0.05, 1.03)
        style(ax)
    axes[0].set_ylabel("MCC")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, name)


# ---------------------------------------------------------------- main ----------------
CAPTIONS = {
    "01b_reproduce_mclrl_fhn": (
        "Reproduction of MCLRL \\citep{nieus2022} on FHN networks ($N=20$, 5\\,s). Median MCC over "
        "networks [interquartile range] at the best $\\lambda$ on the path (peak, the quantity reported "
        "by \\citet{nieus2022}) and with the two blind selection rules."),
    "04_noise": (
        "Observation noise (FHN, $N=20$, 5\\,s). Median MCC over 20 networks [interquartile range] with "
        "each method's pre-specified blind $\\lambda$ rule (in parentheses). Noise SD is given in units "
        "of the subthreshold membrane-potential SD. Best value per row in bold."),
    "06_recording_length": (
        "Recording length (FHN, $N=20$, noise-free). Median MCC over 20 networks [interquartile range] "
        "with each method's blind $\\lambda$ rule. Best value per row in bold."),
    "07_synchrony": (
        "Shared input and coupling strength (FHN, $N=20$, 5\\,s). Median MCC over 20 networks "
        "[interquartile range] with each method's blind $\\lambda$ rule. Best value per row in bold."),
    "08_subsampling": (
        "Partial observation (FHN networks of $N=100$ neurons, 5\\,s). A fraction of the neurons is "
        "observed, chosen at random or as the least or most connected neurons. Median MCC over 20 "
        "networks [interquartile range] with each method's blind $\\lambda$ rule. Best value per row in bold."),
    "10_mismatch_hh": (
        "Model mismatch (HH data, $N=20$). Res\\textsubscript{FHN} and Res\\textsubscript{FHN,E/I} fit the "
        "FHN model to HH recordings; Res\\textsubscript{HH} uses the true model. Median MCC over 20 networks "
        "[interquartile range] with each method's blind $\\lambda$ rule. Best value per row in bold."),
}
TEST_CAPTION = ("{title}. Confirmatory paired comparisons of {method} with MCLRL. $\\Delta$MCC is the "
                "median over networks of the per-network MCC difference ({method} minus reference, blind "
                "rules); W/L counts networks won and lost; $p_{{\\mathrm{{Holm}}}}$ is the Wilcoxon "
                "signed-rank $p$-value, Holm-corrected within the confirmatory family.")


def main():
    global TABDIR, FIGDIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-analyze", action="store_true", help="use existing results/<exp>/analysis/*.csv")
    ap.add_argument("--out", default=os.path.join(ROOT, "paper"))
    args = ap.parse_args()
    TABDIR, FIGDIR = os.path.join(args.out, "tables"), os.path.join(args.out, "figures")
    os.makedirs(TABDIR, exist_ok=True)
    os.makedirs(FIGDIR, exist_ok=True)

    md = ["# Result numbers (auto-generated by scripts/make_results.py)\n"]
    all_E = {}
    for exp in EXPERIMENTS:
        E = load_experiment(exp, analyze_first=not args.no_analyze)
        if E is None:
            continue
        name = exp["name"]
        all_E[name] = E
        md.append(f"\n## {name}: {exp['title']}\n")
        if exp.get("kind") == "repro":
            md += table_repro(name, E, CAPTIONS[name], "tab:" + name)
            figure_repro(name, E)
        else:
            md.append(f"Blind rules: {E['blind']}\n")
            md += table_mcc(name, E, CAPTIONS[name], "tab:" + name)
            if E["tests"] is not None and len(E["tests"]):
                meth = E["tests"][E["tests"].family == "confirmatory"].method
                meth = TEX.get(meth.iloc[0], meth.iloc[0]) if len(meth) else ""
                md.append("\nConfirmatory tests\n")
                md += table_tests(name, E, TEST_CAPTION.format(title=exp["title"], method=meth),
                                  "tab:" + name + "_tests")
            if name == "08_subsampling":
                figure_subsampling(name, E)
            elif len(E["factors"]) == 1:
                figure_1d(name, E)
            else:
                figure_2d(name, E)
        print(f"  {name}: tables and figure written")
    md.append("\n## Simulated activity\n")
    md += table_simulation(all_E)
    write(os.path.join(args.out, "results_numbers.md"), "\n".join(md) + "\n")
    print(f"-> {TABDIR}\n-> {FIGDIR}\n-> {os.path.join(args.out, 'results_numbers.md')}")


if __name__ == "__main__":
    main()
