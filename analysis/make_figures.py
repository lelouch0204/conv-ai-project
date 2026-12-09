"""Regenerate the paper's figures (the poster's charts) from results/.

Usage (from the submission root; needs matplotlib):
    python analysis/make_figures.py          # writes paper/figures/*.pdf
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tables import RES, ROOT, faster, files, nearest, pct, rows, turns_by_arm  # noqa: E402

OUT = ROOT / "paper" / "figures"
BLUE, ORANGE, GREY, GREEN, PURPLE, RED = "#2a6fdb", "#e8833a", "#8c8c8c", "#2e9e5b", "#7a4fc9", "#c8443c"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def bars(ax, cats, series, ylabel, title):
    w = 0.8 / len(series)
    for i, (name, vals, color) in enumerate(series):
        xs = [x + (i - (len(series) - 1) / 2) * w for x in range(len(cats))]
        b = ax.bar(xs, vals, w, label=name, color=color)
        ax.bar_label(b, fmt="%+.0f", fontsize=7, padding=3)
    ax.set_xticks(range(len(cats)), cats)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    ax.margins(y=0.22)
    ax.grid(axis="y", alpha=0.15, linewidth=0.5)
    ax.set_axisbelow(True)


def fig_load():
    """Finding 1: Always draft vs No drafting on the RTX 6000, TTFS saved in ms."""
    p = [r for r in rows(RES / "single_user/lmsys-wait-interrupt-20261130-045912-7424151.jsonl")
         if r.get("type") == "pair"]
    w1 = [r["wait"]["ttfs_ms"] for r in p]
    d1 = [r["interrupt"]["ttfs_ms"] for r in p]
    p50 = [nearest(w1, .5) - nearest(d1, .5)]
    p95 = [nearest(w1, .95) - nearest(d1, .95)]
    by, _ = turns_by_arm(RES / "rtx6000/run0/multi-poisson-r2-4-8-20261201-231642-7470188.jsonl")
    for rate in (2, 4, 8):
        w = [t["ttfs_ms"] for t in by["wait"] if t["rate_per_min"] == rate]
        d = [t["ttfs_ms"] for t in by["interrupt"] if t["rate_per_min"] == rate]
        p50.append(pct(w, .5) - pct(d, .5))
        p95.append(pct(w, .95) - pct(d, .95))
    fig, ax = plt.subplots(figsize=(3.25, 2.25), layout="constrained")
    bars(ax, ["1 user", "2/min", "4/min", "8/min"],
         [("p50", p50, BLUE), ("p95", p95, ORANGE)],
         "TTFS saved (ms)", "Always draft vs. no drafting (RTX 6000, LMSYS)")
    ax.set_ylim(-250, 215)
    ax.set_yticks([-200, -100, 0, 100, 200])
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    fig.savefig(OUT / "load.pdf")


def fig_interference():
    """Finding 2: delay added to a waiting user, and per-step cost by B activity."""
    runs = [r for r in rows(RES / "interference/ab-a10-r2-20261201-230203-7470019.jsonl")
            if r.get("type") == "run"]
    alone = {(r["rep"], r["a_index"]): r for r in runs if r["b_mode"] == "alone"}
    ks = (1, 2, 4, 8)
    p50, p95 = [], []
    for k in ks:
        d = [r["a_ttfs_ms"] - alone[(r["rep"], r["a_index"])]["a_ttfs_ms"] for r in runs
             if r["b_mode"] == "check_write" and r["b_count"] == k and r["a_ttfs_ms"]
             and alone[(r["rep"], r["a_index"])]["a_ttfs_ms"]]
        p50.append(nearest(d, .5))
        p95.append(nearest(d, .95))

    run = RES / "interference/ab-full-a10-r2-20261202-042531-7476523.jsonl"
    step_ms = defaultdict(lambda: defaultdict(list))
    for s in map(json.loads, run.with_suffix(".steps.jsonl").open()):
        _, _, mode, k = s["run"].rsplit("-", 3)
        b = [r for r in s["reqs"] if not r[0].startswith("A-")]
        cls = "none" if not b else "verify" if any(r[1] == "verify" for r in b) else "extend"
        step_ms[(mode, int(k))][cls].append(s["step_ms"])
    base = mean(x for v in step_ms[("alone", 0)].values() for x in v)
    ext = [mean(step_ms[("check_write", k)]["extend"]) - base for k in ks]
    ver = [mean(step_ms[("check_write", k)]["verify"]) - base for k in ks]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.3), layout="constrained")
    cats = [f"K={k}" for k in ks]
    bars(a1, cats, [("p50", p50, BLUE), ("p95", p95, ORANGE)],
         "added TTFS (ms)", "Delay added to a waiting user\n(K other users drafting, RTX 6000)")
    bars(a2, cats, [("others extending", ext, GREY), ("others verifying", ver, RED)],
         "added ms per frontend tick", "Per-tick cost to the waiting user\n(by what the K others are doing)")
    fig.savefig(OUT / "interference.pdf")


def fig_policies():
    """Finding 3: p50 and p95 by policy and load, both GPUs."""
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.0), sharex="col")
    arms = [("interrupt", "Always draft", GREY),
            ("readiness", "Semantic readiness", GREEN)]
    panels = (("RTX 6000, LMSYS", {"interrupt": ("rtx6000/sweepA_live_readiness/*.jsonl", "interrupt"),
                                   "readiness": ("rtx6000/sweepA_live_readiness/*.jsonl", "readiness")}),
              ("H100, MT-Bench", {"interrupt": (("h100/sweepA_live_readiness/*.jsonl", "h100/sweepB_policies/*r16-*.jsonl"), "interrupt"),
                                  "readiness": ("h100/oracle_offline_labels/*.jsonl", "oracle")}))
    for col, (gpu, src) in enumerate(panels):
        vals = defaultdict(dict)
        for arm, (pattern, logged) in src.items():
            for path in files(pattern):
                by, _ = turns_by_arm(path)
                rate = by["wait"][0]["rate_per_min"]
                p50, p95 = faster(by, logged)
                vals[arm][rate] = (p50, p95)
        rates = [4.,8.,16.,32.] if col == 1 else sorted({r for v in vals.values() for r in v})
        loads = [f"{r:g}/min" + ("†" if col == 1 and r == 16 else "") for r in rates]
        for row, q in enumerate(("p50", "p95")):
            ax = axes[row][col]
            for arm, label, color in arms:
                ys = [vals[arm].get(r, (float("nan"),) * 2)[row] for r in rates]
                if col == 1 and row == 1 and arm == 'interrupt':
                    ys[rates.index(8.)] = float('nan')
                ls = "-"
                plot_label = label
                plot_color = color
                ax.plot(loads, ys, marker="o", ms=3, lw=1.4, ls=ls, color=plot_color, label=plot_label)
            ax.axhline(0, color="black", lw=0.6)
            ax.set_ylabel(f"{q} % faster")
            if col == 1 and row == 1:
                ax.set_ylim(-25, 25)
                offscale = vals['interrupt'][8.][1]
                ax.scatter([1], [-23], marker='v', s=22, color=GREY, zorder=4)
                ax.annotate(f"{offscale:.1f}% (stall)", xy=(1, -23), xytext=(1.22, -19),
                            fontsize=7, color='#444444',
                            arrowprops={'arrowstyle':'-', 'color':GREY, 'lw':0.6})
            if row == 0:
                ax.set_title(gpu, fontsize=8)
    handles = {}
    for ax in axes[0]:
        h, labels = ax.get_legend_handles_labels()
        handles.update(zip(labels, h))
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "policies.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_load()
    fig_interference()
    fig_policies()
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.pdf"))))
