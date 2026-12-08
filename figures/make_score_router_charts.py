"""Blog charts for the score-matrix router (#8), read straight from the committed results.json files.

    .venv-gpu/bin/python figures/make_score_router_charts.py
    # -> figures/headline_results.png, score_router_configs.png, router_training.png,
    #    recall_by_activity.png, router_weights_ease.png, oracle_share.png

Test = all 52,963 test users, evaluated once on the val-selected method. "Selection val" = the
5,276 router_tune users that #8 picks epochs and methods on (the other half tunes the grid weights).
The reported method is the val winner (ease_pop_list's MoE); nothing here is chosen by test.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
load = lambda p: json.loads((ROOT / p).read_text())

CONFIGS = [("3exp_list", "3 graph experts\nlistwise"), ("ease_bpr", "+ EASE\nBPR"),
           ("ease_list", "+ EASE\nlistwise"), ("ease_list_t05", "+ EASE\nlistwise, τ=0.5"),
           ("ease_pop_list", "+ EASE + popularity\nlistwise")]
R = {c: load(f"runs/moe_score_{c}/results.json") for c, _ in CONFIGS}
moe = load("runs/moe/results.json")
for r in [moe, *R.values()]:
    assert r["fingerprint"] == "54afd23cf75a", "results from a different split"
best = R["ease_pop_list"]
assert best["test"]["selected"]["method"] == "moe"

# Entity colours (reference categorical palette, fixed order): an expert keeps its colour everywhere.
TEXT, TEXT2, GRID = "#191919", "#666666", "#e4e4e4"
EXPERT = {"lightgcn": ("LightGCN", "#257de0"), "pinsage": ("PinSAGE", "#f47230"),
          "graph_transformer": ("Graph transformer", "#00b894"), "ease": ("EASE (non-graph)", "#f2a600"),
          "pop": ("Popularity", "#ee7fac")}
# Combinations: neutral greys, with the reported method in violet.
UNIFORM, GRIDW, MOE = "#bdbdbd", "#7a7a7a", "#6a4ce2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.edgecolor": "#bbbbbb", "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
})


def ygrid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/" + name)


def r20(d):
    return d["recall@20"]


# ------------------------------------------------------------------ 1. headline: the ladder
T, T3 = best["test"], R["3exp_list"]["test"]
rows = [  # label, test R@20, colour, bold
    ("Most popular", r20(T["mostpop"]), EXPERT["pop"][1], False),
    ("PinSAGE", r20(T["expert:pinsage"]), EXPERT["pinsage"][1], False),
    ("Graph transformer", r20(T["expert:graph_transformer"]), EXPERT["graph_transformer"][1], False),
    ("LightGCN", r20(T["expert:lightgcn"]), EXPERT["lightgcn"][1], False),
    ("EASE (non-graph)", r20(T["expert:ease"]), EXPERT["ease"][1], False),
    ("MoE router, 3 graph experts", r20(moe["test"]["methods"]["moe"]), MOE + "80", False),
    ("Average of 3 graph experts", r20(T3["uniform_avg"]), UNIFORM, False),
    ("Tuned fixed weights, 3 graph experts", r20(T3["router:grid"]), GRIDW, False),
    ("Tuned fixed weights, + EASE + popularity", r20(T["router:grid"]), GRIDW, False),
    ("MoE router, + EASE + popularity", r20(T["moe"]), MOE, True),
]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
y = np.arange(len(rows))
for i, (lab, v, col, bold) in enumerate(rows):
    ax.barh(i, v, height=0.62, color=col, edgecolor="white", linewidth=2)
    ax.text(v + 0.0012, i, f"{v:.3f}", va="center", fontsize=9, color=TEXT,
            fontweight="bold" if bold else "normal", bbox=dict(fc="white", ec="none", pad=0.6))
ax.set_yticks(y, [r[0] for r in rows])
for t, r in zip(ax.get_yticklabels(), rows):
    t.set_color(TEXT)
    if r[3]:
        t.set_fontweight("bold")
bsg = max(r20(T[f"expert:{e}"]) for e in ("lightgcn", "pinsage", "graph_transformer"))
ax.axvline(bsg, color=TEXT2, lw=1, ls=(0, (3, 3)))
ax.text(bsg, len(rows) - 0.35, " best graph expert", fontsize=8, color=TEXT2, va="bottom")
ax.set_xlim(0, 0.112)
ax.set_xlabel("Test Recall@20 (all 52,963 readers)")
ygrid(ax, "x")
lift, lift_e = r20(T["moe"]) / bsg - 1, r20(T["moe"]) / r20(T["expert:ease"]) - 1
ax.set_title(f"Routing per reader: {lift:.0%} above the best graph expert, {lift_e:.0%} above EASE", pad=10)
ax.text(0, -0.2, "Bold: the method selected on validation (router_tune readers), evaluated once on test.",
        transform=ax.transAxes, fontsize=8, color=TEXT2)
save(fig, "headline_results.png")

# ------------------------------------------------------------------ 2. the five router configs
methods = [("uniform_avg", "Uniform average", UNIFORM), ("router:grid", "Tuned fixed weights", GRIDW),
           ("moe", "Per-user MoE router", MOE)]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
w = 0.26
for ax, split, title in ((axes[0], "sel_val", "Selection val (5,276 router_tune readers)"),
                         (axes[1], "test", "Test (52,963 readers)")):
    for j, (m, lab, col) in enumerate(methods):
        vals = [r20(R[c][split][m]) for c, _ in CONFIGS]
        pos = np.arange(len(CONFIGS)) + (j - 1) * w
        ax.bar(pos, vals, w, color=col, edgecolor="white", linewidth=2, label=lab)
    for i, (c, _) in enumerate(CONFIGS):  # mark the method each config selected on val
        sel = R[c]["test"]["selected"]["method"]
        j = [m for m, _, _ in methods].index(sel)
        v = r20(R[c][split][sel])
        ax.text(i + (j - 1) * w, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5,
                color=TEXT, fontweight="bold")
        ax.plot(i + (j - 1) * w, v + 0.0012, marker="v", ms=4, color=TEXT, lw=0)
    ax.set_xticks(np.arange(len(CONFIGS)), [l for _, l in CONFIGS], fontsize=8)
    ax.set_title(title, fontsize=10, fontweight="normal")
    ax.set_ylabel("Recall@20")
    ygrid(ax)
axes[0].set_ylim(0.10, 0.175)
axes[1].set_ylim(0.06, 0.105)
axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
fig.suptitle("The per-user router only moves off the tuned weights once EASE is in and the loss is listwise",
             x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.text(0.01, -0.03, "▼ = the method each config selects on selection val. Where the MoE wasn't selected, "
         "no router epoch beat the grid weights it started from, so its bar equals the grey one. "
         "y-axes don't start at zero.", fontsize=8, color=TEXT2)
fig.tight_layout()
save(fig, "score_router_configs.png")

# ------------------------------------------------------------------ 3. router training curve
fig, ax = plt.subplots(figsize=(7, 3.8))
hist = {k: best["routers"][k]["history"] for k in ("counts", "full")}
grid0 = hist["full"][0]["sel_val_recall@20"]
ax.axhline(grid0, color=GRIDW, lw=1.5, ls=(0, (4, 3)))
ax.text(0.2, grid0 - 0.0006, "start: tuned fixed weights", color=TEXT2, fontsize=8, va="top")
for k, lab, col in (("counts", "Counts-only router", "#a99af0"), ("full", "MoE router (full features)", MOE)):
    e = [h["epoch"] for h in hist[k]]
    v = [h["sel_val_recall@20"] for h in hist[k]]
    ax.plot(e, v, color=col, lw=2, marker="o", ms=4, label=lab)
    b = best["routers"][k]["best_epoch"]
    bv = best["routers"][k]["best_sel_val_recall@20"]
    ax.plot(b, bv, marker="o", ms=9, mfc="none", mec=col, mew=2)
    ax.annotate(f"kept: epoch {b}, {bv:.3f}", (b, bv), xytext=(8, 8) if k == "full" else (10, -14),
                textcoords="offset points",
                fontsize=8, color=TEXT)
ax.set_xlabel("Router epoch (fit on router_fit readers)")
ax.set_ylabel("Selection val Recall@20")
ax.set_title("The router starts at the tuned weights and learns per-reader gains", pad=8)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
ygrid(ax)
save(fig, "router_training.png")

# ------------------------------------------------------------------ 4. recall by reader activity
B = best["test_by_user_bucket"]
buckets = list(B)
blabels = [b.replace("train_ratings_", "") + f"\n({B[b]['n_users']:,} readers)" for b in buckets]
series = [(f"expert:{e}", EXPERT[e][0], EXPERT[e][1], 1.6) for e in ("lightgcn", "pinsage", "graph_transformer", "ease")]
series += [("moe", "MoE router, + EASE + popularity", MOE, 2.6)]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
x = np.arange(len(buckets))
for m, lab, col, lw in series:
    v = [B[b][m]["recall@20"] for b in buckets]
    ax.plot(x, v, color=col, lw=lw, marker="o", ms=5, label=lab, zorder=3 if m == "moe" else 2)
for i, b in enumerate(buckets):
    top = max(B[b][f"expert:{e}"]["recall@20"] for e in ("lightgcn", "pinsage", "graph_transformer", "ease"))
    ax.annotate(f"+{B[b]['moe']['recall@20'] / top - 1:.0%}", (i, B[b]["moe"]["recall@20"]),
                xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
ax.set_xticks(x, blabels, fontsize=8.5)
ax.set_xlabel("Books the reader rated in train")
ax.set_ylabel("Test Recall@20")
ax.set_yscale("log")
ax.set_yticks([0.05, 0.1, 0.2], ["0.05", "0.10", "0.20"])
ax.minorticks_off()
ax.set_title("The router beats the best single model for every kind of reader", pad=8)
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.text(0, -0.25, "Labels: MoE gain over the best single expert in that bucket. Log scale: light readers "
        "have few test books, so their recall is high for every model.", transform=ax.transAxes,
        fontsize=8, color=TEXT2)
ygrid(ax)
save(fig, "recall_by_activity.png")

# ------------------------------------------------------------------ 5. router weights
order = ["lightgcn", "pinsage", "graph_transformer", "ease", "pop"]
WB, WU = best["router_weights_by_book_bucket"], best["router_weights_by_user_bucket"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [5, 4]})
for ax, W, keys, lab, xl in (
        (axes[0], WB, list(WB), lambda k: k.replace("book_train_pos_", "").replace("-max", "+"),
         "Likes the book has in train (ratings of 4-5 stars)"),
        (axes[1], WU, list(WU), lambda k: k.replace("train_ratings_", ""), "Books the reader rated in train")):
    bottom = np.zeros(len(keys))
    for e in order:
        v = np.array([W[k][e] for k in keys])
        ax.bar(np.arange(len(keys)), v, 0.62, bottom=bottom, color=EXPERT[e][1], edgecolor="white",
               linewidth=2, label=EXPERT[e][0])
        for i, (b0, vi) in enumerate(zip(bottom, v)):
            if vi >= 0.08:
                ax.text(i, b0 + vi / 2, f"{vi:.0%}", ha="center", va="center", fontsize=7.5, color=TEXT)
        bottom += v
    ax.set_xticks(np.arange(len(keys)), [lab(k) for k in keys], fontsize=8.5)
    ax.set_xlabel(xl)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
axes[0].set_ylabel("Mean router weight\n(on readers' held-out test likes)")
axes[0].set_title("By book popularity", fontsize=10, fontweight="normal")
axes[1].set_title("By reader activity", fontsize=10, fontweight="normal")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Who the router trusts: the graph transformer on niche books, EASE on mid-popularity ones",
             x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "router_weights_ease.png")

# ------------------------------------------------------------------ 6. oracle: which expert is best per reader
O = T["oracle_best_expert_per_user"]
share = O["share_best_where_experts_differ"]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
es = sorted(order, key=lambda e: share[e])
ax.barh(np.arange(len(es)), [share[e] for e in es], 0.62, color=[EXPERT[e][1] for e in es],
        edgecolor="white", linewidth=2)
for i, e in enumerate(es):
    ax.text(share[e] + 0.004, i, f"{share[e]:.0%}", va="center", fontsize=8.5)
ax.set_yticks(np.arange(len(es)), [EXPERT[e][0] for e in es])
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_xlim(0, 0.3)
ax.set_xlabel(f"Share of readers for whom it is the best expert\n(the {O['frac_users_experts_differ']:.0%} "
              "of test readers where the experts disagree)")
ax.set_title("No expert is best for most readers", fontsize=10, fontweight="normal")
ygrid(ax, "x")
bars = [("Best single expert", r20(T["expert:ease"]), EXPERT["ease"][1]),
        ("MoE router\n(+ EASE + popularity)", r20(T["moe"]), MOE),
        ("Oracle: best expert\nper reader", O["recall@20"], "white")]
for i, (lab, v, col) in enumerate(bars):
    ax2.barh(i, v, 0.62, color=col, edgecolor=TEXT if col == "white" else "white",
             hatch="///" if col == "white" else None, linewidth=1 if col == "white" else 2)
    ax2.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8.5)
ax2.set_yticks(range(len(bars)), [b[0] for b in bars])
ax2.invert_yaxis()
ax2.set_xlim(0, 0.18)
ax2.set_xlabel("Test Recall@20")
gap = (r20(T["moe"]) - r20(T["expert:ease"])) / (O["recall@20"] - r20(T["expert:ease"]))
ax2.set_title(f"The router closes {gap:.0%} of the gap to the oracle", fontsize=10, fontweight="normal")
ygrid(ax2, "x")
fig.suptitle("Why route per reader: the best model differs from reader to reader", x=0.01, ha="left",
             fontweight="bold", fontsize=11)
fig.tight_layout()
save(fig, "oracle_share.png")
