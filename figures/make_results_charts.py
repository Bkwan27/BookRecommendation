"""Results charts for the blog, read straight from the committed results.json files.

    python figures/make_results_charts.py      # -> figures/router_comparison.png,
                                               #    figures/intent_modes.png, figures/router_weights.png
Numbers: test = all 52,963 test users; val = router_tune users (runs/moe/val_router_tune.json).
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
moe, moe_val = load("runs/moe/results.json"), load("runs/moe/val_router_tune.json")
ease = load("runs/ease/results.json")                      # EASE expert (moe/ease.py)
score8 = load("runs/moe_score_ease_pop_list/results.json")  # #8 score router, the team's reported method
intents, pop = load("runs/intents/results.json"), load("runs/popularity/results.json")
for r in (moe, intents, pop, ease, score8):
    assert r["fingerprint"] == "54afd23cf75a", "results from a different split"

# Same entity colours as make_score_router_charts.py (reference categorical palette, fixed order);
# combinations in neutral greys, routers in violet (the 3-expert MoE translucent, #8's MoE solid).
C = {"base": "#ee7fac", "lightgcn": "#257de0", "pinsage": "#f47230", "gt": "#00b894", "ease": "#f2a600",
     "uniform": "#bdbdbd", "grid": "#7a7a7a", "counts": "#a99af0", "moe3": "#6a4ce280", "moe": "#6a4ce2",
     "oracle": "#FFFFFF"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})

# ------------------------------------------------------------------ 1. router comparison
rows = [  # label, test R@20, val R@20 (router_tune) or None, colour
    ("Most popular", pop["test"]["recall@20"], None, C["base"]),
    ("LightGCN", moe["test"]["methods"]["expert:lightgcn"]["recall@20"], moe_val["methods"]["expert:lightgcn"]["recall@20"], C["lightgcn"]),
    ("PinSAGE", moe["test"]["methods"]["expert:pinsage"]["recall@20"], moe_val["methods"]["expert:pinsage"]["recall@20"], C["pinsage"]),
    ("Graph transformer", moe["test"]["methods"]["expert:graph_transformer"]["recall@20"], moe_val["methods"]["expert:graph_transformer"]["recall@20"], C["gt"]),
    ("Counts-only router", moe["test"]["methods"]["router_counts"]["recall@20"], moe_val["methods"]["router_counts"]["recall@20"], C["counts"]),
    ("MoE router", moe["test"]["methods"]["moe"]["recall@20"], moe_val["methods"]["moe"]["recall@20"], C["moe3"]),
    ("Uniform average", moe["test"]["methods"]["uniform"]["recall@20"], moe_val["methods"]["uniform"]["recall@20"], C["uniform"]),
    ("Tuned weights\n(balanced mode)", intents["test"]["balanced"]["recall_all"], intents["val_router_tune"]["balanced"]["recall_all"], C["grid"]),
    ("Tuned weights +\ncontinuation bonus", intents["test"]["balanced_bonus"]["recall_all"], intents["val_router_tune"]["balanced_bonus"]["recall_all"], C["grid"]),
    ("EASE\n(4th expert)", ease["test"]["recall@20"], None, C["ease"]),
    ("Tuned weights, #8\n(+ EASE, popularity)", score8["test"]["router:grid"]["recall@20"], None, C["grid"]),
    ("MoE, #8 (selected)\nteam's reported", score8["test"]["selected"]["recall@20"], None, C["moe"]),
]
oracle = moe["test"]["oracle_best_expert_per_user"]["recall@20"]
fig, ax = plt.subplots(figsize=(11, 4.6))
x = np.arange(len(rows) + 1)
for i, (lab, t, v, col) in enumerate(rows):
    ax.bar(i, t, color=col, edgecolor="#333333", linewidth=0.6)
    ax.text(i, t + 0.002, f"{t:.3f}", ha="center", va="bottom", fontsize=8.5)
    if v is not None:
        ax.plot(i, v, marker="_", markersize=18, color="#333333", markeredgewidth=1.6)
ax.bar(len(rows), oracle, color=C["oracle"], edgecolor="#333333", hatch="//", linewidth=0.6)
ax.text(len(rows), oracle + 0.002, f"{oracle:.3f}", ha="center", va="bottom", fontsize=8.5)
best_single = max(r[1] for r in rows[1:4])
ax.axhline(best_single, color="#666666", lw=0.8, ls="--")
ax.text(len(rows) + 0.45, best_single, "best single\nGNN expert", fontsize=8, va="center", color="#666666")
ax.set_xticks(x, [r[0] for r in rows] + ["Oracle, 3 GNN experts\n(upper bound)"], rotation=30, ha="right")
ax.set_ylabel("Recall@20")
ax.set_title("Combining experts. Bars: test, all 52,963 readers. Dashes: val (router_tune readers), for the runs that\n"
             "report it. The last three bars add EASE; #8 = the team's score router (val-selected).", fontsize=9.5)
ax.set_ylim(0, max(oracle, max(r[2] or 0 for r in rows)) * 1.15)
fig.tight_layout()
fig.savefig(OUT / "router_comparison.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ 2. intent modes
modes = [("uniform", "Plain\naverage"), ("balanced", "Tuned\nblend"),
         ("balanced_bonus", "Tuned blend +\ncontinuation bonus"), ("familiar", "Familiar\nweights"),
         ("continuation_first", "Rule: same author/\nseries first"), ("discover", "Discover\n(weights + filter)"),
         ("uniform_filtered", "Plain average\n+ filter")]
groups = [("recall_all", "all liked books", "#8C8C8C"), ("recall_cont", "continuation books\n(same author/series)", C["gt"]),
          ("recall_disc", "discovery books\n(new authors)", C["pinsage"])]
fig, ax = plt.subplots(figsize=(13, 4.6))
w = 0.26
for j, (key, lab, col) in enumerate(groups):
    vals = [intents["test"][m][key] for m, _ in modes]
    pos = np.arange(len(modes)) + (j - 1) * w
    ax.bar(pos, vals, w, color=col, edgecolor="#333333", linewidth=0.6, label=lab)
    for p, v in zip(pos, vals):
        ax.text(p, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(np.arange(len(modes)), [m[1] for m in modes], fontsize=8.5)
ax.set_ylabel("Test Recall@20 (on that kind of book)")
ax.set_title("Intent modes: test Recall@20 on each kind of book", fontsize=10)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
ax.set_ylim(0, max(intents["test"][m]["recall_cont"] for m, _ in modes) * 1.3)
ax.text(0, -0.2, "The two \"+ filter\" modes remove continuation books, so their continuation recall is 0 by construction.",
        transform=ax.transAxes, fontsize=8, color="#666666")
fig.tight_layout()
fig.savefig(OUT / "intent_modes.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ 3. router weights by book popularity
g = moe["test"]["gates"]["moe"]
W = np.array(g["by_book_popularity_quintile"])          # [5 quintiles, experts]
names = {"lightgcn": ("LightGCN", C["lightgcn"]), "pinsage": ("PinSAGE", C["pinsage"]),
         "graph_transformer": ("Graph transformer", C["gt"])}
fig, ax = plt.subplots(figsize=(6.5, 3.8))
bottom = np.zeros(len(W))
for k, e in enumerate(g["experts"]):
    lab, col = names[e]
    ax.bar(np.arange(len(W)), W[:, k], bottom=bottom, color=col, edgecolor="white", label=lab)
    bottom += W[:, k]
ax.set_xticks(np.arange(len(W)), ["least\npopular", "2", "3", "4", "most\npopular"])
ax.set_xlabel("Popularity of the recommended book (quintile of train positives)")
ax.set_ylabel("Mean router weight\n(on each reader's top 20)")
ax.set_title("MoE router weights by book popularity (test). One run: weights varied\n"
             "between runs, so check several seeds before reading much into them", fontsize=9.5)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
fig.tight_layout()
fig.savefig(OUT / "router_weights.png", dpi=200)
plt.close(fig)
print("wrote figures/router_comparison.png, figures/intent_modes.png, figures/router_weights.png")
