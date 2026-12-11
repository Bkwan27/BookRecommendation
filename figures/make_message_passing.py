"""Draw the general message-passing equation for the blog post's graph ML section.

Writes figures/message_passing.png: the update rule every expert shares, what each symbol means, and what
the aggregation is for each of the three graph experts. Same style as the post's other equations: a centred
equation, a thin rule, then grey definitions.

  python figures/make_message_passing.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["mathtext.fontset"] = "cm"   # Computer Modern, like LaTeX
INK, GREY, RULE = "#1f1f1f", "#6b6b6b", "#dddddd"
OUT = Path(__file__).with_name("message_passing.png")

fig = plt.figure(figsize=(8, 6.0), dpi=200)
fig.patch.set_facecolor("white")
T = dict(transform=fig.transFigure, va="center")

# the shared rule
fig.text(0.5, 0.92, r"$h_v^{(k+1)} \;=\; \mathrm{UPDATE}\left(\, h_v^{(k)},\;"
                     r"\mathrm{AGG}\left(\, \{\, h_u^{(k)} \,:\, u \in \mathcal{N}(v) \,\} \,\right) \right)$",
         ha="center", fontsize=21, color=INK, **T)
fig.add_artist(plt.Line2D([0.05, 0.95], [0.835, 0.835], color=RULE, lw=1, transform=fig.transFigure))

# what the symbols mean
SYM_X, DESC_X = 0.07, 0.21
rows = [
    (r"$h_v^{(k)}$", "node $v$'s vector after $k$ rounds; $h_v^{(0)}$ is its starting embedding"),
    (r"$\mathcal{N}(v)$", "$v$'s neighbours: the books a reader rated, or the readers who rated a book"),
    (r"$\mathrm{AGG}$", "combines the neighbours' vectors into one (what differs between our experts)"),
    (r"$\mathrm{UPDATE}$", "merges that summary with $v$'s own vector"),
]
y = 0.78
for sym, desc in rows:
    fig.text(SYM_X, y, sym, fontsize=14, color=INK, ha="left", **T)
    fig.text(DESC_X, y, desc, fontsize=10.5, color=GREY, ha="left", **T)
    y -= 0.064
fig.text(SYM_X, y - 0.025, "After $k$ rounds, a node's vector summarises its $k$-hop neighbourhood. With 3 rounds, a\n"
         "reader hears from the books they rated, the other readers of those books, and what those\nreaders rated.",
         fontsize=10.5, color=GREY, ha="left", linespacing=1.5, **T)

# what AGG is for each expert
fig.add_artist(plt.Line2D([0.05, 0.95], [0.385, 0.385], color=RULE, lw=1, transform=fig.transFigure))
fig.text(SYM_X, 0.345, "AGG in each of our experts", fontsize=10.5, color=INK, ha="left", weight="bold", **T)
experts = [
    ("LightGCN", r"$\sum_{u \in \mathcal{N}(v)} \frac{h_u}{\sqrt{|\mathcal{N}(u)|\,|\mathcal{N}(v)|}}$",
     "a degree-normalised sum: no weights, no features"),
    ("PinSAGE", r"$\sum_{u \in \mathcal{N}(v)} \alpha_u\, \mathrm{ReLU}(Q\, h_u)$",
     "importance-weighted, over a book's 10 random-walk neighbours (eq. 1)"),
    ("Graph transformer", r"$\sum_{j}\;\; \alpha_j(c)\; W_V\, x_j$",
     "attention over the reader's books, weighted by candidate book $c$ (eqs. 3–5)"),
]
y = 0.265
for name, formula, desc in experts:
    fig.text(SYM_X, y, name, fontsize=10.5, color=INK, ha="left", **T)
    fig.text(0.255, y, formula, fontsize=14, color=INK, ha="left", **T)
    fig.text(0.535, y, desc, fontsize=9.5, color=GREY, ha="left", wrap=True, **T)
    y -= 0.088

# every piece of text must sit inside the image
fig.canvas.draw()
r, W, H = fig.canvas.get_renderer(), fig.bbox.width, fig.bbox.height
for t in fig.texts:
    b = t.get_window_extent(r)
    assert b.x0 >= 0 and b.x1 <= W and b.y0 >= 0 and b.y1 <= H, f"text outside the image: {t.get_text()[:40]!r}"
fig.savefig(OUT, dpi=200, facecolor="white")
print("wrote", OUT)
