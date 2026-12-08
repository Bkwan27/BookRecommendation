"""Graph visualisations for the blog, from the real (processed) goodbooks-10k data.

    python figures/make_graph_figures.py     # -> figures/graph_overview.png, figures/habit_vs_change.png

1. graph_overview.png   a sample of the reader-book bipartite graph: well-known books from seven
                        genres (coloured by genre, sized by popularity), the readers who rated them
                        (small dots) and their train ratings as edges (coloured by stars). Force-directed
                        layout, so readers settle near the genres they read.
2. habit_vs_change.png  two real readers as ego-graphs: their train-period library around them, and
                        the books they went on to like next (val period) as stars. Dashed links join a
                        next book to library books with the same author or series: a creature of habit
                        has many, an agent of change has none.
Readers are anonymous; titles come from the public books.csv. Needs `python -m common.process` first.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
PROC = ROOT / "data" / "processed"
rng = np.random.default_rng(7)

z = np.load(PROC / "interactions.npz")
books = pd.read_csv(PROC / "books.csv")
u, i, r, t, split = z["user"], z["item"], z["rating"], z["t"], z["split"]
train, val = split == 0, split == 1
pop = books["train_pos_count"].to_numpy()
author = books["primary_author"].fillna("").to_numpy()
series = books["series_name"].fillna("").to_numpy()
title = books["title_clean"].fillna(books["title"]).to_numpy()

GENRES = {  # genre -> (colour, tags that map to it), checked in each book's tag order
    "Fantasy": ("#7B4EA3", {"fantasy", "urban-fantasy", "epic-fantasy", "high-fantasy", "magic"}),
    "Science fiction": ("#2A7FB8", {"science-fiction", "dystopian", "dystopia", "sci-fi", "space"}),
    "Romance": ("#D6457A", {"romance", "contemporary-romance", "historical-romance", "chick-lit", "new-adult"}),
    "Mystery & thriller": ("#3B3B3B", {"mystery", "thriller", "crime", "suspense", "mystery-thriller"}),
    "Classics": ("#B8860B", {"classics", "classic", "literature"}),
    "Historical fiction": ("#8C5A2B", {"historical-fiction", "historical"}),
    "Non-fiction": ("#2E8B57", {"non-fiction", "nonfiction", "memoir", "biography", "history", "self-help"}),
}


def genre_of(tags: str):
    for tag in str(tags).split("|"):
        for g, (_, keys) in GENRES.items():
            if tag in keys:
                return g
    return None


genre = np.array([genre_of(x) for x in books["top_tags"]], dtype=object)
short = lambda s, n=26: s if len(s) <= n else s[: n - 1].rstrip() + "…"
STAR_COL = {1: "#C0392B", 2: "#E67E22", 3: "#BDBDBD", 4: "#5DADE2", 5: "#1F618D"}


# ------------------------------------------------------------------ 1. overview of the bipartite graph
def overview(per_genre=7, n_readers=45):
    chosen = []
    for g in GENRES:
        idx = np.flatnonzero(genre == g)
        chosen += list(idx[np.argsort(-pop[idx])][:per_genre])
    chosen = np.array(chosen)
    sel = train & np.isin(i, chosen)
    cnt = pd.Series(u[sel]).value_counts()
    cand = cnt[(cnt >= 4) & (cnt <= 14)].index.to_numpy()
    readers = rng.choice(cand, n_readers, replace=False)
    e = sel & np.isin(u, readers)
    G = nx.Graph()
    for b in chosen:
        G.add_node(("b", b))
    for x in readers:
        G.add_node(("u", x))
    for uu, ii, rr in zip(u[e], i[e], r[e]):
        G.add_edge(("u", uu), ("b", ii), stars=int(rr), weight=1.0 + (rr >= 4))
    G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
    pos = nx.spring_layout(G, k=0.33, iterations=300, seed=3, weight="weight")

    fig, ax = plt.subplots(figsize=(12, 9))
    for s in (3, 1, 2, 4, 5):   # draw low-contrast edges first
        es = [(a, b) for a, b, d in G.edges(data=True) if d["stars"] == s]
        nx.draw_networkx_edges(G, pos, edgelist=es, edge_color=STAR_COL[s], alpha=0.35 if s >= 4 else 0.5,
                               width=0.8, ax=ax)
    rn = [n for n in G if n[0] == "u"]
    nx.draw_networkx_nodes(G, pos, nodelist=rn, node_size=22, node_color="#FFFFFF", edgecolors="#555555",
                           linewidths=0.8, ax=ax)
    bn = [n for n in G if n[0] == "b"]
    sizes = [60 + 360 * (np.log1p(pop[n[1]]) / np.log1p(pop.max())) ** 3 for n in bn]
    nx.draw_networkx_nodes(G, pos, nodelist=bn, node_size=sizes, ax=ax, edgecolors="white", linewidths=0.8,
                           node_color=[GENRES[genre[n[1]]][0] for n in bn])
    for g in GENRES:   # label the most popular book of each genre
        top = max((n for n in bn if genre[n[1]] == g), key=lambda n: pop[n[1]], default=None)
        if top is not None:
            x, y = pos[top]
            ax.text(x, y + 0.075, short(title[top[1]]), ha="center", fontsize=8.5, color=GENRES[g][0],
                    weight="bold", bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.2))
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=9, label=g) for g, (c, _) in GENRES.items()]
    handles += [Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=6, label="reader")]
    handles += [Line2D([], [], color=STAR_COL[s], lw=2, label=f"{s}★ rating") for s in (5, 4, 3, 2, 1)]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=8.5, ncol=2)
    ax.set_title(f"A slice of the reader–book graph: {len(rn)} readers, {len(bn)} books from 7 genres, "
                 f"{G.number_of_edges()} ratings\n(book size = popularity; readers drift toward the genres they read)",
                 fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "graph_overview.png", dpi=200, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ 2. habit vs. change ego-graphs
def continuation_share(user):
    lib = i[train & (u == user)]
    nxt = i[val & (u == user) & (r >= 4)]
    A, S = set(author[lib]) - {""}, set(series[lib]) - {""}
    cont = [(author[b] in A) or (series[b] in S) for b in nxt]
    return lib, nxt, (np.mean(cont) if len(cont) else np.nan)


def pick_reader(habitual: bool):
    users = np.unique(u[val])
    rng.shuffle(users)
    for x in users:
        lib, nxt, share = continuation_share(x)
        if not (30 <= len(lib) <= 55 and 5 <= len(nxt) <= 8):
            continue
        if habitual and share >= 0.8:
            return x, lib, nxt, share
        if not habitual and share == 0.0:
            return x, lib, nxt, share
    raise RuntimeError("no reader found")


def ego(ax, user, lib, nxt, share, label):
    stars = {b: s for b, s in zip(i[train & (u == user)], r[train & (u == user)])}
    # library on a circle, grouped by author so a series reads as an arc
    lib = sorted(lib, key=lambda b: (author[b], series[b], title[b]))
    counts = pd.Series(author[lib]).value_counts()
    palette = ["#7B4EA3", "#2A7FB8", "#D6457A", "#B8860B", "#2E8B57", "#8C5A2B"]
    acol = {a: palette[k] for k, a in enumerate([a for a in counts.index if counts[a] >= 2 and a][:6])}
    ang = np.linspace(0, 2 * np.pi, len(lib), endpoint=False)
    P = {b: (np.cos(a), np.sin(a)) for b, a in zip(lib, ang)}
    for b in lib:
        x, y = P[b]
        ax.plot([0, x], [0, y], color=STAR_COL[stars[b]], lw=0.8, alpha=0.6, zorder=1)
    ax.scatter([P[b][0] for b in lib], [P[b][1] for b in lib], s=55, zorder=3, edgecolors="white", linewidths=0.6,
               c=[acol.get(author[b], "#CFCFCF") for b in lib])
    ax.scatter([0], [0], s=260, c="#FFFFFF", edgecolors="#333333", linewidths=1.5, zorder=4)
    ax.text(0, 0, "reader", ha="center", va="center", fontsize=7.5, zorder=5)
    # next liked books: placed near the library books they continue, else on free angles; then
    # stars that would overlap are pushed apart (several can continue the same author / series)
    free = iter(np.linspace(0.3, 2 * np.pi + 0.3, len(nxt), endpoint=False))
    placed = []
    for b in nxt:
        links = [x for x in lib if (author[x] and author[x] == author[b]) or (series[x] and series[x] == series[b])]
        if links:
            a = np.angle(np.mean([complex(*P[x]) for x in links])) % (2 * np.pi)
            col = acol.get(author[b], "#555555")
        else:
            a = next(free) % (2 * np.pi)
            col = "#E0A100"
        placed.append([a, b, links, col])
    placed.sort(key=lambda p_: p_[0])
    sep = 0.42
    for k in range(1, len(placed)):
        placed[k][0] = max(placed[k][0], placed[k - 1][0] + sep)
    for a, b, links, col in placed:
        X, Y = 1.55 * np.cos(a), 1.55 * np.sin(a)
        for x in links:
            ax.plot([X, P[x][0]], [Y, P[x][1]], ls="--", color=col, lw=1.1, alpha=0.8, zorder=2)
        ax.scatter([X], [Y], marker="*", s=260, c=col, edgecolors="#333333", linewidths=0.6, zorder=6)
        ax.text(1.78 * np.cos(a), 1.78 * np.sin(a), short(title[b], 30), fontsize=7.5,
                ha="left" if np.cos(a) >= 0 else "right", va="center", zorder=7)
    for a_, c in acol.items():
        ax.scatter([], [], c=c, s=40, label=short(a_, 22))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=7.5,
              title="authors read more than once", title_fontsize=7.5)
    n_c = int(round(share * len(nxt)))
    ax.set_title(f"{label}\n{len(lib)} books read · {n_c} of {len(nxt)} next liked books continue an author or series",
                 fontsize=10)
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.2, 2.2); ax.set_aspect("equal"); ax.axis("off")


def habit_vs_change():
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2))
    ego(axes[0], *pick_reader(True), "A creature of habit")
    ego(axes[1], *pick_reader(False), "An agent of change")
    handles = [Line2D([], [], marker="*", ls="", color="#555555", ms=13, label="next liked book (continues the library)"),
               Line2D([], [], marker="*", ls="", color="#E0A100", ms=13, label="next liked book (new author / series)"),
               Line2D([], [], ls="--", color="#555555", label="same author or series")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.99))
    fig.text(0.5, 0.01, "Two real readers, picked as extremes: at least 80% vs. none of their next liked books "
             "continue their library.", ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(OUT / "habit_vs_change.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    overview()
    habit_vs_change()
    print("wrote figures/graph_overview.png and figures/habit_vs_change.png")
