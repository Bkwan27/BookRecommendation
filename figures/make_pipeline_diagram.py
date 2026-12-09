"""Pipeline / routing flowchart for the blog, drawn with Graphviz (open source).

    python figures/make_pipeline_diagram.py             # -> figures/pipeline.{dot,png,svg}

Needs the Graphviz `dot` binary: `brew install graphviz` (macOS), `apt-get install graphviz`
(Colab / Ubuntu). Without it the script still writes figures/pipeline.dot, which you can paste into
any Graphviz viewer (e.g. https://dreampuf.github.io/GraphvizOnline).

Expert sizes are the parameter counts of the final checkpoints (checkpoints-v1 release).
"""
import shutil
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
EXPERTS = [  # name, what it looks at, params, config, colour
    ("LightGCN", "collaborative filtering<br/>ID embeddings smoothed over the graph", "4.05M", "d=64, 3 layers", "#4C72B0"),
    ("PinSAGE", "book content + random-walk neighbours<br/>(tags, author, series, year)", "1.84M", "d=128, 2 layers", "#55A868"),
    ("Graph transformer", "attention over the reader's library<br/>star rating + recency on each edge", "1.03M", "d=64, 2 layers", "#C44E52"),
    ("EASE (not a GNN)", "closed-form item–item model<br/>one 10k × 10k matrix inverse", "100M", "λ = 300", "#8172B3"),
]


def node(label_rows, fill, border="#333333", width=None):
    rows = "".join(f'<tr><td align="center">{r}</td></tr>' for r in label_rows)
    w = f' width="{width}"' if width else ""
    return (f'[shape=plain label=<<table border="1" cellborder="0" cellspacing="0" cellpadding="6" '
            f'bgcolor="{fill}" color="{border}" style="rounded"{w}>{rows}</table>>]')


def build_dot() -> str:
    L = ['digraph G {',
         '  graph [rankdir=LR, fontname="Helvetica", nodesep=0.35, ranksep=0.55, bgcolor="white", pad=0.3];',
         '  node  [fontname="Helvetica", fontsize=12];',
         '  edge  [color="#555555", arrowsize=0.7, penwidth=1.2];']
    L.append('  data ' + node(['<b>goodbooks-10k</b>', '53k readers · 10k books', '6M ratings, 1–5 stars'], "#F2F2F2") + ';')
    L.append('  split ' + node(['<b>shared pipeline</b>', 'per-reader time split 80/10/10',
                                'leak-free book features', 'fingerprint 54afd23cf75a'], "#F2F2F2") + ';')
    L.append('  ugraph ' + node(['<b>user–book graph</b>', 'train ratings as edges', 'stars on edges'], "#EAEAF2") + ';')
    L.append('  subgraph cluster_experts { label=<<b>frozen experts</b>>; fontsize=13; '
             'style="rounded,dashed"; color="#999999";')
    for i, (name, what, params, cfg, col) in enumerate(EXPERTS):
        L.append(f'    e{i} ' + node([f'<font color="white"><b>{name}</b></font>',
                                       f'<font color="white" point-size="10">{what}</font>',
                                       f'<font color="white"><b>{params} params · {cfg}</b></font>'], col) + ';')
    L.append('  }')
    L.append('  z ' + node(['<b>standardise</b>', 'z-score each expert', 'per reader'], "#FFF7E6") + ';')
    L.append('  router ' + node(['<b>MoE router</b>', 'g(u,v) = softmax(MLP(φ))',
                                 'reported (#8, + EASE + popularity):', 'test R@20 0.098'], "#FFE8CC") + ';')
    L.append('  subgraph cluster_modes { label=<<b>intent modes (add-on)</b>>; fontsize=13; '
             'style="rounded,dashed"; color="#999999";')
    # what each "reader says" maps to, per runs/intents (chosen on val; README "Intent-aware recommendations")
    L.append('    fam ' + node(['<b>"more like my library"</b>', 'tuned blend + a bonus for', 'known authors / series'], "#FDE2E2") + ';')
    L.append('    disc ' + node(['<b>"something new"</b>', 'plain average,', 'no same author / series'], "#E2F0E2") + ';')
    L.append('    bal ' + node(['<b>no preference</b>', 'tuned blend'], "#E6ECF5") + ';')
    L.append('  }')
    L.append('  out ' + node(['<b>top-20 books</b>', '+ predicted stars', '+ "because you read…"'], "#F2F2F2") + ';')
    L += ['  data -> split -> ugraph;'] + [f'  ugraph -> e{i};' for i in range(len(EXPERTS))]
    L += [f'  e{i} -> z;' for i in range(len(EXPERTS))]
    L += ['  z -> router;', '  z -> fam;', '  z -> disc;', '  z -> bal;',
          '  router -> out;', '  fam -> out;', '  disc -> out;', '  bal -> out;', '}']
    return "\n".join(L)


if __name__ == "__main__":
    dot = build_dot()
    (OUT / "pipeline.dot").write_text(dot, encoding="utf-8")   # ★ etc.: not the Windows default codepage
    if shutil.which("dot"):
        for fmt in ("png", "svg"):
            subprocess.run(["dot", f"-T{fmt}", "-Gdpi=200", str(OUT / "pipeline.dot"), "-o", str(OUT / f"pipeline.{fmt}")],
                           check=True)
        print("wrote figures/pipeline.png and figures/pipeline.svg")
    else:
        print("wrote figures/pipeline.dot (install Graphviz to render it: brew/apt-get install graphviz)")
