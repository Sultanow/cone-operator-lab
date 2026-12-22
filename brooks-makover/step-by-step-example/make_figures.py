import matplotlib.pyplot as plt
import networkx as nx

from collections import defaultdict
from matplotlib.lines import Line2D


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUT_DIR = "."

RIBBON_OUT = f"{OUT_DIR}/ribbon_graph.png"
CONVERGENCE_OUT = f"{OUT_DIR}/convergence.png"


# ============================================================
# 1. RIBBON GRAPH
# ============================================================

edges = [
    (0, 9),
    (0, 2),
    (0, 1),

    (1, 5),
    (1, 7),

    (2, 5),
    (2, 7),

    (3, 4),
    (3, 9),
    (3, 11),

    # short 2-cycle / double edge
    (4, 13),
    (4, 13),

    (5, 11),

    # short 2-cycle / double edge
    (6, 10),
    (6, 10),

    (6, 12),

    (7, 12),

    (8, 10),
    (8, 12),
    (8, 11),

    (9, 13),
]


G = nx.MultiGraph()

G.add_nodes_from(
    range(14)
)

G.add_edges_from(
    edges
)


# ------------------------------------------------------------
# Layout
# ------------------------------------------------------------

pos = nx.circular_layout(
    G,
    scale=1.0
)


# Rotate the circular layout slightly for a cleaner orientation.
angle = 0.10

c = __import__("math").cos(angle)
s = __import__("math").sin(angle)

for node in pos:

    x, y = pos[node]

    pos[node] = (
        c * x - s * y,
        s * x + c * y
    )


# ------------------------------------------------------------
# Figure
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(8, 8)
)


# Nodes
nx.draw_networkx_nodes(
    G,
    pos,
    node_size=720,
    node_color="#2b83ba",
    edgecolors="black",
    linewidths=1.2,
    ax=ax
)


# Labels
nx.draw_networkx_labels(
    G,
    pos,
    font_size=11,
    font_color="black",
    ax=ax
)


# ------------------------------------------------------------
# Group parallel edges
# ------------------------------------------------------------

pairs = defaultdict(list)

for u, v, key in G.edges(keys=True):

    pair = tuple(
        sorted((u, v))
    )

    pairs[pair].append(
        (u, v, key)
    )


# Highlighted short 2-cycles
highlight = {
    (4, 13): "#d62728",   # red
    (6, 10): "#2ca02c",   # green
}


# ------------------------------------------------------------
# Draw edges
# ------------------------------------------------------------

for pair, edge_list in pairs.items():

    # --------------------------
    # Ordinary single edge
    # --------------------------

    if len(edge_list) == 1:

        u, v, key = edge_list[0]

        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[(u, v)],
            width=1.25,
            edge_color="#222222",
            alpha=0.90,
            ax=ax
        )

    # --------------------------
    # Multiple / double edge
    # --------------------------

    else:

        # for two parallel edges:
        if len(edge_list) == 2:

            rads = [
                -0.17,
                0.17
            ]

        else:

            # generic fallback for >2 edges
            rads = [
                -0.20
                + 0.40 * i / max(1, len(edge_list) - 1)
                for i in range(len(edge_list))
            ]

        color = highlight.get(
            pair,
            "#222222"
        )

        width = (
            3.2
            if pair in highlight
            else 1.4
        )

        for (u, v, key), rad in zip(
            edge_list,
            rads
        ):

            nx.draw_networkx_edges(
                G,
                pos,
                edgelist=[(u, v)],
                width=width,
                edge_color=color,
                alpha=0.96,
                connectionstyle=f"arc3,rad={rad}",
                ax=ax
            )


# ------------------------------------------------------------
# Legend
# ------------------------------------------------------------

legend_handles = [

    Line2D(
        [0],
        [0],
        color="#d62728",
        lw=3.2,
        label=r"2-cycle $(4,13)$"
    ),

    Line2D(
        [0],
        [0],
        color="#2ca02c",
        lw=3.2,
        label=r"2-cycle $(6,10)$"
    )
]


ax.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.02),
    frameon=True,
    fontsize=10,
    ncol=2
)


# ------------------------------------------------------------
# Title + formatting
# ------------------------------------------------------------

ax.set_title(
    "Underlying trivalent multigraph: n=7, seed=12",
    fontsize=15,
    pad=18
)

ax.axis("off")

fig.tight_layout()

fig.savefig(
    RIBBON_OUT,
    dpi=260,
    bbox_inches="tight"
)

plt.close(fig)

print(
    f"Saved: {RIBBON_OUT}"
)


# ============================================================
# 2. CONVERGENCE PLOT (native v0.4.5 runs, see the numerical-status note)
# ============================================================
# Input: bm_cusps/results_native/genus3_n7_seed12_h{0.12,0.10,0.08,0.06}_neig40.json, written by
#   python run_bm.py --n 7 --seed 12 --h H --L0 1.0 --T-ext 5.0 --neig 40 --W 8 --out results_native/...
import json
from pathlib import Path

NATIVE = Path(__file__).resolve().parent.parent / "bm_cusps" / "results_native"
HS = [0.12, 0.10, 0.08, 0.06]
runs = [json.loads((NATIVE / ("genus3_n7_seed12_h%.2f_neig40.json" % h)).read_text()) for h in HS]
series = [
    ("a", "cusped surface: DtN root", [r["lambda1_cusped"] for r in runs], r"$\lambda_1(S)$", "#1f5fa8", "o"),
    ("b", "compact surface", [r["lambda1_compact"] for r in runs], r"$\lambda_1(\bar S)$", "#c2581b", "s"),
]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5))
h2 = [h * h for h in HS]
for ax, (letter, title, vals, ylab, col, mk) in zip(axes, series):
    # Richardson in h^2 from the two finest meshes, drawn at h = 0 with the line through them
    rich = (HS[2] ** 2 * vals[3] - HS[3] ** 2 * vals[2]) / (HS[2] ** 2 - HS[3] ** 2)
    ax.plot([0, h2[2]], [rich, vals[2]], ls=(0, (3, 2)), lw=0.9, color="0.45")
    ax.plot(h2, vals, marker=mk, ms=4.5, lw=1.2, color=col)
    ax.plot([0], [rich], marker=mk, ms=5, mfc="white", mec=col, mew=1.2, ls="none")
    ax.annotate("Richardson %.4f" % rich, (0, rich), xytext=(6, 2), textcoords="offset points", fontsize=8,
                va="bottom", ha="left")
    ax.set_xticks([0] + h2)
    ax.set_xticklabels(["0"] + ["%.2f" % h for h in HS])
    ax.set_xlabel(r"mesh width $h$ (axis linear in $h^2$)")
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left")
    ax.text(-0.22, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    ax.set_xlim(-0.0008, h2[0] + 0.0008)
    ax.margins(y=0.12)
fig.tight_layout(w_pad=2.5)
fig.savefig(CONVERGENCE_OUT, dpi=400, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {CONVERGENCE_OUT}")


# ============================================================
# 3. RELATIVE DECODER, MESH REFINEMENT (Sec. 6.3)
# ============================================================
# Input: the estimates at fixed r_max = 12 (column count_fixed_rmax), written by bm_cusps/inverse/evaluate_campaign.py:
#   bm_cusps/inverse/campaign.csv               production meshes, h = 0.08, 0.06, 0.04
#   bm_cusps/inverse/results/pilot_summary.csv  fallback pilot,    h = 0.12, 0.10, 0.08
import csv
import numpy as np

INVERSE = Path(__file__).resolve().parent.parent / "bm_cusps" / "inverse"
DECODER_OUT = Path(__file__).resolve().parent / "doc" / "figures" / "relative_decoder_convergence.png"


def estimates(name):
    with (INVERSE / name).open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["seed"] == "12" and float(r["depth"]) == 5.5]
    return np.array(sorted((float(r["h"]), float(r["count_fixed_rmax"])) for r in rows)).T


h_prod, c_prod = estimates("campaign.csv")
h_pilot, c_pilot = estimates("results/pilot_summary.csv")
slope, intercept = np.polyfit(h_prod ** 2, c_prod, 1)          # unconstrained: the truth, 2, is not imposed
plt.rcdefaults()
plt.rcParams["font.family"] = "DejaVu Sans"
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
left.plot(h_prod, c_prod, "o-", label="Triangle")
left.plot(h_pilot, c_pilot, "s--", label="Fallback pilot")
left.set_xlabel("Mesh width $h$")
right.plot(h_prod ** 2, c_prod, "o", color="C0")
x = np.array([0, 0.0068])
right.plot(x, intercept + slope * x, color="C0", label="Unconstrained fit")
right.plot([0], [intercept], "x", color="C1", ms=8)
right.set_xlabel("$h^2$")
for ax in (left, right):
    ax.axhline(2, ls=":", color="k")
    ax.set_ylabel("Estimated multiplicity")
    ax.legend(frameon=False)
fig.savefig(DECODER_OUT, dpi=220)
plt.close(fig)
print(f"Saved: {DECODER_OUT.name}  (fit {intercept:.6f} + {slope:.6f} h^2)")
print()
print("Done.")
