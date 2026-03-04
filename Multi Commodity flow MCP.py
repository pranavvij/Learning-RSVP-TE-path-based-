"""
Multi-Commodity Flow — Path-Based LP Formulation
=================================================
Instead of a variable per (commodity, edge), variables are defined
per (commodity, path). A "path" is a complete source-to-sink route.

Variables:
    x[k][p]   >= 0   flow assigned to path p for commodity k
    loss[k]   >= 0   unmet demand for commodity k

Objective:
    Minimize  α × Σ_k priority[k] × loss[k]
            + β × Σ_{k,p} path_metric[k][p] × x[k][p]

    where path_metric[k][p] = Σ_{e ∈ p} metric[e]

Constraints:
    (1) Demand satisfaction (soft):
            Σ_p x[k][p]  =  demand[k] - loss[k]     ∀ k
    (2) Shared edge capacity:
            Σ_{k,p: e ∈ p} x[k][p]  <=  capacity[e] ∀ e
    (3) Non-negativity:
            x[k][p] >= 0,  loss[k] >= 0

Key properties vs edge-based formulation:
    - Fan-out is STRUCTURALLY impossible: a single x[k][p] > 0
      means all flow follows that one path end to end.
    - No binary variables needed — remains a pure LP.
    - Trade-off: number of variables grows with number of paths
      (can be exponential for large networks — use column generation
       for production-scale problems).
    - Path metric enters the objective directly as a scalar per path.
"""

import numpy as np
from scipy.optimize import linprog
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from itertools import islice


# ─────────────────────────────────────────────────────────────────────────────
# 1. Network & Demands
# ─────────────────────────────────────────────────────────────────────────────

def build_network() -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(["S1","S2","A","B","C","D","T1","T2"])
    for u,v,cap,metric in [
        ("S1","A",10,1), ("S1","B",8,2),
        ("S2","B",9,1),  ("S2","C",7,3),
        ("A","C",6,1),   ("A","D",5,2),
        ("B","C",8,1),   ("B","D",7,1),
        ("C","T1",9,1),  ("C","T2",6,2),
        ("D","T1",7,2),  ("D","T2",10,1),
    ]:
        G.add_edge(u,v,capacity=cap,metric=metric)
    return G


def get_demands():
    # (source, sink, demand, label, priority)
    return [
        ("S1","T1",5,"K1",3),
        ("S1","T2",3,"K2",1),
        ("S2","T1",4,"K3",2),
        ("S2","T2",6,"K4",2),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Path Enumeration
# ─────────────────────────────────────────────────────────────────────────────

def enumerate_paths(G, source, sink, max_paths=None):
    """
    Returns all simple paths from source to sink as lists of nodes.
    Optionally capped at max_paths to handle large graphs.
    """
    gen = nx.all_simple_paths(G, source=source, target=sink)
    if max_paths:
        gen = islice(gen, max_paths)
    return list(gen)


def path_metric(G, path):
    """Sum of edge metrics along the path."""
    return sum(G[path[i]][path[i+1]]["metric"] for i in range(len(path)-1))


def path_edges(path):
    """List of (u,v) edge tuples in the path."""
    return [(path[i], path[i+1]) for i in range(len(path)-1)]


def path_label(path):
    return "→".join(path)


# ─────────────────────────────────────────────────────────────────────────────
# 3. LP Solver — Path-Based
# ─────────────────────────────────────────────────────────────────────────────

def solve_path_based(G, demands, alpha=1000.0, beta=1.0, max_paths=None):
    """
    Builds and solves the path-based LP.

    Variable layout:
        For each commodity k (in order), for each path p of k (in order): x[k][p]
        Then loss[k] for each k.

        [x_{K1,p0}, x_{K1,p1}, ..., x_{K2,p0}, ..., loss_{K1}, loss_{K2}, ...]
    """
    edges      = list(G.edges(data=True))
    edge_list  = [(u,v) for u,v,_ in edges]
    edge_idx   = {e:i for i,e in enumerate(edge_list)}
    commodities = [d[3] for d in demands]
    priorities  = {d[3]: d[4] for d in demands}

    E = len(edge_list)
    K = len(commodities)

    # ── Enumerate all paths per commodity ─────────────────────────────────────
    paths = {}   # paths[k] = list of node-lists
    for src,snk,demand,k,_ in demands:
        paths[k] = enumerate_paths(G, src, snk, max_paths=max_paths)
        if not paths[k]:
            raise ValueError(f"No path found from {src} to {snk} for commodity {k}")

    # Print path summary
    print("\n   Path enumeration:")
    for src,snk,demand,k,_ in demands:
        print(f"   {k} ({src}→{snk}): {len(paths[k])} paths found")
        for p in paths[k]:
            pm = path_metric(G, p)
            print(f"      {path_label(p)}  metric={pm}")

    # ── Variable indexing ──────────────────────────────────────────────────────
    # Build offset table: x_offset[k] = start index for commodity k's path vars
    x_offset = {}
    ptr = 0
    for k in commodities:
        x_offset[k] = ptr
        ptr += len(paths[k])

    n_path_vars = ptr           # total path flow variables
    n_loss_vars = K
    n_vars      = n_path_vars + n_loss_vars

    def xv(k, p_idx): return x_offset[k] + p_idx   # path flow var index
    def lv(k_idx):    return n_path_vars + k_idx     # loss var index

    # ── Objective ─────────────────────────────────────────────────────────────
    c = np.zeros(n_vars)

    # Path metric costs
    for k in commodities:
        for p_idx, path in enumerate(paths[k]):
            pm = path_metric(G, path)
            c[xv(k, p_idx)] = beta * pm

    # Loss penalties
    for k_idx, k in enumerate(commodities):
        c[lv(k_idx)] = alpha * priorities[k]

    # ── Constraint 1: Demand satisfaction  Σ_p x[k][p] = demand[k] - loss[k] ─
    # Rearranged: Σ_p x[k][p] + loss[k] = demand[k]
    A_eq = np.zeros((K, n_vars))
    b_eq = np.zeros(K)
    for k_idx, (src,snk,demand,k,_) in enumerate(demands):
        for p_idx in range(len(paths[k])):
            A_eq[k_idx, xv(k, p_idx)] = 1.0
        A_eq[k_idx, lv(k_idx)] = 1.0
        b_eq[k_idx] = demand

    # ── Constraint 2: Edge capacity  Σ_{k,p: e∈p} x[k][p] <= cap[e] ──────────
    A_ub = np.zeros((E, n_vars))
    b_ub = np.zeros(E)
    for e_idx, (u,v,attr) in enumerate(edges):
        for k in commodities:
            for p_idx, path in enumerate(paths[k]):
                if (u,v) in path_edges(path):
                    A_ub[e_idx, xv(k, p_idx)] += 1.0
        b_ub[e_idx] = attr["capacity"]

    # ── Bounds ────────────────────────────────────────────────────────────────
    bounds = [(0, None)] * n_path_vars
    for src,snk,demand,k,_ in demands:
        bounds.append((0, demand))   # 0 <= loss[k] <= demand[k]

    # ── Solve ─────────────────────────────────────────────────────────────────
    result = linprog(c, A_ub=A_ub, b_ub=b_ub,
                     A_eq=A_eq, b_eq=b_eq,
                     bounds=bounds, method="highs")

    if result.status != 0:
        return result.message, None, {}, {}, {}, paths

    x      = result.x
    losses = {k: x[lv(k_idx)] for k_idx,k in enumerate(commodities)}
    delivered = {k: d - losses[k] for _,_,d,k,_ in demands}

    # Path flows: {(k, path_label): flow_value}
    path_flows = {}
    for k in commodities:
        for p_idx, path in enumerate(paths[k]):
            val = x[xv(k, p_idx)]
            if val > 1e-6:
                path_flows[(k, path_label(path))] = val

    # Also convert to edge flows for visualisation compatibility
    edge_flows = {}
    for k in commodities:
        for p_idx, path in enumerate(paths[k]):
            val = x[xv(k, p_idx)]
            if val > 1e-6:
                for u,v in path_edges(path):
                    edge_flows[(k,u,v)] = edge_flows.get((k,u,v), 0) + val

    return "Optimal", result.fun, path_flows, edge_flows, losses, delivered, paths


# ─────────────────────────────────────────────────────────────────────────────
# 4. Reporting
# ─────────────────────────────────────────────────────────────────────────────

def report(G, demands, status, obj, path_flows, edge_flows, losses, delivered, paths):
    commodities = [d[3] for d in demands]
    edge_list   = list(G.edges())

    print("\n" + "=" * 70)
    print("   MCFP — PATH-BASED LP FORMULATION")
    print("=" * 70)
    print(f"   Status         : {status}")
    if obj is not None:
        print(f"   Objective      : {obj:.4f}")
    print()

    total_vars = sum(len(paths[k]) for k in commodities) + len(commodities)
    print(f"   Total path variables : {sum(len(paths[k]) for k in commodities)}")
    print(f"   Total loss variables : {len(commodities)}")
    print(f"   Total LP variables   : {total_vars}")
    print()

    print(f"   {'Comm':<5} {'Demand':>7} {'Delivered':>10} {'Lost':>7} {'Loss%':>7}  Satisfaction")
    print("   " + "─" * 55)
    for src,snk,demand,k,pri in demands:
        d   = delivered.get(k,0)
        l   = losses.get(k,0)
        pct = l/demand*100 if demand else 0
        bar = "▓"*int(d/demand*10) + "░"*int(l/demand*10)
        print(f"   {k:<5} {demand:>7}  {d:>10.3f}  {l:>7.3f}  {pct:>6.1f}%  {bar}")
    tot_d = sum(d[2] for d in demands)
    tot_l = sum(losses.values())
    print("   " + "─" * 55)
    print(f"   {'TOT':<5} {tot_d:>7}  {tot_d-tot_l:>10.3f}  {tot_l:>7.3f}"
          f"  {tot_l/tot_d*100:>6.1f}%")
    print()

    # Active paths
    print("   ── Active Path Flows ──")
    for src,snk,demand,k,_ in demands:
        l = losses.get(k,0)
        print(f"   {k} ({src}→{snk})  delivered={delivered.get(k,0):.3f}"
              f"  lost={l:.3f}")
        active = {lbl: v for (ck,lbl),v in path_flows.items() if ck==k}
        if active:
            for lbl,val in sorted(active.items(), key=lambda x: -x[1]):
                # Compute metric for this path
                path_nodes = lbl.split("→")
                pm = sum(G[path_nodes[i]][path_nodes[i+1]]["metric"]
                         for i in range(len(path_nodes)-1))
                print(f"      flow={val:.3f}  metric={pm}  path: {lbl}")
        else:
            print("      (no flow — fully lost)")
        # Check for fan-out in edge flows
        fanout_nodes = []
        for n in G.nodes():
            out = [(u,v) for u,v in edge_list
                   if u==n and (edge_flows.get((k,u,v)) or 0) > 1e-4]
            if len(out) > 1:
                fanout_nodes.append(n)
        if fanout_nodes:
            print(f"      ⚠ Apparent fan-out at: {fanout_nodes}"
                  f" (multiple paths share these nodes)")
        print()

    # Edge utilisation
    print("   ── Edge Utilisation ──")
    print(f"   {'Edge':<12} {'Used':>6} {'Cap':>4}  {'%':>6}  Bar")
    print("   " + "─" * 42)
    for u,v in edge_list:
        used = sum((edge_flows.get((k,u,v)) or 0) for k in commodities)
        cap  = G[u][v]["capacity"]
        pct  = used/cap*100
        bar  = "█"*int(pct/10) + "░"*(10-int(pct/10))
        print(f"   {u}→{v:<9} {used:>6.2f} {cap:>4}  {pct:>5.1f}%  {bar}")
    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Visualisation
# ─────────────────────────────────────────────────────────────────────────────

COLORS = {"K1":"#E74C3C","K2":"#3498DB","K3":"#2ECC71","K4":"#F39C12"}
POS = {
    "S1":(0,2.5),"S2":(0,0.5),
    "A":(2,3.5), "B":(2,1.5),
    "C":(4,3.0), "D":(4,1.0),
    "T1":(6,2.5),"T2":(6,0.5),
}

def visualise(G, demands, path_flows, edge_flows, losses, delivered, paths, out):
    commodities = [d[3] for d in demands]
    edge_list   = list(G.edges())

    fig = plt.figure(figsize=(22, 12), facecolor="#F2F3F4")
    fig.suptitle("MCFP — Path-Based LP Formulation", fontsize=14, fontweight="bold")
    gs = fig.add_gridspec(2, 3, width_ratios=[2,2,1.5],
                          height_ratios=[3,1.4], hspace=0.42, wspace=0.3)

    ax_all  = fig.add_subplot(gs[0,0])
    ax_path = fig.add_subplot(gs[0,1])
    ax_util = fig.add_subplot(gs[0,2])
    ax_bar  = fig.add_subplot(gs[1,:])

    nkw = dict(node_color="#AED6F1", node_size=1400,
               edgecolors="#1A252F", linewidths=1.5)

    # ── Left: all enumerated paths (topology) ─────────────────────────────────
    ax_all.set_facecolor("#F2F3F4")
    ax_all.set_title("All Enumerated Paths per Commodity\n(all paths shown, width = path metric)",
                     fontsize=9, fontweight="bold")
    nx.draw_networkx_nodes(G, POS, ax=ax_all, **nkw)
    nx.draw_networkx_labels(G, POS, ax=ax_all, font_size=9, font_weight="bold")

    rads_all = {"K1":0.0,"K2":0.12,"K3":-0.12,"K4":0.24}
    for k in commodities:
        for p in paths[k]:
            pm = path_metric(G, p)
            pe = path_edges(p)
            nx.draw_networkx_edges(G, POS, edgelist=pe, ax=ax_all,
                                   edge_color=COLORS[k],
                                   width=max(0.8, 3.0/pm),
                                   arrows=True, arrowsize=12, alpha=0.35,
                                   connectionstyle=f"arc3,rad={rads_all[k]}")

    elabels = {(u,v): f"M={G[u][v]['metric']}\nC={G[u][v]['capacity']}"
               for u,v in G.edges()}
    nx.draw_networkx_edge_labels(G, POS, edge_labels=elabels, ax=ax_all,
                                 font_size=6.5, label_pos=0.38,
                                 bbox=dict(fc="white",ec="none",
                                           boxstyle="round,pad=0.1",alpha=0.8))
    patches = [mpatches.Patch(color=COLORS[k], alpha=0.5,
                              label=f"{k}: {len(paths[k])} paths")
               for s,t,d,k,p in demands]
    ax_all.legend(handles=patches, loc="lower left", fontsize=8,
                  title="Enumerated paths", title_fontsize=8)
    ax_all.axis("off")

    # ── Middle: active (selected) path flows ──────────────────────────────────
    ax_path.set_facecolor("#F2F3F4")
    ax_path.set_title("Active Path Flows (LP solution)\n(width ∝ flow, solid = selected path)",
                      fontsize=9, fontweight="bold")
    nx.draw_networkx_nodes(G, POS, ax=ax_path, **nkw)
    nx.draw_networkx_labels(G, POS, ax=ax_path, font_size=9, font_weight="bold")

    rads = {"K1":0.0,"K2":0.14,"K3":-0.14,"K4":0.28}
    for k in commodities:
        active_edges = {}
        for (ck,lbl),val in path_flows.items():
            if ck != k: continue
            nodes_in_path = lbl.split("→")
            for u,v in path_edges(nodes_in_path):
                active_edges[(u,v)] = active_edges.get((u,v),0) + val
        if not active_edges: continue
        ae_list = list(active_edges.keys())
        widths  = [max(1.5, active_edges[e]*0.9) for e in ae_list]
        nx.draw_networkx_edges(G, POS, edgelist=ae_list, ax=ax_path,
                               edge_color=COLORS[k], width=widths,
                               arrows=True, arrowsize=16, alpha=0.88,
                               connectionstyle=f"arc3,rad={rads[k]}")

    patches2 = [mpatches.Patch(color=COLORS[k],
                               label=f"{k}: {s}→{t}  lost={losses.get(k,0):.1f}")
                for s,t,d,k,p in demands]
    ax_path.legend(handles=patches2, loc="lower left", fontsize=8,
                   title="Commodity / loss", title_fontsize=8, framealpha=0.92)
    ax_path.axis("off")

    # ── Right: edge utilisation ────────────────────────────────────────────────
    ax_util.set_facecolor("#ECF0F1")
    ax_util.set_title("Edge Utilisation", fontsize=10)
    lbls  = [f"{u}→{v}" for u,v in edge_list]
    utils = [sum((edge_flows.get((k,u,v)) or 0) for k in commodities)
             / G[u][v]["capacity"]*100 for u,v in edge_list]
    bcolors = ["#E74C3C" if u>=90 else "#E67E22" if u>=60
               else "#2ECC71" for u in utils]
    ypos = np.arange(len(lbls))
    ax_util.barh(ypos, utils, color=bcolors, edgecolor="white", height=0.65)
    ax_util.set_yticks(ypos); ax_util.set_yticklabels(lbls, fontsize=8)
    ax_util.set_xlim(0,115)
    ax_util.axvline(100, color="red", lw=1.2, ls="--", alpha=0.5)
    ax_util.set_xlabel("Utilisation %", fontsize=9)
    for i,val in enumerate(utils):
        ax_util.text(val+1, i, f"{val:.0f}%", va="center", fontsize=7)

    # ── Bottom: paths per commodity with their metrics ────────────────────────
    ax_bar.set_facecolor("#F2F3F4")
    ax_bar.set_title("All Candidate Paths per Commodity — Path Metric  "
                     "(filled = selected by LP)", fontsize=10)

    bar_x, bar_h, bar_c, bar_a, bar_lbls = [], [], [], [], []
    xtick_pos, xtick_lbl = [], []
    offset = 0
    for src,snk,demand,k,_ in demands:
        active_set = {lbl for (ck,lbl) in path_flows if ck==k}
        for p_idx, path in enumerate(paths[k]):
            pm  = path_metric(G, path)
            lbl = path_label(path)
            sel = lbl in active_set
            bar_x.append(offset)
            bar_h.append(pm)
            bar_c.append(COLORS[k])
            bar_a.append(0.95 if sel else 0.28)
            bar_lbls.append(("★ " if sel else "") + lbl.replace("→", "→\n"))
            offset += 1
        xtick_pos.append(offset - len(paths[k])/2 - 0.5)
        xtick_lbl.append(f"{k}\n({src}→{snk})")
        offset += 0.8   # gap between commodities

    # Draw bars individually to support per-bar alpha
    bars = []
    for bx, bh, bc, ba in zip(bar_x, bar_h, bar_c, bar_a):
        b = ax_bar.bar(bx, bh, color=bc, alpha=ba, edgecolor="grey", width=0.75)
        bars.append(b[0])
    ax_bar.set_xticks(bar_x)
    ax_bar.set_xticklabels(bar_lbls, fontsize=6.5, rotation=15, ha="right")
    for bx,bh,ba in zip(bar_x, bar_h, bar_a):
        if ba > 0.5:
            ax_bar.text(bx, bh+0.05, f"M={bh:.0f}", ha="center",
                        fontsize=7, fontweight="bold")
    # Commodity separators
    for pos,lbl in zip(xtick_pos, xtick_lbl):
        ax_bar.text(pos, max(bar_h)*1.05, lbl, ha="center",
                    fontsize=9, fontweight="bold",
                    bbox=dict(fc="#EAECEE",ec="none",boxstyle="round,pad=0.3"))
    ax_bar.set_ylabel("Path Metric (Σ edge metrics)", fontsize=9)
    ax_bar.set_ylim(0, max(bar_h)*1.25)
    ax_bar.set_xlim(-0.6, offset - 0.2)

    selected_patch = mpatches.Patch(color="grey", alpha=0.95, label="★ Selected by LP")
    candidate_patch = mpatches.Patch(color="grey", alpha=0.28, label="Candidate (not used)")
    ax_bar.legend(handles=[selected_patch, candidate_patch],
                  fontsize=9, loc="upper right")

    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n   Plot saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    G       = build_network()
    demands = get_demands()

    print("Enumerating paths and solving path-based LP …")
    status, obj, path_flows, edge_flows, losses, delivered, paths = \
        solve_path_based(G, demands, alpha=1000.0, beta=1.0)

    report(G, demands, status, obj, path_flows, edge_flows,
           losses, delivered, paths)

    visualise(G, demands, path_flows, edge_flows, losses, delivered, paths,
              "./mcf_path_based.png")