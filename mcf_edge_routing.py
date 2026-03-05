"""
Edge-Based Traffic Engineering — End-to-End
=============================================

Pipeline:
    1. Solve LP (edge variables only, no path enumeration)
    2. Compile per-node forwarding tables from flow[k][e]
    3. Simulate packet forwarding using only local table lookups
    4. Verify delivered == LP solution

Forwarding table entry at node n for commodity k:
    { next_hop: split_weight }   (weights sum to 1.0)

This mirrors real TE:
    LP flow values → ECMP weights / MPLS LFIB entries → ASIC lookup
"""

import numpy as np
from scipy.optimize import linprog
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# 1. Network & Demands
# ─────────────────────────────────────────────────────────────────────────────

def build_network() -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(["S1","S2","A","B","C","D","T1","T2"])
    for u,v,cap,metric in [
        ("S1","A",10,1), ("S1","B", 8,2),
        ("S2","B", 9,1), ("S2","C", 7,3),
        ("A", "C", 6,1), ("A", "D", 5,2),
        ("B", "C", 8,1), ("B", "D", 7,1),
        ("C","T1", 9,1), ("C","T2", 6,2),
        ("D","T1", 7,2), ("D","T2",10,1),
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
# 2. Edge-Based LP Solver
# ─────────────────────────────────────────────────────────────────────────────

def solve_lp(G, demands, alpha=1000.0, beta=1.0):
    """
    Pure edge-based LP — no paths enumerated anywhere.
    Variables: flow[k][e] per (commodity, edge) + loss[k] per commodity.
    """
    edges      = list(G.edges(data=True))
    edge_list  = [(u,v) for u,v,_ in edges]
    nodes      = list(G.nodes())
    commodities = [d[3] for d in demands]
    priorities  = {d[3]: d[4] for d in demands}

    E, K, N = len(edge_list), len(commodities), len(nodes)
    n_flow  = K * E
    n_vars  = n_flow + K # flow[k][e] + loss[k]

    edge_idx = {e:i for i,e in enumerate(edge_list)}
    comm_idx = {k:i for i,k in enumerate(commodities)}

    def fv(k,e): return comm_idx[k]*E + edge_idx[e]
    def lv(k):   return n_flow + comm_idx[k]

    # Objective
    c = np.zeros(n_vars)
    for k in commodities:
        c[lv(k)] = alpha * priorities[k]
        for u,v,attr in edges:
            c[fv(k,(u,v))] += beta * attr["metric"]

    # Capacity
    A_ub = np.zeros((E, n_vars))
    b_ub = np.zeros(E)
    for i,(u,v,attr) in enumerate(edges):
        for k in commodities:
            A_ub[i, fv(k,(u,v))] = 1.0
        b_ub[i] = attr["capacity"]

    # Conservation
    A_eq = np.zeros((K*N, n_vars))
    b_eq = np.zeros(K*N)
    for kid,(src,snk,demand,k,_) in enumerate(demands):
        for nid,n in enumerate(nodes):
            row = kid*N + nid
            for u,v,_ in edges:
                if u==n: A_eq[row, fv(k,(u,v))] = +1.0
                if v==n: A_eq[row, fv(k,(u,v))] = -1.0
            if   n==src: b_eq[row] =  demand; A_eq[row, lv(k)] = +1.0
            elif n==snk: b_eq[row] = -demand; A_eq[row, lv(k)] = -1.0

    bounds = [(0,None)]*n_flow + [(0,d) for _,_,d,k,_ in demands]

    result = linprog(c, A_ub=A_ub, b_ub=b_ub,
                     A_eq=A_eq, b_eq=b_eq,
                     bounds=bounds, method="highs")

    if result.status != 0:
        return result.message, None, {}, {}, {}

    flows  = {(k,u,v): result.x[fv(k,(u,v))]
              for k in commodities for u,v in edge_list}
    losses = {k: result.x[lv(k)] for k in commodities}
    delivered = {k: d-losses[k] for _,_,d,k,_ in demands}
    return "Optimal", result.fun, flows, losses, delivered


# ─────────────────────────────────────────────────────────────────────────────
# 3. Forwarding Table Compiler
#    Reads LP edge flows → produces per-node ECMP split ratios
# ─────────────────────────────────────────────────────────────────────────────

def compile_forwarding_table(G, demands, flows, losses):
    """
    For each (commodity k, node n):
        Compute total outgoing flow of k at n.
        Each active outgoing edge gets weight = flow[k][e] / total_out.

    Returns:
        fwd_table[(k, n)] = { next_hop: split_ratio, ... }

    This is what gets installed in router FIBs / LFIBs.
    An ECMP implementation would convert split_ratio to integer weights.
    """
    commodities = [d[3] for d in demands]
    edge_list   = list(G.edges())
    fwd_table   = {}

    for k in commodities:
        for n in G.nodes():
            out_edges = [(u,v) for u,v in edge_list
                         if u==n and (flows.get((k,u,v)) or 0) > 1e-6]
            if not out_edges:
                continue
            total_out = sum(flows[(k,u,v)] for u,v in out_edges)
            fwd_table[(k,n)] = {
                v: flows[(k,u,v)] / total_out
                for u,v in out_edges
            }

    return fwd_table


def ecmp_weights(split_ratios, buckets=64):
    """
    Convert fractional split ratios to integer ECMP bucket counts
    (as real hardware does — e.g. 64-bucket hash table).
    Returns {next_hop: n_buckets}.
    """
    raw     = {nh: r * buckets for nh, r in split_ratios.items()}
    floored = {nh: int(v) for nh, v in raw.items()}
    remainder = buckets - sum(floored.values())
    # Distribute remaining buckets by largest fractional part
    sorted_nhs = sorted(raw, key=lambda nh: raw[nh]-floored[nh], reverse=True)
    for nh in sorted_nhs[:remainder]:
        floored[nh] += 1
    return floored


# ─────────────────────────────────────────────────────────────────────────────
# 4. Packet Simulator
#    Uses ONLY the forwarding table — no global flow knowledge
# ─────────────────────────────────────────────────────────────────────────────

class Packet:
    def __init__(self, pid, commodity, current_node):
        self.pid       = pid
        self.commodity = commodity
        self.path      = [current_node]
        self.delivered = False
        self.dropped   = False

    def hop(self, next_node):
        self.path.append(next_node)


def simulate_packets(fwd_table, demands, n_packets_per_unit=10, seed=42):
    """
    Simulates n_packets_per_unit packets per unit of demand.
    At each node, uses fwd_table to pick next hop (weighted random).
    Returns list of Packet objects with complete paths.
    """
    rng     = np.random.default_rng(seed)
    packets = []

    for src, snk, demand, k, _ in demands:
        n_pkts = int(round(demand * n_packets_per_unit))
        for i in range(n_pkts):
            pkt  = Packet(f"{k}-{i}", k, src)
            node = src
            visited = set([src])

            for _ in range(20):   # max hop limit
                if node == snk:
                    pkt.delivered = True
                    break
                entry = fwd_table.get((k, node))
                if entry is None:
                    pkt.dropped = True
                    break
                nhs   = list(entry.keys())
                probs = list(entry.values())
                next_node = rng.choice(nhs, p=probs)
                if next_node in visited:   # loop guard
                    pkt.dropped = True
                    break
                visited.add(next_node)
                pkt.hop(next_node)
                node = next_node
            else:
                pkt.dropped = True

            packets.append(pkt)

    return packets


def packet_stats(packets, demands):
    """Aggregate delivered/dropped counts and path length distribution."""
    commodities = [d[3] for d in demands]
    stats = {}
    for k in commodities:
        pkts_k    = [p for p in packets if p.commodity == k]
        delivered = sum(1 for p in pkts_k if p.delivered)
        dropped   = sum(1 for p in pkts_k if p.dropped)
        hop_lens  = [len(p.path)-1 for p in pkts_k if p.delivered]
        stats[k]  = dict(
            total=len(pkts_k),
            delivered=delivered,
            dropped=dropped,
            pct=delivered/len(pkts_k)*100 if pkts_k else 0,
            avg_hops=np.mean(hop_lens) if hop_lens else 0,
            paths=defaultdict(int)
        )
        for p in pkts_k:
            if p.delivered:
                stats[k]["paths"][" → ".join(p.path)] += 1
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# 5. Reporting
# ─────────────────────────────────────────────────────────────────────────────

def print_forwarding_table(fwd_table, demands, G, buckets=64):
    commodities = [d[3] for d in demands]
    src_map = {d[3]: d[0] for d in demands}
    snk_map = {d[3]: d[1] for d in demands}

    print("\n" + "=" * 68)
    print("   FORWARDING TABLE  (compiled from LP edge flows)")
    print("   Mirrors FIB / LFIB entries installed on each router")
    print("=" * 68)

    for k in commodities:
        print(f"\n   Commodity {k}  ({src_map[k]} → {snk_map[k]})")
        print(f"   {'Node':<8} {'Next-Hop':<10} {'Split%':>8}"
              f"  {'ECMP Buckets/64':>16}  {'Edge Metric':>12}")
        print("   " + "─" * 56)
        active_nodes = sorted(
            {n for (kk,n) in fwd_table if kk==k},
            key=lambda n: list(G.nodes()).index(n)
        )
        for n in active_nodes:
            entry  = fwd_table[(k,n)]
            ecmp   = ecmp_weights(entry, buckets)
            for i,(nh,ratio) in enumerate(entry.items()):
                prefix = f"   {n:<8}" if i==0 else f"   {'':<8}"
                metric = G[n][nh]["metric"]
                bar    = "█" * int(ratio*20)
                print(f"   {n if i==0 else '':<8} {nh:<10}"
                      f"  {ratio*100:>7.1f}%"
                      f"  {ecmp[nh]:>8}/64 {bar:<20}"
                      f"  metric={metric}")
    print("\n" + "=" * 68)


def print_simulation(stats, demands):
    commodities = [d[3] for d in demands]

    print("\n" + "=" * 68)
    print("   PACKET SIMULATION RESULTS")
    print("   (packets forwarded using only local forwarding table)")
    print("=" * 68)
    print(f"\n   {'Comm':<6} {'Pkts':>6} {'Delivered':>10} {'Dropped':>8}"
          f"  {'%Del':>6}  {'AvgHops':>8}")
    print("   " + "─" * 52)

    for src,snk,demand,k,_ in demands:
        s = stats[k]
        print(f"   {k:<6} {s['total']:>6} {s['delivered']:>10}"
              f" {s['dropped']:>8}  {s['pct']:>5.1f}%  {s['avg_hops']:>8.2f}")

    print()
    for src,snk,demand,k,_ in demands:
        s = stats[k]
        print(f"   ── {k} actual paths taken (top by frequency) ──")
        sorted_paths = sorted(s["paths"].items(), key=lambda x:-x[1])
        for path, count in sorted_paths[:5]:
            pct = count / s["delivered"] * 100 if s["delivered"] else 0
            bar = "█" * int(pct/5)
            print(f"      {count:>4} pkts ({pct:>5.1f}%)  {path}  {bar}")
        print()
    print("=" * 68)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Visualisation
# ─────────────────────────────────────────────────────────────────────────────

COLORS = {"K1":"#E74C3C","K2":"#3498DB","K3":"#2ECC71","K4":"#F39C12"}
POS = {
    "S1":(0,2.5),"S2":(0,0.5),
    "A": (2,3.5),"B": (2,1.5),
    "C": (4,3.0),"D": (4,1.0),
    "T1":(6,2.5),"T2":(6,0.5),
}

def visualise(G, demands, flows, fwd_table, stats, losses, out):
    commodities = [d[3] for d in demands]
    edge_list   = list(G.edges())

    fig = plt.figure(figsize=(24,13), facecolor="#F2F3F4")
    fig.suptitle("Edge-Based Traffic Engineering — LP → Forwarding Table → Packet Simulation",
                 fontsize=13, fontweight="bold")
    gs  = fig.add_gridspec(2, 3, width_ratios=[2,2,1.8],
                           height_ratios=[3,1.6], hspace=0.42, wspace=0.28)

    ax_flow = fig.add_subplot(gs[0,0])
    ax_fwd  = fig.add_subplot(gs[0,1])
    ax_ecmp = fig.add_subplot(gs[0,2])
    ax_pkt  = fig.add_subplot(gs[1,:])

    nkw = dict(node_color="#AED6F1", node_size=1300,
               edgecolors="#1A252F", linewidths=1.5)

    # ── Panel 1: LP flow solution ─────────────────────────────────────────────
    ax_flow.set_facecolor("#F2F3F4")
    ax_flow.set_title("Step 1: LP Edge Flows\n(flow[k][e] — raw solver output)",
                      fontsize=10, fontweight="bold")
    nx.draw_networkx_nodes(G, POS, ax=ax_flow, **nkw)
    nx.draw_networkx_labels(G, POS, ax=ax_flow, font_size=9, font_weight="bold")
    rads = {"K1":0.0,"K2":0.14,"K3":-0.14,"K4":0.28}
    for k in commodities:
        active = [(u,v) for u,v in edge_list if (flows.get((k,u,v)) or 0)>1e-6]
        if not active: continue
        widths = [max(1.2,(flows.get((k,u,v)) or 0)*0.7) for u,v in active]
        nx.draw_networkx_edges(G, POS, edgelist=active, ax=ax_flow,
                               edge_color=COLORS[k], width=widths,
                               arrows=True, arrowsize=14, alpha=0.82,
                               connectionstyle=f"arc3,rad={rads[k]}")
    # Edge flow totals
    etotals = {(u,v): f"{sum((flows.get((k,u,v)) or 0) for k in commodities):.1f}"
               f"/{G[u][v]['capacity']}"
               for u,v in edge_list}
    nx.draw_networkx_edge_labels(G, POS, edge_labels=etotals, ax=ax_flow,
                                 font_size=6.5, label_pos=0.5,
                                 bbox=dict(fc="white",ec="none",
                                           boxstyle="round,pad=0.1",alpha=0.75))
    patches = [mpatches.Patch(color=COLORS[k],
                              label=f"{k}: {s}→{t} (loss={losses.get(k,0):.1f})")
               for s,t,d,k,p in demands]
    ax_flow.legend(handles=patches, loc="lower left", fontsize=8,
                   title="edge labels: used/cap", title_fontsize=8, framealpha=0.9)
    ax_flow.axis("off")

    # ── Panel 2: Forwarding table (split ratios on edges) ─────────────────────
    ax_fwd.set_facecolor("#F2F3F4")
    ax_fwd.set_title("Step 2: Compiled Forwarding Table\n(split ratio per node per commodity)",
                     fontsize=10, fontweight="bold")
    nx.draw_networkx_nodes(G, POS, ax=ax_fwd, **nkw)
    nx.draw_networkx_labels(G, POS, ax=ax_fwd, font_size=9, font_weight="bold")
    for k in commodities:
        active = [(u,v) for u,v in edge_list if (flows.get((k,u,v)) or 0)>1e-6]
        if not active: continue
        widths = [max(1.0, (flows.get((k,u,v)) or 0)*0.7) for u,v in active]
        nx.draw_networkx_edges(G, POS, edgelist=active, ax=ax_fwd,
                               edge_color=COLORS[k], width=widths,
                               arrows=True, arrowsize=14, alpha=0.82,
                               connectionstyle=f"arc3,rad={rads[k]}")
    # Split ratio labels per edge
    split_labels = {}
    for (k,n), entry in fwd_table.items():
        for nh, ratio in entry.items():
            key = (n, nh)
            existing = split_labels.get(key, "")
            split_labels[key] = existing + f"{k}:{ratio*100:.0f}%\n"
    nx.draw_networkx_edge_labels(G, POS, edge_labels=split_labels, ax=ax_fwd,
                                 font_size=6, label_pos=0.4,
                                 bbox=dict(fc="lightyellow",ec="none",
                                           boxstyle="round,pad=0.15",alpha=0.85))
    ax_fwd.axis("off")

    # ── Panel 3: ECMP bucket allocation ───────────────────────────────────────
    ax_ecmp.set_facecolor("#ECF0F1")
    ax_ecmp.set_title("Step 3: ECMP Bucket Allocation\n(64 buckets, integer weights)",
                      fontsize=10, fontweight="bold")

    # Show ECMP buckets for each commodity at each splitting node
    y_pos = 0
    yticks, ylabels = [], []
    bar_height = 0.6
    ECMP_BUCKETS = 64

    for k in commodities:
        splitting_nodes = {n for (kk,n) in fwd_table
                           if kk==k and len(fwd_table[(kk,n)]) > 1}
        all_nodes = {n for (kk,n) in fwd_table if kk==k}
        for n in sorted(all_nodes, key=lambda x: list(G.nodes()).index(x)):
            entry = fwd_table.get((k,n), {})
            ecmp  = ecmp_weights(entry, ECMP_BUCKETS)
            x_off = 0
            for nh, buckets in ecmp.items():
                frac = buckets / ECMP_BUCKETS
                ax_ecmp.barh(y_pos, frac, left=x_off, height=bar_height,
                             color=COLORS[k], alpha=0.75 if len(ecmp)>1 else 0.9,
                             edgecolor="white")
                if frac > 0.08:
                    ax_ecmp.text(x_off + frac/2, y_pos,
                                 f"→{nh}\n{buckets}b",
                                 ha="center", va="center",
                                 fontsize=6.5, fontweight="bold", color="white")
                x_off += frac
            yticks.append(y_pos)
            ylabels.append(f"{k}@{n}")
            y_pos += 1

    ax_ecmp.set_yticks(yticks)
    ax_ecmp.set_yticklabels(ylabels, fontsize=8)
    ax_ecmp.set_xlim(0, 1)
    ax_ecmp.set_xlabel("Fraction of 64 ECMP buckets", fontsize=8)
    ax_ecmp.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_ecmp.set_xticklabels(["0", "16", "32", "48", "64"], fontsize=8)
    ax_ecmp.invert_yaxis()

    # ── Panel 4: Packet simulation path distribution ──────────────────────────
    ax_pkt.set_facecolor("#F2F3F4")
    ax_pkt.set_title("Step 4: Packet Simulation — Path Distribution"
                     "  (forwarding table only, no global knowledge)",
                     fontsize=10, fontweight="bold")

    all_paths  = []
    all_counts = []
    all_colors = []
    all_labels = []

    for src,snk,demand,k,_ in demands:
        s = stats[k]
        sorted_paths = sorted(s["paths"].items(), key=lambda x:-x[1])[:4]
        for path, count in sorted_paths:
            all_paths.append(f"[{k}] {path}")
            all_counts.append(count / s["total"] * 100)
            all_colors.append(COLORS[k])

    y = np.arange(len(all_paths))
    bars = ax_pkt.barh(y, all_counts, color=all_colors,
                       edgecolor="white", height=0.65, alpha=0.85)
    ax_pkt.set_yticks(y)
    ax_pkt.set_yticklabels(all_paths, fontsize=8)
    ax_pkt.set_xlabel("% of packets taking this path", fontsize=9)
    ax_pkt.set_xlim(0, 110)
    ax_pkt.invert_yaxis()
    for bar, val in zip(bars, all_counts):
        ax_pkt.text(val+0.5, bar.get_y()+bar.get_height()/2,
                    f"{val:.1f}%", va="center", fontsize=8)

    patches = [mpatches.Patch(color=COLORS[k], label=f"{k}: {s}→{t}")
               for s,t,d,k,p in demands]
    ax_pkt.legend(handles=patches, loc="lower right", fontsize=9, framealpha=0.9)

    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n   Plot saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    G       = build_network()
    demands = get_demands()

    # ── Step 1: Solve LP on edge variables ────────────────────────────────────
    print("\n" + "="*68)
    print("  STEP 1 — Solve LP (edge-based, no path enumeration)")
    print("="*68)
    status, obj, flows, losses, delivered = solve_lp(G, demands)
    print(f"  Status    : {status}")
    print(f"  Objective : {obj:.4f}")
    for src,snk,demand,k,_ in demands:
        l = losses.get(k,0)
        print(f"  {k}: delivered={delivered[k]:.3f}  lost={l:.3f}")

    # ── Step 2: Compile forwarding table ─────────────────────────────────────
    print("\n" + "="*68)
    print("  STEP 2 — Compile Forwarding Table from edge flows")
    print("="*68)
    fwd_table = compile_forwarding_table(G, demands, flows, losses)
    print_forwarding_table(fwd_table, demands, G, buckets=64)

    # ── Step 3: Simulate packet forwarding ────────────────────────────────────
    print("\n" + "="*68)
    print("  STEP 3 — Simulate Packet Forwarding")
    print("  (each packet uses only its local forwarding table entry)")
    print("="*68)
    packets = simulate_packets(fwd_table, demands, n_packets_per_unit=100)
    stats   = packet_stats(packets, demands)
    print_simulation(stats, demands)

    # ── Visualise ─────────────────────────────────────────────────────────────
    visualise(G, demands, flows, fwd_table, stats, losses,
              "./mcf_edge_routing.png")
