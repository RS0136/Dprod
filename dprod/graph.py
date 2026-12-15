"""依存グラフと構造的ゼロ（命題 4a、v1 命題 1 の単独基準版）。

ヤコビアンの構造的なスパース性を、無作為な状態での数値微分（複数点）から求める。"""
from __future__ import annotations

import networkx as nx
import numpy as np


def dependency_graph(model, members, u, ntrial=4, seed=0):
    """世界（members が存在）の状態変数間の依存グラフ。辺 j->i は f_i が y_j に依存。"""
    rng = np.random.default_rng(seed)
    n = model.n
    mask = np.zeros((1, n), np.int64); mask[0, list(members)] = 1
    U = np.zeros((1, n)); U[0, list(members)] = np.asarray(u, float)[list(members)]
    ns = model.ns
    dep = np.zeros((ns, ns), bool)
    for tr in range(ntrial):
        y = model.empty_world()
        for i in members:
            model.seed_member(y, i)
        y = np.abs(y) * (0.5 + rng.random(ns)) + rng.random(ns) * 1e-2
        for j in range(n):
            if j not in members:
                model.strip(y, set(members))
        f0 = model.comp_rhs(0.0, y, U, mask, model.par)
        for j in range(ns):
            yy = y.copy(); yy[j] = y[j] * 1.37 + 1e-3
            f1 = model.comp_rhs(0.0, yy, U, mask, model.par)
            dep[:, j] |= (f1 != f0)
    G = nx.DiGraph()
    G.add_nodes_from(range(ns))
    for i in range(ns):
        for j in range(ns):
            if dep[i, j] and i != j:
                G.add_edge(j, i)
    return G


def member_vars(model, i):
    """員 i に属する状態変数の添字（密度と細胞内）。"""
    y = np.zeros(model.ns)
    model.seed_member(y, i)
    idx = set(np.nonzero(y)[0].tolist())
    if hasattr(model, "_b"):
        from .models.hostaware import NC
        idx |= set(range(model._b(i), model._b(i) + NC))
    return idx


def structurally_zero(model, recv, senders, u):
    """送り手の変数から受け手 recv の変数（とそれが読むプール）への有向路が無ければ True。"""
    members = [recv] + list(senders)
    G = dependency_graph(model, members, u)
    rv = member_vars(model, recv)
    # 受け手の保護量が関数である変数：受け手の変数とその祖先
    anc = set(rv)
    for v in rv:
        anc |= nx.ancestors(G, v)
    sv = set()
    for s in senders:
        sv |= member_vars(model, s)
    return len(anc & sv) == 0
