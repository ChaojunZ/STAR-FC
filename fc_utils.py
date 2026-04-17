from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import networkx as nx
from tqdm import tqdm
from sklearn.decomposition import SparseCoder


# -----------------------------
# Multi-view FC construction
# -----------------------------

def _nan_to_num(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def pc_fc(signal_nt: np.ndarray) -> np.ndarray:
    """Pearson correlation FC.

    signal_nt: (N, T)
    returns: (N, N)
    """
    fc = np.corrcoef(signal_nt)
    return _nan_to_num(fc).astype(np.float32)


def hofc_fc(signal_nt: np.ndarray) -> np.ndarray:
    """High-order FC: corr(corr(X))."""
    first = _nan_to_num(np.corrcoef(signal_nt))
    second = _nan_to_num(np.corrcoef(first))
    return second.astype(np.float32)


def sr_fc(signal_nt: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Sparse representation FC using SparseCoder (LASSO-LARS).

    signal_nt: (N, T) treated as N samples with T features.
    returns: (N, N) coefficient matrix (symmetrized).
    """
    X = signal_nt.astype(np.float32)
    D = signal_nt.astype(np.float32)
    coder = SparseCoder(dictionary=D, transform_algorithm='lasso_lars', transform_alpha=alpha)
    coef = coder.transform(X)  # (N, N)
    coef = _nan_to_num(coef)
    coef = (coef + coef.T) / 2.0
    return coef.astype(np.float32)


def compute_multi_fc(timeseries_tn: np.ndarray) -> np.ndarray:
    """Compute 3-view FC stack for one subject.

    timeseries_tn: (T, N)
    returns: conn (N, N, M=3) in order [PC, HOFC, SR]
    """
    if timeseries_tn.ndim != 2:
        raise ValueError(f"timeseries must be 2D (T,N), got {timeseries_tn.shape}")
    # Convert to (N, T)
    sig = timeseries_tn

    A0 = pc_fc(sig)
    A1 = hofc_fc(sig)
    A2 = sr_fc(sig)

    conn = np.stack([A0, A1, A2], axis=-1)  # (N, N, 3)
    # enforce symmetry (numerical safety)
    conn = 0.5 * (conn + np.transpose(conn, (1, 0, 2)))
    return conn.astype(np.float32)


# -----------------------------
# Graph construction for NE
# -----------------------------

def fc_to_graph(fc_matrix: np.ndarray, top_ratio: float = 0.30) -> nx.Graph:
    """Convert FC matrix to a sparse, connected graph.

    Strategy (kept consistent with your original code):
    1) build complete graph with |w|
    2) add MINIMUM spanning tree to ensure connectivity
    3) add Top-K% strongest edges

    Note: Minimum spanning tree tends to pick weaker edges; we keep it for
    backward-compatibility with your original setup.
    """
    A = np.asarray(fc_matrix)
    N = A.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(N))

    for i in range(N):
        for j in range(i + 1, N):
            G.add_edge(i, j, weight=float(abs(A[i, j])))

    mst_edges = nx.minimum_spanning_edges(G, data=False)
    G_mst = nx.Graph()
    G_mst.add_nodes_from(range(N))
    G_mst.add_edges_from(mst_edges)

    all_edges = [(i, j, float(A[i, j])) for i in range(N) for j in range(i + 1, N)]
    all_edges.sort(key=lambda x: abs(x[2]), reverse=True)
    num_top = int(len(all_edges) * float(top_ratio))
    top_edges = all_edges[:num_top]

    final_G = nx.Graph()
    final_G.add_nodes_from(range(N))
    final_G.add_edges_from(G_mst.edges())
    for i, j, w in top_edges:
        final_G.add_edge(i, j, weight=w)

    return final_G


def _new_generate_beta(lambda2: float) -> list:
    gap = 100
    a = list(np.linspace(0, 5 / lambda2, gap))
    b = list(np.linspace(a[-1], 10 / lambda2, gap))
    return a[0:-1] + b


def vertex_entropy_values(G: nx.Graph, belta=None, perturb_strategy: str = 'default', verbose: bool = False) -> np.ndarray:
    """Compute vertex entropy (VE/NE) for all nodes.

    This mirrors your original VertexEnt but removes prints for clean runs.
    Returns VE shape: (N,)
    """
    A = nx.adjacency_matrix(G, nodelist=sorted(G.nodes())).todense()
    A = np.asarray(A, dtype=np.float64)
    if not np.allclose(A, A.T):
        A = 0.5 * (A + A.T)

    L = np.diag(np.array(A.sum(axis=0)).flatten()) - A
    N = G.number_of_nodes()

    eigValue, eigVector = np.linalg.eigh(L)
    eigValue = np.real(eigValue)
    eigVector = np.real(eigVector)

    if belta is None:
        num_components = nx.number_connected_components(G)
        idx = min(num_components, len(eigValue) - 1)
        lam2 = float(eigValue[idx])
        if lam2 <= 1e-12:
            # degenerate; return zeros
            return np.zeros(N, dtype=np.float32)
        belta = _new_generate_beta(lam2)

    # baseline spectral entropy S(beta)
    S = np.zeros(len(belta), dtype=np.float64)
    for i, b in enumerate(belta):
        t = -b * eigValue
        # stable partition
        t = np.clip(t, -700, 700)
        Z = np.sum(np.exp(t))
        if Z <= 1e-300:
            S[i] = 0.0
            continue
        S[i] = -np.sum(np.exp(t) * (t / np.log(2.0) - np.log2(Z)) / Z)

    # eigenvalue perturbation approximation
    lambda_ral = np.zeros((N, N), dtype=np.float64)

    it_nodes = range(N)
    if verbose:
        it_nodes = tqdm(it_nodes, desc="VE eig perturb", unit="node")

    if perturb_strategy == 'default':
        for v_id in it_nodes:
            neib = list(G.neighbors(v_id))
            kx = G.degree(v_id)
            if kx == 0:
                lambda_ral[v_id] = eigValue
                continue
            A_loc = A[np.ix_(neib, neib)]
            N_loc = kx + np.sum(A_loc) / 2.0
            weight = 2 * N_loc / kx / (kx + 1)
            if abs(weight - 1.0) < 1e-12:
                lambda_ral[v_id] = eigValue
                continue

            neib2 = sorted(neib + [v_id])
            dA = weight - A[np.ix_(neib2, neib2)]
            dA = dA - np.diag([weight] * (kx + 1))
            dL = np.diag(np.array(dA.sum(axis=0)).flatten()) - dA

            for j in range(N):
                t__ = eigVector[neib2, j].T @ dL @ eigVector[neib2, j]
                lambda_ral[v_id, j] = eigValue[j] + (float(t__) if np.isscalar(t__) else float(t__[0, 0]))

    elif perturb_strategy == 'remove':
        for v_id in it_nodes:
            neib = list(G.neighbors(v_id))
            pt_A = A.copy()
            pt_A[v_id, :] = 0
            pt_A[:, v_id] = 0
            dA = pt_A - A
            dA = dA[np.ix_(neib, neib)]
            dL = np.diag(np.array(dA.sum(axis=0)).flatten()) - dA
            for j in range(N):
                lambda_ral[v_id, j] = eigValue[j] + float((eigVector[neib, j].T @ dL @ eigVector[neib, j])[0, 0])
    else:
        raise ValueError(f"Unknown perturb_strategy: {perturb_strategy}")

    # VE search: min over beta
    E = np.zeros((len(belta), N), dtype=np.float64)
    it_nodes2 = range(N)
    if verbose:
        it_nodes2 = tqdm(it_nodes2, desc="VE search", unit="node")

    for x in it_nodes2:
        xl_ = lambda_ral[x, :]
        for i, b in enumerate(belta):
            t = -b * xl_
            t = np.clip(t, -700, 700)
            Z = np.sum(np.exp(t))
            if Z <= 1e-300:
                E[i, x] = -S[i]
                continue
            E[i, x] = -np.sum(np.exp(t) * (t / np.log(2.0) - np.log2(Z)) / Z) - S[i]

    VE = np.min(E, axis=0)
    return VE.astype(np.float32)


def compute_ne_multi(conn_nnm: np.ndarray, top_ratio: float = 0.30, verbose: bool = False) -> np.ndarray:
    """Compute NE per view for one subject.

    conn_nnm: (N, N, M)
    returns: ne (N, M)
    """
    N, N2, M = conn_nnm.shape
    if N != N2:
        raise ValueError("conn must be square in first two dims")
    ne = np.zeros((N, M), dtype=np.float32)
    for k in range(M):
        G = fc_to_graph(conn_nnm[:, :, k], top_ratio=top_ratio)
        ne[:, k] = vertex_entropy_values(G, verbose=verbose)
    return ne


# -----------------------------
# Cache I/O
# -----------------------------

@dataclass
class CacheBundle:
    conn_sym: torch.Tensor   # (B, N, N, M)
    ne_multi: torch.Tensor   # (B, N, M)
    labels: torch.Tensor     # (B,)
    ids: torch.Tensor        # (B,)


def save_cache(cache_dir: str, conn_sym: torch.Tensor, ne_multi: torch.Tensor, labels: torch.Tensor, ids: torch.Tensor) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(conn_sym, os.path.join(cache_dir, 'conn_sym.pt'))
    torch.save(ne_multi, os.path.join(cache_dir, 'ne_multi.pt'))
    torch.save(labels, os.path.join(cache_dir, 'labels.pt'))
    torch.save(ids, os.path.join(cache_dir, 'ids.pt'))


def load_cache(cache_dir: str) -> CacheBundle:
    conn_sym = torch.load(os.path.join(cache_dir, 'conn_sym.pt'), map_location='cpu')
    ne_multi = torch.load(os.path.join(cache_dir, 'ne_multi.pt'), map_location='cpu')
    labels = torch.load(os.path.join(cache_dir, 'labels.pt'), map_location='cpu')
    ids = torch.load(os.path.join(cache_dir, 'ids.pt'), map_location='cpu')
    return CacheBundle(conn_sym=conn_sym, ne_multi=ne_multi, labels=labels, ids=ids)


def cache_exists(cache_dir: str) -> bool:
    return (
        os.path.exists(os.path.join(cache_dir, 'conn_sym.pt'))
        and os.path.exists(os.path.join(cache_dir, 'ne_multi.pt'))
        and os.path.exists(os.path.join(cache_dir, 'labels.pt'))
        and os.path.exists(os.path.join(cache_dir, 'ids.pt'))
    )
