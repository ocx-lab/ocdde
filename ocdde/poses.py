"""Ligand pose clustering and recovery against user-provided reference poses."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .sampling import _heavy_rows, _sites, coordinates, positive
from .structure import align


def pose_recovery(rmsd, *, cutoff=2.0):
    """Rows are references and columns are retained candidates. Infinity denotes a miss."""
    distances = np.asarray(rmsd, dtype=float)
    if (
        distances.ndim != 2
        or not distances.size
        or np.isnan(distances).any()
        or distances.min() < 0
        or not np.isfinite(cutoff)
        or cutoff <= 0
    ):
        raise ValueError("Invalid reference-by-candidate RMSD matrix or cutoff")
    hit = distances < cutoff
    rows, cols = linear_sum_assignment(~hit)
    distinct = int(hit[rows, cols].sum())
    return dict(
        minimum_rmsd=[float(v) if np.isfinite(v) else None for v in distances.min(1)],
        hit=hit.any(1),
        any_hit=bool(hit.any()),
        complete=bool(hit.any(1).all()),
        distinct_matches=distinct,
        distinct_complete=distinct == len(hit),
    )


def representatives(ensemble, *, count=1000, seed=42):
    """Return zero-based frame indices and ligand coordinates in the first receptor frame."""
    positive(count, "count")
    ca = ensemble.sites()
    _, xyz = ensemble.heavy("B")
    return _select(align(ca, ca[0], mobile=xyz), count, seed)


def _sampled_poses(frames, length, count, seed):
    """Fit each frame immediately and retain only aligned ligand coordinates."""
    positive(count, "count")
    aligned = []
    for atoms, xyz, _ in frames:
        if not aligned:
            sites = _sites(atoms, "CA", length)
            ligand = _heavy_rows(atoms, "B")
            reference = xyz[sites]
        aligned.append(align(xyz[None, sites], reference, mobile=xyz[None, ligand])[0])
    return _select(np.stack(aligned), count, seed)


def _select(aligned, count, seed):
    selected = np.arange(len(aligned))
    if count < len(aligned):
        from sklearn.cluster import KMeans

        vectors = aligned.reshape(len(aligned), -1) / np.sqrt(aligned.shape[1])
        count = min(count, len(np.unique(vectors, axis=0)))
        cluster = KMeans(n_clusters=count, init="k-means++", n_init=1, random_state=seed).fit(
            vectors
        )
        indices = []
        for k, center in enumerate(cluster.cluster_centers_):
            members = np.flatnonzero(cluster.labels_ == k)
            if len(members):
                indices.append(
                    members[np.argmin(np.linalg.norm(vectors[members] - center, axis=1))]
                )
        selected = np.array(sorted(indices))
        aligned = aligned[selected]
    return dict(indices=selected, ligand_xyz=aligned)


def pose_rmsd(candidates, references, *, permutations=None):
    """Heavy-atom RMSD in an already aligned frame, minimized over allowed permutations."""
    x, y = coordinates(candidates), coordinates(references)
    n = x.shape[1]
    if n != y.shape[1]:
        raise ValueError("Candidate and reference atom counts differ")
    orders = np.arange(n)[None, :] if permutations is None else np.asarray(permutations)
    if (
        orders.ndim != 2
        or not len(orders)
        or orders.shape[1] != n
        or orders.dtype.kind not in "iu"
        or not np.all(np.sort(orders, axis=1) == np.arange(n))
    ):
        raise ValueError("Supply zero-based heavy-atom permutations")
    d = np.full((len(y), len(x)), np.inf)
    for i, ref in enumerate(y):
        for order in orders:
            d[i] = np.minimum(d[i], np.sqrt(np.sum((x[:, order] - ref) ** 2, axis=(1, 2)) / n))
    return d
