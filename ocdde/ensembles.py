"""Representative structures from ligand-free protein and RNA samples."""

from contextlib import contextmanager
from tempfile import TemporaryFile

import numpy as np

from ._complex import pdb
from .cryptic import _pockets
from .sampling import _sites, normalize_sequence, positive, validate_seed
from .structure import align


@contextmanager
def _aligned(frames, length, site):
    """Store aligned structures on disk and read back one frame at a time."""
    with TemporaryFile() as spool:
        offsets = []
        for atoms, xyz, _ in frames:
            if not offsets:
                rows = np.asarray(_sites(atoms, site, length))
                reference = xyz[rows]
            fitted = align(xyz[None, rows], reference, mobile=xyz[None])[0]
            offsets.append(spool.tell())
            np.save(spool, fitted, allow_pickle=False)
        if not offsets:
            raise ValueError("No retained frames")

        def read(index):
            spool.seek(offsets[index])
            return np.load(spool, allow_pickle=False)

        yield atoms, rows, len(offsets), read


def _clusters(sites, count, seed):
    vectors = sites.reshape(len(sites), -1)
    if count == 1:
        labels = np.zeros(len(sites), dtype=int)
    else:
        # Stop indexing distinct coordinate sets as soon as clustering is required.
        distinct = {}
        labels = np.empty(len(sites), dtype=int)
        for index, row in enumerate(vectors):
            key = (row + 0.0).tobytes()  # Canonicalize signed zeros.
            labels[index] = distinct.setdefault(key, len(distinct))
            if len(distinct) > count:
                from sklearn.cluster import KMeans

                model = KMeans(n_clusters=count, n_init=1, random_state=seed, copy_x=False)
                labels = model.fit_predict(vectors)
                break
    clusters = []
    ordered = np.argsort(labels, kind="stable")
    for members in np.split(ordered, np.flatnonzero(np.diff(labels[ordered])) + 1):
        selected = vectors[members]
        selected -= selected.mean(axis=0)
        d2 = np.einsum("ij,ij->i", selected, selected)
        index = int(members[d2.argmin()])
        clusters.append(dict(index=index, size=len(members), fraction=len(members) / len(sites)))
    return sorted(clusters, key=lambda item: (-item["size"], item["index"]))


def _ensemble(draw, seq, count, seed, *, rna):
    seq = normalize_sequence(seq, rna=rna)
    positive(count, "count")
    validate_seed(seed)
    if len(seq) < 3:
        raise ValueError("Need at least three residues for alignment")
    site = "C1'" if rna else "CA"
    spread = "medium_high" if rna else "low"
    frames = draw(seq, rna=rna, stream=True, spread=spread, quality="geometry")
    with _aligned(frames, len(seq), site) as (atoms, rows, n, read):
        sites = np.empty((n, len(rows), 3))
        for index in range(n):
            # Ignore alignment roundoff at the precision of the exported PDB files.
            sites[index] = read(index)[rows].round(3)
        clusters = _clusters(sites, count, seed)
        for item in clusters:
            item["pdb"] = pdb(atoms, read(item["index"]))
    return dict(polymer="rna" if rna else "protein", site=site, retained=n, clusters=clusters)


def protein_ensemble(draw, seq, *, count=5, seed=0):
    """Cluster protein samples on aligned Cα sites and return observed representatives."""
    return _ensemble(draw, seq, count, seed, rna=False)


def rna_ensemble(draw, seq, *, count=5, seed=0):
    """Cluster RNA samples on aligned C1′ sites and return observed representatives."""
    return _ensemble(draw, seq, count, seed, rna=True)


def cryptic_pockets(draw, seq, *, count=5):
    """Find candidate cavities that open and close in ligand-free protein samples."""
    seq = normalize_sequence(seq)
    positive(count, "count")
    if len(seq) < 4:
        raise ValueError("Need at least four residues to define a cavity")
    frames = draw(seq, stream=True, spread="low", quality="geometry")
    with _aligned(frames, len(seq), "CA") as (atoms, rows, n, read):
        if n < 2:
            raise ValueError("Need at least two retained frames to detect cavity changes")
        return _pockets(atoms, rows, n, read, count)
