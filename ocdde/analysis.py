"""Numeric and annotation-based analyses. No model or checkpoint is used."""

from dataclasses import asdict
from inspect import signature

from .affinity import score_affinity
from .dimensions import dimensions, go_effects, idr_shift, pair_distribution, pair_shift, radii
from .gfep import cleft_distances, cleft_shift, relative_shift, stability_shift
from .kinase import kinase_states, kincore_records, reverse_screen
from .landscape import landscape, project
from .pockets import cavity_graph, fit_pocket, pocket_features, pocket_scores, probe_response
from .poses import pose_recovery, pose_rmsd, representatives
from .sampling import validate_seed
from .stability import stability
from .structure import aligned_rmsf, ensemble_shift, invariant_core, rna_rmsf, shift_panel

__all__ = [
    "TASKS",
    "aligned_rmsf",
    "cavity_graph",
    "cleft_distances",
    "cleft_shift",
    "dimensions",
    "ensemble_shift",
    "fit_pocket",
    "go_effects",
    "idr_shift",
    "invariant_core",
    "kinase_states",
    "kincore_records",
    "landscape",
    "pair_distribution",
    "pair_shift",
    "pocket_features",
    "pocket_scores",
    "pose_recovery",
    "pose_rmsd",
    "probe_response",
    "project",
    "radii",
    "relative_shift",
    "representatives",
    "reverse_screen",
    "rna_rmsf",
    "run",
    "score_affinity",
    "shift_panel",
    "stability",
    "stability_shift",
]


def _emd(reference, variant, *, draws=None, seed):
    return dict(emd=ensemble_shift(reference, variant, draws=draws, seed=seed))


def _profiles(ligands, contacts, matched, clearance):
    results = score_affinity(ligands, contacts, matched, clearance)
    return {"results": [asdict(r) for r in results]}


def _features(response, packing, graph, *, classifier=None):
    features = pocket_features(response, packing, graph)
    out = dict(features=features)
    if classifier is not None:
        out["scores"] = pocket_scores(features, **classifier)
    return out


_ANALYSES = {
    "affinity": _profiles,
    "dimensions": dimensions,
    "idr_shift": idr_shift,
    "saxs_shift": pair_shift,
    "rna_rmsf": rna_rmsf,
    "ensemble_shift": _emd,
    "stability": stability_shift,
    "cleft_shift": cleft_shift,
    "pockets": _features,
    "go_effects": go_effects,
    "kinase_states": kinase_states,
    "reverse_screen": reverse_screen,
    "landscape": landscape,
    "poses": pose_recovery,
}


TASKS = {name: fn.__doc__ for name, fn in _ANALYSES.items()}
TASKS.update(
    saxs_shift="Compare normalized pair-distance distributions.",
    affinity="Score precomputed ligand contact profiles.",
    ensemble_shift="Compare matched coordinate ensembles by optimal assignment.",
    pockets="Transform probe features and optionally apply a classifier.",
)


def run(task, *, seed=42, **inputs):
    """Analyse precomputed values without loading or invoking a sampler."""
    if task not in TASKS:
        raise ValueError(f"Unknown analysis {task!r}. Choose from {', '.join(TASKS)}")
    validate_seed(seed)
    handler = _ANALYSES[task]
    if "seed" in signature(handler).parameters:
        inputs["seed"] = seed
    return handler(**inputs)
