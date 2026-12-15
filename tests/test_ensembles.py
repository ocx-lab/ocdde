"""Synthetic frames for polymer representatives and mobile cavities."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ocdde.ensembles import cryptic_pockets, protein_ensemble, rna_ensemble
from ocdde.prediction import DDE


@pytest.mark.parametrize(
    "task,seq,site,polymer,spread,atoms",
    [
        (protein_ensemble, "agagas", "CA", "protein", "low", 24),
        (rna_ensemble, "acgacg", "C1'", "rna", "medium_high", 6),
    ],
)
def test_representatives(model, task, seq, site, polymer, spread, atoms):
    model.drop = {1}
    engine = DDE(model=model, num_samples=7, seed=2)
    result = engine.predict(task.__name__, seq=seq, count=2)
    assert model.calls[0][:2] == (seq.upper(), spread)
    assert model.ligands == [None]
    assert result["site"] == site
    assert result["polymer"] == polymer
    assert result["retained"] == 6
    clusters = result["clusters"]
    assert len(clusters) == 2
    assert sum(row["size"] for row in clusters) == 6
    assert sum(row["fraction"] for row in clusters) == pytest.approx(1)
    assert clusters[0]["size"] >= clusters[1]["size"]
    for row in clusters:
        assert 0 <= row["index"] < 6
        assert row["pdb"].count("ATOM") == atoms
        assert site in row["pdb"]
    assert task(engine._draw, seq, count=2, seed=2) == result
    json.dumps(result, allow_nan=False)


def _atom(i, name):
    return SimpleNamespace(chain_id="A", res_id=i, res_name="ALA", atom_name=name, element="C")


_SHELL = np.vstack((np.eye(3), -np.eye(3))) * 5


def _draw(*frames):
    """Reuse one sampler buffer across frames."""
    atoms = tuple(_atom(i, "CA") for i in range(1, 7))
    if len(frames[0]) == 7:
        atoms += (_atom(1, "CB"),)

    def draw(seq, **kwargs):
        assert kwargs["stream"] and kwargs["quality"] == "geometry"
        buffer = np.empty_like(frames[0])
        for xyz in frames:
            buffer[:] = xyz
            yield atoms, buffer, "low"

    return draw


def _pdb_xyz(row):
    return np.array(
        [
            [float(line[i : i + 8]) for i in (30, 38, 46)]
            for line in row["pdb"].splitlines()
            if line.startswith("ATOM")
        ]
    )


def test_rigid_duplicates_merge_and_select_observed_frames():
    rotated = np.roll(_SHELL, 1, axis=1) + 4
    draw = _draw(_SHELL, rotated, rotated * 2)
    clusters = protein_ensemble(draw, "AAAAAA")["clusters"]
    assert [row["size"] for row in clusters] == [2, 1]
    np.testing.assert_allclose(_pdb_xyz(clusters[0]), _SHELL)
    np.testing.assert_allclose(_pdb_xyz(clusters[1]), _SHELL * 2)
    only = protein_ensemble(draw, "AAAAAA", count=1)["clusters"]
    assert only[0]["fraction"] == 1
    np.testing.assert_allclose(_pdb_xyz(only[0]), _SHELL)


def test_cavity_tracks_aligned_heavy_atoms():
    blocked = np.vstack((_SHELL, [0.25, 0, 0]))
    opened = np.vstack((_SHELL, [6.5, 0, 0]))
    draw = _draw(blocked, np.roll(opened, 1, axis=1) + 4, opened)
    result = cryptic_pockets(draw, "AAAAAA")
    assert result["retained"] == 3
    assert len(result["pockets"]) == 1
    site = result["pockets"][0]
    assert site["residues"] == list(range(1, 7))
    assert site["open_fraction"] == pytest.approx(2 / 3)
    assert site["clearance"] == pytest.approx([-1.45, 3.3, 3.3])
    np.testing.assert_allclose(site["center"], 0, atol=1e-10)
    assert site["closed"]["index"] == 0
    assert site["open"]["index"] in (1, 2)
    assert site["delta_volume"] == max(site["volume"]) - site["volume"][0] > 0
    assert len(site["sasa"]) == 3 and min(site["sasa"]) > 0
    np.testing.assert_allclose(_pdb_xyz(site["open"]), opened)
    np.testing.assert_allclose(_pdb_xyz(site["closed"]), blocked)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("xyz", [_SHELL, np.zeros_like(_SHELL)])
def test_no_fabricated_cavities(xyz):
    draw = _draw(xyz, np.roll(xyz, 1, axis=1) + 4)
    assert cryptic_pockets(draw, "AAAAAA")["pockets"] == []


def test_minimum_samples(model):
    model.drop = {1}
    engine = DDE(model=model, num_samples=2)
    assert engine.protein_ensemble("GAGA")["clusters"][0]["fraction"] == 1
    with pytest.raises(ValueError, match="two retained"):
        engine.cryptic_pockets("GAGA")


@pytest.mark.parametrize(
    "task,seq,kwargs",
    [
        (rna_ensemble, "ACGT", {}),
        (protein_ensemble, "ACGU", {}),
        (protein_ensemble, "GA", {}),
        (rna_ensemble, "ACG", {"count": True}),
        (cryptic_pockets, "GAG", {}),
        (cryptic_pockets, "GAGA", {"count": 0}),
    ],
)
def test_validate_before_sampling(model, task, seq, kwargs):
    with pytest.raises(ValueError):
        task(DDE(model=model)._draw, seq, **kwargs)
    assert model.calls == []
