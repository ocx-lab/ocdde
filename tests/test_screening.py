"""Contact consistency, filtering and panel direction on synthetic complexes."""

import json

import numpy as np
import pytest

import ocdde as dde
from ocdde.__main__ import main
from ocdde.screening import contact_consistency


def test_overlap_atom_identity_empty_and_duplicate_frames():
    a = [[0, 0], [1, 1]]
    b = [[1, 1], [1, 0]]
    result = contact_consistency([a, a + a, b, [], []])
    assert result["score"] == pytest.approx((1 + 2 / 3) / 10)
    assert result["contact_frames"] == 3
    assert result["mean_contacts"] == 6 / 5
    assert contact_consistency([[], []])["score"] == 0
    assert contact_consistency([a, b])["score"] == pytest.approx(1 / 3)
    for invalid in ([], [a], [[[-1, 2]], a], [[[0, 1.5]], b], [[1, 2], a]):
        with pytest.raises(ValueError):
            contact_consistency(invalid)


def test_strict_boundary_parent_only_and_both_directions(model, monkeypatch):
    sample = model.sample

    def shifted(target, **options):
        for i, frame in enumerate(sample(target, **options)):
            xyz = frame.coordinates
            xyz[:] = 100
            xyz[:12] = 0
            xyz[0, 0] = 20
            xyz[1, 0] = -20
            xyz[12] = [20 + (4 if i == 0 else 3.99), 0, 0]
            xyz[13] = [-20, 0, 0]
            xyz[-1] = [0, 0, 0]
            yield frame

    monkeypatch.setattr(model, "sample", shifted)
    engine = dde.DDE(model=model, num_samples=2)
    ligand = "CCO.[Na+]"
    a = engine.contact_screening({"one": "GAG"}, ligand)
    b = engine.hit_screening("GAG", ligand)
    assert a["results"][0] == dict(target="one", **b["results"][0])
    assert b["results"][0]["score"] == 0.5
    assert b["results"][0]["mean_contacts"] == 1.5
    assert model.ligands == [ligand] * 2


def test_panel_validation_ranks_and_filter(model, monkeypatch):
    engine = dde.DDE(model=model, num_samples=4)
    for bad in [[], ["CCO", "OCC"], ["CCO", "*"]]:
        with pytest.raises(ValueError):
            engine.hit_screening("GAG", bad)
    for n in (1, 5, True):
        with pytest.raises(ValueError):
            engine.contact_screening(["GAG"], "CCO", min_valid_frames=n)
    assert not model.calls
    sample = model.sample

    def dropping(target, **options):
        model.drop = set(range({"GAG": 4, "GGA": 3}.get(target[0].sequence, 0)))
        for frame in sample(target, **options):
            frame.coordinates.fill(0)
            yield frame

    monkeypatch.setattr(model, "sample", dropping)
    rows = engine.contact_screening(["GGG", "GAG", "GGA", "AGA"], "CCO")
    assert [r["rank"] for r in rows["results"]] == [1.5, 1.5]
    assert [r["retained"] for r in rows["excluded"]] == [0, 1]
    assert rows["attempted_per_pair"] == 4
    assert not engine.hit_screening("GAG", "CCO")["results"]


def test_seed_order_and_cli(model, monkeypatch, capsys):
    monkeypatch.setenv("OCDDE_CHECKPOINT", "test.pt")
    engine = dde.DDE(model=model, num_samples=3)
    first = engine.hit_screening("GAG", ["CCO", "CCCO"])
    main(
        [
            "predict",
            "hit_screening",
            "--seq",
            "GAG",
            "--ligand",
            "CCCO",
            "--ligand",
            "CCO",
            "--num-samples",
            "3",
        ]
    )
    second = json.loads(capsys.readouterr().out)
    assert {r["smiles"]: r for r in first["results"]} == {r["smiles"]: r for r in second["results"]}
    scores = [r["score"] for r in first["results"]]
    assert np.all(np.diff(scores) <= 0)
    main(
        [
            "predict",
            "contact_screening",
            "--seq",
            "GAG",
            "--seq",
            "GGA",
            "--ligand",
            "CCO",
            "--num-samples",
            "3",
            "--min-valid-frames",
            "3",
        ]
    )
    assert len(json.loads(capsys.readouterr().out)["results"]) == 2
