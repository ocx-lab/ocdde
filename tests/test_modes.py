"""Synthetic receptor-aligned mode grouping and geometry checks."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from ocdde import DDE
from ocdde.__main__ import main
from ocdde.modes import binding_modes, pose_validation
from ocdde.validity import pose_validity


def _draw(offsets):
    atoms = [
        SimpleNamespace(chain_id="A", res_id=i, atom_name="CA", element="C", res_name="GLY")
        for i in range(1, 4)
    ] + [
        SimpleNamespace(chain_id="B", res_id=1, atom_name=e, element=e, res_name="UNL")
        for e in "CO"
    ]
    receptor = np.array([[0, 0, 0], [20, 0, 0], [0, 20, 0]])
    ligand_xyz = np.array([[0, 0, 0], [1.4, 0, 0]])

    def draw(seq, *, ligand, stream, spread, quality):
        assert seq == "GGG" and ligand == "CO" and stream
        assert spread == ("static", "low") and quality == "geometry"
        for i, offset in enumerate(offsets):
            x = np.vstack([receptor, ligand_xyz + offset])
            if i % 2:
                x = x @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) + 9
            yield tuple(atoms), x, spread[i % 2]

    return draw


def test_binding_modes():
    draw = _draw([[0, 3.6, 0], [0, 3.7, 0], [0, 3, 3], [20, 3.5, 0], [0, 0, 30], [0, 2, 0]])
    result = binding_modes(draw, " ggg ", "CO", count=9)
    json.dumps(result, allow_nan=False)
    assert result["retained"] == 6 and result["unassigned"] == 1
    assert result["mode_count"] == 3
    a, b = result["sites"]
    assert a["residues"] == [1] and a["mode_count"] == 2
    assert a["sample_fraction"] == 4 / 6 and a["pass_fraction"] == 0.75
    assert b["residues"] == [2] and b["samples"] == 1
    assert [m["samples"] for m in result["modes"]] == [3, 1, 1]
    assert [m["index"] for m in result["modes"]] == [0, 3, 2]
    expected = {0: [0, 3.6, 0], 3: [20, 3.5, 0], 2: [0, 3, 3]}
    for mode in result["modes"]:
        assert mode["validation"]["valid"]
        molecule = Chem.MolFromMolBlock(mode["ligand_sdf"])
        np.testing.assert_allclose(
            molecule.GetConformer().GetPositions()[0], expected[mode["index"]]
        )
        assert mode["pdb"].count("HETATM") == 2
    short = binding_modes(draw, "GGG", "CO", count=2)
    assert short["modes"] == result["modes"][:2]
    assert short["mode_count"] == 3


def test_no_contact_does_not_create_spurious_site():
    draw = _draw([[0, 0, 30], [0, 0, 40]])
    result = binding_modes(draw, "GGG", "CO")
    assert result["modes"] == result["sites"] == []
    assert result["unassigned"] == 2
    assert pose_validation(draw, "GGG", "CO")["failures"] == {"protein_contact": 2}


def test_streamed_validation_matches_docking(model):
    model.drop.add(0)
    engine = DDE(model=model, num_samples=6)
    checks = engine.pose_validation("GGG", "CCO")
    assert checks["retained"] == 5
    plain = engine.docking("GGG", "CCO", count=2)
    annotated = engine.docking("GGG", "CCO", count=2, validate=True)
    modes = engine.binding_modes("GGG", "CCO")
    assert modes["retained"] == checks["retained"]
    for pose in modes["modes"]:
        assert dict(index=pose["index"], **pose["validation"]) == checks["poses"][pose["index"]]

    for pose in annotated["complexes"]:
        expected = dict(checks["poses"][pose["index"]])
        expected.pop("index")
        assert pose.pop("validation") == expected
    assert plain == annotated
    with pytest.raises(ValueError, match="boolean"):
        engine.docking("GGG", "CCO", count=2, validate=1)


def test_modes_cli(model, capsys):
    flags = ["--seq", "GGG", "--ligand", "CCO", "--num-samples", "4", "--checkpoint", "sample"]
    main(["predict", "binding_modes", *flags, "--count", "1"])
    result = json.loads(capsys.readouterr().out)
    assert result["retained"] == 4 and len(result["modes"]) == 1
    main(["predict", "docking", *flags, "--validate"])
    assert "validation" in json.loads(capsys.readouterr().out)["complexes"][0]
    main(["predict", "pose_validation", *flags])
    assert len(json.loads(capsys.readouterr().out)["poses"]) == 4


@pytest.mark.parametrize("task", [binding_modes, pose_validation])
def test_propagates_coverage_errors(model, task):
    model.drop.update({1, 3})
    draw = DDE(model=model, num_samples=4)._draw
    with pytest.raises(ValueError, match="spreads"):
        task(draw, "GGG", "CO")


def test_offline_validity():
    x = np.array([[0, 0, 0], [1.5, 0, 0]])
    y = [[0, 0, 3.6]]
    result = pose_validity("CC", [x, 2 * x, x + [0, 0, 3.5], x + [0, 0, -1.5]], y, ["C"])
    assert result["passed"] == 1 and result["pass_fraction"] == 0.25
    assert result["failures"] == {"bond_length": 1, "protein_clash": 1, "protein_contact": 1}
    assert result["poses"][0]["min_distance"] == 3.6
    assert result["poses"][0]["min_clearance"] == pytest.approx(3.6 / 3.8)
    # A spectator ion overlaps the receptor. Only the parent is tested.
    assert pose_validity("[Na+].CC", np.vstack([y, x]), y, ["C"])["passed"] == 1
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("smiles", ["F[C@](Cl)(Br)I", "C/C=C/C"])
def test_specified_stereo(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert rdDistGeom.EmbedMolecule(mol, randomSeed=42) == 0
    x = Chem.RemoveHs(mol).GetConformer().GetPositions()
    wrong = x.copy()
    if "@" in smiles:
        wrong[:, 0] *= -1
    else:
        wrong[3] = 2 * x[2] - x[3]
    pose = pose_validity(smiles, [x, wrong], [[0, 0, 4]], ["C"])["poses"]
    assert "stereochemistry" not in pose[0]["failures"]
    assert "stereochemistry" in pose[1]["failures"]


def test_internal_geometry():
    x = [[0, 0, 0], [1.5, 0, 0], [1.5, 1.5, 0], [0, 0, 0]]
    assert "internal_clash" in pose_validity("CCCC", x, [[0, 0, 4]], ["N"])["failures"]
    assert "angle_span" in pose_validity("CCC", [x[0], x[1], x[3]], [[0, 0, 4]], ["N"])["failures"]
    t = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ring = np.stack([np.cos(t), np.sin(t), np.zeros(6)], axis=1) * 1.4
    ring[0, 2] = 1.5
    assert "ring_planarity" in pose_validity("c1ccccc1", ring, [[0, 0, 4]], ["O"])["failures"]


def test_bad_inputs(model):
    engine = DDE(model=model)
    with pytest.raises(ValueError, match="count"):
        binding_modes(engine._draw, "GGG", "CO", count=0)
    with pytest.raises(ValueError, match="three"):
        binding_modes(engine._draw, "GG", "CO")
    with pytest.raises(ValueError, match="SMILES"):
        pose_validation(engine._draw, "GGG", "C O")
    assert not model.calls
    with pytest.raises(ValueError, match="Atom counts"):
        pose_validity("CC", [[1, 2, 3]], [[1, 2, 3]], ["C"])
    with pytest.raises(ValueError, match="protein per pose"):
        pose_validity("C", [[1, 2, 3]], [[[1, 2, 3]], [[1, 2, 3]]], ["C"])
    with pytest.raises(ValueError, match="element"):
        pose_validity("C", [[1, 2, 3]], [[1, 2, 3]], ["H"])


@pytest.mark.parametrize("salt_first", [False, True])
@pytest.mark.parametrize("mobile", [False, True])
def test_counterion_motion_does_not_change_docking(model, monkeypatch, salt_first, mobile):
    from ocdde import analysis, run, sample

    smiles = "[Cl-].C[NH3+]" if salt_first else "C[NH3+].[Cl-]"
    generate = model.sample

    def placements(target, **options):
        for i, frame in enumerate(generate(target, **options)):
            x = 0 if i < 4 else 8
            ion = [0, 1, -16 if mobile and i % 2 == 0 else 16]
            parent = [[x, 3.6, 0], [x + 1.45, 3.6, 0]]
            frame.coordinates[:4] = [0, 0, 0]
            frame.coordinates[4:8] = [8, 0, 0]
            frame.coordinates[8:12] = [0, 12, 0]
            frame.coordinates[12:] = [ion, *parent] if salt_first else [*parent, ion]
            yield frame

    monkeypatch.setattr(model, "sample", placements)
    engine = DDE(model=model, num_samples=6)
    result = engine.docking("GGG", smiles, count=2, validate=True)
    assert [x["index"] for x in result["complexes"]] == [0, 4]
    for x in result["complexes"]:
        assert x["validation"]["valid"]
        assert Chem.MolFromMolBlock(x["ligand_sdf"]).GetNumAtoms() == 3
        assert x["pdb"].count("HETATM") == 3
    assert [x["index"] for x in engine.binding_modes("GGG", smiles, count=2)["modes"]] == [0, 4]
    pool = sample("GGG", model=model, ligand=smiles, num_samples=6)
    selected = analysis.representatives(pool, count=2)
    assert selected["indices"].tolist() == [0, 4]
    assert selected["ligand_xyz"].shape == (2, 2, 3)
    legacy = run(
        "poses",
        sequence="GGG",
        ligand=smiles,
        model=model,
        num_samples=6,
        count=2,
        references=pool.xyz[[0, 4], 12:],
        permutations=[[0, 1, 2]],
    )
    assert legacy["recovery"]["distinct_complete"]
    np.testing.assert_allclose(legacy["ligand_xyz"], selected["ligand_xyz"])
