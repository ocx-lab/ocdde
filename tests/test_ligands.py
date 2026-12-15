"""Synthetic geometric checks for ligand-specific prediction and numeric analysis."""

from types import SimpleNamespace

import numpy as np
import pytest

from ocdde import DDE
from ocdde.ligands import (
    fingerprint_similarity,
    gaussian_rms_w2,
    interaction_fingerprint,
    ligand_comparison,
    ligand_response,
)
from ocdde.surface import residue_sasa, site_volume


def _atom(position, name="CA", *, element="C", residue="GLY", chain="A"):
    return SimpleNamespace(
        res_id=position, atom_name=name, element=element, res_name=residue, chain_id=chain
    )


def test_surface_geometry_and_ligand_exclusion():
    atoms = [_atom(1), _atom(1, chain="B")]
    xyz = np.array([[0, 0, 0], [0, 0, 0]])
    area = 4 * np.pi * 3.1**2
    assert residue_sasa(atoms, xyz, 1)[0] == pytest.approx(area)
    assert site_volume(atoms, xyz, [0, 0, 0], radius=1) == 0
    assert site_volume(atoms, xyz, [5, 0, 0], radius=1) == 7
    # Equal spheres separated by one radius each lose a quarter of their area.
    nearby = [_atom(1), _atom(2)]
    surface = residue_sasa(nearby, [[0, 0, 0], [0, 3.1, 0]], 2)
    np.testing.assert_allclose(surface, 0.75 * area, rtol=0.04)
    with pytest.raises(ValueError, match="residue numbering"):
        residue_sasa(nearby, xyz, 3)


def test_fingerprint_types_frequencies_and_parent_only():
    atoms = (
        _atom(1, "N", element="N"),
        _atom(2, "O", element="O"),
        _atom(3),
        _atom(3, "C"),
        _atom(4),
        _atom(1, chain="B"),
        _atom(1, "O1", element="O", chain="B"),
        _atom(1, "NA", element="NA", chain="B"),
    )

    def draw(seq, **opts):
        assert seq == "GGGG" and opts["stream"] and opts["ligand"] == "CO.[Na+]"
        xyz = np.array(
            [
                [0, 3, 0],
                [0, -3, 0],
                [5, 1, 0],
                [5, -1, 0],
                [10, 0, 0],
                [1.4, 0, 0],
                [0, 0, 0],
                [10, 0, 1],
            ]
        )
        yield atoms, xyz, "low"
        xyz[-3:-1] += 30
        yield atoms, xyz, "low"

    fp = interaction_fingerprint(draw, " gggg ", "CO.[Na+]")
    by_type = dict(zip(fp["types"], fp["frequencies"].T, strict=True))
    assert fp["retained"] == 2
    np.testing.assert_array_equal(by_type["contact"], [0.5, 0.5, 0.5, 0])
    np.testing.assert_array_equal(by_type["protein_donor"], [0.5, 0, 0, 0])
    np.testing.assert_array_equal(by_type["protein_acceptor"], [0, 0.5, 0, 0])
    np.testing.assert_array_equal(by_type["carbon_contact"], [0, 0, 0.5, 0])


def test_formal_charge_geometry():
    atoms = (_atom(1, "NZ", element="N", residue="LYS"), _atom(1, "CL", element="CL", chain="B"))

    def draw(seq, **opts):
        yield atoms, np.array([[0, 0, 0], [3.1, 0, 0]]), "low"

    fp = interaction_fingerprint(draw, "K", "[Cl-]")
    assert fp["frequencies"][0, fp["types"].index("opposite_charge")] == 1


def _synthetic_draw(*, shift=False, distant=False):
    def draw(seq, **opts):
        ligand = opts["ligand"]
        assert opts["stream"] and opts["self_cond_iters"] == 2
        atoms = [_atom(i + 1) for i in range(4)]
        if ligand:
            atoms.append(_atom(1, element=ligand, chain="B"))
        rotation = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
        for i in range(3):
            xyz = np.array([[0.0, 0, 0], [5.5, 0, 0], [0, 5, 0], [0, 0, 8]])
            if ligand:
                if shift:
                    xyz[-1, 2] -= 2 + i
                xyz = np.vstack((xyz, [2.5, 1, 1] if not distant else [50, 50, 50]))
            if not ligand or i == 1:
                xyz = xyz @ rotation + 10
            yield atoms, xyz, "low"

    return draw


def test_response_removes_global_motion_and_ligand_occlusion():
    result = ligand_response(_synthetic_draw(), "GGGG", "C")
    np.testing.assert_array_equal(result["pocket_positions"], [1, 2])
    for key in ("delta_rmsf", "delta_sasa", "displacement", "delta_pocket_volume"):
        np.testing.assert_allclose(result[key], 0, atol=1e-9)
    assert result["holo"]["pocket_volume"] > 0


def test_response_displacement_and_holo_minus_apo():
    result = ligand_response(_synthetic_draw(shift=True), "GGGG", "C")
    assert result["positions_by_displacement"][0] == 4
    assert result["delta_rmsf"][3] > 0.2
    assert result["delta_sasa"][3] < 0
    np.testing.assert_allclose(result["delta_sasa"], result["holo"]["sasa"] - result["apo"]["sasa"])
    assert result["delta_pocket_volume"] < 0


def test_no_contact_preserves_global_changes_without_inventing_a_site():
    draw = _synthetic_draw(distant=True)
    response = ligand_response(draw, "GGGG", "C")
    assert len(response["pocket_positions"]) == 0
    for key in ("delta_pocket_volume", "delta_pocket_sasa", "delta_pocket_rmsf"):
        assert response[key] is None
    pair = ligand_comparison(draw, "GGGG", ["C", "N"])["pairs"][0]
    assert pair["pocket_ca_w2"] is None and pair["fingerprint_similarity"] is None


def test_comparison_order_and_retention(model):
    model.drop = {0}
    draw = DDE(model=model, num_samples=4)._draw
    result = ligand_comparison(draw, "GGGG", ["CO", "CC"])
    assert [r["smiles"] for r in result["results"]] == ["CO", "CC"]
    assert [r["retained"] for r in result["results"]] == [3, 3]
    assert len(model.calls) == 2
    pair = result["pairs"][0]
    reverse = ligand_comparison(draw, "GGGG", ["CC", "CO"])["pairs"][0]
    for key in ("pocket_ca_w2", "fingerprint_similarity"):
        assert pair[key] > 0
        assert pair[key] == pytest.approx(reverse[key])
    fp = interaction_fingerprint(draw, "GGGG", "CO")
    np.testing.assert_array_equal(result["results"][0]["frequencies"], fp["frequencies"])
    model.drop = {0, 1, 2}
    with pytest.raises(ValueError, match="two retained"):
        ligand_response(draw, "GGGG", "CO")


def test_early_validation(model):
    draw = DDE(model=model, num_samples=4)._draw
    with pytest.raises(ValueError, match="three residues"):
        ligand_response(draw, "GG", "CO")
    with pytest.raises(ValueError, match="distinct parent"):
        ligand_comparison(draw, "GGG", ["CO", "OC"])
    with pytest.raises(ValueError, match="two distinct"):
        ligand_comparison(draw, "GGG", "CO")
    assert not model.calls


def test_frequency_cosine():
    assert fingerprint_similarity([[0.5, 0.5]], [[0, 1]]) == pytest.approx(1 / np.sqrt(2))
    assert fingerprint_similarity([0], [1]) is None
    for invalid in ([-1, 0], [[1, 1]], [np.nan, 0], [2, 1]):
        with pytest.raises(ValueError):
            fingerprint_similarity([1, 0], invalid)


def test_gaussian_distance_stable_and_rank_deficient():
    x = np.zeros((2, 3))
    y = np.array([[1, 0, 0], [0, 0, 0]])
    a = np.array([np.diag([4, 0, 1]), np.zeros((3, 3))])
    b = np.array([np.diag([9, 1, 0]), np.zeros((3, 3))])
    assert gaussian_rms_w2(x, a, x, a) == 0.0
    assert gaussian_rms_w2(x, a, y, b) == pytest.approx(np.sqrt(2))
    # Two orthogonal rank-one covariances.
    p = np.array([[1, 1, 0]])
    q = np.array([[1, -1, 0]])
    assert gaussian_rms_w2(x[:1], (p.T @ p)[None], x[:1], (q.T @ q)[None]) == pytest.approx(2)
    with pytest.raises(ValueError, match="positive semidefinite"):
        gaussian_rms_w2(x, a, y, -b)
    with pytest.raises(ValueError, match="matched"):
        gaussian_rms_w2(x, a, y[:1], b)


def test_public_ligand_predictions_use_matched_settings(model):
    engine = DDE(model=model, num_samples=3)
    ligand = "CCO"
    result = engine.predict("ligand_response", seq="GGGG", ligand=ligand)
    assert model.ligands == [ligand, None]
    assert result["holo"]["retained"] == result["apo"]["retained"] == 3
    fp = engine.interaction_fingerprint("GGGG", ligand)
    comparison = engine.ligand_comparison("GGGG", [ligand, "CCN"])
    np.testing.assert_array_equal(result["contact_frequency"], fp["frequencies"][:, 0])
    np.testing.assert_array_equal(comparison["results"][0]["frequencies"], fp["frequencies"])
    for _, spread, _, options in model.calls:
        assert spread == "low" and options.self_cond_iters == 2
    model.calls.clear()
    with pytest.raises(ValueError):
        DDE(model=model, num_samples=1).ligand_response("GGGG", ligand)
    assert not model.calls


def _two_sites(order):
    """Two side chains change each pocket's accessible volume in opposite directions."""
    atoms = [_atom(i + 1) for i in range(6)] + [_atom(1, "CB"), _atom(3, "CB")]
    ca = [[-10, 2, 0], [-10, -2, 0], [10, 2, 0], [10, -2, 0], [1, 0, 8], [1, 0, -8]]

    def draw(seq, **opts):
        for x in order:
            if opts["ligand"]:
                xyz = np.array([*ca, [-10, 3.5, 0], [10, 2, -1.5], [x, 0, 3.5]], float)
                yield atoms + [_atom(1, "C", chain="B")], xyz, 30
            else:
                yield atoms, np.array([*ca, [-10, 2, -1.5], [10, 3.5, 0]], float), 30

    return ligand_response(draw, "AGAGGG", "C")


def test_two_sites_tied_are_separate_and_order_invariant():
    first = _two_sites([-10, -10, 10, 10])
    second = _two_sites([10, -10, 10, -10])
    for result in (first, second):
        assert result["primary_site"] is None and result["unassigned"] == 0
        assert result["pocket_positions"].size == 0
        assert result["apo"]["pocket_volume"] is result["holo"]["pocket_volume"] is None
        for key in ("delta_pocket_volume", "delta_pocket_sasa", "delta_pocket_rmsf"):
            assert result[key] is None
        assert [s["pocket_positions"].tolist() for s in result["sites"]] == [[1, 2], [3, 4]]
        assert [s["sample_fraction"] for s in result["sites"]] == [0.5, 0.5]
        assert [s["delta_pocket_volume"] for s in result["sites"]] == [-18, 18]
        for s in result["sites"]:
            ids = s["pocket_positions"] - 1
            assert s["delta_pocket_sasa"] == pytest.approx(result["delta_sasa"][ids].sum())
            assert s["delta_pocket_rmsf"] == pytest.approx(0)


def test_primary_site_requires_majority_of_all_retained_frames():
    out = _two_sites([10, -10, 10, -10, 10])
    site = out["sites"][0]
    assert out["primary_site"] == site["site"] == 1
    assert site["samples"] == 3 and site["sample_fraction"] == 0.6
    assert out["pocket_positions"].tolist() == [3, 4]
    assert out["delta_pocket_volume"] == site["delta_pocket_volume"] == 18
    assert out["delta_pocket_sasa"] == site["delta_pocket_sasa"]
    assert out["delta_pocket_rmsf"] == site["delta_pocket_rmsf"]
    out = _two_sites([-10, -10, 10, 100])
    assert len(out["sites"]) == 1
    assert out["unassigned"] == 2 and out["primary_site"] is None
    assert out["delta_pocket_volume"] is None
