"""Heavy-atom contacts and steric clearance from in-memory sampler frames.

Copyright 2026 The OpenComplex Team. Licensed under Apache-2.0.
Adapted to use the input molecular graph and streamed atom records.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from rdkit import Chem, RDConfig, rdBase
from rdkit.Chem import ChemicalFeatures
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class _Ensemble:
    contacts: np.ndarray  # [sample, residue]
    matched: np.ndarray  # [sample]
    clearance: np.ndarray  # [sample]


# Vina heavy-atom radii in angstroms, with the Mantina et al. boron radius.
_RADII = {
    "C": 1.90,
    "N": 1.80,
    "O": 1.70,
    "F": 1.50,
    "P": 2.10,
    "S": 2.00,
    "CL": 1.80,
    "BR": 2.00,
    "I": 2.20,
    "B": 1.92,
    "SI": 2.10,
    "SE": 2.00,
}
_BOTH = {"SER OG", "THR OG1", "TYR OH", "CYS SG", "HIS ND1", "HIS NE2"}
_DONORS = _BOTH | {"ASN ND2", "GLN NE2", "TRP NE1", "LYS NZ", "ARG NE", "ARG NH1", "ARG NH2"}
_ACCEPTORS = _BOTH | {"ASP OD1", "ASP OD2", "GLU OE1", "GLU OE2", "ASN OD1", "GLN OE1", "MET SD"}


def _protein_flags(atom) -> tuple[bool, bool]:
    site = f"{atom.res_name} {atom.atom_name}"
    backbone = atom.atom_name == "N" and (atom.res_name != "PRO" or atom.res_id == 1)
    return backbone or site in _DONORS, atom.atom_name == "O" or site in _ACCEPTORS


@cache
def _features():
    return ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"))


@dataclass(frozen=True)
class _Ligand:
    smiles: str
    parent: str
    elements: tuple[str, ...]
    indices: np.ndarray
    donors: np.ndarray
    acceptors: np.ndarray


def _parse_ligand(smiles: str) -> _Ligand:
    if not isinstance(smiles, str) or not smiles or any(c.isspace() for c in smiles):
        raise ValueError("Supply one nonempty SMILES string per ligand, without names or spaces")
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if (
        mol is None
        or not mol.GetNumHeavyAtoms()
        or any(a.GetAtomicNum() <= 1 for a in mol.GetAtoms())
    ):
        raise ValueError("Invalid ligand SMILES or unsupported hydrogen/wildcard atom")

    # The sampler exports heavy atoms in input order. Keep the full formulation
    # for sampling and use the largest connected component only for scoring.
    fragments = sorted(Chem.GetMolFrags(mol), key=len, reverse=True)
    if len(fragments) > 1 and len(fragments[0]) == len(fragments[1]):
        raise ValueError("Ambiguous ligand mixture. Supply a single parent molecule")
    parent = fragments[0]
    elements = tuple(a.GetSymbol().upper() for a in mol.GetAtoms())
    for i in parent:
        if elements[i] not in _RADII:
            raise ValueError(f"Unsupported ligand element {elements[i]}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    key = Chem.MolFragmentToSmiles(mol, atomsToUse=parent, canonical=True)
    donors = np.array(
        [a.GetAtomicNum() in (7, 8, 16) and a.GetTotalNumHs() > 0 for a in mol.GetAtoms()]
    )
    acceptors = np.zeros(len(elements), dtype=bool)
    for feature in _features().GetFeaturesForMol(mol):
        family = feature.GetFamily()
        if family in ("Donor", "Acceptor"):
            flags = donors if family == "Donor" else acceptors
            flags[list(feature.GetAtomIds())] = True
    indices = np.array(parent)
    return _Ligand(smiles, key, elements, indices, donors[indices], acceptors[indices])


def _contact(gap: np.ndarray) -> np.ndarray:
    return np.exp(-4 * np.maximum(0.0, gap) ** 2)


def _atom_rows(atoms, ligand, length):
    """Check the receptor and parent ligand without allocating pairwise matrices."""
    if {a.chain_id for a in atoms} != {"A", "B"}:
        raise ValueError("Expected protein chain A and ligand chain B")
    protein = [
        i
        for i, a in enumerate(atoms)
        if a.chain_id == "A" and a.atom_name != "OXT" and a.element.upper() not in ("H", "D")
    ]
    residues = np.array([atoms[i].res_id - 1 for i in protein])
    if set(residues) != set(range(length)):
        raise ValueError("Protein residue numbering does not match the input sequence")
    ligand_rows = [i for i, a in enumerate(atoms) if a.chain_id == "B"]
    if tuple(atoms[i].element.upper() for i in ligand_rows) != ligand.elements:
        raise ValueError("Sampler ligand heavy-atom order does not match SMILES")
    return protein, residues, np.array(ligand_rows)[ligand.indices]


class _Geometry:
    """Precompute atom correspondences and permitted contacts once per ligand."""

    def __init__(self, atoms, ligand: _Ligand, length: int):
        self.atoms = tuple(atoms)
        self.protein, self.residues, self.ligand = _atom_rows(atoms, ligand, length)
        protein = [atoms[i] for i in self.protein]
        radii = np.array([_RADII[atoms[i].element.upper()] for i in self.ligand])
        self.radii = radii[:, None] + np.array([_RADII[a.element.upper()] for a in protein])
        donor, acceptor = np.array([_protein_flags(a) for a in protein]).T
        self.polar = ligand.donors | ligand.acceptors
        self.partners = ((ligand.donors[:, None] & acceptor) | (ligand.acceptors[:, None] & donor))[
            self.polar
        ]

    def measure(self, frame, contacts: np.ndarray) -> tuple[float, float]:
        if tuple(frame.atoms) != self.atoms:
            raise ValueError("Sampler atom order changed within an ensemble")
        xyz = np.asarray(frame.coordinates, dtype=np.float64)
        if xyz.shape != (len(self.atoms), 3) or not np.isfinite(xyz).all():
            raise ValueError("Expected finite coordinates with shape (atoms, 3)")
        distance, gap = self.contact_profile(xyz, contacts)
        apolar = _contact(gap.min(axis=1)[~self.polar])
        polar = _contact(np.where(self.partners, gap[self.polar], np.inf).min(axis=1))
        matched = (apolar.sum() + polar.sum()) / len(gap)
        return float(matched), float(np.min(distance / self.radii))

    def contact_profile(self, xyz, contacts):
        """Accumulate the strongest heavy-atom contact at each residue."""
        distance = cdist(xyz[self.ligand], xyz[self.protein])
        gap = distance - self.radii
        np.maximum.at(contacts, self.residues, _contact(gap.min(axis=0)))
        contacts[contacts < 1e-15] = 0
        return distance, gap


def _measure(frames: Iterable, ligand: _Ligand, length: int, n: int) -> _Ensemble:
    contacts = np.zeros((n, length))
    matched = np.empty(n)
    clearance = np.empty(n)
    geometry = None
    count = 0
    for count, frame in enumerate(frames, start=1):
        if count > n:
            raise ValueError("Sampler returned more frames than requested")
        if geometry is None:
            geometry = _Geometry(frame.atoms, ligand, length)
        matched[count - 1], clearance[count - 1] = geometry.measure(frame, contacts[count - 1])
    if count != n:
        raise ValueError(f"Sampler returned {count} frames, expected {n}")
    return _Ensemble(contacts, matched, clearance)
