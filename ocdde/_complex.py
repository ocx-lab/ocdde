"""Structure export and selection of complete receptor-ligand samples."""

from tempfile import TemporaryFile

import numpy as np
from rdkit import Chem

from ._geometry import _parse_ligand
from .poses import _sampled_poses
from .sampling import _sites
from .structure import align
from .validity import _SampleChecks


def _placed_ligand(atoms, xyz, smiles):
    """Attach the selected chain B coordinates to the input molecular graph."""
    molecule = Chem.MolFromSmiles(smiles)
    rows = [i for i, atom in enumerate(atoms) if atom.chain_id == "B"]
    if [atoms[i].element.upper() for i in rows] != [
        a.GetSymbol().upper() for a in molecule.GetAtoms()
    ]:
        raise ValueError("Sampler ligand atom order does not match SMILES")
    pose = Chem.Conformer(len(rows))
    pose.Set3D(True)
    for i, row in enumerate(rows):
        pose.SetAtomPosition(i, xyz[row].tolist())
    molecule.AddConformer(pose)
    return molecule


def _connectivity(molecule, serials, lines):
    """Encode formal charges and repeat PDB neighbours according to bond order."""
    graph = Chem.Mol(molecule)
    Chem.Kekulize(graph, clearAromaticFlags=True)
    for atom, serial in zip(graph.GetAtoms(), serials, strict=True):
        charge = atom.GetFormalCharge()
        if charge and abs(charge) <= 9:
            sign = "+" if charge > 0 else "-"
            lines[serial - 1] = lines[serial - 1][:78] + f"{abs(charge)}{sign}"
        neighbors = []
        for bond in atom.GetBonds():
            other = bond.GetOtherAtomIdx(atom.GetIdx())
            neighbors.extend([serials[other]] * int(bond.GetBondTypeAsDouble()))
        for start in range(0, len(neighbors), 4):
            lines.append(
                f"CONECT{serial:5}" + "".join(f"{n:5}" for n in neighbors[start : start + 4])
            )


def pdb(atoms, xyz, *, ligand=None):
    """Write protein A and, for docking, ligand B with its input connectivity."""
    lines, serials = [], []
    for atom, point in zip(atoms, xyz, strict=True):
        if atom.chain_id != "A" and ligand is None:
            continue
        serial = len(lines) + 1
        element = atom.element.upper()
        name = atom.atom_name
        if len(element) == 1 and len(name) < 4:
            name = " " + name
        coords = "".join(f"{v:8.3f}" for v in point)
        if (
            len(name) > 4
            or len(atom.res_name) > 3
            or serial > 99999
            or not 1 <= atom.res_id <= 9999
            or len(coords) != 24
        ):
            raise ValueError("Structure exceeds PDB field widths")
        if atom.chain_id == "B":
            serials.append(serial)
        record = "ATOM" if atom.chain_id == "A" else "HETATM"
        lines.append(
            f"{record:<6}{serial:5} {name:<4} {atom.res_name:>3} {atom.chain_id}"
            f"{atom.res_id:4}    {coords}  1.00  0.00          {element:>2}  "
        )
    if ligand is not None:
        if isinstance(ligand, str):
            ligand = _placed_ligand(atoms, xyz, ligand)
        _connectivity(ligand, serials, lines)
    return "\n".join([*lines, "END", ""])


class _ComplexStore:
    """Retain full poses on disk until the representative indices are known."""

    def __init__(self, spool, length, ligand):
        self.spool = spool
        self.length = length
        self.ligand = ligand
        self.offsets = []
        self.checks = None

    def record(self, frames):
        for atoms, xyz, spread in frames:
            if not self.offsets:
                self.atoms = atoms
                self.sites = _sites(atoms, "CA", self.length)
                self.reference = xyz[self.sites]
            self.offsets.append(self.spool.tell())
            np.save(self.spool, xyz, allow_pickle=False)
            yield atoms, xyz, spread

    def export(self, index, *, validate=False):
        self.spool.seek(self.offsets[index])
        xyz = np.load(self.spool, allow_pickle=False)
        fitted = align(xyz[None, self.sites], self.reference, mobile=xyz[None])[0]
        molecule = _placed_ligand(self.atoms, fitted, self.ligand)
        result = dict(
            index=int(index),
            pdb=pdb(self.atoms, fitted, ligand=molecule),
            ligand_sdf=Chem.MolToMolBlock(molecule) + "$$$$\n",
        )
        if validate:
            if self.checks is None:
                self.checks = _SampleChecks(_parse_ligand(self.ligand), self.atoms, self.length)
            result["validation"], _ = self.checks.frame(xyz)
        return result


def complexes(frames, length, ligand, count, seed, *, validate=False):
    """Cluster on aligned ligands and optionally check each exported complex."""
    if type(validate) is not bool:
        raise ValueError("validate must be a boolean")
    with TemporaryFile() as spool:
        store = _ComplexStore(spool, length, ligand)
        selected = _sampled_poses(store.record(frames), length, count, seed, _parse_ligand(ligand))
        structures = [store.export(i, validate=validate) for i in selected["indices"]]
    return dict(ligand=ligand, retained=len(store.offsets), complexes=structures)
