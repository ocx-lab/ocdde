"""Structure export and selection of complete receptor-ligand samples."""

from tempfile import TemporaryFile

import numpy as np
from rdkit import Chem

from .poses import _sampled_poses
from .sampling import _sites
from .structure import align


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


def complexes(frames, length, ligand, count, seed):
    """Cluster on aligned ligands, keeping full coordinates in temporary storage."""
    with TemporaryFile() as spool:
        offsets = []
        atoms = reference = sites = None

        def record():
            nonlocal atoms, reference, sites
            for topology, xyz, spread in frames:
                if atoms is None:
                    atoms = topology
                    sites = _sites(atoms, "CA", length)
                    reference = xyz[sites]
                offsets.append(spool.tell())
                np.save(spool, xyz, allow_pickle=False)
                yield topology, xyz, spread

        selected = _sampled_poses(record(), length, count, seed)
        structures = []
        for index in selected["indices"]:
            spool.seek(offsets[index])
            xyz = np.load(spool, allow_pickle=False)
            fitted = align(xyz[None, sites], reference, mobile=xyz[None])[0]
            molecule = _placed_ligand(atoms, fitted, ligand)
            structures.append(
                dict(
                    index=int(index),
                    pdb=pdb(atoms, fitted, ligand=molecule),
                    ligand_sdf=Chem.MolToMolBlock(molecule) + "$$$$\n",
                )
            )
    return dict(ligand=ligand, retained=len(offsets), complexes=structures)
