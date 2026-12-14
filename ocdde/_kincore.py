"""Drive the official KinCoRe standalone program on local sampler frames."""

import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ._complex import pdb
from .kinase import STATES, kincore_records

# Reference ligands for the paired kinase screen.
ATP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
ADP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"


class KinCoRe:
    """Use a trusted installation. Never use request fields as command arguments."""

    def __init__(self):
        path = os.getenv("OCDDE_KINCORE") or shutil.which("kinase_state.py")
        if not path:
            raise RuntimeError("Set OCDDE_KINCORE to the official KinCoRe kinase_state.py")
        script = Path(path).expanduser().resolve()
        if script.is_dir():
            script = (script / "kinase_state.py").resolve()
        if not script.is_file() or not (script.parent / "HMMs").is_dir():
            raise RuntimeError("Expected kinase_state.py with the KinCoRe HMMs directory")
        # The standalone tool builds shell commands from its own installation path.
        if not re.fullmatch(r"[a-zA-Z0-9_./+-]+", str(script)):
            raise RuntimeError("Use a KinCoRe installation path without shell characters or spaces")
        if not shutil.which("hmmsearch"):
            raise RuntimeError("KinCoRe requires HMMER hmmsearch on PATH")
        python = shutil.which(os.getenv("OCDDE_KINCORE_PYTHON", sys.executable))
        if not python:
            raise RuntimeError("Check OCDDE_KINCORE_PYTHON")
        self.command = [str(Path(python).absolute()), str(script), "frame.pdb"]

    def labels(self, frames):
        for index, (atoms, xyz, _) in enumerate(frames):
            with TemporaryDirectory(prefix="ocdde-") as directory:
                Path(directory, "frame.pdb").write_text(pdb(atoms, xyz), encoding="ascii")
                proc = subprocess.run(self.command, cwd=directory, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(f"KinCoRe failed on frame {index}: {proc.stderr.strip()[-500:]}")
            rows = [line.split() for line in proc.stdout.splitlines()]
            labels = [row for row in rows if len(row) >= 5 and row[4] == "Labels"]
            if len(labels) != 1 or len(labels[0]) < 19 or labels[0][2] != "A":
                raise ValueError(
                    f"Expected one KinCoRe assignment for chain A on frame {index}. "
                    "Check the kinase domain, HMMs and KinCoRe version."
                )
            yield labels[0], proc.stdout

    def conformations(self, frames):
        counts = Counter()
        for fields, _ in self.labels(frames):
            state = f"{fields[12]}-{fields[13]}"
            if state not in STATES:
                if "None" not in fields[12:14]:
                    raise ValueError(f"Unexpected KinCoRe state {state}")
                state = "unassigned"
            counts[state] += 1
        total = sum(counts.values())
        full = {s: counts[s] for s in (*STATES, "unassigned")}
        return dict(frames=total, counts=full, occupancies={s: n / total for s, n in full.items()})

    def records(self, frames):
        """Annotate only when the current condition and target are consumed."""
        for _, text in self.labels(frames):
            yield from kincore_records(text)
