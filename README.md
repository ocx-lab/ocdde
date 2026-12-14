# OCDDE

Predict relative responses from a sequence, ligand SMILES or a set of variants.
OCDDE uses OpenComplex locally to sample structures, applies the filters for
each task and computes the requested readout. Use `ocdde.analysis` to work
directly with existing coordinates, features or annotations.

## Quick start

Use Python 3.10 or newer. Install Git and PyTorch 2.10 or newer for your
device, then run the following from the repository root. Set the path to
your local weights once per session.

```sh
python -m pip install '.[sampler]'
export OCDDE_CHECKPOINT="$PWD/oc2_params.pt"
ocdde --list
ocdde predict affinity --seq GAG --ligand CCO --ligand CCCO --device cpu --num-samples 2
```

The short examples use synthetic inputs to check the interface. Two draws
are insufficient for a reliable ranking. Check sensitivity to the sample
count and seed before interpreting results.

```python
import ocdde as dde

engine = dde.DDE(device="cpu", num_samples=6)
series = engine.affinity("GAG", ["CCO", "CCCO"])
for row in series["results"]:
    print(row["rank"], row["smiles"], row["relative_score"])

size = engine.dimensions("GAGGAG")
variants = engine.stability("GAGGAG", ["A2G", "GAGAG"])
poses = engine.docking("GAGGAG", "CCO")
```

The first prediction loads the model. Subsequent calls on the same engine
reuse it. You can also pass `DDE(checkpoint="...")` or `DDE(model=model)`.
For a single call, use `dde.predict("dimensions", seq="GAGGAG", device="cpu")`.
The sampler extra includes scikit-learn for clustering and installs the
[tested OpenComplex2 dev revision](https://github.com/ocx-lab/OpenComplex2/tree/8a02bded6c9d77f49813acc5f86f8ea385a02ca0).
The adapter uses `import opencomplex as ocsampler` and supports the
`opencomplex2` name of that revision. The package ships code only.

## Predictions

Each name is both an engine method and an `ocdde predict` task. The
[prediction reference](docs/predictions.md) explains sampling, field names,
interpretation and optional settings.

| Method | Required input | Main output |
| --- | --- | --- |
| `affinity` | `seq`, `ligands` or `ligand` | Within-series potency ranks, geometry for a single ligand |
| `stability` | `seq`, `variants` | Relative native-contact stability scores and ranks |
| `binding_response` | `seq`, `variants`, `ligand` | Reference pocket support, cleft occupancy changes and ranks |
| `target_screening` | `sequences`, `ligand` | Kinase ranking and valid frame counts by condition |
| `docking` | `seq`, `ligand` | Representative complexes in PDB and matching ligands in SDF |
| `pockets` | `seq` | Residue contact scores and probe-induced changes |
| `dimensions` | `seq` | Disordered-chain radius of gyration and P(r) |
| `conformational_response` | `seq_a`, `seq_b` | Folded-chain ΔRg, ΔP(r) and structural displacement |
| `flexibility` | `seq` | Protein or RNA fluctuations by residue |
| `kinase_conformation` | `seq` | KinCoRe state frequencies |

**Interpretation.** Ranking scores are dimensionless. A single ligand yields
geometry alone. Absolute Kd, IC50 and binding free energy require separate
calibration. Automatic cleft selection and mean probe contacts are exploratory
structural readouts. The two kinase tasks require a local installation of
[KinCoRe and HMMER](docs/predictions.md#kinase-setup).

### Command line

Repeat `--variant` for each variant, `--ligand` for a ligand series or
`--seq` for multiple sequences. You can also pass a JSON file or pipe a
JSON object to standard input. The command writes JSON to standard output.

```sh
ocdde predict stability --seq GAGGAG --variant A2G --variant GAGAG
ocdde predict conformational_response --seq GAGGAG --seq GAGAG
printf '%s\n' '{"seq":"GAGGAG","ligand":"CCO","count":2}' | ocdde predict docking -
```

## Analysis without a sampler

For precomputed inputs, install `python -m pip install '.[analysis]'`.
Use `ocdde analysis --list` to see the 14 offline analyses. They cover
reference recovery, landscape comparisons, ontology statistics, classifier
features and other numerical readouts. No model or checkpoint is needed.

```python
from ocdde import analysis

matches = analysis.pose_recovery([[0.5, 4.0], [3.2, 1.2]])
print(matches["distinct_matches"])
```

```sh
printf '%s\n' '{"rmsd":[[0.5,4.0],[3.2,1.2]]}' | ocdde analysis poses -
```

See the [analysis and compatibility reference](docs/tasks.md) for array shapes
and JSON fields. Earlier `dde.run`, `ocdde run`, `dde.predict_affinity` and
`ocdde --sequence ... --ligand ...` calls are still available. The public
prediction catalogue is now `dde.TASKS`. Use `dde.analysis.TASKS` for offline
inputs.

## Affinity scoring

Use one linear protein with standard one-letter amino acid codes. Each ligand
must have a distinct parent molecule. Give an explicit stereoisomer when known.
For salts, the sampler sees the full SMILES and scoring uses the largest
connected heavy-atom fragment. A tie for largest fragment raises an error.
Supported parent elements are B, C, N, O, F, Si, P, S, Cl, Se, Br and I.

1. Sample each complex with the same number of frames and the `low` spread.
   The random stream for each ligand depends on the seed and its canonical
   parent SMILES. Process one frame at a time and retain only observables.
2. Pool all ligands equally, including the one being scored. For each pose,
   measure contact with the shared pocket, chemically matched ligand contact
   and steric clearance. The shared pocket weights each residue by its mean
   contact across the pool.
3. Set one bit per measure when its value strictly exceeds the pooled
   two-thirds quantile. This gives eight states. Smooth the ligand and mean
   reference occupancies with the same Hamming-distance kernel, using unit
   decay and a mixing weight of 1/8.
4. Average `P_ligand / P_reference - 1` after smoothing over states 011,
   101, 110 and 111. Each meets at least two criteria. The four weights are
   fixed and equal.

Scoring uses the sampler's unrounded coordinates and heavy-atom order.
RDKit assigns atom types from the supplied molecular graph.

## Test

The offline tests use synthetic inputs and require no checkpoint or sampler.

```sh
python -m pip install '.[test]'
python -m pytest -q
```

## License

[Apache-2.0](LICENSE). Copyright 2026 The OpenComplex Team.
