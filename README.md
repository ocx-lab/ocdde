# OCDDE

**Technical report** · [OCDDE: An Open Harness for Preclinical Drug Discovery (Zenodo)](https://doi.org/10.5281/zenodo.25534015)

**OCDDE (DDE)** is a task harness for the
[OpenComplex2 (OC2)](https://github.com/ocx-lab/OpenComplex2) foundation model.
Give DDE a sequence, ligand SMILES or a set of variants. DDE prepares the
conditions for each task, requests structural samples from OC2, filters the
samples and computes the requested scores or rankings. Both run locally.

Use `ocdde.analysis` to work directly with existing coordinates, features or
annotations without loading OC2 or its weights.

For CPU or CUDA inference, follow the quick start below. For NPU inference
with FlagOS, use [ocdde_npu](https://github.com/ocx-lab/ocdde_npu).
Both repositories install the `ocdde` package, so use separate Python
environments if you need both.

## Quick start

### Install the release pair

[OCDDE v0.1.0](https://github.com/ocx-lab/ocdde/releases/tag/v0.1.0) uses
[OpenComplex2 v2.5.0](https://github.com/ocx-lab/OpenComplex2/releases/tag/v2.5.0)
for predictions. Use Git and a fresh Python 3.10+ environment with
[PyTorch](https://pytorch.org/get-started/locally/) 2.6+ (2.10 recommended).
For [offline analysis](#analysis-without-a-sampler), skip the sampler and weights.

```sh
python -m pip install \
  'opencomplex2[ligands] @ git+https://github.com/ocx-lab/OpenComplex2.git@v2.5.0' \
  'ocdde[sampler] @ git+https://github.com/ocx-lab/ocdde.git@v0.1.0'
ocdde --list
```

### Download the weights

If you already have the OpenComplex2 v2.5 checkpoint, reuse it by setting
`OC2_CHECKPOINT` to its absolute path and skip the download.

Sign in to [`ocxlabs/OpenComplex2`](https://huggingface.co/ocxlabs/OpenComplex2)
in a browser and accept the access conditions. Approval is automatic. Download
`oc2_params.pt` from **Files and versions** into the current directory, or run
the following commands with a read token from the same account.

```sh
python -m pip install -U huggingface_hub
hf auth login
hf download ocxlabs/OpenComplex2 oc2_params.pt --revision f2da44a0d68508f808a2ff93343a5b39c95e4597 --local-dir .
```

If you get HTTP 401, check that `hf auth whoami` shows the account that accepted
the conditions and that its token can read this gated model.
Run `sha256sum oc2_params.pt` (Linux) or `shasum -a 256 oc2_params.pt` (macOS).
The expected SHA-256 is
`6ab328216647e38d1370e3d73d7997d3f481657de6a3220a5f9388a1a1f087a3`.

From the directory containing the checkpoint, set the path once per shell session.

```sh
export OC2_CHECKPOINT="$PWD/oc2_params.pt"
```

DDE passes an explicit checkpoint or `OCDDE_CHECKPOINT` to OC2. Otherwise
OC2 checks `OC2_CHECKPOINT` and then `oc2_params.pt` in its package.
Passing a loaded model skips checkpoint lookup.

### Run a prediction

```sh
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
poses = engine.docking("GAGGAG", "CCO", validate=True)
targets = engine.contact_screening({"first": "GAGGAG", "second": "GAGAG"}, "CCO")
hits = engine.hit_screening("GAGGAG", ["CCO", "CCCO"])
modes = engine.binding_modes("GAGGAG", "CCO")
checks = engine.pose_validation("GAGGAG", "CCO")
shift = engine.ligand_response("GAGGAG", "CCO")
```

The first prediction loads the model. Subsequent calls on the same engine
reuse it. You can also pass `DDE(checkpoint="...")` or `DDE(model=model)`.
If you already use OC2, pass the loaded foundation model directly to the harness.

```python
import opencomplex2 as ocsampler
from ocdde import DDE

model = ocsampler.load_model("oc2_params.pt", device="cpu", compile=False)
engine = DDE(model=model, num_samples=6)
report = engine.predict("affinity", seq="GAG", ligands=["CCO", "CCCO"], include_metadata=True)
```

An injected model must expose `sp_size=1`. Its default sampling call
accepts `target`, `num_samples`, `seed` and `spread`. Tasks that adjust self-conditioning
also require support for the `options` keyword.
If you wrap the sampler, forward each prediction's original index, seed,
spread, grid size and `sampling_options` to preserve its
[replay settings](docs/ensembles.md#replaying-a-representative).
For a single call, use `dde.predict("dimensions", seq="GAGGAG", device="cpu")`.
The adapter imports `opencomplex2` as `ocsampler`. Every frame must report
its spread. Keep the exact
source revisions or wheel digests of both packages for replay.

Use the [execution settings](docs/predictions.md#execution-settings) to limit
attention memory without writing a sampler wrapper. To include package
fingerprints and per-request settings, use `engine.predict(..., include_metadata=True)`
or `ocdde predict ... --include-metadata`. Use each request's
[condition and input index](docs/predictions.md#run-metadata) to match it to
the original panel. Direct task methods keep their usual return fields.

Sequences work on their own. To supply a local alignment, pass
`engine.protein_ensemble("GAGGAG", a3m="query.a3m")` or add `--a3m query.a3m`
to a single-sequence prediction. See [alignment inputs](docs/predictions.md#optional-alignments)
for panels. Exported representatives include the original sample seed, index,
spread schedule and coordinate transform for [replay](docs/ensembles.md#replaying-a-representative).
The package ships code only.

## Predictions

Each of the 20 names is both an engine method and an `ocdde predict` task. The
[prediction reference](docs/predictions.md) explains sampling, field names,
interpretation and optional settings.

| Method | Required input | Main output |
| --- | --- | --- |
| [`protein_ensemble`](docs/ensembles.md) | `seq` | Protein clusters, sample fractions and representative PDBs |
| [`rna_ensemble`](docs/ensembles.md) | `seq` | RNA clusters, sample fractions and representative PDBs |
| `flexibility` | `seq` | Protein or RNA fluctuations by residue |
| `kinase_conformation` | `seq` | KinCoRe state frequencies |
| `dimensions` | `seq` | Disordered-chain radius of gyration and P(r) |
| `pockets` | `seq` | Residue contact scores and probe-induced changes |
| [`cryptic_pockets`](docs/ensembles.md#cryptic_pockets) | `seq` | Candidate cavities, open and closed structures, area and volume |
| [`contact_screening`](docs/predictions.md#contact-consistency) | `sequences`, `ligand` | General protein ranking by contact consistency |
| `target_screening` | `sequences`, `ligand` | Kinase ranking and valid frame counts by condition |
| [`hit_screening`](docs/predictions.md#contact-consistency) | `seq`, `ligands` | Exploratory ligand ranking by contact consistency |
| [`docking`](docs/modes.md) | `seq`, `ligand` | Representative PDB and SDF pairs, optional checks |
| [`binding_modes`](docs/modes.md) | `seq`, `ligand` | Sites, mode fractions, contacts and representative complexes |
| [`pose_validation`](docs/modes.md) | `seq`, `ligand` | Per-pose geometry checks and failure counts |
| [`interaction_fingerprint`](docs/ligands.md) | `seq`, `ligand` | Interaction frequencies by residue and type |
| `affinity` | `seq`, `ligands` or `ligand` | Within-series potency ranks, geometry for a single ligand by default |
| `stability` | `seq`, `variants` | Relative native-contact stability scores and ranks |
| `binding_response` | `seq`, `variants`, `ligand` | Reference pocket support, cleft occupancy changes and ranks |
| [`ligand_response`](docs/ligands.md#ligand_response) | `seq`, `ligand` | Bound minus free fluctuations, exposure, pocket volume and displacement |
| [`ligand_comparison`](docs/ligands.md#ligand_comparison) | `seq`, `ligands` | Pairwise fingerprint similarities and shared pocket distances |
| `conformational_response` | `seq_a`, `seq_b` | Folded-chain ΔRg, ΔP(r) and structural displacement |

**Interpretation.** Default ranking scores are dimensionless. Contact
consistency measures how often poses agree. A repeatable pose can still be
incorrect. Absolute Kd, IC50 and binding free energy require separate
calibration. Cavity detection, automatic cleft selection and probe contacts
are exploratory. The two kinase tasks require a local installation of
[KinCoRe and HMMER](docs/predictions.md#kinase-setup).
The [optional trained readouts](docs/predictions.md#optional-trained-readouts)
require separate parameters. All default methods work without these add-ons.

### Command line

Repeat `--variant` for each variant, `--ligand` for a ligand series or
`--seq` for multiple sequences. You can also pass a JSON file or pipe a
JSON object to standard input. The command writes JSON to standard output.

```sh
ocdde predict stability --seq GAGGAG --variant A2G --variant GAGAG
ocdde predict conformational_response --seq GAGGAG --seq GAGAG
ocdde predict contact_screening --seq GAGGAG --seq GAGAG --ligand CCO
ocdde predict hit_screening --seq GAGGAG --ligand CCO --ligand CCCO
ocdde predict docking --seq GAGGAG --ligand CCO --count 2 --validate
printf '%s\n' '{"seq":"GAGGAG","ligand":"CCO","count":2}' | ocdde predict docking -
```

## Analysis without a sampler

For precomputed inputs, install OCDDE alone with Git and Python 3.10+.

```sh
python -m pip install 'ocdde @ git+https://github.com/ocx-lab/ocdde.git@v0.1.0'
```

Use `ocdde analysis --list` to see the 24 offline analyses. They cover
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

See the [analysis reference](docs/tasks.md) for array shapes, JSON fields
and examples that combine `dde.sample` with `dde.analysis`. Use `dde.TASKS`
for the prediction catalogue and `dde.analysis.TASKS` for offline tasks.

## Affinity scoring

Use one linear protein with standard one-letter amino acid codes. Each ligand
must have a distinct parent molecule. Give an explicit stereoisomer when known.
Supply one ASCII SMILES per ligand without whitespace or trailing names.
Atom map numbers do not distinguish parent molecules or determine
stereochemistry. Results retain the original input SMILES.
For salts, the sampler sees the full SMILES and scoring uses the largest
connected heavy-atom fragment. A tie for largest fragment raises an error.
Supported parent elements are B, C, N, O, F, Si, P, S, Cl, Se, Br and I.

1. Sample each complex with the same number of frames and the `low` spread.
   The random stream for each ligand depends on the seed and its canonical
   parent SMILES. Process one frame at a time and retain only observables.
2. Pool all ligands equally, including the one being scored. For each pose,
   measure contact with the shared pocket, chemically matched ligand contact
   and steric clearance. The shared pocket weights each residue by its mean
   contact across the pool. DDE uses accurate summation for the profile
   and pocket dot products so array layout and frame order do not split
   ties. Results follow the input ligand order.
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

For development with adjacent source checkouts, run
`python -m pip install '../OpenComplex2[ligands]' '.[test,sampler]'` from the
OCDDE repository root. Local builds need `parse_spread`, `Protein.residue_names`,
`RNA.residue_names`, `Ligand.heavy_atom_names` and `Prediction.sampling_options`.

The offline tests use synthetic inputs and require no checkpoint or sampler.

```sh
python -m pip install '.[test]'
python -m pytest -q
```

The additional `tests/test_opencomplex2.py` checks run when OpenComplex2 is
installed. They exercise its public types and call signatures with synthetic
coordinates. No weights or database downloads are needed.

## Citation

If you use OCDDE in your research, please cite the technical report:

```bibtex
@misc{the_opencomplex_team_2026_25534015,
  author       = {{The OpenComplex Team}},
  title        = {OCDDE: An Open Harness for Preclinical Drug Discovery},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v0.1},
  doi          = {10.5281/zenodo.25534015},
  url          = {https://doi.org/10.5281/zenodo.25534015},
}
```

## License

[Apache-2.0](LICENSE). Copyright 2026 The OpenComplex Team.
