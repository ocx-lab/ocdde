# Ligand contacts and structural responses

Use a configured `DDE` instance, a protein sequence and one or more ligand
SMILES. OCDDE draws each condition once, with low spread, two self-conditioning
iterations and the [geometry filter](predictions.md#inputs-and-defaults).
`retained` counts the samples that pass. Global profiles weight each retained
sample equally, including samples with no contacts. OCDDE samples the full formulation
and scores its largest connected component.

```python
fp = engine.interaction_fingerprint(seq, ligand)
for position, row in zip(fp["positions"], fp["frequencies"]):
    if row[0] > 0:
        print(position, dict(zip(fp["types"], row)))

shift = engine.ligand_response(seq, ligand)
for site in shift["sites"]:
    print(site["pocket_positions"], site["sample_fraction"], site["delta_pocket_volume"])

comparison = engine.ligand_comparison(seq, ligands)
for pair in comparison["pairs"]:
    print(pair["smiles_a"], pair["smiles_b"], pair["fingerprint_similarity"])
```

## interaction_fingerprint

Rows of `frequencies` follow the one-based residue `positions` and columns
follow `types`. A frame contributes at most one hit per residue and type.
The rules use protein and parent-ligand heavy atoms, excluding terminal OXT.

| Type | Geometric rule |
| --- | --- |
| `contact` | Any heavy-atom distance ≤ 4.5 Å |
| `carbon_contact` | Carbon–carbon distance from 3.0 to 4.5 Å |
| `protein_donor` | Protein donor and ligand acceptor from 2.4 to 3.5 Å |
| `protein_acceptor` | Protein acceptor and ligand donor from 2.4 to 3.5 Å |
| `opposite_charge` | Asp/Glu carboxylate oxygen or Lys NZ/Arg NH1/NH2 and an oppositely charged ligand atom from 2.4 to 4.5 Å |

The polar rules use protein atom names and the ligand molecular graph.
They omit hydrogen angles and protonation-state inference. Treat them as
candidate interactions. The general contact channel includes close overlaps.
Use `pose_validation` to inspect geometry separately.

## ligand_response

Supply at least three residues and allow at least two retained samples per
condition. OCDDE aligns both ensembles on all Cα positions to one retained
bound frame. The lowest SHA-256 digest of the Cα coordinates determines
the reference independently of input order. Each `delta_` value is the bound mean or statistic
minus its ligand-free counterpart. The samples are independent across
conditions.

- `apo` and `holo` each report per-residue Cα `rmsf` (Å), mean `sasa` (Å²)
  and `retained` for the whole ensemble. Protein-only surface and volume
  calculations remove the ligand from the bound frames so its direct
  occlusion does not drive the difference. Surface area uses 128 spherical
  samples per atom, Bondi radii and a 1.4 Å probe.
- `delta_rmsf`, `delta_sasa`, `contact_frequency` and `displacement` follow
  sequence order. Displacement is the distance between the two mean Cα
  positions. `positions_by_displacement` lists all residues, largest first.
  This ordering does not test statistical significance.

### Reading multiple sites

Each entry in `sites` describes one recurring ligand location. Only bound
frames contacting at least two residues enter the search. OCDDE visits
ligand centroids in decreasing order of neighbour count within 4 Å, resolving
ties by coordinates. Each accepted neighbourhood takes its unassigned
frames and must contain at least two. The site's `pocket_positions` are
the residues contacted in at least half of these frames. Neighbourhoods
without any such residue are skipped.

- `samples` counts frames assigned to this site. Its `sample_fraction` uses
  **all** retained bound frames as the denominator, including `unassigned`.
- Each site's `holo` statistics use only its assigned frames. Its `apo`
  statistics use all ligand-free samples at the same positions and centre.
  `delta_pocket_rmsf` compares mean Cα RMSF over those residues and
  `delta_pocket_sasa` compares their summed mean areas.
- `delta_pocket_volume` compares mean free volumes (Å³) within 6 Å of
  `center`, the site's mean ligand centroid. A 1 Å grid estimates space
  available to a 1.4 Å probe, including exterior solvent and sealed voids.
  The value depends on the grid and alignment.

Only a site covering **more than half** of retained bound frames supplies
the top-level pocket summaries. Its one-based ID appears in `primary_site`.
Otherwise `primary_site`, the three top-level pocket changes and both
global profiles' `pocket_volume` fields are null. The top-level
`pocket_positions` array is then empty. Inspect `sites` for each response.
The method reuses bound samples from a temporary file during analysis
and removes it before sampling the ligand-free ensemble.

## ligand_comparison

Supply at least two ligands with distinct parent molecules. The length and
sample requirements match `ligand_response`. `results` returns fingerprints
in input order. OCDDE uses the first retained receptor of the lexicographically
first canonical parent SMILES as a shared Cα alignment reference. This keeps
the reference stable when reordering the same panel.

Each entry in `pairs` reports the cosine `fingerprint_similarity` across all
residues and types, or `None` if either fingerprint is zero. `pocket_positions`
lists residues contacted in at least half of each ligand's retained frames.
`pocket_ca_w2` (Å) estimates how much the shared pocket's Cα distributions
differ. OCDDE fits a 3D Gaussian with population covariance at each aligned
Cα and returns the root mean square of the site-wise 2-Wasserstein distances.
Without a shared residue, the distance is `None`. These comparisons describe
sampled geometry and do not measure affinity.

Use `ocdde.analysis.fingerprint_similarity(first, second)` to compare
precomputed frequency arrays with the same residue and type order.
