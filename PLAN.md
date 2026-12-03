# Project Plan — Fast and Flexible Protein Design Using Deep Graph Neural Networks

For the presentation, use the [current scope and verified demonstration](VIVA.md).

**Project 13 — Fast and Flexible Protein Design Using Deep Graph Neural Networks**  
Category: Drug Discovery

The project deliverable implements **Fast and Flexible Protein Design Using Deep Graph Neural Networks**, an inverse-design system built around the published ProteinSolver network by Strokach and colleagues. A user supplies a target structure and identifies which residue positions may change. The system generates multiple candidate sequences, ranks them, provides fast mutational compatibility scoring, and presents computational evidence about how closely each candidate reproduces the target shape. The published network was trained on more than 72 million sequences mapped onto over 80,000 experimental structures. [Current progress](PROGRESS.md)

## What the working system demonstrates

| Step | Evidence for the demonstration |
|---|---|
| Specify the target | Load a PDB or mmCIF structure and select a protein chain. Show the mapping from PDB residue numbers to graph nodes and the heavy-atom spatial contacts used as edges. |
| Select positions and generate | On supported conformations of ubiquitin (`1UBI`, `1UBQ`) or matched `1CRN` / `1VII` coordinates, mark a subset of residues for redesign. Run the compiled TorchScript weights, produce ranked candidate sequences, and verify that every fixed residue is preserved. |
| Rank candidates | Show the deterministic prefix-beam ranking rule, mean assigned probability, and selected-site identity relative to the reference sequence. |
| Check the target shape | Independently fold candidate sequences with template-free CPU DMPfold2 and compare aligned Cα coordinates against the target backbone via Kabsch RMSD and prediction confidence, including the native sequence as a control. |

## Benchmark and evaluation protocol

Use Figure 2B of Strokach et al. as the primary benchmark: mask every amino acid, run one forward pass, and take the highest-probability amino acid at each position. For each protein, divide exact matches by scored positions and average these fractions with **equal weight per protein**, reporting 95% confidence intervals via 10,000-replicate Gene3D superfamily cluster bootstrapping. [Paper](https://doi.org/10.1016/j.cels.2020.08.016)

| Evaluation step | Dataset | Measured baseline |
|---|---|---|
| Validation shard audit | Authors' `validation.snappy.parquet`, 1,283 eligible sequences (138 families) | Reproduce 27.29% mean per-sequence recovery (49,113 / 178,957 pooled) and stratify by CATH class and chain length. |
| Held-out test shard audit | Authors' `test.snappy.parquet`, 1,420 eligible sequences (150 families) | Measure 26.57% mean per-sequence recovery (53,608 / 199,634 pooled) and identify structural sensitivity across CATH folds. |
| CPU latency & mutation fidelity | 7 canonical folds (`1VII`–`1N5U`) and 90 sampled substitutions | Verify sub-second one-shot scaling (`5.3–254.1 ms`) and `mode="site"` vs `mode="full"` correlation (`r = 0.960–0.984`, `41.4x–93.6x` speedup). |
| Multi-fold structural checks | `1VII`, `1CRN`, `1UBQ` via CPU DMPfold2 | Compare native controls, partial-6 beam redesigns, incremental decoding, and one-shot decoding using Kabsch Cα RMSD and charge clashes. |

## Where the work lives

| Work | Starting points |
|---|---|
| Coordinate parsing & biophysical metrics | [PDB chain reader](src/data/pdb_to_graph.py), [biophysical metrics](src/validate/metrics.py), [DMPfold2 validator](src/validate/ubiquitin_folds.py) |
| Serving & UI | [FastAPI routes](src/serve/app.py), [TorchScript runtime](src/serve/pretrained.py), [upload engine](src/serve/structure_files.py), [sequence scoring](src/generate/score.py), [frontend](src/serve/frontend/index.html) |
| Auditing, bundling & QA | [Reference evaluator](src/eval/eval_paper_reference.py), [bundle exporter](src/eval/export_pretrained_workspace.py), [stratified audit](src/eval/ieee_parquet_breakdown.py), [serving benchmarks](src/eval/ieee_serving_benchmarks.py), [verification checks](src/eval/verify_serve.py) |
| Publication | [IEEE manuscript](paper/structure_studio_ieee.tex), [references](paper/references.bib), [figures](paper/figures/) |
