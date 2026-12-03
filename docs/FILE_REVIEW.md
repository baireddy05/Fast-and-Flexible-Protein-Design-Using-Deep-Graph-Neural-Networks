# Repository file review

Use [the viva guide](../VIVA.md) to navigate the running application. This inventory summarizes the active files for **Fast and Flexible Protein Design Using Deep Graph Neural Networks**.

| Area | Role |
|---|---|
| `src/serve/app.py`, `pretrained.py`, `structure_files.py` | Active FastAPI gateway, compiled TorchScript inference (`workspace.pt`), upload coordinate parsing, Kabsch superposition, and triangle-inequality `17.001 Å` contact updates. |
| `src/serve/frontend/` | Three user-facing pages (`index.html`, `reference.html`, `evidence.html`), redirect stub (`structure.html`), six JavaScript modules (`app.js`, `backbone-viewer.js`, `examples.js`, `navigation.js`, `results.js`, `ribbon-viewer.js`, `structure.js`), and shared `styles.css`. Assets include six reference views, bundled `1ubi.pdb`, 3Dmol.js, upstream license, and saved 1UBQ DMPfold2 evidence. |
| `checkpoints/pretrained/workspace.pt` | Checksum-verified `3.62 MB` TorchScript bundle storing the frozen published ProteinSolver network and four reference graphs (`1ubq`, `1crn`, `1vii`, `1ubi`). |
| `data/raw/` | Experimental PDB files (`1ubq.pdb`, `1crn.pdb`, `1vii.pdb`, `4z8j.pdb`, `4unu.pdb`, `1oc7.pdb`, `1n5u.pdb`) used by the reference workspace and 7-fold CPU serving benchmarks. |
| `data/validation/` | Saved stratified cohort benchmark (`ieee-cohort-breakdown.json`) and CPU latency / mutation speedup / multi-fold DMPfold2 report (`ieee-serving-benchmarks.json`). |
| `src/data/pdb_to_graph.py` | Canonical 3-to-1 amino-acid map (`RES3TO1`) and Biotite Cα parser (`parse_chain`) used by upload inspection, DMPfold2 alignment, and benchmarks. |
| `src/generate/score.py` | Masked per-residue log-probability scoring (`score_sequence`, `score_mutations`) supporting both `site` and `full` evaluation modes. |
| `src/validate/` | Biophysical metrics (`metrics.py`: core-packing correlation, charge clashes, Kyte-Doolittle hydropathy, net charge) and CPU DMPfold2 ubiquitin validation (`ubiquitin_folds.py`). |
| `src/eval/` | Published reference evaluator (`eval_paper_reference.py`), TorchScript workspace exporter (`export_pretrained_workspace.py`), stratified Gene3D evaluator (`ieee_parquet_breakdown.py`), serving & DMPfold2 benchmarker (`ieee_serving_benchmarks.py`), figure generator (`plot_ieee_figures.py`), and automated QA suites (`verify_serve.py`, `verify_structure_upload.py`, `verify_demo_evidence.py`). |
| `deploy/oracle/` | Container packaging (`package.py`, `Dockerfile`, `compose*.yaml`, `start.sh`) and end-to-end site checker (`check_site.py`). |
| `paper/` | IEEE I-SMAC 2026 LaTeX manuscript (`structure_studio_ieee.tex`, `references.bib`), 300-DPI figures (`figures/`), and compiled PDF (`structure_studio_ieee.pdf`). |
| `docs/` | Reference ProteinSolver network source (`ProteinSolver-source.txt`), upstream MIT license (`ProteinSolver-LICENSE.txt`), this inventory (`FILE_REVIEW.md`), KMCE spiral-bound documentation (`Project_School_Report.docx`, `Project_School_Report.pdf`, `Architecture_Diagram.png`), and five standalone Milestone-2 video scripts (`milestone2_scripts/`). |
| Root guides | `README.md` (setup & run), `DEMO.md` (walkthrough), `VIVA.md` (oral defense), `PLAN.md` (project scope), `PROGRESS.md` (handoff & log), `AGENTS.md` (continuity convention), `requirements.txt`. |
