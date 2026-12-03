# Fast and Flexible Protein Design Using Deep Graph Neural Networks

Fast and Flexible Protein Design Using Deep Graph Neural Networks is a local research application for inspecting protein coordinates, selecting residues and comparing ranked sequence candidates. Its inference engine is the published ProteinSolver network by Strokach, Becerra, Corbi-Verge, Perez-Riba and Kim. This project integrates coordinate inspection, model serving, candidate ranking, the browser interface and evaluation reports. [Model repository](https://github.com/ostrokach/proteinsolver) · [Research paper](https://doi.org/10.1016/j.cels.2020.08.016) · [Upstream software license](src/serve/frontend/assets/ProteinSolver-LICENSE.txt)

## Run the website

Open the [live website](https://proteinsolver.duckdns.org/) for the presentation. The [viva and code guide](VIVA.md), [short walkthrough](DEMO.md) and [reviewed file inventory](docs/FILE_REVIEW.md) accompany the demo.

### First run on Windows

Open PowerShell in the project folder containing this README. Install 64-bit Python 3.11 if needed. The first setup downloads Python packages and requires internet access. The CPU model and demo data are already included.

```powershell
py -3.11 -m venv venv311
.\venv311\Scripts\python.exe -m pip install --upgrade pip
.\venv311\Scripts\python.exe -m pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cpu
.\venv311\Scripts\python.exe -m pip install -r requirements.txt
.\venv311\Scripts\python.exe -m uvicorn src.serve.app:app --host 127.0.0.1 --port 8013
```

If your Python 3.11 installation provides `python` without the Windows launcher, check `python --version` and use `python -m venv venv311` for the first line.

Open the [local workspace](http://127.0.0.1:8013/). Keep the terminal open. Choose **Load ubiquitin demo** and generate one candidate using the default settings. The reference result is 20 matching residues out of 76. Press **Ctrl+C** in the terminal to stop. On later runs, repeat only the last command.

### First run on Linux or macOS

From the project folder, run `python3.11 -m venv venv311`, then `venv311/bin/python -m pip install --upgrade pip`. On Linux, install the CPU wheel with `venv311/bin/python -m pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cpu`. On macOS, pip selects the platform wheel during the next command. Then run:

```sh
venv311/bin/python -m pip install -r requirements.txt
venv311/bin/python -m uvicorn src.serve.app:app --host 127.0.0.1 --port 8013
```

## Browser workspace

For a shareable deployment, use the [Oracle Cloud hosting guide](deploy/oracle/README.md).

- **Design studio** accepts PDB and mmCIF files up to 10 MiB and displays a rotatable ribbon with helices in purple, sheets in teal and loops in pink, alongside the chains, sequence and residue numbering. Biotite estimates secondary structure from the observed coordinates. The locally bundled 3Dmol.js draws the ribbon. Sparse chains can be inspected as a Cα trace. Drag or use the arrow keys to rotate. Scroll, pinch or use the + and − buttons to zoom. Choose **Reset view** to fit the chain. Design supports verified crambin and villin reference coordinates and closely matching ubiquitin conformations. Other chains can be inspected.
- **Reference lab** generates ranked candidates, scores sequences by mean masked-site log probability and evaluates substitutions for the curated structures.
- **Evidence** reports the published checkpoint’s 27.29% mean fully masked recovery across 1,283 validation proteins. Model confidence and sequence identity are displayed separately.

## Ubiquitin structure comparison

Five saved 1UBQ candidate sequences have independent DMPfold2 comparisons against the experimental backbone. The application displays the saved measurement when the returned sequence matches exactly. [Folding report](src/serve/frontend/assets/validation/1ubq/report.json)

## Verification

```powershell
.\venv311\Scripts\python.exe -m src.eval.verify_serve
.\venv311\Scripts\python.exe -m src.eval.verify_structure_upload
.\venv311\Scripts\python.exe -m src.eval.verify_demo_evidence
```

The source checkpoint is `e53-s1952148-d93703104.state`, SHA-256 `1e8272f05ec19041394568c949bbdbf012ee72c1595be7157c4bb0324d0b5727`. The workspace bundle includes the compiled network with these weights and the four reference graphs. [Bundle exporter](src/eval/export_pretrained_workspace.py) · [Presentation walkthrough](DEMO.md)
