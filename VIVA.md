# Fast and Flexible Protein Design Using Deep Graph Neural Networks — Oral Defense

## Your opening, in 30 seconds

“Given an observed protein shape, which amino acids does a model consider compatible with it? We integrated the published ProteinSolver network into a local application. I’ll load ubiquitin, show how the coordinates reach the model, and compare predicted letters with the experimental sequence. Then I’ll show a separate folding measurement. The authors trained the network. Our project contribution is the working application and its reproducible evaluation.”

The December 3 demo is ready on this computer for the curated examples. Arbitrary uploaded structures support inspection, with design available for the supported matches. Agree on that scope before grading if possible. [Project handoff](PROGRESS.md)

## Five minutes at the keyboard

| Time | What to show | What to say or check |
|---|---|---|
| 0:00 | Open the studio. Click **Load ubiquitin demo**, rotate the ribbon, then open **Observed sequence and residue numbers**. | “This is 1UBI, chain A. The file contains 76 observed residues. The ribbon colors show the estimated secondary structure.” The uploaded ribbon uses the selected chain’s observed coordinates. |
| 0:50 | Leave positions blank, request one candidate and click **Generate candidates**. | “With all letters masked, rank 1 matches 20 of 76 letters, or 26.3%. This input supplied 1,419 residue contacts. This number describes this single structure.” |
| 1:35 | Open **Reference lab**, keep ubiquitin **1UBQ**, enter `1,5-8,76`, request five, and click **Generate sequence**. | “Six positions can change. Seventy stay fixed. Rank 1 matches two of the six and has 46.49% mean model confidence.” Point at the highlighted sites. 1UBI and 1UBQ are different coordinate records of ubiquitin. |
| 2:30 | Select **Score a sequence**, **Use the reference sequence**, then **Score sequence**. Switch to **Check a substitution** and run the default M1A. | “Copying the reference gives 100% identity by definition and a score of −1.855. Replacing methionine at position 1 with alanine changes the site's model score by −6.180.” Neither score has energy units. |
| 3:20 | Open **Evidence** and point to the benchmark and the folding table. | “Across 1,283 eligible proteins, the mean fraction recovered is 27.29%. For the saved 1UBQ comparison, align all 76 alpha carbons. Native gives 2.30 Å, rank 1 gives 2.49 Å. Rank 4 is slightly closer at 2.48 Å.” |
| 4:10 | Open the network source and the saved validation record from the table below. | Walk from a masked input through message passing to 20 scores per position. Show how the benchmark counts correct letters before rounding. Finish by identifying who trained the weights. |

## When someone asks “show me the code”

Open the linked file in the editor and use **Ctrl+F** for the named symbol. Start with the function attached to the visible control, then follow the one call that supplies its data.

| Examiner points at | Open and find | What to explain |
|---|---|---|
| File picker, drop area, chain selector or form | [Studio HTML](src/serve/frontend/index.html) · [Studio events](src/serve/frontend/structure.js), `inspect` and the `design` submit listener | HTML defines controls. JavaScript sends the file bytes and selected chain to FastAPI, waits for JSON, then updates the page. Busy controls prevent a second submission. |
| 3D ribbon viewer | [Ribbon viewer](src/serve/frontend/ribbon-viewer.js) and [coordinate reader](src/serve/structure_files.py) | Biotite estimates helix, sheet and coil from the Cα geometry. Carbonyl oxygen positions orient the ribbon. 3Dmol.js draws each connected segment, and isolated observed residues appear as points. |
| Navigation, mobile layout and keyboard access | [Navigation](src/serve/frontend/navigation.js) · [CSS](src/serve/frontend/styles.css), `@media` · [Results](src/serve/frontend/results.js), `title.focus` | The three pages share a header and stylesheet. Show the skip link, form labels, narrow-screen layout rules and focus moving to a finished result. |
| Reference lab tabs, score button or protein names | [Reference HTML](src/serve/frontend/reference.html) · [Reference controller](src/serve/frontend/app.js), `setTask`, `requestBody`, `runAnalysis` · [Examples](src/serve/frontend/examples.js) | Task selection changes the fields. Design, scoring and substitution post to different endpoints. The server performs the calculation. Example names, native sequences and ribbon views supply the display. |
| Highlighted residues, ranks or folding table | [Result renderer](src/serve/frontend/results.js), `showSequence`, `showResults`, `showCandidateFolds`, `showFoldComparison` | Returned JSON supplies ranks and measurements. The browser highlights selected sites and attaches an existing fold measurement to an exact candidate sequence in the 1UBQ context. |
| Which backend received the request? | [API](src/serve/app.py), `inspect_file`, `design_file`, `generate`, `score`, `mutate`, `health` | Upload routes accept coordinate text. Reference routes accept a chosen structure and parameters. In the browser’s Network panel, click a request and compare its response to the visible result. [Local API descriptions](http://127.0.0.1:8013/docs) |
| How is a file understood? | [Coordinate reader](src/serve/structure_files.py), `protein_atoms`, `describe_chain`, `match_chain`, `design_structure` | Read model 1, choose a chain, identify observed residues and compare mapped heavy atoms with stored references after alignment. Ubiquitin contacts come from the uploaded coordinates. Crambin and villin use verified reference graphs. |
| Where is the graph? | [Graph representation](src/eval/eval_paper_reference.py), `reference_graph` | One node per residue. Spatial contacts connect residues that may be distant along the chain. Each contact is represented in both directions. Edge features encode normalized distance and signed separation along the sequence. |
| Where is the **actual model class**? | [Verified author source](docs/ProteinSolver-source.txt), `class Net`, `get_graph_conv_layer`, `class EdgeConvMod` · [Model loader](src/eval/eval_paper_reference.py), `load_paper_model` | This offline source matches the fingerprint recorded for the benchmark. Follow the calls made by `Net.forward`. Other definitions in the author file include unused experiments. [Author software license](docs/ProteinSolver-LICENSE.txt) |
| Where are the learned weights? | [Bundle exporter](src/eval/export_pretrained_workspace.py), `load_paper_model` and `assert_close` · [Runtime](src/serve/pretrained.py), `load_reference` | The exporter loads the published parameters, freezes the network and compares outputs on the reference graphs. The running application loads the compiled network and four graphs from `checkpoints/pretrained/workspace.pt` once per process. |
| What is masked and how are candidates ordered? | [Inference](src/serve/pretrained.py), `selected_positions`, `_rank_designs`, `ranked_choices` | Follow the six requested indices to the mask, then the returned probabilities to candidate ranks. Only those six letters are written into a copy of the native sequence. |
| How are score and substitution calculated? | [Sequence scoring](src/generate/score.py), `per_residue_logprob` · [API](src/serve/app.py), `sequence_score` and `mutate` | Whole-sequence scoring masks one position at a time and averages the log probability assigned to the supplied letter. The UI's substitution mode compares replacement and original at the same masked site. |
| Where does 27.29% come from? | [Benchmark calculation](src/eval/eval_paper_reference.py), `recovery_sum` · [Stratified cohort report](data/validation/ieee-cohort-breakdown.json), `validation` and `mean_per_sequence` · [Evidence page](src/serve/frontend/evidence.html) | The page displays a saved evaluation. For each protein, divide correct letters by eligible positions. Average those fractions, giving each protein equal weight. |
| Where is the 3D validation? | [Folding comparison](src/validate/ubiquitin_folds.py), `run` and `aligned_rmsd` · [Report](src/serve/frontend/assets/validation/1ubq/report.json) | A separate predictor folded the native sequence and five candidates. Translation and rotation align corresponding Cα coordinates. RMSD summarizes their distances in ångströms. |
| Where is the proof that the demo still works? | [Reference route checks](src/eval/verify_serve.py) · [Upload checks](src/eval/verify_structure_upload.py) · [Evidence checks](src/eval/verify_demo_evidence.py) | Show the assertions for matching predictions, all 70 fixed residues, altered ubiquitin coordinates changing contacts, invalid inputs, and saved coordinates reproducing the six RMSDs. |

## Questions worth rehearsing aloud

**What is inverse folding, and why a graph?** Forward folding starts with letters and predicts shape. Here the input is a shape and the output is a candidate assignment of letters. A graph captures that residues distant in sequence can touch in space. A geometric contact can therefore carry information directly between those residues.

**Who trained it, and what did you build?** Strokach and colleagues trained ProteinSolver. The paper reports more than 70 million sequences associated with more than 80,000 structures. Our application integrates coordinate inspection, reference matching, inference, selected-site ranking, the web interface and evaluation. The local benchmark concerns 1,283 validation proteins. Claim personal responsibility only for contributions you can substantiate. [Original paper](https://pubmed.ncbi.nlm.nih.gov/32971019/)

**How does a single prediction pass work?** For the 76-residue ubiquitin example, the input has 76 residue tokens, a pair of node indices per directed edge, and two numbers per edge. A token can represent one of 20 amino acids or a mask. The author network embeds nodes and edges in 128 dimensions. Each of four graph-convolution blocks combines the two endpoint representations with the edge representation, sums incoming messages and adds a residual update. The output is 76 rows of 20 scores. Softmax turns a selected row into probabilities summing to one. Inference uses frozen parameters and evaluation mode.

**Do the five candidates require five independent predictions?** Selected positions share one masked forward pass. The ranker keeps up to five partial assignments under the sum of their assigned site probabilities. Dividing by the common number of selected sites gives the displayed mean. Exact ties prefer more native matches, then alphabetical order. The remaining site probabilities are fixed throughout this calculation. This ranking makes no physical joint-fold guarantee.

**How can the identity be 33.3% when almost all letters look the same?** Only six positions were requested. Two match, so selected-site identity is 2/6. Including the 70 fixed sites would produce 72/76, about 94.7%. That denominator would give credit for residues the model was told to preserve.

**Why is 46.49% confidence different from 33.3% identity?** Confidence averages the model’s probability for each chosen letter. Identity counts observed agreement with the reference. Neither number is a calibrated probability of successful folding. Several different sequences can fit a similar shape.

**Did you measure the authors’ paper result yourself?** The saved run evaluates their weights in a specified fully masked, single-pass, top-1 setting. It scores 1,283 eligible entries and averages their individual recoveries. Pooling all residues would instead give 49,113/178,957, about 27.44%. State the split, weights, method and denominator when comparing results. The benchmark evaluator uses argmax. The UI’s native-match tie breaker is separate.

**Why were some validation entries excluded? Could the input reveal native information?** The evaluator removes alignment gaps and skips empty sequences or sequences with nonstandard letters. The saved evaluation used 1,283 of the 1,331 entries. Fully masked describes the residue tokens. Contacts derived from native heavy atoms, including side chains, can still reveal information about residue identity. Exact-reference demonstrations also have known native answers.

**What happens if I bring my own PDB?** The studio reads model 1 and displays the observed chains, residue identifiers and backbone. A chain must match supported coordinates and atom identities for design. The demonstration supports nearby conformations of mapped ubiquitin and coordinate matches to crambin or villin. Missing residues and insertion codes can make the file’s numbering differ from the displayed one-based sequence positions. Show the numbering disclosure before entering a range.

**Which parts run live?** Upload inspection, matching, generation, sequence scoring and substitution scoring run locally on CPU. The benchmark and folding comparison are saved experiments. Changing selected positions recalculates candidates. A saved folding measurement is attached only when the exact 1UBQ candidate sequence has a recorded result.

**Why can rank 4 fold closer than rank 1? Why is native RMSD above zero?** Rank uses ProteinSolver's confidence. DMPfold2 makes its own structural prediction. Its native control differs from the experimental coordinates because it too is a predictor. Only one target was evaluated, 70 of 76 sites were fixed, and a difference of 0.01 Å between two candidates cannot establish practical superiority.

**What does a negative substitution score mean?** For M1A, the model gives alanine a lower score than methionine at masked position 1 in the reference context. The difference is in log-probability units. Stability, function and binding would require separate evidence. A list of substitutions in the API scores each separately against the reference.

**Can you claim you trained the weights or claim publication-level model improvement?** No. The deployed weights are the published ProteinSolver parameters trained by Strokach and colleagues. Claim the integrated application, coordinate-sensitive upload engine, fast single-pass mutation scoring, CPU TorchScript deployment, and reproducible benchmark and folding evaluations. [Project record](PROGRESS.md)

**Where does inference run, and can browser actions modify weights?** Inference runs with frozen parameters inside `torch.inference_mode` in [the runtime loader](src/serve/pretrained.py) using the compiled bundle `checkpoints/pretrained/workspace.pt`. Browser requests cannot change model parameters.

**What do PDB, UniParc and Gene3D contribute?** PDB identifiers connect the demo to deposited experimental coordinates. UniParc identifiers identify sequence records in the saved validation and test rows. Gene3D identifiers group related structural domains by family or superfamily, enabling family-cluster uncertainty intervals and CATH structural stratification.

**Why use a fingerprint, and why keep two environments?** A SHA-256 fingerprint checks which exact file bytes were used. It helps catch a different checkpoint or coordinate file but cannot establish biological accuracy. The presentation environment loads a precompiled CPU model. The research environment includes dependencies for reading the paper's Parquet data and loading the original graph-network source. The evidence check below can run from the presentation environment using saved results.

**Where does my uploaded file go? Is the site deployed?** The local browser sends file contents to the FastAPI process on this laptop. The upload handler limits the body to 10 MiB, decodes the text and parses it in memory. The demonstration binds to the loopback address. Public hosting, multi-user load testing and production operations are outside the verified deployment.

**What technology actually runs on the laptop?** The frontend uses HTML, CSS, browser JavaScript modules, 3Dmol.js and Canvas. FastAPI serves both the pages and the local API. Biotite reads coordinates, NumPy and SciPy support geometry, and PyTorch executes the compiled model. The research environment uses PyTorch Geometric and PyArrow to verify and export the published network. The presentation uses the installed local CPU environment.

## If something fails in the room

From the project folder, the existing Windows environment can start the demo offline.

```powershell
.\venv311\Scripts\python.exe -m uvicorn src.serve.app:app --host 127.0.0.1 --port 8013
```

| Symptom | First check |
|---|---|
| Page will not open | Open [local health](http://127.0.0.1:8013/health). If the command reports the port is already occupied and health says ProteinSolver is ready, use the running server. Open [the studio](http://127.0.0.1:8013/). |
| Demo button cannot load its file | Select [the bundled PDB](src/serve/frontend/assets/1ubi.pdb) with the file picker. A healthy match shows 76 residues, chain A and 0.000 Å. |
| Design controls stay hidden | Read the selected chain’s eligibility message. An inspect-only result is expected for an unrelated structure. Use the bundled example to demonstrate inference. |
| Invalid positions or a missing fold result | Enter one-based indices. For the saved folds choose **Reference lab → 1UBQ**, positions `1,5-8,76`, and five candidates. |
| Browser or projector remains unavailable | Open the exact network source, saved counts and folding report above. Run the checks below. Identify saved experiments as saved when presenting them. |

```powershell
.\venv311\Scripts\python.exe -m src.eval.verify_serve
.\venv311\Scripts\python.exe -m src.eval.verify_structure_upload
.\venv311\Scripts\python.exe -m src.eval.verify_demo_evidence
```

**If asked to reproduce 27.29% directly from the weights**, this command ran successfully on the presentation computer on November 30. Run it from the project root. It uses the separate research environment and the original validation shard on this machine. The quicker evidence check above uses the individual counts already saved.

```powershell
& '..\ProteinDesign-1\.venv\Scripts\python.exe' -m src.eval.eval_paper_reference --model-file '..\ProteinDesign-1\scratch\official_model.py' --ckpt '..\ProteinDesign-1\checkpoints\pretrained\e53-s1952148-d93703104.state' --parquet '..\Resources\Datasets\part-00000-4f535e50-cdf4-4275-b6b3-a3038f24a1a9-c000.snappy.parquet' --threads 2
```

Expected output is 1,283 sequences scored, 48 excluded, mean per sequence 27.2869%, and residue-weighted recovery 27.4440% (49,113/178,957).

**Closed-book rehearsal.** Give yourself five minutes. Load the sample, predict the six-position identity before reading it, locate the code for the button and its endpoint, open the real network class, and reproduce one reported number from its raw evidence. Then answer “Who trained it?” and “What happens with my own structure?” in one sentence each. If you can do those steps starting from a closed editor, you can navigate the project when the examiner changes the order.
