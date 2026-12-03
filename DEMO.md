# Fast and Flexible Protein Design Using Deep Graph Neural Networks — Presentation

Start the local server using the [README](README.md#run-the-website) and open [the local workspace](http://127.0.0.1:8013/).

Use the [oral defense and code guide](VIVA.md) for the timed demonstration, source files, expected measurements and troubleshooting.

1. Choose **Load ubiquitin demo**. Open the observed sequence and residue numbers, select chain A and drag the 3D backbone to rotate it, zoom in, then choose **Reset view**. This file contains 76 residues.
2. Leave the positions empty and generate one candidate. With all 76 positions hidden, the published model recovers 20 native letters on the 1UBI example.
3. Enter `1,5-8,76` and request five candidates. Only six positions can change. The results show each candidate’s confidence and identity at those six positions.
4. In **Reference lab**, choose ubiquitin (1UBQ) and repeat the six-position, five-candidate run. The saved folding measurements apply to these exact sequences. Try **Score a sequence** or **Check a substitution** to see how ProteinSolver scores a candidate in context.
5. Open **Evidence** for the benchmark and native folding control. Recovery measures agreement with native amino acids. It does not establish that a candidate folds as intended.

Credit the pretrained network and weights to Strokach and colleagues. The application provides the upload, coordinate inspection, serving, ranking, visualization and evidence workflow. [Original paper](https://doi.org/10.1016/j.cels.2020.08.016)
