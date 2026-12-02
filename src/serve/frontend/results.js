// Keep returned sequences as text. Ten-letter groups make long chains easier to read.
export function showSequence(container, sequence, selectedPositions) {
  const groups = sequence.match(/.{1,10}/g) || [];
  const selected = new Set(selectedPositions);
  container.replaceChildren(...groups.map((group, index) => {
    const span = element("span", group);
    if (selected.size && selected.size < sequence.length) {
      span.replaceChildren(...Array.from(group, (letter, offset) =>
        selected.has(10 * index + offset + 1) ? element("mark", letter) : document.createTextNode(letter)));
    }
    return span;
  }));
}

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

export async function showFoldComparison(container) {
  if (container.querySelector("table")) return;
  container.textContent = "Loading comparison…";
  try {
    const response = await fetch("/workspace/assets/validation/1ubq/report.json");
    if (!response.ok) throw new Error();
    const report = await response.json();
    const table = document.createElement("table");
    table.append(element("caption", "Chain A · experimental structure 1UBQ"));
    const header = table.createTHead().insertRow();
    for (const name of ["Sequence", "Cα RMSD (Å)", "Residues aligned", "Folding confidence"]) {
      header.append(element("th", name));
    }
    const body = table.createTBody();
    for (const result of report.results) {
      const row = body.insertRow();
      const name = result.label === "native" ? "Native control" : result.label.replace("rank-", "Rank ");
      const heading = element("th", name);
      heading.scope = "row";
      row.append(heading, element("td", result.ca_rmsd_angstrom.toFixed(2)),
        element("td", `${result.aligned_residues}/${report.target_length}`),
        element("td", result.mean_folding_confidence.toFixed(3)));
    }
    container.replaceChildren(table);
  } catch {
    container.textContent = "The saved comparison could not be loaded. Reopen this section to retry.";
  }
}

function metrics(values) {
  const list = document.createElement("dl");
  list.className = "metrics";
  for (const [label, value] of values) {
    const pair = document.createElement("div");
    pair.append(element("dt", label), element("dd", value));
    list.append(pair);
  }
  return list;
}

function scoredSequence(score, identity) {
  return metrics([
    ["Model score", score.toFixed(3)],
    ["Reference identity", identity.toFixed(1) + "%"],
  ]);
}

async function showCandidateFolds(items) {
  try {
    const response = await fetch("/workspace/assets/validation/1ubq/report.json");
    if (!response.ok) throw new Error();
    const report = await response.json();
    for (const [sequence, label] of items) {
      const saved = report.results.find(row => row.label !== "native" && row.sequence === sequence);
      label.textContent = saved
        ? `Saved DMPfold2 result for this sequence against 1UBQ: ${saved.ca_rmsd_angstrom.toFixed(2)} Å Cα RMSD across ${saved.aligned_residues} residues.`
        : "No saved folding measurement for this candidate.";
    }
  } catch {
    for (const [, label] of items) label.textContent = "Saved folding measurements are unavailable.";
  }
}

export function showResults(task, data, proteinName) {
  const title = document.getElementById("result-title");
  const note = document.getElementById("result-note");
  const content = document.getElementById("result-content");
  content.replaceChildren();

  if (task === "design") {
    const multiple = data.designs.length > 1;
    title.textContent = multiple ? "Ranked candidates" : "Generated sequence";
    note.textContent = data.fixed_count
      ? `ProteinSolver predicted ${data.redesign_positions.length} selected positions and kept ${data.fixed_count} fixed. Highlighted letters mark the selected positions used to measure confidence and identity.`
      : "ProteinSolver predicted all positions. Confidence averages their assigned probabilities. Identity counts matches to the reference.";
    if (multiple) note.textContent += " Candidates are ordered by mean confidence. Ties favor more reference matches, then alphabetical order.";
    const foldItems = [];
    for (const design of data.designs) {
      const item = document.createElement("article");
      item.className = "result-item";
      const sequence = document.createElement("div");
      sequence.className = "sequence";
      showSequence(sequence, design.seq, data.redesign_positions);
      const scores = metrics([
        ["Mean confidence", (design.mean_probability * 100).toFixed(2) + "%"],
        [data.fixed_count ? "Selected-site identity" : "Reference identity", design.selected_identity.toFixed(1) + "%"],
      ]);
      const heading = multiple ? `Rank ${design.rank}` : "Sequence 1";
      item.append(element("h3", heading), scores, sequence);
      if (data.pdb === "1ubq") {
        const label = element("p", "Checking saved folding measurements…");
        label.className = "hint";
        item.append(label);
        foldItems.push([design.seq, label]);
      }
      content.append(item);
    }
    if (foldItems.length) showCandidateFolds(foldItems);
  } else if (task === "score") {
    title.textContent = "Sequence score";
    note.textContent = `Higher scores mean the model finds a sequence more compatible with the ${proteinName} shape.`;
    content.append(scoredSequence(data.score, data.id_to_wt));
  } else {
    title.textContent = "Substitution result";
    note.textContent = "A positive change means the model prefers the replacement at this position. A negative change means it prefers the original.";
    for (const [change, difference] of Object.entries(data.dscores)) {
      content.append(metrics([["Substitution", change], ["Change in model score", difference.toFixed(3)]]));
    }
  }
  document.getElementById("results").hidden = false;
  title.focus();
}
