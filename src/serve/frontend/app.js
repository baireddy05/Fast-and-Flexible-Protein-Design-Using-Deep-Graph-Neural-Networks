import { proteins, aminoAcids } from "./examples.js";
import { showResults, showSequence, showFoldComparison } from "./results.js?v=3";

const byId = id => document.getElementById(id);
const protein = byId("protein");
const position = byId("position");
const replacement = byId("replacement");
const run = byId("run");
const taskButtons = document.querySelectorAll("[data-task]");
const viewButtons = document.querySelectorAll("[data-view]");
const tasks = {
  design: { heading: "Design settings", action: "Generate sequence", endpoint: "/generate" },
  score: { heading: "Scoring settings", action: "Score sequence", endpoint: "/score" },
  change: { heading: "Substitution settings", action: "Check substitution", endpoint: "/mutate" },
};
let task = "design";
let view = "front";

function showFields(id, visible) {
  const fields = byId(id);
  fields.hidden = !visible;
  fields.disabled = !visible;
}

function setTask(nextTask) {
  task = nextTask;
  for (const name of Object.keys(tasks)) showFields(name + "-fields", name === task);
  for (const button of taskButtons) button.setAttribute("aria-pressed", button.dataset.task === task);
  byId("settings-heading").textContent = tasks[task].heading;
  run.textContent = tasks[task].action;
  clearResult();
}

function setView(nextView) {
  view = nextView;
  const image = byId("structure-image");
  image.src = `/workspace/assets/${protein.value}-${view}.webp`;
  image.alt = `${proteins[protein.value].name} ribbon diagram, ${view} view`;
  for (const button of viewButtons) button.setAttribute("aria-pressed", button.dataset.view === view);
}

function selectProtein() {
  const example = proteins[protein.value];
  byId("protein-name").textContent = example.name;
  byId("fold-check").hidden = protein.value !== "1ubq";
  byId("pdb-tag").textContent = "PDB " + protein.value.toUpperCase();
  byId("reference-meta").textContent = `${example.name} · Chain A · ${example.sequence.length} amino acids`;
  showSequence(byId("reference-sequence"), example.sequence);
  setView("front");
  position.max = example.sequence.length;
  position.value = 1;
  byId("redesign-positions").value = "";
  byId("sequence-input").value = "";
  updatePosition();
  clearResult();
}

function updatePosition() {
  const index = position.valueAsNumber;
  const original = proteins[protein.value].sequence[index - 1];
  byId("position-hint").textContent = original
    ? `Position ${index} contains ${aminoAcids[original].toLowerCase()} (${original}).`
    : `Enter a sequence position from 1 to ${position.max}.`;
  for (const option of replacement.options) option.disabled = option.value === original;
  if (replacement.value === original) {
    replacement.value = Array.from(replacement.options).find(option => !option.disabled).value;
  }
}


function setFeedback(message, error = false) {
  const feedback = byId("feedback");
  feedback.hidden = !message;
  feedback.textContent = message;
  feedback.dataset.error = error;
}

function clearResult() {
  byId("results").hidden = true;
  setFeedback("");
}

function requestBody() {
  const pdb = protein.value;
  const reference = proteins[pdb].sequence;
  if (task === "design") {
    const positions = byId("redesign-positions").value.trim().replace(/[–—]/g, "-");
    return { pdb, positions: positions || null, num: byId("candidate-count").valueAsNumber };
  }
  if (task === "score") {
    const seq = byId("sequence-input").value.toUpperCase().replace(/\s/g, "");
    if (seq.length !== reference.length || Array.from(seq).some(letter => !aminoAcids[letter])) {
      byId("sequence-input").focus();
      throw new Error(`Enter exactly ${reference.length} standard amino acid letters for this protein.`);
    }
    return { pdb, seq };
  }
  const index = position.valueAsNumber;
  return { pdb, muts: [reference[index - 1] + index + replacement.value], mode: "site" };
}

async function runAnalysis(event) {
  event.preventDefault();
  clearResult();
  let body;
  try {
    body = requestBody();
  } catch (error) {
    setFeedback(error.message, true);
    return;
  }
  // Keep the selected inputs beside their result while the model is running.
  byId("controls").disabled = true;
  for (const button of taskButtons) button.disabled = true;
  run.textContent = "Running…";
  setFeedback("The model is calculating your result.");
  try {
    const response = await fetch(tasks[task].endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      const detail = (await response.json().catch(() => ({}))).detail;
      throw new Error(typeof detail === "string" ? detail : `The model returned an error (${response.status}). Try again.`);
    }
    showResults(task, await response.json(), proteins[protein.value].name);
    setFeedback("Analysis complete.");
  } catch (error) {
    setFeedback(error instanceof TypeError ? "Could not reach the model. Check your connection and try again." : error.message, true);
  } finally {
    byId("controls").disabled = false;
    for (const button of taskButtons) button.disabled = false;
    run.textContent = tasks[task].action;
  }
}

async function checkModel() {
  const status = byId("model-status");
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error();
    const health = await response.json();
    if (health.status !== "ok") throw new Error();
    status.dataset.state = "online";
    status.textContent = "Model online";
  } catch {
    status.dataset.state = "offline";
    status.textContent = "Model offline";
  }
}

for (const [letter, name] of Object.entries(aminoAcids)) replacement.add(new Option(`${letter} · ${name}`, letter));
for (const button of taskButtons) button.addEventListener("click", () => setTask(button.dataset.task));
for (const button of viewButtons) button.addEventListener("click", () => setView(button.dataset.view));
protein.addEventListener("change", selectProtein);
byId("fold-check").addEventListener("toggle", event => {
  if (event.target.open) showFoldComparison(byId("fold-scores"));
});
position.addEventListener("input", updatePosition);
byId("analysis-form").addEventListener("input", clearResult);
byId("analysis-form").addEventListener("submit", runAnalysis);
byId("use-reference").addEventListener("click", () => {
  byId("sequence-input").value = proteins[protein.value].sequence;
  clearResult();
});
byId("copy-reference").addEventListener("click", async () => {
  const button = byId("copy-reference");
  try {
    await navigator.clipboard.writeText(proteins[protein.value].sequence);
    button.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(byId("reference-sequence"));
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    button.textContent = "Selected for copying";
  }
  window.setTimeout(() => { button.textContent = "Copy sequence"; }, 2000);
});
byId("open-guide").addEventListener("click", () => byId("guide").showModal());
byId("close-guide").addEventListener("click", () => byId("guide").close());

selectProtein();
setTask("design");
checkModel();
