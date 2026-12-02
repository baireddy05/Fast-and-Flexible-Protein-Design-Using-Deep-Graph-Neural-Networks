import { showResults, showSequence } from "./results.js?v=3";

import { createBackboneViewer } from "./backbone-viewer.js?v=1";

import { createRibbonViewer } from "./ribbon-viewer.js?v=1";

const el = id => document.getElementById(id);
let file, inspection, referenceTrace;
const setTrace = createBackboneViewer(el("trace"), el("camera-controls"));

const setRibbon = createRibbonViewer(el("ribbon-view"), el("camera-controls"));

function showStructure(data) {
  const trace = data?.trace || [];
  const ribbon = setRibbon(trace, data?.ribbon);
  const backbone = !ribbon && Boolean(inspection) && trace.some(Boolean);
  el("trace").hidden = !backbone;
  el("preview").hidden = Boolean(inspection) || ribbon;
  el("empty-trace").hidden = !inspection || ribbon || backbone;
  el("camera-controls").hidden = el("camera-help").hidden = !(ribbon || backbone);
  el("ribbon-legend").hidden = !ribbon && Boolean(inspection);
  if (inspection) {
    const count = inspection.sequence.length;
    el("viewer-caption").textContent = `${count} ${count === 1 ? "residue" : "residues"} · ${ribbon ? "3D ribbon" : "observed Cα trace"}`;
  }
  setTrace(backbone ? trace : []);
}

fetch("/workspace/assets/1ubq-ribbon.json").then(json).then(data => {
  referenceTrace = data;
  if (!inspection) showStructure(data);
}).catch(() => { /* The reference ribbon image is already displayed. */ });

function status(message, isError = false) {
  el("message").textContent = message;
  el("message").classList.toggle("error", isError);
}
function busy(value) {
  for (const id of ["input-fields", "chain", "design-controls"]) el(id).disabled = value;
}
async function json(response) {
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "The server could not process this request.");
  }
  return response.json();
}

function resetInspection() {
  inspection = null;
  for (const id of ["inspection", "results", "design"]) el(id).hidden = true;
  el("viewer-title").textContent = "Ubiquitin";
  el("viewer-mode").textContent = "Reference preview";
  el("viewer-id").textContent = "PDB 1UBQ";
  el("viewer-caption").textContent = "1UBQ · ribbon diagram";
  el("setup-help").textContent = "Load a supported structure to choose residues to redesign.";
  el("setup-help").hidden = false;
  showStructure(referenceTrace);
}

async function inspect(chain) {
  resetInspection();
  busy(true);
  status("Reading coordinates…");
  try {
    if (file.size > 10 * 1024 * 1024) throw new Error("Choose a file of 10 MiB or smaller.");
    const params = chain === undefined ? "" : "?" + new URLSearchParams({chain});
    inspection = await json(await fetch("/structure/inspect" + params, {method:"POST", body:file}));
    el("file-name").textContent = file.name;
    el("chain").replaceChildren(...inspection.chains.map(id => new Option(id || "(blank)", id)));
    el("chain").value = inspection.chain;
    const count = inspection.sequence.length, observed = inspection.trace.filter(Boolean).length;
    const residueUnit = count === 1 ? "residue" : "residues";
    el("summary").textContent = `${count} observed ${residueUnit} · ${observed} Cα ${observed === 1 ? "coordinate" : "coordinates"} in model 1.`;
    el("viewer-mode").textContent = "Uploaded backbone";
    el("viewer-id").textContent = "Chain " + (inspection.chain || "(blank)");
    el("viewer-title").textContent = file.name;
    showSequence(el("native"), inspection.sequence);
    el("numbering").textContent = inspection.residues.map((residue, i) => `${i+1}→${residue}`).join("   ");
    el("eligibility").textContent = inspection.reference
      ? `Matched ${inspection.reference.toUpperCase()} at ${inspection.aligned_rmsd.toFixed(3)} Å heavy-atom RMSD. ` +
        (["1ubi", "1ubq"].includes(inspection.reference) ? "ProteinSolver will use contacts measured from your file." : "ProteinSolver will use the verified reference graph.")
      : "Inspection complete. Design supports close conformations of the mapped ubiquitin chain and coordinate matches to the crambin or villin reference.";
    el("design").hidden = !inspection.reference;
    el("setup-help").hidden = Boolean(inspection.reference);
    if (!inspection.reference) el("setup-help").textContent = "Inspection only. Design is available for matched ubiquitin, crambin and villin structures.";
    el("positions").value = "";
    el("number").value = "1";
    el("inspection").hidden = false;
    showStructure(inspection); status("Structure loaded.");
  } catch (error) { resetInspection(); status(error.message, true); }
  finally { busy(false); }
}

el("structure-file").addEventListener("change", event => {
  if (event.target.files.length) { file = event.target.files[0]; inspect(); }
});
el("chain").addEventListener("change", event => inspect(event.target.value));
const dropArea = el("drop-area");
for (const name of ["dragenter", "dragover", "dragleave", "drop"]) {
  dropArea.addEventListener(name, event => {
    event.preventDefault();
    dropArea.classList.toggle("dragging", name === "dragenter" || name === "dragover");
    if (name !== "drop" || el("input-fields").disabled) return;
    if (event.dataTransfer.files.length !== 1) return status("Choose one coordinate file at a time.", true);
    file = event.dataTransfer.files[0];
    el("structure-file").value = "";
    inspect();
  });
}
el("demo").addEventListener("click", async () => {
  busy(true);
  resetInspection();
  status("Loading the bundled example…");
  try {
    const response = await fetch("/workspace/assets/1ubi.pdb");
    if (!response.ok) throw new Error("The bundled 1UBI file is unavailable.");
    file = new File([await response.blob()], "1ubi.pdb");
    el("structure-file").value = "";
    await inspect();
  } catch (error) { status(error.message, true); }
  finally { busy(false); }
});
el("design").addEventListener("input", () => { el("results").hidden = true; });
el("design").addEventListener("submit", async event => {
  event.preventDefault(); busy(true); el("results").hidden = true; status("Running ProteinSolver…");
  try {
    const params = new URLSearchParams({count:el("number").value, chain:inspection.chain});
    if (el("positions").value.trim()) params.set("positions", el("positions").value.trim().replace(/[–—]/g, "-"));
    const result = await json(await fetch(`/structure/design?${params}`, {method:"POST", body:file}));
    if (result.model !== "pretrained") throw new Error("The server returned a different checkpoint. Reload the studio and try again.");
    showResults("design", result, file.name);
    const positions = result.redesign_positions;
    const matches = positions.filter(p => result.designs[0].seq[p-1] === inspection.sequence[p-1]).length;
    el("result-note").append(` Rank 1 matched ${matches} of ${positions.length} predicted positions in this file.`);
    if (result.coordinate_source === "uploaded") el("result-note").append(` The uploaded chain supplied ${result.contact_pairs} residue contacts.`);
    status("Generation complete.");
  } catch (error) { status(error.message, true); el("message").scrollIntoView({block:"nearest"}); }
  finally { busy(false); }
});
