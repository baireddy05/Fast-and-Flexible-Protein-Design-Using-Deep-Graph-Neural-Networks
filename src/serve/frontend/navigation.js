const header = document.getElementById("workspace-header");
const pages = [["studio", "/", "Design studio"], ["reference", "/workspace/reference.html", "Reference lab"], ["evidence", "/workspace/evidence.html", "Evidence"]];
header.className = "masthead";
header.innerHTML = `<a class="skip" href="#main">Skip to content</a>
<div class="shell bar"><a class="brand" href="/"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span>Fast and Flexible Protein Design Using Deep Graph Neural Networks</a>
<nav aria-label="Workspace">${pages.map(([key, path, name]) => `<a href="${path}" ${document.body.dataset.page === key ? 'aria-current="page"' : ""}>${name}</a>`).join("")}</nav>
<span class="lab-label">Powered by ProteinSolver</span></div>`;
