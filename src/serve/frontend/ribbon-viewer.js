// Biotite assigns the secondary structure; 3Dmol uses the carbonyl oxygen
// to orient the ribbon across each pair of adjacent alpha carbons.
export function createRibbonViewer(host, controls) {
  let viewer, home;
  const palette = {a: 0xb57aff, b: 0x44cfce, c: 0xd09bd3};
  function reset() {
    if (home) viewer.setView(home);
  }
  controls.querySelector("[data-reset]").addEventListener("click", () => { if (!host.hidden) reset(); });
  for (const [selector, factor] of [["[data-zoom-in]", 1.25], ["[data-zoom-out]", 0.8]]) {
    controls.querySelector(selector).addEventListener("click", () => { if (!host.hidden) viewer.zoom(factor); });
  }
  host.addEventListener("keydown", event => {
    switch (event.key) {
      case "ArrowLeft": viewer.rotate(-12, "y"); break;
      case "ArrowRight": viewer.rotate(12, "y"); break;
      case "ArrowUp": viewer.rotate(-12, "x"); break;
      case "ArrowDown": viewer.rotate(12, "x"); break;
      case "+": case "=": viewer.zoom(1.25); break;
      case "-": viewer.zoom(0.8); break;
      case "Home": reset(); break;
      default: return;
    }
    event.preventDefault();
  });
  new ResizeObserver(() => { if (!host.hidden) viewer?.resize(); }).observe(host);

  return function display(trace, ribbon) {
    host.hidden = true;
    if (!ribbon || !window.$3Dmol) return false;
    const atoms = [], isolated = [], unoriented = [];
    let previous, segment = 0, runLength = 0;
    function finishRun() {
      if (runLength === 1) isolated.push(atoms.length - 2);
      runLength = 0;
      segment++;
    }
    for (let i = 0; i < trace.length; i++) {
      const ca = trace[i], oxygen = ribbon.oxygen[i];
      if (!ca || !oxygen) {
        finishRun();
        previous = null;
        if (ca) unoriented.push(ca);
        continue;
      }
      if (previous && Math.hypot(...ca.map((v, axis) => v - previous[axis])) > 4.5) finishRun();
      const type = ribbon.classes[i];
      const residue = {resi: i + 1, chain: String(segment), resn: "UNK", hetflag: false,
        ss: type === "a" ? "h" : type === "b" ? "s" : "c", color: palette[type] ?? palette.c};
      for (const [name, point] of [["CA", ca], ["O", oxygen]]) {
        atoms.push({...residue, atom: name, elem: name === "CA" ? "C" : "O",
          x: point[0], y: point[1], z: point[2], bonds: [], bondOrder: []});
      }
      runLength++;
      previous = ca;
    }
    finishRun();
    if (atoms.length === 0 || isolated.length * 2 === atoms.length) return false;
    for (const [x, y, z] of unoriented) {
      isolated.push(atoms.length);
      atoms.push({atom: "CA", elem: "C", chain: String(++segment), x, y, z, bonds: [], bondOrder: []});
    }
    host.hidden = false;
    try {
      viewer ??= window.$3Dmol.createViewer(host, {backgroundAlpha: 0, antialias: true});
      viewer.removeAllModels();
      const model = viewer.addModel();
      model.addAtoms(atoms);
      model.setStyle({}, {cartoon: {arrows: true, style: "oval", colorfunc: atom => atom.color}});
      if (isolated.length) model.setStyle({index: isolated}, {sphere: {radius: 0.55, color: palette.c}});
      viewer.resize();
      viewer.setView([0, 0, 0, 0, ...(ribbon.viewQuaternion ?? [0, 0, 0, 1])]);
      viewer.zoomTo();
      viewer.zoom(1.4);
      viewer.render();
      home = viewer.getView().slice();
      return true;
    } catch (error) {
      console.warn("Ribbon rendering unavailable", error);
      host.hidden = true;
      return false;
    }
  };
}
