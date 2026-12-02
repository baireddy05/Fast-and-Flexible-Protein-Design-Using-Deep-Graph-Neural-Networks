// Perspective viewer for the observed Cα positions, in their original chain order.
function projectPoints(points, yaw, pitch) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  return points.map(([x, y, z]) => {
    const rotatedX = cy * x + sy * z, rotatedZ = cy * z - sy * x;
    const rotatedY = cp * y - sp * rotatedZ, depth = sp * y + cp * rotatedZ;
    const perspective = 4 / (4 - depth);
    return {x: rotatedX * perspective, y: rotatedY * perspective, depth, perspective};
  });
}

export function createBackboneViewer(canvas, controls) {
  const context = canvas.getContext("2d");
  const pointers = new Map();
  const homeYaw = -0.35, homePitch = 0.22;
  let points = [], bonds = [], fitX = 1, fitY = 1;
  let yaw = 0, pitch = 0, zoom = 1, frame = 0;

  function invalidate() {
    if (!frame) frame = requestAnimationFrame(draw);
  }

  function draw() {
    frame = 0;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(width * dpr), pixelHeight = Math.round(height * dpr);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);
    if (!points.length) return;

    const scale = 0.45 * Math.min(width / fitX, height / fitY) * zoom;
    const projected = projectPoints(points, yaw, pitch);
    for (const point of projected) {
      point.x = width / 2 + point.x * scale;
      point.y = height / 2 - point.y * scale;
    }
    // Draw far geometry first so crossing backbone segments have a visible depth order.
    const geometry = projected.map((p, index) => ({a: index, b: index, depth: p.depth}));
    for (const [a, b] of bonds) {
      geometry.push({a, b, depth: (projected[a].depth + projected[b].depth) / 2});
    }
    geometry.sort((a, b) => a.depth - b.depth);
    const thickness = Math.max(1.5, Math.min(6, 34 / Math.sqrt(points.length))) * Math.sqrt(zoom);
    context.lineCap = "round";
    for (const item of geometry) {
      const a = projected[item.a], b = projected[item.b];
      const light = (item.depth + 1) / 2;
      const color = `hsl(${168 - 18 * light} 48% ${32 + 51 * light}%)`;
      if (item.a === item.b) {
        context.fillStyle = color;
        context.beginPath();
        context.arc(a.x, a.y, thickness * a.perspective * 0.75, 0, 2 * Math.PI);
        context.fill();
      } else {
        context.strokeStyle = color;
        context.lineWidth = thickness * (a.perspective + b.perspective) / 2;
        context.beginPath();
        context.moveTo(a.x, a.y);
        context.lineTo(b.x, b.y);
        context.stroke();
      }
    }
  }

  function reset() {
    yaw = homeYaw;
    pitch = homePitch;
    zoom = 1;
    invalidate();
  }

  function magnify(factor) {
    zoom = Math.max(0.4, Math.min(6, zoom * factor));
    invalidate();
  }

  function rotate(dx, dy) {
    yaw += dx;
    pitch += dy;
    invalidate();
  }

  function pinchDistance() {
    const [a, b] = pointers.values();
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  canvas.addEventListener("pointerdown", e => {
    if (e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, {x: e.clientX, y: e.clientY});
  });
  canvas.addEventListener("pointermove", e => {
    const previous = pointers.get(e.pointerId);
    if (!previous) return;
    const distance = pointers.size === 2 ? pinchDistance() : 0;
    pointers.set(e.pointerId, {x: e.clientX, y: e.clientY});
    if (pointers.size === 1) rotate((e.clientX - previous.x) * 0.012, (e.clientY - previous.y) * 0.012);
    else if (distance > 1) magnify(pinchDistance() / distance);
  });
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(event, e => pointers.delete(e.pointerId));
  }
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    const delta = e.deltaMode === 0 ? e.deltaY : e.deltaY * 16;
    magnify(Math.exp(-Math.max(-200, Math.min(200, delta)) * 0.002));
  }, {passive: false});
  canvas.addEventListener("keydown", e => {
    switch (e.key) {
      case "ArrowLeft": rotate(-0.15, 0); break;
      case "ArrowRight": rotate(0.15, 0); break;
      case "ArrowUp": rotate(0, -0.15); break;
      case "ArrowDown": rotate(0, 0.15); break;
      case "+": case "=": magnify(1.25); break;
      case "-": magnify(0.8); break;
      case "Home": reset(); break;
      default: return;
    }
    e.preventDefault();
  });
  controls.querySelector("[data-zoom-in]").addEventListener("click", () => magnify(1.25));
  controls.querySelector("[data-zoom-out]").addEventListener("click", () => magnify(0.8));
  controls.querySelector("[data-reset]").addEventListener("click", reset);
  new ResizeObserver(invalidate).observe(canvas);

  return function setTrace(trace) {
    points = [];
    bonds = [];
    let previous = null;
    for (const p of trace) {
      if (p) {
        const i = points.length;
        points.push(p);
        if (previous && Math.hypot(p[0] - previous[0], p[1] - previous[1], p[2] - previous[2]) <= 4.5) {
          bonds.push([i - 1, i]);
        }
      }
      previous = p;
    }
    if (points.length) {
      const center = [0, 1, 2].map(axis => points.reduce((sum, p) => sum + p[axis], 0) / points.length);
      points = points.map(p => p.map((v, axis) => v - center[axis]));
      const radius = points.reduce((r, p) => Math.max(r, Math.hypot(...p)), 0) || 1;
      points = points.map(p => p.map(v => v / radius));
      fitX = fitY = 0.6;
      for (const point of projectPoints(points, homeYaw, homePitch)) {
        fitX = Math.max(fitX, Math.abs(point.x));
        fitY = Math.max(fitY, Math.abs(point.y));
      }
    }
    reset();
  };
}
