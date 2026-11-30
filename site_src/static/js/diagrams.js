/* Clickable architecture diagrams. Drawn from data/architectures.json; every sentence shown in the
   side panel is quoted from the paper (data/paper.json), and prompts are the Appendix F tables. */
(function () {
  "use strict";
  const { el, svg, getJSON } = window.Site;
  // Nodes are placed on a 4-column x 3-row grid (fractional columns allowed) in a 1100x360 box.
  const W = 176, H = 80, VBW = 1100;
  const COLW = (VBW - 40 - W) / 3, ROWY = [12, 140, 268];
  const place = (n) => Object.assign(n, { x: 20 + n.col * COLW, y: ROWY[n.row] });

  let spec, paper, arch, selected = null, playing = null;

  function sentencesOf(text) { return text.split(/(?<=[.!?])\s+(?=[A-Z])/); }
  function quote(ref) {
    const para = ref.para === "agent_system" ? paper.agent_system : paper.architecture_text[ref.para];
    const re = new RegExp(ref.match, "i");
    return sentencesOf(para || "").filter((s) => re.test(s));
  }
  const promptTables = new Map();

  function centre(n) { return [n.x + W / 2, n.y + H / 2]; }
  // Point where the segment from the box centre toward (tx, ty) leaves the box.
  function exitPoint(n, tx, ty) {
    const [cx, cy] = centre(n);
    const dx = tx - cx, dy = ty - cy;
    if (!dx && !dy) return [cx, cy];
    const s = Math.min(Math.abs((W / 2 + 4) / (dx || 1e-9)), Math.abs((H / 2 + 4) / (dy || 1e-9)));
    return [cx + dx * s, cy + dy * s];
  }

  function drawArrowDefs(root) {
    const defs = svg("defs");
    for (const [id, cls] of [["arrow", "arrowhead"], ["arrow-active", "arrowhead-active"]]) {
      defs.append(svg("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" },
        svg("path", { d: "M0,0 L10,5 L0,10 z", class: cls })));
    }
    root.append(defs);
  }

  function render() {
    const root = document.getElementById("arch-svg");
    root.replaceChildren();
    drawArrowDefs(root);
    const nodes = Object.fromEntries(arch.nodes.map((n) => [n.id, place(n)]));
    const edgeLayer = svg("g"), nodeLayer = svg("g"), labelLayer = svg("g");
    arch.edges.forEach((e, i) => {
      const a = nodes[e.from], b = nodes[e.to];
      const [ax, ay] = centre(a), [bx, by] = centre(b);
      const curve = e.curve || 0;
      // control point offset perpendicular to the segment
      const mx = (ax + bx) / 2, my = (ay + by) / 2, len = Math.hypot(bx - ax, by - ay) || 1;
      const px = mx - ((by - ay) / len) * curve, py = my + ((bx - ax) / len) * curve;
      const [sx, sy] = exitPoint(a, curve ? px : bx, curve ? py : by);
      const [tx, ty] = exitPoint(b, curve ? px : ax, curve ? py : ay);
      const d = curve ? `M${sx},${sy} Q${px},${py} ${tx},${ty}` : `M${sx},${sy} L${tx},${ty}`;
      const g = svg("g", { class: "edge", "data-step": e.step });
      g.append(svg("path", { d, "marker-end": "url(#arrow)", "marker-start": e.both ? "url(#arrow)" : null }));
      edgeLayer.append(g);
      if (e.label) {
        const lx = curve ? (mx + px) / 2 : mx, ly = (curve ? (my + py) / 2 : my) - 8;
        const lg = svg("g", { class: "edge", "data-step": e.step });
        lg.append(svg("text", { x: lx, y: ly, "text-anchor": "middle", class: "halo", text: e.label }));
        lg.append(svg("text", { x: lx, y: ly, "text-anchor": "middle", text: e.label }));
        labelLayer.append(lg);
      }
    });
    arch.nodes.forEach((n) => {
      const agent = spec.agents[n.agent];
      const label = n.label || agent.name;
      const g = svg("g", { class: `node kind-${agent.kind}`, tabindex: 0, role: "button", "aria-label": `${label}: show role and prompts` });
      g.append(svg("rect", { x: n.x, y: n.y, width: W, height: H, rx: 10 }));
      const words = label.split(" ");
      const lines = label.length > 14 && words.length > 1
        ? [words.slice(0, Math.ceil(words.length / 2)).join(" "), words.slice(Math.ceil(words.length / 2)).join(" ")]
        : [label];
      lines.forEach((t, i) => g.append(svg("text", {
        x: n.x + W / 2, y: n.y + H / 2 + (i - (lines.length - 1) / 2) * 24 + 7, "text-anchor": "middle", text: t,
      })));
      if (selected === n.id) g.classList.add("is-selected");
      g.addEventListener("click", () => select(n.id));
      g.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); select(n.id); } });
      nodeLayer.append(g);
    });
    root.append(edgeLayer, nodeLayer, labelLayer);
    document.getElementById("arch-caption").textContent =
      paper.captions[arch.figure] ? `Appendix figure: ${paper.captions[arch.figure]}` : "";
    renderPanel();
  }

  function renderPanel() {
    const panel = document.getElementById("arch-panel");
    panel.replaceChildren();
    if (!selected) {
      panel.append(el("h3", { text: arch.name }), el("p", { text: paper.architecture_text[arch.paper] || "" }));
      return;
    }
    const node = arch.nodes.find((n) => n.id === selected);
    const agent = spec.agents[node.agent];
    panel.append(el("h3", { text: node.label || agent.name }));
    quote(agent.text).forEach((s) => panel.append(el("p", { text: s })));
    if (agent.prompts.length) {
      panel.append(el("div", { class: "prompt-role", text: `Prompts (${agent.prompts.length})` }));
      agent.prompts.forEach((cap) => {
        const t = promptTables.get(cap);
        if (!t) return;
        const d = el("details", {}, el("summary", { text: cap }));
        t.rows.forEach(([role, text]) => d.append(el("div", { class: "prompt-role", text: role }), el("div", { class: "prompt-text", text })));
        panel.append(d);
      });
    }
    panel.append(el("button", { class: "btn-small", type: "button", text: "Back to overview", onclick: () => select(null) }));
  }

  function select(id) {
    selected = id;
    document.querySelectorAll("#arch-svg .node").forEach((g, i) => g.classList.toggle("is-selected", arch.nodes[i].id === id));
    renderPanel();
  }

  function setStep(step) {
    if (!arch) return;
    const edges = document.querySelectorAll("#arch-svg .edge");
    edges.forEach((g) => {
      const on = step !== null && Number(g.dataset.step) === step;
      g.classList.toggle("is-active", on);
      g.classList.toggle("is-dim", step !== null && !on);
      const p = g.querySelector("path");
      if (p) {
        p.setAttribute("marker-end", on ? "url(#arrow-active)" : "url(#arrow)");
        if (p.hasAttribute("marker-start")) p.setAttribute("marker-start", on ? "url(#arrow-active)" : "url(#arrow)");
      }
    });
    const labels = arch.edges.filter((e) => e.step === step && e.label).map((e) => e.label);
    const max = Math.max(...arch.edges.map((e) => e.step));
    document.getElementById("arch-step").textContent = step === null ? "" : `Step ${step} of ${max}${labels.length ? ": " + labels.join(" · ") : ""}`;
  }

  function stop() {
    if (playing) clearInterval(playing);
    playing = null;
    document.getElementById("arch-play").textContent = "Play";
    setStep(null);
  }
  function play() {
    if (playing) return stop();
    const max = Math.max(...arch.edges.map((e) => e.step));
    let step = 1;
    setStep(step);
    document.getElementById("arch-play").textContent = "Stop";
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    playing = setInterval(() => {
      step += 1;
      if (step > max) return stop();
      setStep(step);
    }, reduce ? 2600 : 1800);
  }

  function choose(id) {
    stop();
    arch = spec.architectures.find((a) => a.id === id);
    selected = null;
    document.querySelectorAll("#arch-tabs .pill").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.id === id)));
    render();
  }

  Promise.all([getJSON("data/architectures.json"), getJSON("data/paper.json")]).then(([s, p]) => {
    spec = s; paper = p;
    p.prompts.forEach((t) => promptTables.set(t.caption, t));
    const tabs = document.getElementById("arch-tabs");
    spec.architectures.forEach((a) => {
      const b = el("button", { class: "pill", type: "button", role: "tab", "aria-selected": "false", text: a.name, onclick: () => choose(a.id) });
      b.dataset.id = a.id;
      tabs.append(b);
    });
    document.getElementById("arch-play").addEventListener("click", play);
    choose("solo");
  });
})();
