/* Shared helpers for the project page: names, data loading, tooltip, small DOM/SVG builders. */
(function () {
  "use strict";

  // Display names, as the paper prints them.
  const ARM_NAME = {
    solo: "solo", handoff: "handoff", hierarchical: "hierarchical", redundant: "redundant",
    adversarial: "adversarial", adjust: "reconfiguration", generate: "generating",
    dynamic: "dynamic", oracle: "oracle", random: "random",
  };
  const STATIC = ["solo", "handoff", "hierarchical", "redundant", "adversarial"];
  const ORCH = ["adjust", "generate"];
  const ROUTERS = ["dynamic", "oracle", "random"];
  const GROUP = {};
  STATIC.forEach((a) => (GROUP[a] = "static"));
  ORCH.forEach((a) => (GROUP[a] = "orch"));
  ROUTERS.forEach((a) => (GROUP[a] = "router"));
  const GROUP_NAME = { static: "Static", orch: "Orchestrating", router: "Selection routers" };
  const MODELS = ["o4-mini", "Flash-Lite", "v4-pro"];
  const MODEL_SLUG = { "o4-mini": "o4-mini", "Flash-Lite": "flash-lite", "v4-pro": "v4-pro" };
  const DATASETS = ["MedQA", "NEJM_Ext"];
  const DS_NAME = { MedQA: "MedQA-EXT", NEJM_Ext: "NEJM-EXT", pooled: "Both" };

  const cache = new Map();
  function getJSON(path) {
    if (!cache.has(path)) {
      cache.set(path, fetch(path).then((r) => {
        if (!r.ok) throw new Error(path + ": " + r.status);
        return r.json();
      }));
    }
    return cache.get(path);
  }

  // Per-case files are stored gzipped. GitHub Pages serves .gz as plain bytes, so unpack here;
  // if a server already decoded it (Content-Encoding), the bytes will not start with the gzip magic.
  async function getCase(model, dataset, id) {
    const path = `data/cases/${MODEL_SLUG[model]}/${dataset}_${id}.json.gz`;
    if (cache.has(path)) return cache.get(path);
    const p = fetch(path).then(async (r) => {
      if (!r.ok) throw new Error(path + ": " + r.status);
      const buf = new Uint8Array(await r.arrayBuffer());
      if (buf[0] === 0x1f && buf[1] === 0x8b) {
        const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
        return JSON.parse(await new Response(stream).text());
      }
      return JSON.parse(new TextDecoder().decode(buf));
    });
    cache.set(path, p);
    return p;
  }

  function el(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? "" : v);
    }
    for (const c of kids.flat()) if (c !== null && c !== undefined) n.append(c.nodeType ? c : String(c));
    return n;
  }
  const SVGNS = "http://www.w3.org/2000/svg";
  function svg(tag, attrs, ...kids) {
    const n = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined) continue;
      if (k === "text") n.textContent = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v);
    }
    for (const c of kids.flat()) if (c) n.append(c);
    return n;
  }

  // One row of pill buttons. options: [[value, label]]. Calls onChange(value).
  function pills(label, options, value, onChange) {
    const group = el("div", { class: "control-group", role: "group", "aria-label": label },
      el("span", { class: "label-text", text: label }));
    const buttons = options.map(([v, text]) => {
      const b = el("button", { class: "pill", type: "button", "aria-pressed": String(v === value), text });
      b.addEventListener("click", () => {
        buttons.forEach((x) => x.setAttribute("aria-pressed", "false"));
        b.setAttribute("aria-pressed", "true");
        onChange(v);
      });
      b.dataset.value = v;
      return b;
    });
    group.append(...buttons);
    group.setValue = (v) => buttons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.value === String(v))));
    return group;
  }

  const tip = () => document.getElementById("tooltip");
  function showTip(evt, html) {
    const t = tip();
    t.innerHTML = html;
    t.hidden = false;
    const pad = 14, w = t.offsetWidth, h = t.offsetHeight;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + w > window.innerWidth - 8) x = evt.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = evt.clientY - h - pad;
    t.style.left = Math.max(8, x) + "px";
    t.style.top = Math.max(8, y) + "px";
  }
  function hideTip() { tip().hidden = true; }
  function escapeHTML(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  const pct = (x) => (x === null || x === undefined ? "–" : x.toFixed(1) + "%");

  // Simple event bus so the wall and the pipeline gallery can open a case in the replay.
  const bus = new EventTarget();
  function openCase(detail) {
    bus.dispatchEvent(new CustomEvent("open-case", { detail }));
    document.getElementById("replay").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  document.addEventListener("click", (e) => {
    if (e.target && e.target.id === "copy-bib") {
      const text = document.getElementById("bibtex").textContent;
      navigator.clipboard?.writeText(text).then(() => { e.target.textContent = "Copied"; setTimeout(() => (e.target.textContent = "Copy"), 1500); });
    }
  });

  window.Site = {
    ARM_NAME, STATIC, ORCH, ROUTERS, GROUP, GROUP_NAME, MODELS, MODEL_SLUG, DATASETS, DS_NAME,
    getJSON, getCase, el, svg, pills, showTip, hideTip, escapeHTML, pct, bus, openCase,
  };
})();
