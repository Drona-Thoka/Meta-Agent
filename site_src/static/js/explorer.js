/* Accuracy explorer: one horizontal bar per architecture or router, with its Wilson 95% interval,
   and reference lines for the mean and best static architecture and the theoretical routing limit. */
(function () {
  "use strict";
  const S = window.Site;
  const { el, svg } = S;
  const state = { model: "o4-mini", ds: "pooled", k: 7, sort: null };
  let data;

  const ORDER = [...S.STATIC, ...S.ORCH, ...S.ROUTERS];
  const W = 900, LABEL = 150, RIGHT = 80, ROW = 30, GROUP_GAP = 26, TOP = 58;

  function draw() {
    const cell = data.cells[`${state.model}|${state.ds}`];
    const k = String(state.k);
    const x = (v) => LABEL + ((W - LABEL - RIGHT) * v) / 100;
    const rows = [];
    let y = TOP;
    ["static", "orch", "router"].forEach((g) => {
      rows.push({ group: g, y }); y += GROUP_GAP;
      ORDER.filter((a) => S.GROUP[a] === g).forEach((a) => { rows.push({ arm: a, y }); y += ROW; });
      y += 6;
    });
    const height = y + 30;
    const root = svg("svg", { viewBox: `0 0 ${W} ${height}`, role: "img",
      "aria-label": `Top-${k} accuracy by architecture, ${state.model}, ${S.DS_NAME[state.ds]}` });

    // grid + axis
    const grid = svg("g", { class: "grid" }), axis = svg("g", { class: "axis" });
    for (let v = 0; v <= 100; v += 20) {
      grid.append(svg("line", { x1: x(v), x2: x(v), y1: TOP - 6, y2: height - 26 }));
      axis.append(svg("text", { x: x(v), y: height - 8, "text-anchor": "middle", text: v + "%" }));
    }
    root.append(grid, axis);

    // reference lines, labels staggered so close values do not collide
    const ref = cell.ref[k];
    const refs = [["mean static", ref.mean], ["best static", ref.best], ["routing limit", ref.ceiling]];
    refs.forEach(([name, v], i) => {
      root.append(svg("line", { class: "ref-line", x1: x(v), x2: x(v), y1: 14 + i * 14, y2: height - 26,
        style: `stroke: var(--ink-2)` }));
      root.append(svg("text", { class: "ref-label", x: x(v) + 4, y: 22 + i * 14, text: `${name} ${v.toFixed(1)}%` }));
    });

    rows.forEach((r) => {
      if (r.group) {
        root.append(svg("text", { class: "group-label", x: 0, y: r.y + 16, text: S.GROUP_NAME[r.group] }));
        return;
      }
      const v = cell.arms[r.arm][k];
      const g = svg("g");
      const by = r.y + 6, bh = ROW - 12, bx = x(0), bw = Math.max(0, x(v.p) - x(0));
      const rad = Math.min(4, bw);
      // bar anchored at the baseline with a rounded data end
      g.append(svg("path", { class: `bar-${S.GROUP[r.arm]}`,
        d: `M${bx},${by} h${bw - rad} a${rad},${rad} 0 0 1 ${rad},${rad} v${bh - 2 * rad} a${rad},${rad} 0 0 1 -${rad},${rad} h-${bw - rad} z` }));
      g.append(svg("line", { class: "ci", x1: x(v.lo), x2: x(v.hi), y1: by + bh / 2, y2: by + bh / 2 }));
      [v.lo, v.hi].forEach((e) => g.append(svg("line", { class: "ci", x1: x(e), x2: x(e), y1: by + 3, y2: by + bh - 3 })));
      g.append(svg("text", { x: LABEL - 10, y: by + bh / 2 + 4, "text-anchor": "end", text: S.ARM_NAME[r.arm] }));
      // values sit in their own column right of the plot, clear of the reference lines
      g.append(svg("text", { class: "value", x: W - 4, y: by + bh / 2 + 4, "text-anchor": "end", text: v.p.toFixed(1) + "%" }));
      const hit = svg("rect", { class: "hit", x: 0, y: r.y, width: W, height: ROW });
      hit.addEventListener("mousemove", (e) => S.showTip(e,
        `<b>${S.ARM_NAME[r.arm]}</b> · ${state.model} · ${S.DS_NAME[state.ds]}<br>Top-${k}: ${v.p.toFixed(2)}% (${v.c} of ${v.n})<br>95% interval ${v.lo.toFixed(1)}–${v.hi.toFixed(1)}%`));
      hit.addEventListener("mouseleave", S.hideTip);
      g.append(hit);
      root.append(g);
    });
    document.getElementById("explorer-chart").replaceChildren(root,
      el("div", { class: "legend" },
        ...["static", "orch", "router"].map((g) => el("span", {}, el("span", { class: "swatch", style: `background: var(--${g})` }), S.GROUP_NAME[g])),
        el("span", { class: "muted", text: "Whiskers: Wilson 95% interval" })));
    drawTable(cell);
  }

  function drawTable(cell) {
    const cols = [["arm", "Architecture"], ["group", "Group"], ...[1, 3, 5, 7].map((k) => [k, `Top-${k} (%)`]), ["n", "n"]];
    let rows = ORDER.map((a) => ({ arm: a, group: S.GROUP_NAME[S.GROUP[a]], n: cell.arms[a]["7"].n,
      ...Object.fromEntries([1, 3, 5, 7].map((k) => [k, cell.arms[a][k].p])) }));
    if (state.sort) {
      const [key, dir] = state.sort;
      rows = rows.slice().sort((a, b) => (a[key] > b[key] ? 1 : a[key] < b[key] ? -1 : 0) * dir);
    }
    const head = el("tr", {}, cols.map(([key, label]) => {
      const th = el("th", { scope: "col", tabindex: 0, text: label + (state.sort && state.sort[0] === key ? (state.sort[1] > 0 ? " ▲" : " ▼") : "") });
      const go = () => { state.sort = [key, state.sort && state.sort[0] === key ? -state.sort[1] : -1]; drawTable(cell); };
      th.addEventListener("click", go);
      th.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
      return th;
    }));
    const body = rows.map((r) => el("tr", {}, cols.map(([key]) =>
      el("td", { text: key === "arm" ? S.ARM_NAME[r.arm] : typeof r[key] === "number" && key !== "n" ? r[key].toFixed(2) : r[key] }))));
    document.getElementById("explorer-table").replaceChildren(
      el("div", { class: "table-scroll" }, el("table", { class: "table is-narrow" }, el("thead", {}, head), el("tbody", {}, body))),
      el("p", { class: "muted small", text: `${state.model} · ${S.DS_NAME[state.ds]}. Click a column to sort.` }));
  }

  S.getJSON("data/results.json").then((d) => {
    data = d;
    const f = document.getElementById("explorer-filters");
    f.append(
      S.pills("Model", S.MODELS.map((m) => [m, m]), state.model, (v) => { state.model = v; draw(); }),
      S.pills("Dataset", [["MedQA", "MedQA-EXT"], ["NEJM_Ext", "NEJM-EXT"], ["pooled", "Both"]], state.ds, (v) => { state.ds = v; draw(); }),
      S.pills("Top-k", [1, 3, 5, 7].map((k) => [String(k), String(k)]), String(state.k), (v) => { state.k = Number(v); draw(); }));
    draw();
  });
})();
