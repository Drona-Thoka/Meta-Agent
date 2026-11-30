/* Case wall: every case (column) against every architecture and router (row) for one model and
   dataset. A cell is filled when the correct diagnosis is within the chosen Top-k. */
(function () {
  "use strict";
  const S = window.Site;
  const { el, svg } = S;
  const state = { model: "o4-mini", ds: "MedQA", k: 7, sort: "difficulty" };
  const walls = {};

  const ROWS = [...S.STATIC, ...S.ORCH, ...S.ROUTERS];
  const LABEL = 130, RH = 18, STRIP = 40;

  function load(model) {
    const slug = S.MODEL_SLUG[model];
    if (!walls[slug]) walls[slug] = S.getJSON(`data/wall_${slug}.json`);
    return walls[slug];
  }

  async function draw() {
    const wall = await load(state.model);
    const k = state.k;
    const arms = wall.arms;                      // 5 static + adjust + generate
    const cases = wall.datasets[state.ds].map(([id, dx, ks, picks]) => {
      const hit = {};
      arms.forEach((a, i) => (hit[a] = ks[i] > 0 && ks[i] <= k));
      S.ROUTERS.forEach((r, i) => {
        const j = arms.indexOf(picks[i]);
        hit[r] = j >= 0 && ks[j] > 0 && ks[j] <= k;
        hit["pick_" + r] = picks[i];
      });
      const solved = S.STATIC.filter((a) => hit[a]).length;
      return { id, dx, hit, solved };
    });
    if (state.sort === "difficulty") cases.sort((a, b) => b.solved - a.solved || a.id - b.id);
    else cases.sort((a, b) => a.id - b.id);

    const n = cases.length;
    const cw = Math.max(4, Math.min(10, Math.floor(1040 / n)));
    const gx = (i) => LABEL + i * cw;
    const groups = [["static", S.STATIC], ["orch", S.ORCH], ["router", S.ROUTERS]];
    let y = STRIP + 10;
    const rowY = {};
    const labels = [];
    groups.forEach(([g, list]) => {
      labels.push({ g, y });
      y += 16;
      list.forEach((a) => { rowY[a] = y; y += RH; });
      y += 8;
    });
    const width = LABEL + n * cw + 10, height = y + 4;
    const root = document.getElementById("wall-svg");
    root.setAttribute("viewBox", `0 0 ${width} ${height}`);
    root.setAttribute("width", width);
    root.setAttribute("height", height);
    root.replaceChildren();

    // strip: how many static architectures solved each case
    root.append(svg("text", { x: LABEL - 8, y: STRIP - 4, "text-anchor": "end", class: "group-label", text: "Static solved" }));
    cases.forEach((c, i) => {
      const h = (c.solved / 5) * (STRIP - 8);
      root.append(svg("rect", { x: gx(i), y: STRIP - h, width: Math.max(1, cw - 1), height: h, style: "fill: var(--static); opacity: 0.55" }));
      if (c.solved === 1) root.append(svg("rect", { class: "lone", x: gx(i), y: STRIP + 2, width: Math.max(1, cw - 1), height: 3 }));
    });

    labels.forEach(({ g, y: ly }) => root.append(svg("text", { class: "group-label", x: 0, y: ly + 11, text: S.GROUP_NAME[g] })));
    const grid = svg("g");
    ROWS.forEach((a) => {
      root.append(svg("text", { class: "row-label", x: LABEL - 8, y: rowY[a] + RH / 2 + 4, "text-anchor": "end", text: S.ARM_NAME[a] }));
      cases.forEach((c, i) => {
        grid.append(svg("rect", {
          class: "cell", x: gx(i), y: rowY[a] + 1, width: Math.max(1, cw - 1), height: RH - 2,
          style: `fill: var(${c.hit[a] ? "--hit" : "--miss"})`, "data-i": i, "data-a": a,
        }));
      });
    });
    root.append(grid);

    grid.addEventListener("mousemove", (e) => {
      const t = e.target;
      if (!t.dataset || t.dataset.i === undefined) return S.hideTip();
      const c = cases[+t.dataset.i], a = t.dataset.a;
      const pick = S.ROUTERS.includes(a) ? `<br>Picked: ${S.ARM_NAME[c.hit["pick_" + a]] || "none"}` : "";
      S.showTip(e, `<b>Case ${c.id}</b> · ${S.escapeHTML(c.dx)}<br>${S.ARM_NAME[a]}: ${c.hit[a] ? "correct" : "not correct"} at Top-${k}${pick}<br>Static architectures that solved it: ${c.solved} of 5<br><span style="opacity:.75">Click to read this run</span>`);
    });
    grid.addEventListener("mouseleave", S.hideTip);
    grid.addEventListener("click", (e) => {
      const t = e.target;
      if (!t.dataset || t.dataset.i === undefined) return;
      S.hideTip();
      S.openCase({ model: state.model, dataset: state.ds, id: cases[+t.dataset.i].id, arm: t.dataset.a });
    });

    const count = (f) => cases.filter(f).length;
    const none = count((c) => c.solved === 0), one = count((c) => c.solved === 1), all = count((c) => c.solved === 5);
    document.getElementById("wall-summary").replaceChildren(
      el("span", {}, "Cases: ", el("b", { text: n })),
      el("span", {}, "Solved by no static architecture: ", el("b", { text: none })),
      el("span", {}, "By exactly one: ", el("b", { text: one })),
      el("span", {}, "By all five: ", el("b", { text: all })),
      el("span", {}, "Routing limit: ", el("b", { text: S.pct((100 * (n - none)) / n) })));
    document.getElementById("wall-legend").replaceChildren(
      el("span", {}, el("span", { class: "swatch", style: "background: var(--hit)" }), `Correct diagnosis within Top-${k}`),
      el("span", {}, el("span", { class: "swatch", style: "background: var(--miss); border: 1px solid var(--line)" }), "Not within Top-" + k),
      el("span", {}, el("span", { class: "swatch", style: "background: var(--focus); height: 4px" }), "Solved by only one static architecture"));
  }

  const f = document.getElementById("wall-filters");
  f.append(
    S.pills("Model", S.MODELS.map((m) => [m, m]), state.model, (v) => { state.model = v; draw(); }),
    S.pills("Dataset", [["MedQA", "MedQA-EXT"], ["NEJM_Ext", "NEJM-EXT"]], state.ds, (v) => { state.ds = v; draw(); }),
    S.pills("Top-k", [1, 3, 5, 7].map((k) => [String(k), String(k)]), String(state.k), (v) => { state.k = Number(v); draw(); }),
    S.pills("Order", [["difficulty", "By difficulty"], ["id", "By case id"]], state.sort, (v) => { state.sort = v; draw(); }));
  draw();
})();
