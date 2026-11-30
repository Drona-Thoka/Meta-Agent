/* Generated-pipeline gallery: the Generating Architecture's designs grouped by node sequence. */
(function () {
  "use strict";
  const S = window.Site;
  const { el } = S;
  const state = { model: "o4-mini", all: false };
  let data;
  const SHOW = 10;

  function chain(example) {
    const c = el("div", { class: "chain" });
    (example || []).forEach((n, i) => {
      if (i) c.append(el("span", { class: "arrow", text: "→" }));
      c.append(el("span", { class: `node-chip t-${n.type}`, text: n.type + (n.loop_cap ? ` ×${n.loop_cap}` : "") }));
    });
    return c;
  }

  function draw() {
    const m = data.models[state.model];
    const top = m.shapes[0];
    document.getElementById("pipe-summary").replaceChildren(
      `${m.total} designs, ${m.shapes.length} distinct node sequences. The most common sequence covers `,
      el("b", { text: S.pct((100 * top.n) / m.total) }),
      ` of cases. The builder changed ${m.repaired} designs; ${m.fallback} fell back to a default pipeline. ` +
      "Loop caps vary within a sequence; each row shows one example's.");
    const list = document.getElementById("pipe-list");
    const shapes = state.all ? m.shapes : m.shapes.slice(0, SHOW);
    const max = m.shapes[0].n;
    list.replaceChildren(...shapes.map((s) => {
      const cases = el("div", { class: "pipe-cases" }, el("span", { class: "muted", text: "Read: " }),
        ...s.cases.slice(0, 6).map(([ds, id]) => el("a", { href: "#replay", text: `${S.DS_NAME[ds]} ${id}`,
          onclick: (e) => { e.preventDefault(); S.openCase({ model: state.model, dataset: ds, id, arm: "generate" }); } })));
      return el("div", { class: "pipe" },
        el("div", {}, chain(s.example), cases),
        el("div", { class: "pipe-stats" },
          el("div", { text: `${s.n} cases (${S.pct((100 * s.n) / m.total)})` }),
          el("div", { class: "pipe-bar", style: `width: ${Math.max(2, (100 * s.n) / max)}%` }),
          el("div", { text: `Top-1 ${S.pct((100 * s.c1) / s.n)} · Top-7 ${S.pct((100 * s.c7) / s.n)}` })));
    }));
    if (m.shapes.length > SHOW) {
      list.append(el("button", { class: "btn-small", type: "button", style: "margin-top: .75rem",
        text: state.all ? "Show fewer" : `Show all ${m.shapes.length}`, onclick: () => { state.all = !state.all; draw(); } }));
    }
  }

  S.getJSON("data/pipelines.json").then((d) => {
    data = d;
    document.getElementById("pipe-filters").append(
      S.pills("Model", S.MODELS.map((m) => [m, m]), state.model, (v) => { state.model = v; state.all = false; draw(); }));
    draw();
  });
})();
