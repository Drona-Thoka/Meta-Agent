/* Case replay: the logged transcript of one case under one architecture, or two side by side. */
(function () {
  "use strict";
  const S = window.Site;
  const { el } = S;
  const ALL = [...S.STATIC, ...S.ORCH, ...S.ROUTERS];
  const state = { model: "o4-mini", ds: "MedQA", id: null, arm: "solo", compare: "" };
  let ids = {};          // `${model}|${ds}` -> sorted case ids
  let controls = {};

  const PHASE = { patient: "Interview", consultation: "Consultation", consult: "Consultation", critic: "Critique",
    critique: "Critique", coordination: "Coordinator", verdict: "Verdict", gate: "Gate" };

  function speakerClass(sp) {
    if (/^(Doctor|Worker)/.test(sp)) return "doctor";
    if (/^Patient/.test(sp)) return "patient";
    if (/^Critic/.test(sp)) return "critic";
    return "other";
  }
  function speakerName(sp) {
    const m = /^Doctor_(\d+)$/.exec(sp);
    return m ? `Doctor ${Number(m[1]) + 1}` : sp;
  }
  function cleanText(sp, text) { return /^Doctor/.test(sp) ? text.replace(/^Doctor:\s*/, "") : text; }

  function transcript(turns) {
    const box = el("div", { class: "transcript" });
    let phase = null;
    turns.forEach(([sp, ph, text]) => {
      if (ph !== phase) { phase = ph; box.append(el("div", { class: "phase", text: PHASE[ph] || ph || "" })); }
      box.append(el("div", { class: `msg ${speakerClass(sp)}` },
        el("span", { class: "who", text: speakerName(sp) }), el("p", { text: cleanText(sp, text) })));
    });
    if (!turns.length) box.append(el("p", { class: "muted small", text: "No dialogue was logged for this run." }));
    return box;
  }

  function dxList(rec) {
    return el("ol", { class: "dx-list" }, (rec.dx || []).map((d, i) =>
      el("li", { class: rec.rank === i + 1 ? "is-correct" : null, text: d })));
  }

  function outcomeText(rec) {
    if (!rec || !rec.k) return "Correct diagnosis not in the Top-7";
    return rec.rank ? `Correct diagnosis ranked ${rec.rank} of 7` : `Correct within Top-${rec.k}`;
  }

  function subTabs(labels, render) {
    const holder = el("div");
    const tabs = el("div", { class: "subtabs" });
    const show = (i) => {
      [...tabs.children].forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
      holder.replaceChildren(render(i));
    };
    labels.forEach((l, i) => tabs.append(el("button", { class: "pill", type: "button", "aria-pressed": "false", text: l, onclick: () => show(i) })));
    show(0);
    return el("div", {}, tabs, holder);
  }

  function chain(pipeline) {
    const c = el("div", { class: "chain" });
    (pipeline || []).forEach((n, i) => {
      if (i) c.append(el("span", { class: "arrow", text: "→" }));
      const cap = n.loop_cap ? ` ×${n.loop_cap}` : "";
      c.append(el("span", { class: `node-chip t-${n.type}`, text: `${n.type}${cap}` }));
    });
    return c;
  }

  function runCard(cs, arm) {
    const card = el("div", { class: "run" });
    const routed = S.ROUTERS.includes(arm);
    const pickArm = routed ? cs.routers[arm].chose : null;
    const rec = routed ? cs.arms[pickArm] : cs.arms[arm];
    card.append(el("h3", { text: S.ARM_NAME[arm] }));
    const facts = el("div", { class: "facts" },
      el("div", {}, "Correct diagnosis: ", el("b", { text: cs.dx })),
      el("div", { text: outcomeText(rec) }));
    card.append(facts);

    if (routed) {
      const r = cs.routers[arm];
      facts.append(el("div", {}, "Picked: ", el("b", { text: S.ARM_NAME[pickArm] || "none" }), r.fallback ? " (fallback after an unparseable reply)" : ""));
      if (r.why) card.append(el("div", { class: "note-box", text: r.why }));
      card.append(el("p", { class: "muted small", text: `The ${S.ARM_NAME[pickArm]} run this router reports:` }));
    }
    if (!rec) { card.append(el("p", { class: "muted", text: "No run recorded." })); return card; }
    const kind = routed ? pickArm : arm;

    if (kind === "handoff" && rec.switches !== undefined && rec.switches !== null)
      facts.append(el("div", { text: `Doctor switches: ${rec.switches}${rec.confidence ? " · confidence scores: " + rec.confidence.join(", ") : ""}` }));
    if (kind === "adversarial") {
      facts.append(el("div", { text: `Diagnosis revised after critique: ${rec.revised ? "yes" : "no"}` }));
    }
    if (kind === "adjust") {
      facts.append(el("div", {}, "Controller chose ", el("b", { text: S.ARM_NAME[rec.chose] || rec.chose || "none" }),
        rec.params ? " with " + Object.entries(rec.params).map(([k, v]) => `${k} = ${v}`).join(", ") : ""));
      if (rec.why) card.append(el("div", { class: "note-box", text: rec.why }));
    }
    if (kind === "generate") {
      card.append(el("div", { class: "prompt-role", text: "Generated pipeline" }), chain(rec.pipeline));
      if (rec.repairs && rec.repairs.length) card.append(el("div", { class: "note-box", text: "Builder changes: " + rec.repairs.join("; ") }));
      if (rec.why) card.append(el("div", { class: "note-box", text: rec.why }));
    }

    if (kind === "redundant") {
      const docs = rec.doctors || [];
      const v = rec.votes || {};
      facts.append(el("div", { text: `Ballots: ${(v.ballots || []).join(", ")} · tie-breaker: ${v.tiebreak ?? "–"} · winner: Doctor ${v.winner ?? "–"}` }));
      card.append(subTabs(docs.map((d, i) => `Doctor ${i + 1}${d.k ? " ✓" : ""}`),
        (i) => el("div", {}, transcript(docs[i].d), el("div", { class: "prompt-role", text: `Doctor ${i + 1}'s list` }), dxList({ dx: docs[i].dx, rank: null }))));
    } else if (kind === "hierarchical") {
      if (rec.advice) card.append(el("div", { class: "prompt-role", text: "Coordinator advice at the midpoint" }), el("div", { class: "note-box", text: rec.advice }));
      const by = (w) => rec.d.filter((t) => t[3] === w);
      card.append(subTabs(["Worker 1", "Worker 2"], (i) => transcript(by(i + 1))));
      if (rec.analysis) {
        const d = el("details", {}, el("summary", { class: "small", text: "Coordinator's integrated analysis" }), el("div", { class: "note-box", text: rec.analysis }));
        card.append(d);
      }
    } else {
      card.append(transcript(rec.d || []));
    }
    card.append(el("div", { class: "prompt-role", text: "Final Top-7" }), dxList(rec));
    return card;
  }

  async function draw() {
    const body = document.getElementById("replay-body");
    if (state.id === null) return;
    body.replaceChildren(el("div", { class: "loading", text: "Loading case…" }));
    let cs;
    try { cs = await S.getCase(state.model, state.ds, state.id); }
    catch (e) { body.replaceChildren(el("p", { class: "loading", text: "Could not load this case." })); return; }
    controls.id.value = state.id;
    const outcomes = document.getElementById("replay-outcomes");
    outcomes.replaceChildren(...ALL.map((a) => {
      const rec = S.ROUTERS.includes(a) ? cs.arms[cs.routers[a].chose] : cs.arms[a];
      const hit = rec && rec.k > 0;
      return el("button", { class: `outcome ${hit ? "is-hit" : "is-miss"}`, type: "button", "aria-pressed": String(a === state.arm),
        title: outcomeText(rec), onclick: () => { state.arm = a; draw(); } },
        el("span", { class: "mark", text: hit ? "✓" : "✗" }), S.ARM_NAME[a]);
    }));
    body.classList.toggle("is-compare", !!state.compare);
    body.replaceChildren(runCard(cs, state.arm), ...(state.compare ? [runCard(cs, state.compare)] : []));
  }

  async function ensureIds() {
    const key = `${state.model}|${state.ds}`;
    if (!ids[key]) {
      const wall = await S.getJSON(`data/wall_${S.MODEL_SLUG[state.model]}.json`);
      for (const ds of S.DATASETS) ids[`${state.model}|${ds}`] = wall.datasets[ds].map((r) => r[0]).sort((a, b) => a - b);
    }
    return ids[key];
  }
  async function step(delta) {
    const list = await ensureIds();
    const i = Math.max(0, list.indexOf(state.id));
    state.id = list[(i + delta + list.length) % list.length];
    draw();
  }

  async function init() {
    const f = document.getElementById("replay-filters");
    controls.model = S.pills("Model", S.MODELS.map((m) => [m, m]), state.model, async (v) => { state.model = v; await ensureIds(); draw(); });
    controls.ds = S.pills("Dataset", [["MedQA", "MedQA-EXT"], ["NEJM_Ext", "NEJM-EXT"]], state.ds, async (v) => {
      state.ds = v; const list = await ensureIds(); if (!list.includes(state.id)) state.id = list[0]; draw(); });
    controls.id = el("input", { class: "input-plain", type: "number", min: 0, "aria-label": "Case id" });
    controls.id.addEventListener("change", async () => {
      const list = await ensureIds(); const v = Number(controls.id.value);
      if (list.includes(v)) { state.id = v; draw(); } else controls.id.value = state.id;
    });
    const compare = el("select", { class: "select-plain", "aria-label": "Compare with" },
      el("option", { value: "", text: "nothing" }), ...ALL.map((a) => el("option", { value: a, text: S.ARM_NAME[a] })));
    compare.addEventListener("change", () => { state.compare = compare.value; draw(); });
    f.append(controls.model, controls.ds,
      el("div", { class: "control-group" }, el("span", { class: "label-text", text: "Case" }),
        el("button", { class: "btn-small", type: "button", text: "‹", "aria-label": "Previous case", onclick: () => step(-1) }),
        controls.id,
        el("button", { class: "btn-small", type: "button", text: "›", "aria-label": "Next case", onclick: () => step(1) }),
        el("button", { class: "btn-small", type: "button", text: "Random", onclick: async () => {
          const list = await ensureIds(); state.id = list[Math.floor(Math.random() * list.length)]; draw(); } })),
      el("div", { class: "control-group" }, el("span", { class: "label-text", text: "Compare with" }), compare));

    // Start on a case only one static architecture solved: the slice a router could use.
    const wall = await S.getJSON(`data/wall_${S.MODEL_SLUG[state.model]}.json`);
    await ensureIds();
    const lone = wall.datasets[state.ds].find(([, , ks]) => ks.slice(0, 5).filter((k) => k > 0).length === 1);
    if (lone) { state.id = lone[0]; state.arm = wall.arms[lone[2].findIndex((k) => k > 0)]; }
    else state.id = ids[`${state.model}|${state.ds}`][0];
    draw();
  }

  S.bus.addEventListener("open-case", async (e) => {
    const { model, dataset, id, arm } = e.detail;
    state.model = model; state.ds = dataset; state.id = id; if (arm) state.arm = arm;
    controls.model.setValue(model); controls.ds.setValue(dataset);
    await ensureIds();
    draw();
  });
  init();
})();
