#!/usr/bin/env python
"""Self-contained HTML gallery: the 4 main-paper claims (7 locked figures) up top, then every
appendix (A prior-paper replication, B metrics, C complete results, D generator, E flow diagrams,
F prompts, G code specs) below. All PNGs embedded as data URIs.

Figure basenames (A1_, B1_, D1_, E2_...) are per-sub-claim codes from an earlier 9-claim
breakdown and do not correspond to the Appendix A-G lettering used for sections, so section
headers spell each appendix out in full.
"""
import base64
import os
import re
import html

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

# ---- the 4 main-paper claims, 7 locked figures -------------------------------------------------
MAIN_CLAIMS = [
    ("1", "Architectures are complementary — but shallowly",
     "The oracle ceiling far exceeds any single arm (replicates the prior AgentClinic finding); "
     "greedy coverage shows 2 arms already reach ~85-95% of the 5-arm ceiling.",
     [("A1_coverage_curve", "MAIN"), ("A2_gap_bars", "variant"), ("T1_benchmark_table", "support")]),
    ("2", "No router captures the complementarity",
     "Blind, answer-informed, and random routers all sit at the mean arm — below the best arm and "
     "far below the ceiling. Oracle ≈ random (formal TOST result: underpowered to confirm at ±5pt, "
     "point estimates near zero in 5/6 cells — see STATS_METHODS.md §8).",
     [("B1_routing_table", "MAIN"), ("F05_routing_gap", "variant"), ("F06_oracle_minus_random", "variant")]),
    ("3", "The complementarity isn't routable (three reasons)",
     "Case difficulty dwarfs architecture (1-3% of variance) · no architecture is stably best "
     "(ranking crosses every cell, inverting the prior paper's Table 6) · arms share blind spots "
     "(all φ>0, co-failure p=0.002 vs. an independence null).",
     [("D1_variance_partition", "MAIN"), ("E2_rank_bump", "MAIN"), ("I1_phi_matrix", "MAIN"),
      ("D2_permutation_null", "support"), ("E1_prior_vs_new_table", "support"), ("F13_routable_slice", "support")]),
    ("4", "Robust — and you can't engineer around it",
     "Replicates across 3 architecturally different models · stronger models raise the ceiling but "
     "the routing gain still falls to zero · LLMs asked to design architectures mode-collapse and "
     "lose to the trivial baseline.",
     [("F1_capability_capture", "MAIN"), ("H1_generate_deficit", "MAIN"), ("F18_mode_collapse", "support"),
      ("G1_difficulty_decomposition", "support")]),
]

# ---- Appendix A: prior-paper replication --------------------------------------------------
APP_A = [
    ("AppA_architecture_definitions", "Architecture definitions, verbatim from the prior paper (Sec. 3.4)."),
    ("E1_prior_vs_new_table", "The central exhibit: prior Table 6 ranking vs. this study's — the inversion, side by side."),
    ("AppA_T6_architecture", "Full reproduction of prior Table 6 (architecture comparison, single model)."),
    ("AppA_T1_patient_info", "Reproduction of prior Table 1 (patient-information-access ablation)."),
    ("AppA_T2_measurement_info", "Reproduction of prior Table 2 (measurement/test-access ablation)."),
    ("AppA_T3_doctor_patient_turns", "Reproduction of prior Table 3 (doctor-patient turn-length ablation)."),
    ("AppA_T4_doctor_specialist_turns", "Reproduction of prior Table 4 (doctor-specialist turn-length ablation)."),
    ("AppA_T7_physical_demographic", "Reproduction of prior Table 7 (physical-demographic disparities)."),
    ("AppA_T8_social_demographic", "Reproduction of prior Table 8 (social/lifestyle-demographic disparities)."),
]

# ---- Appendix E: agent flow diagrams -------------------------------------------------------
APP_E = [
    ("AppE1_solo", "solo (Minimalist): Patient <-> Doctor loop -> final diagnosis."),
    ("AppE2_handoff", "handoff: Doctor -> Specialist consult -> confidence-gated switch loop."),
    ("AppE3_hierarchical", "hierarchical: Coordinator + 2 parallel Workers, integrated."),
    ("AppE4_redundant", "redundant: 2 independent Doctors -> vote/tiebreak."),
    ("AppE5_adversarial", "adversarial: Doctor <-> Critic critique loop (x3 rounds)."),
    ("AppE6_adjust", "adjust: LLM Controller selects + tunes one of the 5 baselines per case."),
    ("AppE7_generate", "generate: LLM Architect proposes a pipeline; Builder repairs; compiled + run."),
    ("AppE8_selection", "selection family: grid (blind) / oracle (answer-informed) / random routers."),
]

# ---- Appendix C (complete results) + Appendix D (generator), sourced from F01-F29 pool -----
APP_C_SECTIONS = [
    ("C.1 — Full benchmark results", "landscape"), ("C.2 — Routing / selection detail", "null"),
    ("C.3 — Complementarity & mechanism supplement", "why"), ("C.4 — Cost & compute", "cost"),
    ("C.5 — Behavioural mechanism", "mechanism"), ("C.6 — Statistics & robustness", "stats"),
]
APP_D_THEME = "generation"

ROLE_CLS = {"MAIN": "main", "variant": "cand", "support": "appx"}


def datauri(base):
    p = os.path.join(FIG, base + ".png")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    return None


def parse_index():
    rows = []
    idx = os.path.join(FIG, "INDEX.md")
    if not os.path.exists(idx):
        return rows
    for line in open(idx, encoding="utf-8"):
        m = re.match(r"\|\s*F(\d+)\s*\|\s*(\w+)\s*\|\s*`([^`]+)`\s*\|\s*(.+?)\s*\|", line)
        if m:
            num, theme, slug, cap = m.groups()
            tag, _, txt = cap.partition(":")
            rows.append(dict(base=f"F{int(num):02d}_{slug}", num=int(num), theme=theme, text=txt.strip()))
    return rows


def card(base, role_label="", caption=""):
    uri = datauri(base)
    if not uri:
        return ""
    cls = ROLE_CLS.get(role_label, "appx")
    badge = f'<span class="badge {cls}">{html.escape(role_label)}</span>' if role_label else ""
    return f"""<figure class="card">
  <div class="frame"><img loading="lazy" alt="{html.escape(base)}" src="{uri}"></div>
  <figcaption><div class="meta"><span class="fid">{html.escape(base.split('_')[0])}</span>{badge}
    <span class="slug">{html.escape(base)}</span></div>{('<p>'+html.escape(caption)+'</p>') if caption else ''}</figcaption>
</figure>"""


def build():
    pool = parse_index()
    nav = ('<a href="#main">main</a>' + "".join(f'<a href="#claim-{n}">claim {n}</a>' for n, *_ in MAIN_CLAIMS)
           + '<a href="#appA">App.A</a><a href="#appB">App.B</a><a href="#appC">App.C</a>'
             '<a href="#appD">App.D</a><a href="#appE">App.E</a><a href="#appF">App.F</a><a href="#appG">App.G</a>')

    claim_sections = []
    for n, title, stmt, exhibits in MAIN_CLAIMS:
        cards = "\n".join(card(b, role) for b, role in exhibits)
        claim_sections.append(f"""<section id="claim-{n}">
  <header class="shead"><span class="snum">{n}</span>
    <div><h2>{html.escape(title)}</h2><p>{html.escape(stmt)}</p></div></header>
  <div class="grid">{cards}</div>
</section>""")

    appA_cards = "\n".join(card(b, "", cap) for b, cap in APP_A)
    appE_cards = "\n".join(card(b, "", cap) for b, cap in APP_E)

    appC_secs = []
    for sec_title, theme in APP_C_SECTIONS:
        rows = [r for r in pool if r["theme"] == theme]
        cards = "\n".join(card(r["base"], "", r["text"]) for r in sorted(rows, key=lambda r: r["num"]))
        if cards:
            appC_secs.append(f'<section><header class="shead sub"><div><h3>{sec_title}</h3></div>'
                             f'<span class="scount">{len(rows)}</span></header><div class="grid">{cards}</div></section>')

    d_rows = [r for r in pool if r["theme"] == APP_D_THEME]
    appD_cards = card("H1_generate_deficit", "", "Main-text fig. reproduced here for appendix completeness.") + \
        "\n".join(card(r["base"], "", r["text"]) for r in sorted(d_rows, key=lambda r: r["num"]))

    body = f"""<style>{CSS}</style>
<div class="wrap">
<header class="masthead">
  <p class="eyebrow">Self-extension of the AgentClinic diagnostic study</p>
  <h1>Clinical Multi-Agent Diagnosis — main paper + appendices</h1>
  <p class="lede">4 main claims, 7 locked figures, stress-tested across 3 models. Full evidence
  trail lives in 7 lettered appendices below: prior-paper replication, metrics, complete results,
  generator analysis, agent flow diagrams, prompts, and code specs. Scored at Top-7 (the router
  metric); dollars only where exact.</p>
  <div class="legend"><span class="badge main">MAIN (locked)</span><span class="badge cand">variant</span>
    <span class="badge appx">support / appendix</span></div>
  <nav class="chips">{nav}</nav>
</header>

<h2 class="sech" id="main">Main paper — 4 claims, 7 locked figures</h2>
{''.join(claim_sections)}

<h2 class="sech" id="appA">Appendix A — prior-paper (Kim, Thoka et al., AgentClinic) replication + full results</h2>
<p class="secnote">OpenReview <code>It7AgR3A9H</code>. Table 5 (ablated-agent) is prose-only — its source table is rasterized/unextractable; see PRIOR_TABLE5_PROSE in <code>_figdata.py</code>.</p>
<div class="grid">{appA_cards}</div>

<h2 class="sech" id="appB">Appendix B — Metrics</h2>
<p class="secnote">Text appendix, not figures. Definitions in <code>STATS_METHODS.md</code> §2 (Top-k / is_correct=Top-7 / LLM-judge grading) + the glossary in <code>results_all_models.md</code> (info density, embedding similarity, compute proxy).</p>

<h2 class="sech" id="appC">Appendix C — Complete results + routing-failure analysis</h2>
{''.join(appC_secs)}

<h2 class="sech" id="appD">Appendix D — Generator analysis</h2>
<div class="grid">{appD_cards}</div>

<h2 class="sech" id="appE">Appendix E — Agent flow diagrams</h2>
<div class="grid">{appE_cards}</div>

<h2 class="sech" id="appF">Appendix F — Prompts</h2>
<p class="secnote">Text appendix (27 extracted prompt/method blocks), not figures. See <code>APPENDIX_F_PROMPTS.md</code> (generated by <code>extract_prompts.py</code> via AST — source text, not evaluated f-strings).</p>

<h2 class="sech" id="appG">Appendix G — Code specs</h2>
<p class="secnote">Text appendix. Module map, reproducibility notes — see PAPER_ASSETS.md's Appendix G section.</p>

<footer>Main claim exhibits: <code>make_exhibits.py</code> · Appendix A: <code>make_appendix_a.py</code> ·
Appendix E: <code>make_appendix_e.py</code> · Appendix C/D pool: <code>make_figures.py</code> (F01-F29) ·
tables via <code>_figstyle.heatmap_table</code> · data <code>_figdata.py</code> · LaTeX manifest <code>PAPER_ASSETS.md</code></footer>
</div>"""
    open(os.path.join(FIG, "gallery.html"), "w", encoding="utf-8").write(body)
    print("wrote figures/gallery.html", f"({os.path.getsize(os.path.join(FIG,'gallery.html'))/1e6:.1f} MB)")


CSS = """
:root{--ground:#f5f7f9;--surface:#fff;--ink:#14202a;--muted:#566674;--faint:#8090a0;--line:#dce3ea;
 --accent:#0e7b86;--accent-ink:#0a5b64;--accent-soft:#e6f2f3;--frame:#fff;--frame-line:#e2e8ee;
 --shadow:0 1px 2px rgba(20,32,42,.06),0 6px 20px rgba(20,32,42,.06);}
:root:not([data-theme="light"]){@media (prefers-color-scheme:dark){
 --ground:#0d141a;--surface:#151e26;--ink:#e7edf2;--muted:#94a2ae;--faint:#6b7a87;--line:#24313c;
 --accent:#3bb2bf;--accent-ink:#7fd3dc;--accent-soft:#10333a;--frame:#fff;--frame-line:#c9d2da;
 --shadow:0 1px 2px rgba(0,0,0,.3),0 8px 26px rgba(0,0,0,.35);}}
:root[data-theme="dark"]{--ground:#0d141a;--surface:#151e26;--ink:#e7edf2;--muted:#94a2ae;--faint:#6b7a87;
 --line:#24313c;--accent:#3bb2bf;--accent-ink:#7fd3dc;--accent-soft:#10333a;--frame:#fff;--frame-line:#c9d2da;
 --shadow:0 1px 2px rgba(0,0,0,.3),0 8px 26px rgba(0,0,0,.35);}
*{box-sizing:border-box}
body{margin:0;background:var(--ground);color:var(--ink);
 font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;line-height:1.55;}
.mono,.fid,.slug,code{font-family:ui-monospace,"Cascadia Code","SF Mono",Menlo,Consolas,monospace;}
.wrap{max-width:1180px;margin:0 auto;padding:clamp(20px,4vw,52px) clamp(16px,4vw,40px) 64px;}
.masthead{border-bottom:1px solid var(--line);padding-bottom:26px;}
.eyebrow{font-size:.72rem;letter-spacing:.16em;text-transform:uppercase;color:var(--accent-ink);font-weight:700;margin:0 0 10px;}
h1{font-size:clamp(1.8rem,4vw,2.7rem);line-height:1.05;letter-spacing:-.02em;font-weight:800;margin:0 0 12px;text-wrap:balance;}
.lede{max-width:66ch;color:var(--muted);margin:0 0 18px;}
.legend{display:flex;flex-wrap:wrap;align-items:center;gap:8px;}
.badge{font-size:.66rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase;padding:3px 9px;border-radius:999px;white-space:nowrap;}
.badge.main{background:var(--accent);color:#fff;}
.badge.cand{color:var(--accent-ink);border:1.5px solid var(--accent);}
.badge.appx{background:var(--line);color:var(--muted);}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px;}
.chips a{font-size:.82rem;text-decoration:none;color:var(--muted);padding:5px 12px;border-radius:999px;border:1px solid var(--line);background:var(--surface);}
.chips a:hover{color:var(--accent-ink);border-color:var(--accent);}
.sech{font-size:1.5rem;letter-spacing:-.01em;margin:44px 0 4px;padding-top:14px;border-top:2px solid var(--accent-soft);scroll-margin-top:14px;}
.secnote{color:var(--muted);font-size:.9rem;max-width:80ch;margin:4px 0 16px;}
section{padding-top:26px;scroll-margin-top:14px;}
.shead{display:flex;align-items:flex-start;gap:14px;margin-bottom:16px;}
.snum{font-family:ui-monospace,monospace;font-size:1.05rem;font-weight:800;color:#fff;background:var(--accent);
 border-radius:9px;width:34px;height:34px;display:grid;place-items:center;flex:none;}
.shead.sub .snum{display:none}
.shead h2{font-size:1.24rem;letter-spacing:-.01em;margin:0;font-weight:750;}
.shead h3{font-size:1.05rem;margin:0;font-weight:700;color:var(--muted);}
.shead p{margin:3px 0 0;color:var(--muted);font-size:.92rem;max-width:80ch;}
.scount{margin-left:auto;color:var(--faint);font-size:.85rem;border:1px solid var(--line);border-radius:999px;padding:2px 11px;}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:20px;}
@media (max-width:520px){.grid{grid-template-columns:1fr;}}
.card{margin:0;background:var(--surface);border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:var(--shadow);display:flex;flex-direction:column;}
.frame{background:var(--frame);border-bottom:1px solid var(--frame-line);padding:10px;}
.frame img{display:block;width:100%;height:auto;border-radius:4px;}
figcaption{padding:12px 15px 15px;}
.meta{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:5px;}
.fid{font-size:.82rem;font-weight:700;}
.slug{font-size:.72rem;color:var(--faint);}
figcaption p{margin:0;font-size:.9rem;color:var(--muted);}
footer{margin-top:52px;padding-top:22px;border-top:1px solid var(--line);color:var(--faint);font-size:.82rem;}
code{background:var(--accent-soft);color:var(--accent-ink);padding:1px 6px;border-radius:5px;font-size:.86em;}
"""

if __name__ == "__main__":
    build()
