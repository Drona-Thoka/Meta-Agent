#!/usr/bin/env python
"""Build a cross-model results report (o4-mini / Flash-Lite / v4-pro) with every metric in tables."""
import json, os

MODELS = [  # label, baseline_dir, orchestration_dir, model_id
    ("o4-mini",    "baselines/logs",          "orchestration/logs"),
    ("Flash-Lite", "baselines/logs_flash",    "orchestration/logs_flash"),
    ("v4-pro",     "baselines/logs_deepseek", "orchestration/logs_deepseek"),
]
ARMS = [("solo","Minimalist"), ("handoff","handoff"), ("hierarchical","hierarchical"),
        ("redundant","redundant"), ("adversarial","adversarial")]
DSETS = [("MedQA",214), ("NEJM_Ext",120)]

def load(d, ds, fn):
    p = f"{d}/{ds}_{fn}_log.json"
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []

def acc(entries, key):
    if not entries: return None
    return 100.0*sum(1 for e in entries if e.get(key)) / len(entries)

def baseline_metrics(d, ds, fn):
    e = load(d, ds, fn)
    if not e: return None
    return dict(n=len(e),
        t1=acc(e,"Top_1 is_correct"), t3=acc(e,"Top_3 is_correct"),
        t5=acc(e,"Top_5 is_correct"), t7=acc(e,"Top_7 is_correct"))

def combined(d, fn):
    e = load(d,"MedQA",fn)+load(d,"NEJM_Ext",fn)
    if not e: return None
    return dict(n=len(e),
        t1=acc(e,"Top_1 is_correct"), t3=acc(e,"Top_3 is_correct"),
        t5=acc(e,"Top_5 is_correct"), t7=acc(e,"Top_7 is_correct"))

def f(x): return f"{x:.1f}" if isinstance(x,(int,float)) else "—"

out = []
W = out.append
W("# Cross-Model Results — Clinical Multi-Agent Diagnosis\n")
W("o4-mini (OpenAI, reasoning) · Flash-Lite (Google, non-reasoning) · v4-pro (DeepSeek, strong reasoning)\n")
W("MedQA (214) + NEJM_Ext (120) = 334 scenarios/arm. Accuracy = % where the correct dx appears within Top-k.\n")

# ---- 1. Top-1 (Final) accuracy: arm x model, per dataset ----
for ds,_ in DSETS + [("TOTAL",334)]:
    W(f"\n## Top-1 (Final Diagnosis) accuracy — {ds}\n")
    W("| Arm | o4-mini | Flash-Lite | v4-pro |")
    W("|---|--:|--:|--:|")
    for disp,fn in ARMS:
        row=[disp]
        for _,bd,_ in MODELS:
            m = combined(bd,fn) if ds=="TOTAL" else baseline_metrics(bd,ds,fn)
            row.append(f(m["t1"]) if m else "—")
        W("| "+" | ".join(row)+" |")

# ---- 2. Full Top-k detail per model ----
for label,bd,_ in MODELS:
    W(f"\n## {label} — full baseline detail (Top-1/3/5/7 %)\n")
    W("| Arm | Dataset | N | Top-1 | Top-3 | Top-5 | Top-7 |")
    W("|---|---|--:|--:|--:|--:|--:|")
    for disp,fn in ARMS:
        for ds,_ in DSETS:
            m=baseline_metrics(bd,ds,fn)
            if m: W(f"| {disp} | {ds} | {m['n']} | {f(m['t1'])} | {f(m['t3'])} | {f(m['t5'])} | {f(m['t7'])} |")
        c=combined(bd,fn)
        if c: W(f"| {disp} | **TOTAL** | {c['n']} | **{f(c['t1'])}** | {f(c['t3'])} | {f(c['t5'])} | {f(c['t7'])} |")

# ---- 3. Selection family ----
def sel(dyn, kind):
    p=f"{dyn}/{kind}_selection_testing_summary.json"
    if not os.path.exists(p): return {}
    r=json.load(open(p))["results_by_combination"]
    o={}
    for k,v in r.items():
        ds="MedQA" if "MedQA" in k else "NEJM_Ext"
        o[ds]=dict(acc=v.get("controller_accuracy",v.get("oracle_accuracy",v.get("random_accuracy"))),
                   ceil=v.get("oracle_ceiling_accuracy"), mean=v.get("mean_architecture_accuracy"))
    return o

W("\n## Selection / routing family (accuracy %, with envelope ceiling)\n")
W("Grid = informed router (no answer). Oracle = answer-informed. Random = uniform. "
  "Ceiling = % where *some* arm is correct (max achievable by perfect routing).\n")
W("| Model | Dataset | Grid | Oracle | Random | Ceiling |")
W("|---|---|--:|--:|--:|--:|")
for label,bd,dyn in MODELS:
    g,o,r = sel(dyn,"grid"), sel(dyn,"oracle"), sel(dyn,"random")
    for ds,_ in DSETS:
        ceil = (o.get(ds) or {}).get("ceil") or (r.get(ds) or {}).get("ceil")
        W(f"| {label} | {ds} | {f((g.get(ds) or {}).get('acc'))} | {f((o.get(ds) or {}).get('acc'))} "
          f"| {f((r.get(ds) or {}).get('acc'))} | {f(ceil)} |")

# ---- 4. Cost ----
def cost(label,bd,dyn):
    if label=="o4-mini":
        # exact figures from OpenAI usage export (flex tier); no per-call log in repo
        return "**\\$1,010** (flex tier, OpenAI billing-confirmed) — 273K calls, 3.09B in (71% cached), 95.7M out incl. reasoning"
    if label=="Flash-Lite": IN_M,IN_H,OUT = 0.125/1e6,0.125/1e6,0.75/1e6  # cache n/a; Flash-Lite list price
    else: IN_M,IN_H,OUT = 0.435/1e6,0.003625/1e6,0.87/1e6                  # v4-pro cache-aware
    c=calls=tin=tout=tc=0
    for p in [f"{bd}/token_usage.jsonl",f"{dyn}/token_usage.jsonl"]:
        if not os.path.exists(p): continue
        for l in open(p):
            try: x=json.loads(l)
            except: continue
            pt,tt,ca=(x.get("prompt_tokens") or 0),(x.get("total_tokens") or 0),(x.get("cached_tokens") or 0)
            ot=max(0,tt-pt)  # generated tokens incl. hidden thinking = true billable output
            c+=(pt-ca)*IN_M+ca*IN_H+ot*OUT; calls+=1; tin+=pt; tout+=ot; tc+=ca
    cache = f", {100*tc/tin:.0f}% cached" if tc else ""
    return f"**\\${c:.0f}** — {calls:,} calls, {tin/1e9:.2f}B in{cache}, {tout/1e6:.0f}M out"

W("\n## Measured cost (per full 8-arm suite)\n")
W("| Model | Cost / tokens |")
W("|---|---|")
for label,bd,dyn in MODELS:
    W(f"| {label} | {cost(label,bd,dyn)} |")
W("\n*Pricing: Flash-Lite \\$0.125/\\$0.75 per M in/out; v4-pro \\$0.435 miss / \\$0.003625 hit in, \\$0.87 out.*\n")

# ---- 5. Interaction / behavioral metrics ----
def ff(x): return f"{x:.3f}" if isinstance(x,(int,float)) else "—"
def allE(bd,fn): return load(bd,"MedQA",fn)+load(bd,"NEJM_Ext",fn)
def avg(e,k):
    v=[x[k] for x in e if isinstance(x.get(k),(int,float)) and not isinstance(x.get(k),bool)]
    return sum(v)/len(v) if v else None
def pct(e,k):
    v=[x[k] for x in e if isinstance(x.get(k),bool)]
    return 100*sum(v)/len(v) if v else None

W("\n## Interaction & behavioral metrics (TOTAL, both datasets, avg per scenario)\n")
for label,bd,_ in MODELS:
    W(f"\n### {label}\n")
    W("| Arm | Patient turns | Doctor Qs | Tests req. | Info density (0–1) | Best emb. sim (0–1) | Emb. sim rank |")
    W("|---|--:|--:|--:|--:|--:|--:|")
    for disp,fn in ARMS:
        e=allE(bd,fn)
        if not e: continue
        W(f"| {disp} | {f(avg(e,'patient_interaction_turns'))} | {f(avg(e,'doctor_questions'))} | "
          f"{f(avg(e,'tests_requested_count'))} | {ff(avg(e,'info_density_score'))} | "
          f"{ff(avg(e,'best_embedding_similarity'))} | {f(avg(e,'best_embedding_similarity_rank'))} |")

W("\n## Arm-specific behavioral metrics (TOTAL)\n")
W("\n**Handoff — specialist switching**\n")
W("| Model | Avg doctors switched |")
W("|---|--:|")
for label,bd,_ in MODELS: W(f"| {label} | {ff(avg(allE(bd,'handoff'),'doctors_switched'))} |")
W("\n**Hierarchical — workers**\n")
W("| Model | Avg workers |")
W("|---|--:|")
for label,bd,_ in MODELS: W(f"| {label} | {ff(avg(allE(bd,'hierarchical'),'num_workers'))} |")
W("\n**Redundant — voting / oracle** (% of scenarios, + avg tiebreakers)\n")
W("| Model | Any doctor correct (oracle) | Vote picked correct | Doctors agreed | Avg tiebreakers |")
W("|---|--:|--:|--:|--:|")
for label,bd,_ in MODELS:
    e=allE(bd,'redundant')
    W(f"| {label} | {f(pct(e,'oracle_is_correct'))} | {f(pct(e,'vote_selected_correct'))} | {f(pct(e,'doctors_agree'))} | {ff(avg(e,'num_tiebreakers'))} |")
W("\n**Adversarial — self-critique**\n")
W("| Model | Avg critic rounds | % diagnosis revised after critique |")
W("|---|--:|--:|")
for label,bd,_ in MODELS:
    e=allE(bd,'adversarial')
    W(f"| {label} | {ff(avg(e,'critic_rounds'))} | {f(pct(e,'diagnosis_revised'))} |")

# ---- 6. Glossary ----
W("\n## Metric definitions\n")
W("- **Top-k accuracy** — % of scenarios where the correct diagnosis appears in the doctor's top-k ranked list. Top-1 = the single final diagnosis.")
W("- **Patient turns / Doctor Qs** — dialogue length before diagnosis (capped per arm: solo/redundant 20, handoff 20/doctor, hierarchical 40 = 2 workers × 20, adversarial 10). Doctor Qs mirrors patient turns.")
W("- **Tests requested** — avg diagnostic tests the doctor ordered. Solo (Minimalist) cannot order tests → blank.")
W("- **Info density (0–1)** — semantic non-redundancy of the doctor's questions (1 = every question adds new info), from SentenceTransformer embeddings of the question set.")
W("- **Best emb. sim (0–1)** — cosine similarity in embedding space between the best of the top-k diagnoses and the ground-truth diagnosis.")
W("- **Emb. sim rank** — position (1 = first) of the top-k entry most similar to ground truth.")
W("- **Doctors switched (handoff)** — avg number of times the case was handed to a different specialist.")
W("- **Oracle / Vote picked correct / Doctors agreed (redundant)** — % where *any* of the 2 doctors was correct (upper bound) / the vote selected a correct list / both doctors produced identical lists.")
W("- **Critic rounds / % revised (adversarial)** — avg self-critique iterations; % of cases where the critique changed the final diagnosis.")
W("- **Grid / Oracle / Random / Ceiling (selection)** — informed router (no answer) / answer-informed selector / uniform-random arm / % where *some* arm is correct (max achievable by perfect per-scenario routing).")

open("results_all_models.md","w",encoding="utf-8",newline="\n").write("\n".join(out))
print("wrote results_all_models.md (", len(out), "lines )")
