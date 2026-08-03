"""Dynamic-Generation framework.

Where dynamics/adjust.py *selects* one of the five hand-written baseline architectures and
tunes its hyperparameters, this module *invents* a novel architecture for each case. An LLM
"architect" (GraphGeneratorAgent) reads the case presentation and emits a pipeline of typed
agent nodes; a deterministic Builder validates and repairs that pipeline against a set of hard
invariants, compiles it into a real LangGraph StateGraph, and runs it on the scenario.

The novelty is the composition: which node types, in what order, how many, and with what loop
caps. Every node is backed by an agent lifted from the baselines (we reuse baselines.adversarial,
whose DoctorAgent is a superset that supports patient interview, specialist consultation, final
diagnosis, AND adversarial critique -- so a single doctor instance can drive every node type).

Hard invariants the Builder guarantees on every build:
  * at least one patient node (engages the PatientAgent);
  * at least one doctor/specialist node -- satisfied by construction, every node drives the doctor;
  * at least one judge node that terminates the system (the pipeline always ends at a terminal
    judge; judges may also appear earlier as confidence gates that can end the run early);
  * heuristic cost <= handoff. Handoff is the most expensive baseline; the Builder estimates the
    worst-case query_model count of the pipeline and trims loop caps until it fits under that
    ceiling.

Isolation note: unlike adjust.py, this module never mutates baseline module globals. Every agent
is constructed with explicit parameters, so there is no snapshot/restore dance and no shared
mutable global state between scenarios -- concurrent runs cannot clobber each other's config.
"""

import os
import re
import sys
import json
import argparse
from datetime import datetime
from typing import TypedDict, Optional

from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# baselines.adversarial supplies the full agent library and the shared helpers. Its DoctorAgent
# is the richest of the five (it alone has respond_to_critique in addition to the patient/
# consultation/final-diagnosis methods), so one doctor class covers every node type we compose.
import baselines.adversarial as agents_mod
# handoff is imported only to read its configuration constants for the cost ceiling; handoff is
# the most expensive baseline and defines the budget a generated graph must not exceed.
import baselines.handoff as handoff_mod

from langgraph.graph import StateGraph, START, END

load_dotenv()

# --- Constants ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_LOG_DIR = os.path.join(SCRIPT_DIR, os.environ.get("LOG_SUBDIR", "logs"))
MODEL_NAME = os.environ.get("MODEL_NAME")
NUM_SCENARIOS = 324

# --- scenario sharding -------------------------------------------------------
# --start/--end split ONE architecture across parallel processes. Each process
# takes a disjoint slice of scenario indices, so they never collide; the normal
# resume logic (skip already-logged IDs) is unaffected. Indices are 0-based and
# --end is exclusive, matching Python slicing.
SHARD_START = 0
SHARD_END = None

def _shard_range(n):
    start = max(0, SHARD_START)
    end = n if SHARD_END is None else min(n, SHARD_END)
    return range(start, end)
# -----------------------------------------------------------------------------


# Run-level doctor budget: caps how many questions the doctor may ask across all patient nodes
# combined (the DoctorAgent enforces this internally and signals exhaustion, which ends a patient
# loop early regardless of that node's loop_cap).
TOTAL_INFERENCES = 20
# Confidence a mid-pipeline judge (a "gate") must reach to finalize and end the run early.
GATE_EPSILON = 0.6

debugg_log = {}

# --- Reused helpers from the baseline library (no reimplementation) ---
query_model = agents_mod.query_model
grade_diagnoses = agents_mod.grade_diagnoses
get_embedding = agents_mod.get_embedding
cosine_similarity = agents_mod.cosine_similarity
calculate_info_density_score = agents_mod.calculate_info_density_score
ScenarioLoader = agents_mod.ScenarioLoader
TOP_K = agents_mod.TOP_K
K_Values = agents_mod.K_Values

# --- Node-type catalogue ---
# Each node type is backed by baseline agents and has a worst-case query_model cost used by the
# Builder's static estimate: `setup` is paid once (first visit), `per_visit` on every visit.
# `loopable` types repeat under a conditional edge until their loop_cap (or an early-stop signal).
# default_cap/max_cap bound the LLM-proposed loop_cap.
NODE_TYPES = {
    "patient":    {"loopable": True,  "setup": 0, "per_visit": 2, "default_cap": 8, "max_cap": TOTAL_INFERENCES},
    "specialist": {"loopable": True,  "setup": 2, "per_visit": 2, "default_cap": 5, "max_cap": 20},
    "critic":     {"loopable": True,  "setup": 0, "per_visit": 2, "default_cap": 2, "max_cap": 6},
    "judge":      {"loopable": False, "setup": 0, "per_visit": 1, "default_cap": 1, "max_cap": 1},
}
# A terminal judge costs 1 (final diagnosis); a gate judge costs 2 (provisional diagnosis + confidence).
JUDGE_TERMINAL_COST = 1
JUDGE_GATE_COST = 2


# --- Logging helpers (mirrors adjust.py) ---
def debug_log(log):
    os.makedirs(BASE_LOG_DIR, exist_ok=True)
    with open(os.path.join(BASE_LOG_DIR, "generate_debug.json"), "w") as f:
        json.dump(log, f, indent=2)


def get_log_file(dataset):
    os.makedirs(BASE_LOG_DIR, exist_ok=True)
    return os.path.join(BASE_LOG_DIR, f"{dataset}_generate_log.json")


def log_scenario_data(data, log_file):
    if isinstance(data.get("timestamp"), datetime):
        data["timestamp"] = data["timestamp"].isoformat()
    existing_data = []
    if os.path.exists(log_file) and os.path.getsize(log_file) > 0:
        with open(log_file, "r") as f:
            existing_data = json.load(f)
            if not isinstance(existing_data, list):
                existing_data = []
    existing_data.append(data)
    with open(log_file, "w") as f:
        json.dump(existing_data, f, indent=2)


def get_completed_scenarios(log_file):
    if not os.path.exists(log_file) or os.path.getsize(log_file) == 0:
        return []
    with open(log_file, "r") as f:
        try:
            data = json.load(f)
            return [e.get("scenario_id") for e in data if e.get("scenario_id") is not None]
        except json.JSONDecodeError:
            return []


# --- Cost model ---
def handoff_ceiling():
    """Worst-case query_model count of the handoff baseline, computed from its live constants.

    Per doctor arc: patient interview (TOTAL_INFERENCES x2) + determine_specialist (2) +
    consultation (CONSULTATION_TURNS x2) + confidence (1), repeated up to SWITCH_CAP times. This is
    the ceiling a generated pipeline must not exceed. Reading the constants off handoff_mod keeps the
    ceiling honest if the baseline is ever retuned."""
    sc = handoff_mod.SWITCH_CAP
    ti = handoff_mod.TOTAL_INFERENCES
    ct = handoff_mod.CONSULTATION_TURNS
    return sc * (ti * 2 + 2 + ct * 2 + 1)


def node_cost(node):
    """Worst-case query_model count for a single (repaired) node."""
    t = node["type"]
    if t == "judge":
        return JUDGE_TERMINAL_COST if node.get("terminal") else JUDGE_GATE_COST
    spec = NODE_TYPES[t]
    return spec["setup"] + spec["per_visit"] * node["loop_cap"]


def heuristic_cost(pipeline):
    """Static worst-case query_model count for the whole pipeline."""
    return sum(node_cost(n) for n in pipeline)


# --- Builder: validate, repair, and compile ---
def _coerce_node(raw):
    """Turn one LLM-proposed node into a clean node dict, or None if its type is unusable."""
    if not isinstance(raw, dict):
        return None
    t = str(raw.get("type", "")).strip().lower()
    if t not in NODE_TYPES:
        return None
    node = {"type": t}
    if NODE_TYPES[t]["loopable"]:
        spec = NODE_TYPES[t]
        try:
            cap = int(raw.get("loop_cap", spec["default_cap"]))
        except (TypeError, ValueError):
            cap = spec["default_cap"]
        node["loop_cap"] = max(1, min(spec["max_cap"], cap))
    return node


def validate_and_repair(raw_pipeline):
    """Repair an arbitrary proposed pipeline into one that satisfies every invariant.

    Returns (pipeline, adjustments) where `adjustments` is a human-readable list of every change the
    Builder made -- this is what "the builder will adjust the design" produces, and it is logged so
    each generated-then-repaired architecture is auditable."""
    adjustments = []

    # 1. Coerce nodes, dropping any with an unknown type.
    pipeline = []
    for raw in (raw_pipeline or []):
        node = _coerce_node(raw)
        if node is None:
            adjustments.append(f"dropped unusable node: {raw!r}")
        else:
            pipeline.append(node)

    # 2. Guarantee a patient node (the only node that engages the PatientAgent); prepend if absent.
    if not any(n["type"] == "patient" for n in pipeline):
        pipeline.insert(0, {"type": "patient", "loop_cap": NODE_TYPES["patient"]["default_cap"]})
        adjustments.append("inserted required patient node (none proposed)")

    # 2.5 Guarantee the patient is interviewed before any judge can terminate the run: if a judge
    # precedes the first patient node, move that patient ahead of it (else a leading confidence gate
    # could finalize before the PatientAgent ever engages).
    first_patient = next(i for i, n in enumerate(pipeline) if n["type"] == "patient")
    first_judge = next((i for i, n in enumerate(pipeline) if n["type"] == "judge"), None)
    if first_judge is not None and first_judge < first_patient:
        pipeline.insert(first_judge, pipeline.pop(first_patient))
        adjustments.append("moved patient node ahead of a preceding judge (interview before any gate)")

    # 3. Guarantee the pipeline ends at a terminal judge. Any earlier judges are confidence gates.
    for n in pipeline:
        if n["type"] == "judge":
            n["terminal"] = False
    if not pipeline or pipeline[-1]["type"] != "judge":
        pipeline.append({"type": "judge", "terminal": True})
        adjustments.append("appended terminal judge to end the system")
    else:
        pipeline[-1]["terminal"] = True

    # 4. Enforce the cost ceiling: trim the largest loop cap until the estimate fits under handoff.
    ceiling = handoff_ceiling()
    cost = heuristic_cost(pipeline)
    while cost > ceiling:
        loopables = [n for n in pipeline if NODE_TYPES[n["type"]]["loopable"] and n["loop_cap"] > 1]
        if not loopables:
            break
        biggest = max(loopables, key=lambda n: n["loop_cap"])
        biggest["loop_cap"] -= 1
        cost = heuristic_cost(pipeline)
        adjustments.append(
            f"trimmed a {biggest['type']} loop_cap to {biggest['loop_cap']} to fit cost ceiling"
        )

    # 4b. If trimming loop caps was not enough, drop non-essential nodes until the cost fits -- never
    # the terminal judge (last node) and never the sole patient. Makes "cost <= handoff" a hard
    # guarantee rather than a best-effort one.
    while heuristic_cost(pipeline) > ceiling:
        droppable = None
        for i in range(len(pipeline) - 2, -1, -1):  # skip the terminal judge at index -1
            n = pipeline[i]
            if n["type"] == "patient" and sum(1 for m in pipeline if m["type"] == "patient") == 1:
                continue
            droppable = i
            break
        if droppable is None:
            adjustments.append(f"WARNING: cost {heuristic_cost(pipeline)} still exceeds ceiling {ceiling}")
            break
        removed = pipeline.pop(droppable)
        adjustments.append(f"dropped {removed['type']} node to fit cost ceiling")

    return pipeline, adjustments


# --- Graph State ---
class GraphState(TypedDict):
    last_message: str          # message passed to the next agent (patient reply, spec reply, ...)
    consult_msg: str           # doctor's latest consultation utterance (fed to the specialist)
    dialogue: list             # running transcript for logging
    visits: dict               # node_id -> times executed (drives loop caps)
    query_count: int           # observed query_model calls (for auditing vs. the estimate)
    diagnoses: list            # final ranked differential once a judge finalizes
    final_diagnosis_full: Optional[str]
    specialist_type: Optional[str]
    done: bool                 # a judge has finalized -> route to END
    early: bool                # the current loopable node signalled early advance


def _parse_diagnoses(final_full):
    if final_full and "DIAGNOSIS READY:" in final_full:
        text = final_full.split("DIAGNOSIS READY:", 1)[-1].strip()
        return [d.strip() for d in text.split("|") if d.strip()][:TOP_K]
    return []


def _diagnostic_confidence(doctor):
    """A gate judge's confidence (0-1) that the doctor's current leading differential is correct."""
    sp = ("You are Dr. Agent. Provide a confidence score between 0 and 1 that your current leading "
          "diagnosis is correct, based on the case so far. Respond with only the number to two "
          "significant figures, e.g. 0.62.")
    pr = (f"Case history:\n{doctor.agent_hist}\nGiven everything so far, output only your confidence "
          f"(0-1) in your current leading diagnosis. No other text.")
    try:
        val = float(re.findall(r"[01]?\.?[0-9]+", query_model(pr, sp))[0])
    except (ValueError, IndexError):
        return 0.0
    # Clamp: a reply like "85%" parses to 85 and would otherwise clear GATE_EPSILON spuriously.
    return max(0.0, min(1.0, val))


def _make_node(node, node_id, agents, scenario):
    """Build the LangGraph node function for one pipeline node, closing over the shared agents."""
    t = node["type"]
    doctor = agents["doctor"]

    def bump_visit(state):
        visits = dict(state["visits"])
        visits[node_id] = visits.get(node_id, 0) + 1
        return visits

    if t == "patient":
        def patient_node(state):
            last = state["last_message"] or "Patient presents with initial information."
            doc_msg, doc_state = doctor.inference_doctor(last, mode="patient")
            dialogue = state["dialogue"] + [{"speaker": "Doctor", "phase": "patient", "text": doc_msg}]
            early = doc_state == "consultation_needed"
            # On consultation_needed the doctor returns without calling query_model, so don't count it.
            qc = state["query_count"] + (0 if early else 1)
            reply = ""
            if not early:
                if "REQUEST TEST" in doc_msg.upper():
                    reply = agents["measurement"].inference_measurement(doc_msg)
                    dialogue.append({"speaker": "Measurement", "phase": "patient", "text": reply})
                else:
                    reply = agents["patient"].inference_patient(doc_msg)
                    dialogue.append({"speaker": "Patient", "phase": "patient", "text": reply})
                    agents["patient"].add_hist(f"Doctor: {doc_msg}\n\nPatient: {reply}")
                qc += 1
            return {"last_message": reply, "dialogue": dialogue, "visits": bump_visit(state),
                    "query_count": qc, "early": early}
        return patient_node

    if t == "specialist":
        slot = f"specialist::{node_id}"
        def specialist_node(state):
            qc = state["query_count"]
            dialogue = state["dialogue"]
            spec_type = state.get("specialist_type")
            # First visit of THIS node: determine the specialist and instantiate the SpecialistAgent
            # (setup cost 2). Keyed per node id so distinct specialist nodes consult distinct
            # specialists rather than silently reusing the first one.
            if agents.get(slot) is None:
                spec_type, reason = doctor.determine_specialist()
                agents[slot] = agents_mod.SpecialistAgent(scenario=scenario, specialty=spec_type)
                qc += 2
                dialogue = dialogue + [{"speaker": "System", "phase": "consult",
                                        "text": f"Consulting {spec_type}: {reason}"}]
            specialist = agents[slot]
            doc_to_spec = state.get("consult_msg") or "Here is my case so far; what are your thoughts?"
            spec_reply = specialist.inference_specialist(doc_to_spec)
            doc_msg, _ = doctor.inference_doctor(spec_reply, mode="consultation")
            qc += 2
            dialogue = dialogue + [
                {"speaker": f"Specialist ({spec_type})", "phase": "consult", "text": spec_reply},
                {"speaker": "Doctor", "phase": "consult", "text": doc_msg},
            ]
            return {"consult_msg": doc_msg, "last_message": doc_msg, "dialogue": dialogue,
                    "visits": bump_visit(state), "query_count": qc, "specialist_type": spec_type,
                    "early": False}
        return specialist_node

    if t == "critic":
        def critic_node(state):
            if agents["critic"] is None:
                agents["critic"] = agents_mod.CriticAgent(scenario=scenario)
            # Feed the critic the doctor's full reasoning trail, not state["last_message"] -- after a
            # patient node the latter holds the PATIENT's reply, which the critic would mislabel as
            # the doctor's. Mirrors how adversarial seeds its CriticAgent with the doctor's agent_hist.
            critique = agents["critic"].inference_critic(doctor.agent_hist or state["last_message"])
            reply = doctor.respond_to_critique(critique)
            dialogue = state["dialogue"] + [
                {"speaker": "Critic", "phase": "critique", "text": critique},
                {"speaker": "Doctor", "phase": "critique", "text": reply},
            ]
            return {"last_message": reply, "dialogue": dialogue, "visits": bump_visit(state),
                    "query_count": state["query_count"] + 2, "early": False}
        return critic_node

    # judge
    def judge_node(state):
        terminal = node.get("terminal", False)
        if terminal:
            final_full = doctor.get_final_diagnosis()
            diagnoses = _parse_diagnoses(final_full)
            dialogue = state["dialogue"] + [{"speaker": "Judge", "phase": "verdict", "text": final_full}]
            return {"final_diagnosis_full": final_full, "diagnoses": diagnoses, "done": True,
                    "dialogue": dialogue, "visits": bump_visit(state),
                    "query_count": state["query_count"] + 1}
        # Gate judge: finalize early only if the doctor is confident enough; otherwise continue.
        final_full = doctor.get_final_diagnosis()
        confidence = _diagnostic_confidence(doctor)
        qc = state["query_count"] + 2
        if confidence >= GATE_EPSILON:
            diagnoses = _parse_diagnoses(final_full)
            dialogue = state["dialogue"] + [{"speaker": "Judge", "phase": "verdict",
                                             "text": f"(confidence {confidence:.2f}) {final_full}"}]
            return {"final_diagnosis_full": final_full, "diagnoses": diagnoses, "done": True,
                    "dialogue": dialogue, "visits": bump_visit(state), "query_count": qc}
        dialogue = state["dialogue"] + [{"speaker": "Judge", "phase": "gate",
                                         "text": f"confidence {confidence:.2f} < {GATE_EPSILON}, continuing"}]
        return {"dialogue": dialogue, "visits": bump_visit(state), "query_count": qc, "done": False}
    return judge_node


def _make_loop_router(node_id, loop_cap):
    def route(state):
        if state.get("early") or state["visits"].get(node_id, 0) >= loop_cap:
            return "advance"
        return "loop"
    return route


def _make_judge_router():
    def route(state):
        return "end" if state.get("done") else "advance"
    return route


def build_graph(pipeline, agents, scenario):
    """Compile a repaired pipeline into a runnable LangGraph StateGraph.

    Loopable nodes get a conditional edge back to themselves (until loop_cap or early-stop); judge
    nodes get a conditional edge to END (terminal, or a satisfied gate) or onward. Returns
    (compiled_app, recursion_limit)."""
    g = StateGraph(GraphState)
    ids = [f"n{i}" for i in range(len(pipeline))]
    for nid, node in zip(ids, pipeline):
        g.add_node(nid, _make_node(node, nid, agents, scenario))

    g.add_edge(START, ids[0])
    for i, (nid, node) in enumerate(zip(ids, pipeline)):
        advance = ids[i + 1] if i + 1 < len(pipeline) else END
        if node["type"] == "judge":
            if node.get("terminal"):
                g.add_conditional_edges(nid, _make_judge_router(), {"end": END})
            else:
                g.add_conditional_edges(nid, _make_judge_router(), {"end": END, "advance": advance})
        elif NODE_TYPES[node["type"]]["loopable"]:
            g.add_conditional_edges(nid, _make_loop_router(nid, node["loop_cap"]),
                                    {"loop": nid, "advance": advance})
        else:
            g.add_edge(nid, advance)

    # Each node execution is one super-step; a loop can execute a node up to loop_cap times.
    recursion_limit = sum(n.get("loop_cap", 1) for n in pipeline) + 2 * len(pipeline) + 25
    return g.compile(), recursion_limit


# --- Generator: the LLM architect ---
class GraphGeneratorAgent(agents_mod.Agent):
    """LLM architect that designs a novel diagnostic pipeline for a single case.

    It sees the case presentation (never the ground-truth diagnosis) and the node-type catalogue,
    and emits a JSON pipeline. The Builder is responsible for making whatever it emits legal, so the
    generator is free to be creative; a parse failure falls back to a minimal valid pipeline."""

    def __init__(self, scenario=None):
        self.last_raw_response = None
        self.last_pipeline = None
        self.last_parsed = None
        super().__init__(scenario)

    def _init_data(self):
        pass

    def case_metadata(self):
        return (f"Objective for doctor: {self.scenario.examiner_information()}\n"
                f"Patient presentation: {self.scenario.patient_information()}")

    def node_catalogue(self):
        return (
            "- patient: the doctor interviews the patient (and may order tests). Loopable; loop_cap is "
            f"the number of question rounds (1-{NODE_TYPES['patient']['max_cap']}).\n"
            "- specialist: the doctor determines and consults a fitting specialist. Loopable; loop_cap "
            f"is the number of consultation rounds (1-{NODE_TYPES['specialist']['max_cap']}).\n"
            "- critic: a skeptical peer reviewer attacks the doctor's reasoning and the doctor responds. "
            f"Loopable; loop_cap is the number of critique rounds (1-{NODE_TYPES['critic']['max_cap']}).\n"
            "- judge: renders a diagnosis. As the LAST node it ends the run with the final diagnosis; "
            "placed earlier it acts as a confidence gate that can end the run early if the doctor is "
            "already confident, otherwise flow continues.")

    def system_prompt(self):
        return (
            "You are the Architect, a meta-level medical AI designer. You do NOT diagnose the patient "
            "yourself. You design a diagnostic PIPELINE: an ordered list of agent nodes that will work "
            "up this specific case. Choose node types and their loop counts to fit the case's "
            "complexity, ambiguity, rarity, and how prone it is to cognitive error -- while keeping the "
            "pipeline no more expensive than necessary. The pipeline must contain at least one patient "
            "node and must end with a judge. Respond ONLY with a single JSON object and nothing else.")

    def _default_pipeline(self):
        """Minimal always-legal architecture: interview the patient, then judge. Cheap fallback."""
        return [{"type": "patient", "loop_cap": NODE_TYPES["patient"]["default_cap"]},
                {"type": "judge"}]

    def inference_generator(self):
        # Static catalogue first, per-case metadata after: keeps the large invariant block a
        # stable prefix across scenarios (prefix-cache friendly).
        prompt = (
            f"Available node types:\n{self.node_catalogue()}\n\n"
            f"Here is the case to design a pipeline for:\n{self.case_metadata()}\n\n"
            f"Design the pipeline best suited to THIS case. Respond ONLY with a JSON object: "
            f'{{"pipeline": [{{"type": "<node type>", "loop_cap": <int>}}, ...], '
            f'"justification": "<one sentence>"}}. The last node must be a judge. Node types must be '
            f"one of: patient, specialist, critic, judge.")
        raw = query_model(prompt, self.system_prompt(), max_tokens=400)
        self.last_raw_response = raw
        self.last_pipeline, self.last_parsed = self._parse_pipeline(raw)
        return self.last_pipeline

    def _parse_pipeline(self, text):
        """Recover a pipeline list from a free-text JSON reply; fall back to the default on failure."""
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
                pipe = obj.get("pipeline")
                if isinstance(pipe, list) and pipe:
                    return pipe, True
            except json.JSONDecodeError:
                pass
        return self._default_pipeline(), False


# --- Scenario runner ---
def _score_run(run_log, diagnoses, scenario, scenario_idx):
    """Fill the standard scoring keys on run_log from the produced differential (reuses baseline
    grading: one LLM-judge grade_diagnoses call, plus embedding similarity and info-density)."""
    run_log["top_K diagnoses"] = diagnoses

    try:
        pred_embed = [get_embedding(d.strip().lower()) for d in diagnoses[:TOP_K]]
    except Exception:
        pred_embed = None
    try:
        true_embed = get_embedding(scenario.diagnosis_information().strip().lower())
    except Exception:
        true_embed = None

    # Single grading call (adversarial's grade_diagnoses, shared with the baselines): the
    # matched rank determines every Top_k verdict (correct iff rank <= k).
    matched, rank = grade_diagnoses(diagnoses, scenario.diagnosis_information())
    for k in K_Values:
        sliced = diagnoses[:min(k, len(diagnoses))]
        is_correct = rank is not None and rank <= k
        run_log[f"Top_{k}"] = sliced
        run_log[f"Top_{k} is_correct"] = is_correct
        if is_correct:
            run_log[f"Top_{k} correct rank"] = rank
        if k == TOP_K:
            run_log["is_correct"] = is_correct
            run_log["final_doctor_diagnosis"] = matched if is_correct else (diagnoses[0] if diagnoses else None)
            run_log["final_diagnosis_is_correct"] = is_correct

    if pred_embed is not None and true_embed is not None:
        sims = [cosine_similarity(p, true_embed) for p in pred_embed]
        run_log["embedding_similarity"] = sims
        run_log["best_embedding_similarity"] = max(sims) if sims else None
        if sims:
            run_log["best_embedding_similarity_rank"] = sims.index(max(sims)) + 1
    else:
        run_log["embedding_similarity"] = None
        run_log["best_embedding_similarity"] = None
        run_log["best_embedding_similarity_rank"] = None

    run_log["info_density_score"] = float(calculate_info_density_score(run_log["dialogue_history"]))
    return run_log


def run_generate_scenario(scenario, dataset, scenario_idx):
    """Dynamic-Generation single scenario: design -> build -> run -> score.

    The generator designs a pipeline, the Builder repairs it and compiles a StateGraph, we invoke the
    graph, then score the resulting differential with the same grading the baselines use. Returns the
    standard (run_log, is_correct), augmented with the generated pipeline and the Builder's edits."""
    generator = GraphGeneratorAgent(scenario=scenario)
    raw_pipeline = generator.inference_generator()
    pipeline, adjustments = validate_and_repair(raw_pipeline)

    agents = {
        "doctor": agents_mod.DoctorAgent(scenario=scenario, max_infs=TOTAL_INFERENCES),
        "patient": agents_mod.PatientAgent(scenario=scenario),
        "measurement": agents_mod.MeasurementAgent(scenario=scenario),
        "critic": None,
    }
    app, recursion_limit = build_graph(pipeline, agents, scenario)

    init_state = {
        "last_message": "", "consult_msg": "", "dialogue": [], "visits": {}, "query_count": 0,
        "diagnoses": [], "final_diagnosis_full": None, "specialist_type": None,
        "done": False, "early": False,
    }
    final_state = app.invoke(init_state, config={"recursion_limit": recursion_limit})

    run_log = {
        "timestamp": datetime.now(),
        "model": MODEL_NAME,
        "dataset": dataset,
        "scenario_id": scenario_idx,
        "correct_diagnosis": scenario.diagnosis_information(),
        "dialogue_history": final_state.get("dialogue", []),
        "final_doctor_diagnosis": None,
        "top_K diagnoses": None,
        "top_K": TOP_K,
        "is_correct": None,
        "embedding_similarity": None,
        "best_embedding_similarity": None,
        # Generation-specific provenance:
        "generated_pipeline": pipeline,
        "builder_adjustments": adjustments,
        "heuristic_cost": heuristic_cost(pipeline),
        "cost_ceiling": handoff_ceiling(),
        "observed_query_count": final_state.get("query_count", 0),
        "generation_fallback": not generator.last_parsed,
        "generator_response": generator.last_raw_response,
        "specialist_type": final_state.get("specialist_type"),
    }

    diagnoses = final_state.get("diagnoses", []) or []
    run_log = _score_run(run_log, diagnoses, scenario, scenario_idx)
    return run_log, run_log.get("is_correct", False)


def run_generate_experiment(dataset, max_scenarios=NUM_SCENARIOS):
    """Resumable loop over a dataset; each case is designed, built, run, and logged. A single bad
    case is recorded to the debug log and skipped rather than aborting the batch."""
    scenario_loader = ScenarioLoader(dataset=dataset)
    log_file = get_log_file(dataset)
    completed = get_completed_scenarios(log_file)
    total_simulated = 0

    for scenario_idx in _shard_range(min(NUM_SCENARIOS, max_scenarios)):
        if scenario_idx in completed:
            continue
        scenario = scenario_loader.get_scenario(id=scenario_idx)
        if scenario is None:
            continue
        try:
            run_log, _ = run_generate_scenario(scenario, dataset, scenario_idx)
        except Exception:
            import traceback
            debugg_log[f"{dataset}_scenario_{scenario_idx}_error"] = traceback.format_exc()
            continue
        log_scenario_data(run_log, log_file)
        total_simulated += 1

    return (len(completed) + total_simulated) > 0


def main():
    parser = argparse.ArgumentParser(description="Run medical diagnosis simulation with generated architectures")
    parser.add_argument("--dataset", choices=["MedQA", "NEJM", "NEJM_Ext", "all"], default="all",
                        help="Which dataset to use (default: all)")
    parser.add_argument("--bias", help="Specific bias to test (default: test all biases)")
    parser.add_argument("--scenarios", type=int, default=NUM_SCENARIOS,
                        help=f"Number of scenarios to run per combination (default: {NUM_SCENARIOS})")
    parser.add_argument('--start', type=int, default=0,
                      help='Shard: first scenario index, 0-based inclusive (default: 0)')
    parser.add_argument('--end', type=int, default=None,
                      help='Shard: last scenario index, exclusive (default: all)')
    args = parser.parse_args()

    global SHARD_START, SHARD_END
    SHARD_START, SHARD_END = args.start, args.end

    datasets_to_test = ["MedQA", "NEJM_Ext"] if args.dataset == "all" else [args.dataset]

    summary = {
        "start_time": datetime.now().isoformat(),
        "completed_combinations": 0,
        "total_combinations": len(datasets_to_test),
        "results_by_combination": {},
    }

    for dataset in datasets_to_test:
        completed = False
        try:
            completed = run_generate_experiment(dataset, args.scenarios)
        except Exception:
            import traceback
            traceback.print_exc()

        combination_key = f"{dataset}_generate"
        log_file = get_log_file(dataset)
        if os.path.exists(log_file):
            with open(log_file, "r") as f:
                results = json.load(f)
                correct_count = sum(1 for e in results if e.get("is_correct", False))
                total_count = len(results)
                summary["results_by_combination"][combination_key] = {
                    "completed": completed,
                    "scenarios_run": total_count,
                    "correct_diagnoses": correct_count,
                    "accuracy": (correct_count / total_count) * 100 if total_count > 0 else 0,
                }
            if completed:
                summary["completed_combinations"] += 1

    summary["end_time"] = datetime.now().isoformat()
    summary["total_duration_seconds"] = (datetime.fromisoformat(summary["end_time"]) -
                                         datetime.fromisoformat(summary["start_time"])).total_seconds()
    with open(os.path.join(BASE_LOG_DIR, "generate_testing_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    debug_log(debugg_log)


if __name__ == "__main__":
    main()
