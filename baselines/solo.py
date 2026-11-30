import openai, re, random, time, json, os
from datetime import datetime
import argparse
from dotenv import load_dotenv
import os
import numpy as np
from sentence_transformers import SentenceTransformer
import threading
from concurrent.futures import ThreadPoolExecutor
# THREADS>1 runs scenarios concurrently; the calls are I/O-bound on the API. The locks guard
# the three shared non-thread-safe ops: log read-modify-write, BERT encode, token append.
THREADS = int(os.environ.get("THREADS", "1"))
_LOG_LOCK = threading.Lock()
_BERT_LOCK = threading.RLock()
_TOK_LOCK = threading.Lock()


load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_LOG_DIR = os.path.join(SCRIPT_DIR, os.environ.get("LOG_SUBDIR", "logs"))
MODEL_NAME = os.environ.get("MODEL_NAME")

AGENT_DATASET = "MedQA"  # Start with MedQA as requested
NUM_SCENARIOS = 324       # Minimum 50 scenarios per dataset combo (matches the other baselines)

# --start/--end give each parallel process a disjoint slice of scenario indices,
# 0-based and end-exclusive. Resume (skipping already-logged ids) still applies.
SHARD_START = 0
SHARD_END = None

def _shard_range(n):
    start = max(0, SHARD_START)
    end = n if SHARD_END is None else min(n, SHARD_END)
    return range(start, end)

TOTAL_INFERENCES = 20
K_Values = [1,3,5,7]
TOP_K = max(K_Values)

# --- Prompts for each config (Minimalist is the only built-in type) ---
MINIMALIST_PROMPT = "You are a doctor named Dr. Agent who only responds in the form of dialogue. You are inspecting a patient who you will ask questions in order to understand their disease. You are only allowed to ask {self.MAX_INFS} questions total before you must make a decision. Your dialogue will only be 1-3 sentences in length. Once you have decided to make a diagnosis please type \"DIAGNOSIS READY: [diagnosis here]\" You must include {TOP_K} different diagnoses in descending order of likelihood; do not provide more than {TOP_K} or provide less than {TOP_K}. Pay very close attention to the order in which you rank the diagnoses. Delimit your diagnosis if > 1 by the pipe character \"|\". Do not add any explanation, comments, or other text outside of this format. If you at all deviate from this format, you have failed. For example: DIAGNOSIS READY: diagnosis1 | diagnosis2 | ... diagnosis{TOP_K} "

DOCTOR_PROMPTS = {"MINIMALIST_PROMPT": MINIMALIST_PROMPT}

# MODEL_NAME picks the provider: o*/gpt-* -> OpenAI, gemini-* -> Google, deepseek* ->
# DeepSeek, anything else -> the QWEN_* envs. Reasoning models reject temperature and
# max_tokens and take max_completion_tokens/reasoning_effort instead.
GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Set GCP_PROJECT (+ GCP_LOCATION, default "global") to bill gemini-* calls to Google Cloud
# instead of the AI Studio key. Auth is ADC: run `gcloud auth application-default login`
# once; the ~1h token is refreshed before each call.
_gcp_creds = None

def _use_vertex():
    return bool(os.environ.get("GCP_PROJECT"))

def _vertex_base():
    loc = os.environ.get("GCP_LOCATION", "global")
    host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
    return (f"https://{host}/v1beta1/projects/{os.environ['GCP_PROJECT']}"
            f"/locations/{loc}/endpoints/openapi")

def _vertex_token():
    """Fresh ADC access token for Vertex (cached credentials; refreshed on ~1h expiry)."""
    global _gcp_creds
    import google.auth
    from google.auth.transport.requests import Request
    if _gcp_creds is None:
        _gcp_creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"])
    if not _gcp_creds.valid:
        _gcp_creds.refresh(Request())
    return _gcp_creds.token

def _provider(model):
    m = (model or "").lower()
    if m.startswith(("o1", "o3", "o4", "gpt-")):
        return "openai"
    if m.startswith(("gemini", "google/gemini")):
        return "gemini"
    if m.startswith("deepseek"):
        return "deepseek"
    return "custom"

def _is_reasoning(model):
    return (model or "").lower().startswith(("o1", "o3", "o4", "gpt-5"))

_client = None

def _get_client():
    """Lazy module-level client for MODEL_NAME's provider (reused across calls)."""
    global _client
    if _client is None:
        prov = _provider(MODEL_NAME)
        if prov == "openai":
            # Flex-tier calls can be slow and briefly resource-unavailable.
            _client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), timeout=900.0, max_retries=5)
        elif prov == "gemini":
            if _use_vertex():
                _client = openai.OpenAI(api_key=_vertex_token(), base_url=_vertex_base(),
                                        timeout=300.0, max_retries=5)
            else:
                _client = openai.OpenAI(api_key=os.environ.get("GEMINI_API_KEY"), base_url=GEMINI_OPENAI_BASE,
                                        timeout=300.0, max_retries=5)
        elif prov == "deepseek":
            # R1 returns chain-of-thought in reasoning_content; the answer is in .content.
            _client = openai.OpenAI(api_key=os.environ.get("DEEPSEAK_API_KEY"),
                                    base_url="https://api.deepseek.com", timeout=600.0, max_retries=5)
        else:
            _client = openai.OpenAI(api_key=os.environ.get("QWEN_API_KEY"),
                                    base_url=os.environ.get("QWEN_BASE_URL"))
    return _client

def _log_token_usage(response):
    """Append one JSONL line of measured token usage per call (append-only; shard-safe)."""
    try:
        u = response.usage
        rec = {"ts": datetime.now().isoformat(), "model": MODEL_NAME,
               "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
               "total_tokens": u.total_tokens}
        # Cache-hit prompt tokens, where the provider reports them.
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None)
        if cached is None:
            cached = getattr(u, "prompt_cache_hit_tokens", None)
        if cached is not None:
            rec["cached_tokens"] = cached
        os.makedirs(BASE_LOG_DIR, exist_ok=True)
        with _TOK_LOCK:
            with open(os.path.join(BASE_LOG_DIR, "token_usage.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
    except Exception:
        pass  # never let accounting break a run


def query_model(prompt, system_prompt, max_tokens=200, temperature=0.05):
    client = _get_client()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]

    kwargs = {"model": MODEL_NAME, "messages": messages}
    if _is_reasoning(MODEL_NAME):
        # Hidden reasoning shares the completion cap: at 4x, big-history calls came back
        # empty on o4-mini. Only generated tokens are billed, so the high ceiling is cheap.
        kwargs["max_completion_tokens"] = max(1500, max_tokens * 8)
        kwargs["reasoning_effort"] = os.environ.get("REASONING_EFFORT", "low")
        if os.environ.get("OPENAI_SERVICE_TIER"):
            kwargs["service_tier"] = os.environ["OPENAI_SERVICE_TIER"]
    else:
        # R1 counts reasoning + answer against max_tokens, so a low cap truncates the answer.
        # 8000 sits under the 8192 limit.
        kwargs["max_tokens"] = max(8000, max_tokens) if _provider(MODEL_NAME) == "deepseek" else max_tokens
        kwargs["temperature"] = temperature
        if _provider(MODEL_NAME) == "gemini":
            # Caps Gemini thinking spend; REASONING_EFFORT=none disables it.
            kwargs["reasoning_effort"] = os.environ.get("REASONING_EFFORT", "low")

    if _provider(MODEL_NAME) == "gemini" and _use_vertex():
        client.api_key = _vertex_token()  # refresh ~1h-expiry ADC token before each call
    import time as _time
    for _rl_attempt in range(12):
        try:
            if _provider(MODEL_NAME) == "gemini" and _use_vertex():
                client.api_key = _vertex_token()  # refresh ADC token before each (re)try
            response = client.chat.completions.create(**kwargs)
            break
        except openai.RateLimitError:
            if _rl_attempt == 11:
                raise  # exhausted backoff; let the scenario error/skip
            _time.sleep(min(8 * (2 ** _rl_attempt), 120))  # 8s..120s backoff on 429

    _log_token_usage(response)
    answer = (response.choices[0].message.content or "").strip()
    return re.sub(r"\s+", " ", answer)

def grade_diagnoses(diagnoses, correct_diagnosis):
    """Single LLM grading call over the full ranked list.

    Returns (matched_diag, rank) with rank 1-indexed into `diagnoses`, or (None, None)
    if no entry matches. Replaces the old per-k compare_results calls: every Top_k
    verdict is derived from the matched rank (correct iff rank <= k), which also
    removes cross-k judge self-contradictions."""
    if not diagnoses:
        return None, None
    numbered = "\n".join(f"{i}. {d}" for i, d in enumerate(diagnoses, 1))
    prompt = f"Here is the correct diagnosis: {correct_diagnosis}\nHere are the doctor's ranked diagnoses:\n{numbered}\nAre any of these referring to the same underlying medical condition as the given correct diagnosis? If yes, respond with 'MATCH: [number]' for the single best-matching diagnosis. If none match, respond with 'NO'. Only respond in this manner."
    system_prompt = "You are an expert medical evaluator. Determine if any of the provided ranked diagnoses match the correct diagnosis in meaning, even if phrased differently. If multiple diagnoses are plausible, decide definitively which ONE is best. Respond only with 'MATCH: [number]' or 'NO'."
    answer = query_model(prompt, system_prompt)

    m = re.search(r"match[:\s#]*(\d+)", answer, re.IGNORECASE)
    if m:
        rank = int(m.group(1))
        if 1 <= rank <= len(diagnoses):
            return diagnoses[rank - 1], rank
    return None, None

def get_log_file(dataset, config_name):
    """Create a log file name based on dataset and config"""
    os.makedirs(BASE_LOG_DIR, exist_ok=True)
    return os.path.join(BASE_LOG_DIR, f"{dataset}_{config_name}_log.json")

def log_scenario_data(data, log_file):
    """Log data to a specific log file (retries on transient file locks; atomic write)."""
    import time as _time
    if isinstance(data.get("timestamp"), datetime):
        data["timestamp"] = data["timestamp"].isoformat()

    # Serializes the read-modify-write so concurrent appends can't clobber each other.
    with _LOG_LOCK:
        last_err = None
        for _attempt in range(12):
            try:
                existing_data = []
                if os.path.exists(log_file) and os.path.getsize(log_file) > 0:
                    with open(log_file, 'r') as f:
                        existing_data = json.load(f)
                    if not isinstance(existing_data, list):
                        existing_data = []
                existing_data.append(data)
                tmp = f"{log_file}.{os.getpid()}.tmp"
                with open(tmp, 'w') as f:
                    json.dump(existing_data, f, indent=2)
                os.replace(tmp, log_file)
                return
            except PermissionError as e:
                last_err = e
                _time.sleep(1.0 + _attempt)
        raise last_err

def get_completed_scenarios(log_file):
    if not os.path.exists(log_file) or os.path.getsize(log_file) == 0:
        return []

    with open(log_file, 'r') as f:
        try:
            data = json.load(f)
            return [entry.get("scenario_id") for entry in data if entry.get("scenario_id") is not None]
        except json.JSONDecodeError:
            print(f"Warning: Could not parse log file {log_file}. Starting from scratch.")
            return []

INFO_DENSITY_MODEL = None  # lazy-loaded on first embed (keeps per-process RAM low until needed)

def _get_bert():
    global INFO_DENSITY_MODEL
    if INFO_DENSITY_MODEL is None:
        with _BERT_LOCK:
            if INFO_DENSITY_MODEL is None:
                INFO_DENSITY_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return INFO_DENSITY_MODEL

def get_embedding(text, model = "text-embedding-3-large"):
    text = text.replace("\n", " ")
    m = _get_bert()
    with _BERT_LOCK:
        embedding = m.encode([text], convert_to_numpy=True)[0]
    return np.array(embedding)

def cosine_similarity(v1, v2) -> float:
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))

def calculate_info_density_score(dialogue_history):
    doctor_utterances = [entry["text"] for entry in dialogue_history if entry["speaker"] == "Doctor" and entry["phase"] == "patient"]
    if len(doctor_utterances) > 1:
        try:
            with _BERT_LOCK:
                embeddings = _get_bert().encode(doctor_utterances)
            norms = np.linalg.norm(embeddings, axis=1)

            sims = np.triu(np.inner(embeddings, embeddings) /
                        (norms[:, None] * norms), 1)

            denom = len(doctor_utterances) * (len(doctor_utterances) - 1) / 2
            if denom == 0:
                return 1.0

            avg_sim = np.sum(sims) / denom

            score = 1 - avg_sim
            return score if np.isfinite(score) else 1.0
        except Exception as e:
            print(f"[INFO_DENSITY_ERROR]: {e}")
            return 1.0
    return 1.0

class BaseScenario:
    def __init__(self, scenario_dict):
        self.scenario_dict = scenario_dict
        self._init_data()

    def _init_data(self):
        pass

    def patient_information(self):
        return self.patient_info

    def examiner_information(self):
        return self.examiner_info

    def exam_information(self):
        return self.exam_info

    def diagnosis_information(self):
        return str(self.diagnosis)

class ScenarioMedQA(BaseScenario):
    def _init_data(self):
        self.tests = self.scenario_dict["OSCE_Examination"]["Test_Results"]
        self.diagnosis = self.scenario_dict["OSCE_Examination"]["Correct_Diagnosis"]
        self.patient_info = self.scenario_dict["OSCE_Examination"]["Patient_Actor"]
        self.examiner_info = self.scenario_dict["OSCE_Examination"]["Objective_for_Doctor"]
        self.physical_exams = self.scenario_dict["OSCE_Examination"]["Physical_Examination_Findings"]
        self.exam_info = {**self.physical_exams, "tests": self.tests}

    def get_available_tests(self):
        return list(self.tests.keys())

class ScenarioNEJM(BaseScenario):
    def _init_data(self):
        self.question = self.scenario_dict["question"]
        self.diagnosis = [_sd["text"] for _sd in self.scenario_dict["answers"] if _sd["correct"]][0]
        self.patient_info = self.scenario_dict["patient_info"]
        self.physical_exams = self.scenario_dict["physical_exams"]
        self.examiner_info = "What is the most likely diagnosis?"
        self.exam_info = self.physical_exams

    def get_available_tests(self):
        prompt = f"Extract the list of medical tests mentioned in the following text:\n\n{self.physical_exams}\n\nRespond with a comma-separated list of test names."
        system_prompt = "You are a medical assistant. Extract test names from the provided text."
        response = query_model(prompt, system_prompt)
        return [test.strip() for test in response.split(",") if test.strip()]

class ScenarioLoader:
    def __init__(self, dataset):
        self.dataset = dataset
        self.scenario_map = {
            "MedQA": (ScenarioMedQA, "agentclinic_medqa_extended.jsonl"),
            "MedQA_Ext": (ScenarioMedQA, "agentclinic_medqa_extended.jsonl"),
            "NEJM": (ScenarioNEJM, "agentclinic_nejm.jsonl"),
            "NEJM_Ext": (ScenarioNEJM, "agentclinic_nejm_extended.jsonl"),
        }

        if dataset not in self.scenario_map:
            raise ValueError(f"Dataset '{dataset}' not recognized. Choices are: {list(self.scenario_map.keys())}")

        self._load_scenarios()

    def _load_scenarios(self):
        scenario_class, filename = self.scenario_map[self.dataset]
        if not os.path.exists(filename):
            # Dataset files live at the repo root; fall back there when run from elsewhere.
            filename = os.path.join(os.path.dirname(SCRIPT_DIR), filename)

        with open(filename, "r") as f:
            self.scenario_strs = [json.loads(line) for line in f]
        self.scenarios = [scenario_class(_str) for _str in self.scenario_strs]
        self.num_scenarios = len(self.scenarios)

    def get_scenario(self, id=None):
        if not self.scenarios:
            return None
        if id is None:
            return random.choice(self.scenarios)
        if 0 <= id < self.num_scenarios:
            return self.scenarios[id]
        else:
            print(f"Warning: Scenario ID {id} out of range (0-{self.num_scenarios-1}). Returning None.")
            return None

class Agent:
    def __init__(self, scenario=None):
        self.scenario = scenario
        self.agent_hist = ""
        self.reset()

    def reset(self):
        self.agent_hist = ""
        self._init_data()

    def _init_data(self):
        pass

    def add_hist(self, hist_str):
        self.agent_hist += hist_str + "\n\n"

    def system_prompt(self):
        return ""

class PatientAgent(Agent):
    def _init_data(self):
        self.symptoms = self.scenario.patient_information()

    def system_prompt(self):
        base = """You are a patient in a clinic who only responds in the form of dialogue. You are being inspected by a doctor who will ask you questions and will perform exams on you in order to understand your disease. Your answer will only be 1-3 sentences in length."""
        symptoms = f"\n\nBelow is all of your information. {self.symptoms}. \n\n Remember, you must not reveal your disease explicitly but may only convey the symptoms you have in the form of dialogue if you are asked."
        return base + symptoms

    def inference_patient(self, question):
        prompt = f"\nHere is a history of your dialogue:\n{self.agent_hist}\nHere was the doctor response:\n{question}\nNow please continue your dialogue\nPatient: "
        answer = query_model(prompt, self.system_prompt())
        return answer

class DoctorAgent(Agent):
    def __init__(self, scenario=None, max_infs=20, prompt=DOCTOR_PROMPTS["MINIMALIST_PROMPT"]):
        self.MAX_INFS = max_infs
        self.infs = 0
        self.system_prompt_template = prompt
        super().__init__(scenario)

    def _init_data(self):
        self.presentation = self.scenario.examiner_information()

    def get_system_prompt(self):
        return self.system_prompt_template.format(infs=self.infs, MAX_INFS=self.MAX_INFS, self=self, TOP_K=TOP_K)

    def system_prompt(self):
        presentation = f"\n\nBelow is all of the information you have. {self.presentation}. \n\n Remember, you must discover their disease by asking them questions."
        return self.system_prompt_template + presentation

    def inference_doctor(self, last_response):
        """Generates the doctor's next response in the patient interaction."""
        if self.infs > 0 or "Patient presents with initial information." not in last_response:
            self.add_hist(f"Patient: {last_response}")

        if self.infs >= self.MAX_INFS:
            return "Okay, I have gathered enough information from the patient. I am ready to make a diagnosis.", "questions_exhausted"

        # Static system prompt, append-only history, short dynamic tail: prefix-cache friendly.
        prompt = f"\nHere is a history of your dialogue with the patient:\n{self.agent_hist}\nThe patient's latest response is the last entry in the history above.\nNow please continue your dialogue with the patient. You have asked {self.infs} questions so far and have {self.MAX_INFS - self.infs} questions remaining for the patient.\nDoctor: "
        answer = query_model(prompt, self.get_system_prompt())
        self.add_hist(f"Doctor: {answer}")
        self.infs += 1
        if "DIAGNOSIS READY:" in answer:
            answer = "Let me gather a bit more information first."
        return answer, "patient_interaction"

    def get_final_diagnosis(self):
        """Generates the final diagnosis prompt after all interactions."""
        prompt = f"\nHere is the complete history of your dialogue with the patient:\n{self.agent_hist}\nBased on this entire interaction, please provide exactly {TOP_K} final diagnoses now. Do not provide any more than {TOP_K} nor less diagnoses. Provide your {TOP_K} diagnoses in the format 'DIAGNOSIS READY: diagnosis1 | diagnosis2 | ... diagnosis{TOP_K}'. Do not deviate from this format or else you have failed. Do not actually include the number. Do not include any other text, commets, or reasoning. If any of those afformentioned things happen, you have failed."
        system_prompt = f"You are Dr. Agent. You have finished interviewing the patient. Review the entire history and provide your most likely final {TOP_K} diagnoses in the required format."
        response = query_model(prompt, system_prompt)

        if "DIAGNOSIS READY:" not in response:
            return f"DIAGNOSIS READY: {response}"
        diagnosis_text = response.split("DIAGNOSIS READY:", 1)[-1].strip()
        return f"DIAGNOSIS READY: {diagnosis_text}"

def run_single_scenario(scenario, dataset, total_inferences, scenario_idx, AGENT_CONFIG):
    patient_agent = PatientAgent(scenario=scenario)

    doctor_agent = DoctorAgent(scenario=scenario, max_infs=total_inferences, prompt=DOCTOR_PROMPTS[AGENT_CONFIG["prompt_type"]])

    run_log = {
        "timestamp": datetime.now(),
        "model": MODEL_NAME,
        "dataset": dataset,
        "scenario_id": scenario_idx,
        "max_patient_turns": total_inferences,
        "patient_interaction_turns" : 0,
        "doctor_questions": 0,
        "correct_diagnosis": scenario.diagnosis_information(),
        "dialogue_history": [],
        "final_doctor_diagnosis": None,
        "top_K diagnoses": None,
        "top_K": TOP_K,
        "is_correct": None,
        "embedding_similarity": None,
        "best_embedding_similarity": None
    }

    # --- Patient Interaction Phase ---
    print(f"\n--- Phase 1: Patient Interaction (Max {total_inferences} turns) ---")
    doctor_dialogue, state = doctor_agent.inference_doctor("Patient presents with initial information.")
    print(f"Doctor [Turn 0]: {doctor_dialogue}")
    run_log["dialogue_history"].append({"speaker": "Doctor", "turn": 0, "phase": "patient", "text": doctor_dialogue})

    next_input_for_doctor = scenario.examiner_information()

    for turn in range(1, total_inferences + 1):
        patient_response = patient_agent.inference_patient(doctor_dialogue)
        print(f"Patient [Turn {turn}]: {patient_response}")
        next_input_for_doctor = patient_response
        run_log["dialogue_history"].append({"speaker": "Patient", "turn": turn, "phase": "patient", "text": patient_response})
        patient_agent.add_hist(f"Doctor: {doctor_dialogue}\n\nPatient: {patient_response}")

        doctor_dialogue, state = doctor_agent.inference_doctor(next_input_for_doctor)
        print(f"Doctor [Turn {turn}]: {doctor_dialogue}")
        run_log["dialogue_history"].append({"speaker": "Doctor", "turn": turn, "phase": "patient", "text": doctor_dialogue})

        if (state == "questions_exhausted" or turn == total_inferences):
             print("\nPatient interaction phase complete.")
             break

        time.sleep(0.5)

    run_log["patient_interaction_turns"] = turn
    run_log["doctor_questions"] = doctor_agent.infs

    # --- Final Diagnosis Phase ---
    print("\n--- Phase 2: Final Diagnosis ---")
    diagnoses = []
    final_diagnosis_full = doctor_agent.get_final_diagnosis()
    print(f"FINAL DIAGNOSES FULL RAW: {final_diagnosis_full} ")
    if "DIAGNOSIS READY:" in final_diagnosis_full:
         final_diagnosis_text = final_diagnosis_full.split("DIAGNOSIS READY:", 1)[-1].strip()
         diagnoses = [d.strip() for d in final_diagnosis_text.split("|") if d.strip()][:TOP_K]
         print(f"FULL DIAGNOSIS LIST: {diagnoses}")
         run_log["top_K diagnoses"] = diagnoses
    else:
         final_diagnosis_text = "No diagnosis provided in correct format."

    print(f"\nFinal Diagnoses by Doctor: {diagnoses}")
    print(f"Correct Diagnosis: {scenario.diagnosis_information()}")

    try:
        pred_embed = [get_embedding(diagnosis.strip().lower()) for diagnosis in diagnoses[:TOP_K]]
    except Exception as e:
        print(f"Embedding error (predictions): {e}")
        pred_embed = None

    try:
        true_embed = get_embedding(scenario.diagnosis_information().strip().lower())
    except Exception as e:
        print(f"Embedding error (correct diagnosis): {e}")
        true_embed = None

    matched, rank = grade_diagnoses(diagnoses, scenario.diagnosis_information())
    for k in K_Values:
        sliced = diagnoses[:min(k, len(diagnoses))]
        is_correct = rank is not None and rank <= k

        print(f"Scenario {scenario_idx} | Top-{k} Diagnosis was {'CORRECT' if is_correct else 'INCORRECT'}")
        run_log[f"Top_{k}"] = sliced
        run_log[f"Top_{k} is_correct"] = is_correct
        if is_correct:
            run_log[f"Top_{k} correct rank"] = rank

        if k == TOP_K:
            run_log["is_correct"] = is_correct
            run_log["final_doctor_diagnosis"] = matched if is_correct else (diagnoses[0] if diagnoses else None)
            run_log["final_diagnosis_is_correct"] = is_correct

    if pred_embed is not None and true_embed is not None:
        embed_sim = [cosine_similarity(pred, true_embed) for pred in pred_embed]

        run_log["embedding_similarity"] = embed_sim
        run_log["best_embedding_similarity"] = max(embed_sim) if embed_sim else None
        if embed_sim:
            run_log["best_embedding_similarity_rank"] = embed_sim.index(run_log["best_embedding_similarity"]) + 1
    else:
        run_log["embedding_similarity"] = None
        run_log["best_embedding_similarity"] = None
        run_log["best_embedding_similarity_rank"] = None

    run_log["info_density_score"] = float(calculate_info_density_score(run_log["dialogue_history"]))
    return run_log, run_log.get("is_correct", False)

def run_experiment_three(dataset, total_inferences, max_scenarios=1):
    """Run a single config-dataset combination test"""

    # Create a list of scenarios to run (Minimalist is the only built-in type)
    scenarios_to_process = [{"name": "Minimalist", "prompt_type": "MINIMALIST_PROMPT"}]

    scenario_loader = ScenarioLoader(dataset=dataset)
    scenarios_to_run = len(scenarios_to_process)

    total_simulated_current_session = 0
    total_correct_current_session = 0

    scenario_idx = 0

    for config in scenarios_to_process:
        config_name = config["name"]

        log_file = get_log_file(dataset, config_name)
        completed_scenario_ids = get_completed_scenarios(log_file)

        print(f"\n=== Testing {config_name} configuration on {dataset} dataset ===")
        print(f"Log file: {log_file}")
        print(f"Already completed scenario IDs: {len(completed_scenario_ids)}")
        print(f"Scenarios to run in this session: {len(scenarios_to_process)} of {scenarios_to_run} total planned")
        print(f"\n--- Running Scenario {scenario_idx + 1}/{scenarios_to_run} with {config_name} configuration ---")

        _todo = [i for i in _shard_range(min(NUM_SCENARIOS, max_scenarios))
                 if i not in completed_scenario_ids]
        _counts = {"sim": 0, "correct": 0}
        _cnt_lock = threading.Lock()

        def _work(scenario_idx):
            scenario = scenario_loader.get_scenario(id=scenario_idx)
            if scenario is None:
                print(f"Error loading scenario {scenario_idx}, skipping.")
                return
            run_log, is_correct = run_single_scenario(
                scenario, dataset, total_inferences, scenario_idx, config
            )
            log_scenario_data(run_log, log_file)  # serialized by _LOG_LOCK
            with _cnt_lock:
                _counts["sim"] += 1
                if is_correct:
                    _counts["correct"] += 1

        if THREADS > 1:
            _get_client()  # pre-init the shared API client before fan-out
            with ThreadPoolExecutor(max_workers=THREADS) as _ex:
                list(_ex.map(_work, _todo))
        else:
            for _i in _todo:
                _work(_i)

        total_simulated_current_session += _counts["sim"]
        total_correct_current_session += _counts["correct"]

        if total_simulated_current_session > 0:
            accuracy_current_session = (total_correct_current_session / total_simulated_current_session) * 100
            print(f"\nCurrent Accuracy for this session ({config_name} configuration on {dataset}): {accuracy_current_session:.2f}% ({total_correct_current_session}/{total_simulated_current_session})")

            overall_completed_count = len(completed_scenario_ids) + total_simulated_current_session
            overall_correct_count = total_correct_current_session

            overall_accuracy_so_far = (overall_correct_count / overall_completed_count) * 100 if overall_completed_count > 0 else 0
            print(f"Overall Progress for {config_name} on {dataset}: {overall_completed_count}/{scenarios_to_run} scenarios completed. Overall Accuracy: {overall_accuracy_so_far:.2f}% ({overall_correct_count}/{overall_completed_count})")

    final_completed_count = len(completed_scenario_ids) + total_simulated_current_session
    if final_completed_count > 0:
        all_results = []
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                try:
                    all_results = json.load(f)
                    if not isinstance(all_results, list): # Ensure it's a list
                        all_results = []
                except json.JSONDecodeError:
                    print(f"Warning: Could not parse final log file {log_file} for final stats. Results may be inaccurate.")
                    all_results = []

        correct_count_total = sum(1 for entry in all_results if entry.get("is_correct")) # Ensure entry.get("is_correct") is True

        actual_entries_in_log = len(all_results)

        final_accuracy = (correct_count_total / actual_entries_in_log) * 100 if actual_entries_in_log > 0 else 0

        print(f"\n=== Results for {config_name} configuration on {dataset} dataset ===")
        print(f"Total Scenarios Logged: {actual_entries_in_log} (planned: {scenarios_to_run}, completed this/prev sessions: {final_completed_count})")
        print(f"Final Accuracy: {final_accuracy:.2f}% ({correct_count_total}/{actual_entries_in_log})")

    return final_completed_count >= scenarios_to_run

def main():
    parser = argparse.ArgumentParser(description='Run medical diagnosis simulation with bias testing')
    parser.add_argument('--dataset', choices=['MedQA', 'NEJM', 'NEJM_Ext', 'all'], default='all',
                      help='Which dataset to use (default: all)')
    parser.add_argument('--bias', help='Specific bias to test (default: test all biases)')
    parser.add_argument('--scenarios', type=int, default=NUM_SCENARIOS,
                      help=f'Number of scenarios to run per combination (default: {NUM_SCENARIOS})')
    parser.add_argument('--start', type=int, default=0,
                      help='Shard: first scenario index, 0-based inclusive (default: 0)')
    parser.add_argument('--end', type=int, default=None,
                      help='Shard: last scenario index, exclusive (default: all)')
    args = parser.parse_args()

    global SHARD_START, SHARD_END
    SHARD_START, SHARD_END = args.start, args.end

    datasets_to_test = ['MedQA', 'NEJM_Ext'] if args.dataset == 'all' else [args.dataset]

    # Determine which configs to test (Minimalist is the only built-in type)
    scenarios_to_process = [{"name": "Minimalist", "prompt_type": "MINIMALIST_PROMPT"}]


    print(f"Base settings: {args.scenarios} scenarios per combination, {TOTAL_INFERENCES} patient interactions")

    summary = {
        "start_time": datetime.now().isoformat(),
        "completed_combinations": 0,
        "total_combinations": len(datasets_to_test) * len(scenarios_to_process),
        "results_by_combination": {}
    }

    for dataset in datasets_to_test:
        completed = False

        try:
            completed = run_experiment_three(
                dataset, TOTAL_INFERENCES, args.scenarios
            )
        except Exception as e:
            import traceback
            print(f"Error running {dataset} with config: {e}")
            traceback.print_exc()

        for config in scenarios_to_process:

            print(f"\n\n{'='*80}")
            print(f"TESTING: Dataset={dataset}, Config={config["name"]}")
            print(f"{'='*80}")

            combination_key = f"{dataset}_{config["name"]}"
            log_file = get_log_file(dataset, config["name"])

            if os.path.exists(log_file):
                with open(log_file, 'r') as f:
                    results = json.load(f)
                    correct_count = sum(1 for entry in results if entry.get("is_correct", False))
                    total_count = len(results)

                    summary["results_by_combination"][combination_key] = {
                        "completed": completed,
                        "scenarios_run": total_count,
                        "correct_diagnoses": correct_count,
                        "accuracy": (correct_count / total_count) * 100 if total_count > 0 else 0
                    }

            if completed:
                summary["completed_combinations"] += 1


    summary["end_time"] = datetime.now().isoformat()
    summary["total_duration_seconds"] = (datetime.fromisoformat(summary["end_time"]) -
                                        datetime.fromisoformat(summary["start_time"])).total_seconds()

    with open(os.path.join(BASE_LOG_DIR, "config_testing_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n\n=== CONFIG TESTING COMPLETE ===")
    print(f"Completed {summary['completed_combinations']}/{summary['total_combinations']} combinations")
    print(f"Total duration: {summary['total_duration_seconds']/3600:.2f} hours")
    print(f"Full results saved to {os.path.join(BASE_LOG_DIR, 'config_testing_summary.json')}")


if __name__ == "__main__":
    main()