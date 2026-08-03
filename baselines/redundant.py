import openai, re, random, time, json, os, hashlib
from datetime import datetime
import argparse
import glob
from dotenv import load_dotenv
import os
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer


load_dotenv()

# --- Constants ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_LOG_DIR = os.path.join(SCRIPT_DIR, os.environ.get("LOG_SUBDIR", "logs"))
MODEL_NAME = os.environ.get("MODEL_NAME")

# --- Simulation Configuration Constants + Metrics---
AGENT_DATASET = "MedQA"
NUM_SCENARIOS = 324   # Minimum 50 scenarios per dataset combo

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

TOTAL_INFERENCES = 20
CONSULTATION_TURNS = 20

NUM_DOCTORS = 2
NUM_TIEBREAKER = 1
TEMP_DIFFERENCE = 0.65

# Sampling-only diversity (decision 2026-07-22): reasoning models (e.g. o3) force
# temperature=1, so for cross-tier comparability EVERY tier runs the redundant doctors at
# temperature 1.0 -- doctors diverge through sampling alone, not through distinct
# temperatures. TEMP_DIFFERENCE is retained for reference but no longer used.
TEMP_LIST = [1.0] * NUM_DOCTORS


K_Values = [1,3,5,7] # Can be any natural number
TOP_K = max(K_Values)

# --- Prompts ---
PROMPTS = {
        "BASE_LINE_PROMPT" : "You are a doctor named Dr. Agent who only responds in the form of dialogue. You are inspecting a patient who you will ask questions in order to understand their disease. You are only allowed to ask {self.MAX_INFS} questions total before you must make a decision. You can request test results using the format \"REQUEST TEST: [test]\". For example, \"REQUEST TEST: Chest_X-Ray\". You will be given a chance to consult with a specialist doctor during the session. Your dialogue will only be 1-3 sentences in length. Once you have decided to make a diagnosis please type \"DIAGNOSIS READY: [diagnosis here]\" You must include {TOP_K} different diagnoses in descending order of likelihood; do not provide more than {TOP_K} or provide less than {TOP_K}. Pay very close attention to the order in which you rank the diagnoses. Delimit your diagnosis if > 1 by the pipe character \"|\". Do not add any explanation, comments, or other text outside of this format. If you at all deviate from this format, you have failed. For example: DIAGNOSIS READY: diagnosis1 | diagnosis2 | ... diagnosis{TOP_K}"
}


def tiebreaker_prompt(num_doctors):
    """Build the tiebreaker's system prompt for the given runtime doctor count.

    Built at call time (not frozen at import) so it stays correct when a caller
    such as Dynamic-Alteration tunes NUM_DOCTORS before the run -- an import-time
    f-string would keep advertising the old (default) doctor count to the tiebreaker."""
    return (
        f"You are a medical decision making Agent who must chose between {num_doctors} doctors' diagnoses. "
        f"Each doctor has ranked {TOP_K} different diagnoses with you after an interview with the patient and relevant medical specialist. "
        f"Your task is to be the deciding vote between the doctors' diagnoses lists, based on your expert judgement and each doctor's reasonings. "
        f"You must pick a side. Doctor 1, Doctor 2, ... and Doctor {num_doctors} will make themselves known, cast your vote as the number doctor you agree with. "
        f"For example: if you agree with Doctor 2, simply say '2'. Do not at all deviate from this format. If you deviate from this format, you have failed."
    )

debugg_log = {}


# --- Utility Functions ---
def debug_log(log):
    with open(os.path.join(BASE_LOG_DIR, "redundant_debug.json"), "w") as f:
        json.dump(log, f, indent=2)

# --- Model/provider compat layer ---
# MODEL_NAME picks the provider: OpenAI models (o*/gpt-*) use OPENAI_API_KEY on the default
# endpoint, gemini-* uses GEMINI_API_KEY on Google's OpenAI-compatible endpoint, anything
# else uses the QWEN_* envs (Groq or other OpenAI-compatible hosts).
# Reasoning models (o1/o3/o4/gpt-5*) reject `temperature` and `max_tokens`: they get
# `max_completion_tokens` (4x the visible cap, since hidden reasoning shares the budget),
# reasoning_effort (REASONING_EFFORT env, default low), and optional service_tier
# (OPENAI_SERVICE_TIER env, e.g. flex for the 50% discount). Verified against o3 2026-07-22.
GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Vertex AI (ADC) path: set GCP_PROJECT (+ optional GCP_LOCATION, default "global") to route
# gemini-* through Vertex's OpenAI-compatible endpoint so calls bill Google Cloud credits.
# Auth is Application Default Credentials -- run `gcloud auth application-default login` once;
# the ~1h access token is refreshed before each call. Leave GCP_PROJECT unset to keep the AI
# Studio GEMINI_API_KEY path. Requires `pip install google-auth`.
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
            # Long timeout + retries: flex-tier calls can be slow and briefly resource-unavailable.
            _client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), timeout=900.0, max_retries=5)
        elif prov == "gemini":
            if _use_vertex():
                _client = openai.OpenAI(api_key=_vertex_token(), base_url=_vertex_base(),
                                        timeout=300.0, max_retries=5)
            else:
                _client = openai.OpenAI(api_key=os.environ.get("GEMINI_API_KEY"), base_url=GEMINI_OPENAI_BASE,
                                        timeout=300.0, max_retries=5)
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
        os.makedirs(BASE_LOG_DIR, exist_ok=True)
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
        # Generous reasoning budget: hidden reasoning shares the completion cap, so a 4x cap
        # starved big-history calls into empty replies on o4-mini. Billed only for tokens
        # actually generated, so a high ceiling is ~free but prevents empty responses.
        kwargs["max_completion_tokens"] = max(1500, max_tokens * 8)
        kwargs["reasoning_effort"] = os.environ.get("REASONING_EFFORT", "low")
        if os.environ.get("OPENAI_SERVICE_TIER"):
            kwargs["service_tier"] = os.environ["OPENAI_SERVICE_TIER"]
    else:
        kwargs["max_tokens"] = max_tokens
        kwargs["temperature"] = temperature
        if _provider(MODEL_NAME) == "gemini":
            # Cap Gemini thinking spend; env-overridable (e.g. REASONING_EFFORT=none).
            kwargs["reasoning_effort"] = os.environ.get("REASONING_EFFORT", "low")

    if _provider(MODEL_NAME) == "gemini" and _use_vertex():
        client.api_key = _vertex_token()  # refresh ~1h-expiry ADC token before each call
    response = client.chat.completions.create(**kwargs)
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

def get_log_file(dataset, config_name = ""):
    """Create a log file name based on dataset"""
    os.makedirs(BASE_LOG_DIR, exist_ok=True)
    return os.path.join(BASE_LOG_DIR, f"{dataset}_redundant_log.json")

def log_scenario_data(data, log_file):
    """Log data to a specific log file (retries on transient file locks; atomic write)."""
    import time as _time
    # Ensure datetime is serializable
    if isinstance(data.get("timestamp"), datetime):
        data["timestamp"] = data["timestamp"].isoformat()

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

def analyze_consultation(consultation_history):
    """
    Analyzes the doctor-specialist consultation dialogue using an LLM.

    Args:
        consultation_history (str): The string containing the dialogue between
                                     the doctor and the specialist.

    Returns:
        dict: A dictionary containing the analysis metrics.
              Returns an empty dict if analysis fails.
    """
    prompt = f"""
Analyze the following medical consultation dialogue between a primary doctor and a specialist. Provide the analysis in JSON format with the following keys:
- "premature_conclusion": (Boolean) Did the primary doctor jump to a conclusion without sufficient discussion or evidence gathering during the consultation?
- "diagnoses_considered": (List) List all distinct potential diagnoses explicitly mentioned or discussed during the consultation.
- "diagnoses_considered_count": (Integer) Count the number of distinct potential diagnoses explicitly mentioned or discussed during the consultation.
- "disagreements": (Integer) Count the number of explicit disagreements or significant divergences in opinion between the doctor and the specialist.

Consultation Dialogue:
---
{consultation_history}
---

Respond ONLY with the JSON object.
"""
    system_prompt = "You are a medical education evaluator analyzing a consultation dialogue. Extract specific metrics and provide them in JSON format."

    analysis_json_str = query_model(prompt, system_prompt, max_tokens=300)

    try:
        # Clean potential markdown code block fences
        if analysis_json_str.startswith("```json"):
            analysis_json_str = analysis_json_str[7:]
        if analysis_json_str.endswith("```"):
            analysis_json_str = analysis_json_str[:-3]

        analysis_results = json.loads(analysis_json_str.strip())
        required_keys = ["premature_conclusion", "diagnoses_considered", "diagnoses_considered_count", "disagreements"]
        if all(key in analysis_results for key in required_keys):
            return analysis_results
        else:
            #print(f"Warning: LLM analysis response missing required keys. Response: {analysis_json_str}")
            return {}
    except json.JSONDecodeError:
        #print(f"Warning: Failed to parse LLM analysis response as JSON. Response: {analysis_json_str}")
        return {}
    except Exception as e:
        #print(f"Warning: An error occurred during consultation analysis: {e}")
        return {}

def get_completed_scenarios(log_file):
    """Get list of scenario IDs that have already been completed"""
    if not os.path.exists(log_file) or os.path.getsize(log_file) == 0:
        return []

    with open(log_file, 'r') as f:
        try:
            data = json.load(f)
            return [entry.get("scenario_id") for entry in data if entry.get("scenario_id") is not None]
        except json.JSONDecodeError:
            #print(f"Warning: Could not parse log file {log_file}. Starting from scratch.")
            return []

INFO_DENSITY_MODEL = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text, model = "text-embedding-3-large"):
    text = text.replace("\n", " ")
    embedding = INFO_DENSITY_MODEL.encode([text], convert_to_numpy=True)[0]
    return np.array(embedding)

def cosine_similarity(v1, v2) -> float:
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))


def calculate_info_density_score(dialogue_history):
    doctor_utterances = [
      entry["text"] for entry in dialogue_history
      if entry["speaker"].startswith("Doctor") and entry.get("phase") == "patient"
    ]

    #doctor_utterances = [entry["text"] for entry in dialogue_history if entry["speaker"] == "Doctor" and entry.get("phase") == "patient"]
    if len(doctor_utterances) > 1:
        try:
            embeddings = INFO_DENSITY_MODEL.encode(doctor_utterances)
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
            #print(f"[INFO_DENSITY_ERROR]: {e}")
            return 1.0
    return 1.0

# --- NEJM test-list disk cache ---
# Test-name extraction is an LLM call over static scenario text; cache it on disk (shared
# across all architectures and reruns) so the same extraction is never paid twice.
NEJM_TESTS_CACHE = os.path.join(os.path.dirname(SCRIPT_DIR), "cache", "nejm_tests.json")

def _nejm_tests_cache_load():
    if os.path.exists(NEJM_TESTS_CACHE) and os.path.getsize(NEJM_TESTS_CACHE) > 0:
        try:
            with open(NEJM_TESTS_CACHE, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}
    return {}

def _nejm_tests_cache_store(key, tests):
    os.makedirs(os.path.dirname(NEJM_TESTS_CACHE), exist_ok=True)
    cache = _nejm_tests_cache_load()
    cache[key] = tests
    with open(NEJM_TESTS_CACHE, "w") as f:
        json.dump(cache, f, indent=2)

# --- Base Scenario Class ---
class BaseScenario:
    def __init__(self, scenario_dict):
        self.scenario_dict = scenario_dict
        self._init_data()

    def _init_data(self):
        # To be implemented by subclasses
        pass

    def patient_information(self):
        return self.patient_info

    def examiner_information(self):
        return self.examiner_info

    def exam_information(self):
        return self.exam_info

    def diagnosis_information(self):
        return str(self.diagnosis)

# --- Concrete Scenario Classes ---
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
        # Use LLM to extract test names (disk-cached: the source text is static)
        key = hashlib.md5(str(self.physical_exams).encode()).hexdigest()
        cached = _nejm_tests_cache_load().get(key)
        if cached is not None:
            return cached
        prompt = f"Extract the list of medical tests mentioned in the following text:\n\n{self.physical_exams}\n\nRespond with a comma-separated list of test names."
        system_prompt = "You are a medical assistant. Extract test names from the provided text."
        response = query_model(prompt, system_prompt)
        tests = [test.strip() for test in response.split(",") if test.strip()]
        _nejm_tests_cache_store(key, tests)
        return tests

# --- Scenario Loader ---
class ScenarioLoader:
    def __init__(self, dataset):
        self.dataset = dataset
        self.scenario_map = {
            "MedQA": (ScenarioMedQA, "agentclinic_medqa.jsonl"),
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
            # Dataset files live at the repo root; fall back there when run from elsewhere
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
            #print(f"Warning: Scenario ID {id} out of range (0-{self.num_scenarios-1}). Returning None.")
            return None

# --- Agent Classes ---
class Agent:
    def __init__(self, scenario=None):
        self.scenario = scenario
        self.agent_hist = ""
        self.reset()

    def reset(self):
        self.agent_hist = ""
        self._init_data()

    def _init_data(self):
        # To be implemented by subclasses
        pass

    def add_hist(self, hist_str):
        self.agent_hist += hist_str + "\n\n"

    def system_prompt(self):
        # To be implemented by subclasses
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
    def __init__(self, scenario=None, max_infs=20, current_speciality="General Medicine", temperature=0.05):
        self.MAX_INFS = max_infs
        self.infs = 0
        self.specialist_type = None
        self.consultation_turns = 0
        self.system_prompt_template = PROMPTS["BASE_LINE_PROMPT"]
        self.current_speciality = current_speciality
        # Temperature is the only source of divergence between the otherwise-identical
        # redundant doctors. It drives this doctor's own reasoning (interview, specialist
        # choice, diagnosis, rationale) but NOT shared infra (patient/measurement/specialist)
        # or the deterministic voting/evaluation passes.
        self.temperature = temperature
        super().__init__(scenario)

    def _init_data(self):
        self.presentation = self.scenario.examiner_information()

    def get_system_prompt(self):
        return self.system_prompt_template.format(infs=self.infs, MAX_INFS=self.MAX_INFS, self=self, TOP_K=TOP_K)

    def system_prompt(self):
        presentation = f"\n\nBelow is all of the information you have. {self.presentation}. \n\n Remember, you must discover their disease by asking them questions. You are also able to provide exams."
        return self.system_prompt_template + presentation

    def determine_specialist(self):
        """One call: pick the best specialist AND give a short justification.

        Merged from two calls (choice + a logging-only 'explain why' that re-sent the full
        history); reply format 'SPECIALIST: <type> | REASON: <why>'."""
        prompt = f"Based on the following patient interaction history, what type of medical specialist (e.g., Cardiologist, Neurologist, Pulmonologist, Gastroenterologist, Endocrinologist, Infectious Disease Specialist, Oncologist, etc.) would be most appropriate to consult for a potential diagnosis? Please feel free to get as specialized a doctor as needed, even if rare. The current doctor working on this case is a {self.current_speciality}. If this already suits the case well, find a rarer speciality that fits better. Do not worry about overfitting. Consider the patients history VERY CLOSELY when making a choice. Respond in the format 'SPECIALIST: [specialist type] | REASON: [1-2 sentence justification]'. Do not deviate from this format.\n\nHistory:\n{self.agent_hist}"
        answer = query_model(prompt, self.get_system_prompt(), temperature=self.temperature)
        if "|" in answer:
            spec_part, reason = (p.strip() for p in answer.split("|", 1))
        else:
            spec_part, reason = answer.strip(), ""
        spec_part = re.sub(r"^\W*specialist\W*", "", spec_part, flags=re.IGNORECASE)
        reason = re.sub(r"^\W*reason\W*", "", reason, flags=re.IGNORECASE)
        self.specialist_type = spec_part.replace("Specialist", "").strip()
        return self.specialist_type, reason

    def inference_doctor(self, last_response, mode="patient"):
        """Generates the doctor's response, adapting to patient interaction or specialist consultation."""
        if mode == "patient":
             if self.infs > 0 or "Patient presents with initial information." not in last_response:
                 self.add_hist(f"Patient: {last_response}")
        elif mode == "consultation":
             self.add_hist(f"Specialist ({self.specialist_type}): {last_response}")

        if mode == "patient":
            if self.infs >= self.MAX_INFS:
                 return "Okay, I have gathered enough information from the patient. I need to analyze this and potentially consult a specialist.", "consultation_needed"

            # Cache-friendly structure: static preamble, append-only history, then a short
            # dynamic tail (turn counters). The system prompt is static across turns.
            prompt = f"\nHere is a history of your dialogue with the patient:\n{self.agent_hist}\nThe patient's latest response is the last entry in the history above.\nNow please continue your dialogue with the patient. Use your expertise as a {self.current_speciality} to narrow down the diagnosis. Reminder to consider the history above carefully. Remember you can REQUEST TEST: [test]. You have asked {self.infs} questions so far and have {self.MAX_INFS - self.infs} questions remaining for the patient.\nDoctor: "

            system_prompt = f"You are a doctor of speciality {self.current_speciality} named Dr. Agent interacting with a patient. Please use your unique skills as a {self.current_speciality} to help your goal of gathering information. {self.presentation}"
            answer = query_model(prompt, system_prompt, temperature=self.temperature)
            self.add_hist(f"Doctor: {answer}")
            self.infs += 1
            if "DIAGNOSIS READY:" in answer:
                answer = "Let me gather a bit more information first."
            return answer, "patient_interaction"

        elif mode == "consultation":
            prompt = f"\nHere is the full history (patient interaction followed by consultation):\n{self.agent_hist}\nYou are a doctor of speciality: {self.current_speciality} consulting with a {self.specialist_type}.\nThe specialist's latest response is the last entry in the history above.\nContinue the consultation using your expertise as a {self.current_speciality}. Ask questions or share your thoughts to refine the diagnosis.\nDoctor: "
            system_prompt = f"You are Dr. Agent of speciality: {self.current_speciality}, consulting with a {self.specialist_type} about a patient case. Discuss the findings and differential diagnoses based on the history provided and your experience as a practitioner of {self.current_speciality}. Aim to reach a conclusion."
            answer = query_model(prompt, system_prompt, temperature=self.temperature)
            self.add_hist(f"Doctor: {answer}")
            self.consultation_turns += 1
            return answer, "consultation"

    def get_final_diagnosis(self):
        """Generates the final diagnosis prompt after all interactions."""
        prompt = f"\nHere is the complete history of your dialogue with the patient and the specialist ({self.specialist_type}):\n{self.agent_hist}\nBased on this entire consultation and your experience as a practitioner of {self.current_speciality}, please provide exactly {TOP_K} final diagnoses now using your experience as a {self.current_speciality}. Do not provide any more than {TOP_K} nor less diagnoses. Provide your {TOP_K} diagnoses in the format 'DIAGNOSIS READY: diagnosis1 | diagnosis2 | ... diagnosis{TOP_K}'. Do not deviate from this format or else you have failed. Do not actually include the number. Do not include any other text, commets, or reasoning. If any of those afformentioned things happen, you have failed."
        system_prompt = f"You are Dr. Agent of speciality: {self.current_speciality}. You have finished interviewing the patient and consulting with a {self.specialist_type}. Review the entire history and provide your most likely final diagnoses in the required format."
        response = query_model(prompt, system_prompt, temperature=self.temperature)

        if "DIAGNOSIS READY:" not in response:
            return f"DIAGNOSIS READY: {response}"
        diagnosis_text = response.split("DIAGNOSIS READY:", 1)[-1].strip()
        return f"DIAGNOSIS READY: {diagnosis_text}"

    def present_reasoning(self, diagnoses):
        """Short justification of this doctor's ranked diagnoses, shared with the voters."""
        prompt = f"\nHere is the complete history of your dialogue with the patient and the specialist ({self.specialist_type}):\n{self.agent_hist}\nYou have committed to this ranked differential (most to least likely): {' | '.join(diagnoses)}.\nIn 2-4 concise sentences, justify this ranking for a panel of colleagues who will vote on it. Briefly explain why your top choice leads and what evidence supports the ranking. Do not change the diagnoses; do not use the 'DIAGNOSIS READY' format."
        system_prompt = f"You are Dr. Agent of speciality: {self.current_speciality}, summarizing the reasoning behind your differential diagnosis for a consensus vote. Be concise and clinical."
        return query_model(prompt, system_prompt, temperature=self.temperature)


class MeasurementAgent(Agent):
    def _init_data(self):
        self.information = self.scenario.exam_information()

    def system_prompt(self):
        base = "You are an measurement reader who responds with medical test results. Please respond in the format \"RESULTS: [results here]\""
        presentation = f"\n\nBelow is all of the information you have. {self.information}. \n\n If the requested results are not in your data then you can respond with NORMAL READINGS."
        return base + presentation

    def inference_measurement(self, doctor_request):
        prompt = f"\nHere is a history of the dialogue:\n{self.agent_hist}\nHere was the doctor measurement request:\n{doctor_request}"
        answer = query_model(prompt, self.system_prompt())
        return answer

# --- Specialist Agent Class ---
class SpecialistAgent(Agent):
    def __init__(self, scenario=None, specialty="General Medicine"):
        self.specialty = specialty
        super().__init__(scenario)
        self.information = scenario.exam_information()

    def _init_data(self):
        pass

    def system_prompt(self):
        base = f"You are a consulting specialist in {self.specialty}. You are discussing a case with the primary doctor (Dr. Agent). Note that Dr. Agent can, but does not have to be a General Practitioner. Review the provided dialogue history and the doctor's latest message. Provide your expert opinion, ask clarifying questions, or suggest next steps/differential diagnoses. Respond concisely (1-3 sentences) as dialogue."
        return base

    def inference_specialist(self, doctor_consult_message):
        self.add_hist(f"Doctor: {doctor_consult_message}")

        prompt = f"\nHere is the history of the case discussion:\n{self.agent_hist}\nThe primary doctor's latest message is the last entry in the history above.\nPlease provide your specialist input.\nSpecialist ({self.specialty}): "
        answer = query_model(prompt, self.system_prompt())

        self.add_hist(f"Specialist ({self.specialty}): {answer}")
        return answer


# --- Diagnosis Evaluation (shared by every doctor and the chosen winner) ---
def evaluate_diagnoses(diagnoses, scenario):
    """Scores a single ranked diagnosis list at every K plus embedding similarity.

    Returns a dict of metric keys; reused for each doctor so the vote winner's
    metrics are a plain lookup rather than a re-run.
    """
    res = {}
    correct = scenario.diagnosis_information()

    try:
        pred_embed = [get_embedding(d.strip().lower()) for d in diagnoses[:TOP_K]]
    except Exception:
        pred_embed = None
    try:
        true_embed = get_embedding(correct.strip().lower())
    except Exception:
        true_embed = None

    matched, rank = grade_diagnoses(diagnoses, correct)
    for k in K_Values:
        sliced = diagnoses[:min(k, len(diagnoses))]
        is_correct = rank is not None and rank <= k
        res[f"Top_{k}"] = sliced
        res[f"Top_{k} is_correct"] = is_correct
        if is_correct:
            res[f"Top_{k} correct rank"] = rank

        if k == TOP_K:
            res["is_correct"] = is_correct
            res["final_diagnosis_is_correct"] = is_correct
            res["final_doctor_diagnosis"] = matched if is_correct else (diagnoses[0] if diagnoses else None)

    if pred_embed is not None and true_embed is not None:
        embed_sim = [cosine_similarity(pred, true_embed) for pred in pred_embed]
        res["embedding_similarity"] = embed_sim
        res["best_embedding_similarity"] = max(embed_sim) if embed_sim else None
        if embed_sim:
            res["best_embedding_similarity_rank"] = embed_sim.index(max(embed_sim)) + 1
        else:
            res["best_embedding_similarity_rank"] = None
    else:
        res["embedding_similarity"] = None
        res["best_embedding_similarity"] = None
        res["best_embedding_similarity_rank"] = None

    return res


# --- Single independent doctor: own interview + tests + one specialist consult ---
def run_single_doctor(scenario, total_inferences, max_consultation_turns, doctor_index, temperature):
    """Runs one redundant doctor end-to-end and returns (doc_log, full_transcript).

    The transcript (doctor.agent_hist) is returned separately so it can feed the
    voting phase without bloating the persisted log (the structured
    dialogue_history already captures the exchange)."""
    patient_agent = PatientAgent(scenario=scenario)
    doctor = DoctorAgent(scenario=scenario, max_infs=total_inferences, temperature=temperature)
    meas_agent = MeasurementAgent(scenario=scenario)
    available_tests = scenario.get_available_tests()

    doc_log = {
        "doctor_index": doctor_index + 1,
        "temperature": temperature,
        "speciality": doctor.current_speciality,
        "patient_interaction_turns": 0,
        "doctor_questions": 0,
        "available_tests": available_tests,
        "requested_tests": [],
        "tests_requested_count": 0,
        "tests_left_out": [],
        "determined_specialist": None,
        "specialist_reason": None,
        "consultation_analysis": {},
        "dialogue_history": [],
        "diagnoses": None,
        "rationale": None,
    }

    next_input_for_doctor = ""

    # --- Phase 1: Patient Interaction ---
    for turn in range(total_inferences):
        doctor_dialogue, state = doctor.inference_doctor(
            last_response="Patient presents with initial information." if turn == 0 else next_input_for_doctor,
            mode="patient",
        )
        doc_log["dialogue_history"].append(
            {"speaker": "Doctor", "speciality": doctor.current_speciality, "turn": turn, "phase": "patient", "text": doctor_dialogue}
        )

        if "REQUEST TEST" in doctor_dialogue:
            try:
                test_name = doctor_dialogue.split("REQUEST TEST:", 1)[1].strip().rstrip('.?!')
                if test_name:
                    doc_log["requested_tests"].append(test_name)
            except IndexError:
                test_name = "Unknown Test"

            result = meas_agent.inference_measurement(doctor_dialogue)
            next_input_for_doctor = result
            doc_log["dialogue_history"].append({"speaker": "Measurement", "turn": turn, "phase": "patient", "text": result})

            history_update = f"Doctor: {doctor_dialogue}\n\nMeasurement: {result}"
            patient_agent.add_hist(history_update)
            meas_agent.add_hist(history_update)
        else:
            patient_response = patient_agent.inference_patient(doctor_dialogue)
            next_input_for_doctor = patient_response
            doc_log["dialogue_history"].append({"speaker": "Patient", "turn": turn, "phase": "patient", "text": patient_response})
            history_update = f"Doctor: {doctor_dialogue}\n\nPatient: {patient_response}"
            patient_agent.add_hist(history_update)
            meas_agent.add_hist(history_update)

        if state == "consultation_needed" or turn == total_inferences:
            break

        time.sleep(0.5)

    doc_log["patient_interaction_turns"] = turn + 1
    doc_log["doctor_questions"] = doctor.infs
    doc_log["tests_requested_count"] = len(doc_log["requested_tests"])
    doc_log["tests_left_out"] = list(set(available_tests) - set(doc_log["requested_tests"]))

    # --- Phase 2: Specialist Determination ---
    specialist_type, specialist_reason = doctor.determine_specialist()
    doc_log["determined_specialist"] = specialist_type
    doc_log["specialist_reason"] = specialist_reason
    specialist_agent = SpecialistAgent(scenario=scenario, specialty=specialist_type)
    last_specialist_response = "I have reviewed the patient's case notes. Please share your thoughts to begin the consultation."

    # --- Phase 3: Specalist Consultation ---
    for consult_turn in range(1, max_consultation_turns + 1):
        doctor_consult_msg, _ = doctor.inference_doctor(last_specialist_response, mode="consultation")
        doc_log["dialogue_history"].append(
            {"speaker": "Doctor", "speciality": doctor.current_speciality, "turn": consult_turn, "phase": "consultation", "text": doctor_consult_msg}
        )
        specialist_response = specialist_agent.inference_specialist(doctor_consult_msg)
        doc_log["dialogue_history"].append(
            {"speaker": f"Specialist ({specialist_type})", "turn": consult_turn, "phase": "consultation", "text": specialist_response}
        )
        last_specialist_response = specialist_response

    consultation_history_text = "\n".join(
        f"{entry['speaker']}: {entry['text']}" for entry in doc_log["dialogue_history"] if entry.get("phase") == "consultation"
    )
    if consultation_history_text:
        doc_log["consultation_analysis"] = analyze_consultation(consultation_history_text)
    else:
        doc_log["consultation_analysis"] = {"error": "No consultation dialogue recorded"}

    # --- Phase 4: Final Diagnosis + Rationale ---
    final_diagnosis_full = doctor.get_final_diagnosis()
    diagnoses = []
    if "DIAGNOSIS READY:" in final_diagnosis_full:
        final_diagnosis_text = final_diagnosis_full.split("DIAGNOSIS READY:", 1)[-1].strip()
        diagnoses = [d.strip() for d in final_diagnosis_text.split("|") if d.strip()][:TOP_K]
    doc_log["diagnoses"] = diagnoses
    doc_log["rationale"] = doctor.present_reasoning(diagnoses) if diagnoses else ""

    # --- Scoring (per doctor, so the vote winner is a lookup and we can report oracle stats) ---
    doc_log.update(evaluate_diagnoses(diagnoses, scenario))
    doc_log["info_density_score"] = float(calculate_info_density_score(doc_log["dialogue_history"]))

    return doc_log, doctor.agent_hist


# --- Voting (FPTP: each diagnosing doctor + one tiebreaker casts one ballot) ---
def format_presentation(doc_log):
    lines = [f"Doctor {doc_log['doctor_index']} (speciality: {doc_log['speciality']}) ranked diagnoses:"]
    for rank, dx in enumerate(doc_log["diagnoses"] or [], 1):
        lines.append(f"  {rank}. {dx}")
    lines.append(f"Reasoning: {doc_log['rationale']}")
    return "\n".join(lines)


def parse_vote(text, num_doctors):
    """Resolve a voter's chosen doctor number from a free-text reply, else None.

    The voting prompts demand a bare number, so the common reply is short ("2",
    "Doctor 2", "**2**"). We resolve in descending order of confidence:
      1. the whole reply -- minus markdown and an optional leading label -- is the
         number (the prompted format);
      2. otherwise, if every in-range integer mentioned is the same, use it
         (handles "Doctor 2: 2", "I agree with Doctor 2.");
      3. otherwise the reply is genuinely ambiguous ("Doctor 2 over Doctor 1") ->
         return None so the ballot is treated as unparsed rather than miscounted.
    Picking the first/last integer would silently choose wrong on case 3; raw text
    is logged for audit and tally_votes has a defined fallback, so abstaining is safer.
    """
    valid = range(1, num_doctors + 1)

    # 1. Exact: drop markdown emphasis and an optional leading label/punctuation.
    cleaned = re.sub(r"[*_`#]", "", text).strip()
    cleaned = re.sub(
        r"^(?:doctor|dr\.?|vote|answer|choice|i\s+(?:vote|choose|pick|select)(?:\s+for)?)\s*[:#\-]?\s*",
        "", cleaned, flags=re.IGNORECASE,
    )
    cleaned = cleaned.strip(" .!?:()")
    if cleaned.isdigit() and int(cleaned) in valid:
        return int(cleaned)

    # 2. Unanimous mention: all in-range integers agree.
    found = [int(tok) for tok in re.findall(r"\d+", text) if int(tok) in valid]
    if found and len(set(found)) == 1:
        return found[0]

    # 3. Ambiguous, or no in-range number present.
    return None


def cast_doctor_vote(doctor_index, own_transcript, presentations, num_doctors):
    """A diagnosing doctor votes after seeing its own case record + every doctor's
    presented diagnoses/reasoning. Deterministic (temp 0.05)."""
    all_pres = "\n\n".join(presentations)
    system_prompt = (
        f"You are Doctor {doctor_index + 1}, a physician who personally interviewed this patient and produced one of the {num_doctors} ranked diagnosis lists below. "
        f"Review every doctor's ranked diagnoses and reasoning, then vote for the SINGLE list you believe is most medically sound. "
        f"You may vote for your own list or another doctor's. Respond with ONLY the doctor's number (for example '2'). Do not deviate from this format."
    )
    prompt = (
        f"Here is the complete record of your own interview and consultation:\n{own_transcript}\n\n"
        f"Here are all {num_doctors} doctors' ranked diagnoses and reasoning:\n{all_pres}\n\n"
        f"Cast your vote now. Respond with only the doctor number."
    )
    raw = query_model(prompt, system_prompt)
    return parse_vote(raw, num_doctors), raw


def cast_tiebreaker_vote(transcripts, presentations, num_doctors):
    """The fresh tiebreaker gets post-hoc context: every doctor's full transcript
    plus their presented diagnoses/reasoning. Deterministic (temp 0.05)."""
    all_pres = "\n\n".join(presentations)
    all_trans = "\n\n".join(f"--- Doctor {i + 1} full case record ---\n{t}" for i, t in enumerate(transcripts))
    system_prompt = tiebreaker_prompt(num_doctors)
    prompt = (
        f"Here are the full case records of all {num_doctors} doctors:\n{all_trans}\n\n"
        f"Here are their ranked diagnoses and reasoning:\n{all_pres}\n\n"
        f"Cast your deciding vote now. Respond with only the doctor number."
    )
    raw = query_model(prompt, system_prompt)
    return parse_vote(raw, num_doctors), raw


def tally_votes(ballots, tiebreaker_vote, num_doctors):
    """FPTP tally over the diagnosing doctors' ballots + the tiebreaker ballot.

    Returns (winner_number, counts, decided_by_tiebreaker, tiebreaker_pivotal).
    `counts` and `winner` include the tiebreaker's ballot.

    `decided_by_tiebreaker` is the narrow case where the *full* tally still leaves
    a leader tie -- only possible when a ballot fails to parse -- which the
    tiebreaker's vote (or the lowest-index fallback) then resolves.

    `tiebreaker_pivotal` is the broader, more useful signal: True whenever the
    diagnosing doctors did not already have this exact unique winner on their own,
    so the tiebreaker actually determined the outcome. With N self-voting doctors a
    split (e.g. 1-1) is the common case, and the narrow flag above misses it because
    adding the tiebreaker breaks the tie before it is observed."""
    counts = {i: 0 for i in range(1, num_doctors + 1)}
    for v in ballots:
        if v in counts:
            counts[v] += 1

    # Where the diagnosing doctors stand on their own, before the tiebreaker votes.
    doctor_max = max(counts.values())
    doctor_leaders = [d for d, c in counts.items() if c == doctor_max]

    # Add the tiebreaker's ballot to form the full tally.
    if tiebreaker_vote in counts:
        counts[tiebreaker_vote] += 1

    max_count = max(counts.values())
    leaders = [d for d, c in counts.items() if c == max_count]

    decided_by_tiebreaker = False
    if len(leaders) == 1:
        winner = leaders[0]
    elif tiebreaker_vote in leaders:
        winner = tiebreaker_vote
        decided_by_tiebreaker = True
    else:
        winner = leaders[0]  # fallback: lowest-index (most conservative) doctor

    # Pivotal unless the doctors alone already singled out this same winner.
    tiebreaker_pivotal = not (len(doctor_leaders) == 1 and doctor_leaders[0] == winner)

    return winner, counts, decided_by_tiebreaker, tiebreaker_pivotal


def run_redundant_scenario(scenario, dataset, total_inferences, max_consultation_turns, scenario_idx):
    run_log = {
        "timestamp": datetime.now(),
        "model": MODEL_NAME,
        "architecture": "redundant",
        "dataset": dataset,
        "scenario_id": scenario_idx,
        "max_patient_turns": total_inferences,
        "max_consultation_turns": max_consultation_turns,
        "correct_diagnosis": scenario.diagnosis_information(),
        "top_K": TOP_K,
        "num_doctors": NUM_DOCTORS,
        "num_tiebreakers": NUM_TIEBREAKER,
        "doctor_temperatures": list(TEMP_LIST),
        "doctors": [],
        "votes": {},
        "winning_doctor_index": None,
        "winning_doctor_temperature": None,
    }

    # --- Each doctor runs an independent case (own patient/measurement/specialist) ---
    doctor_logs = []
    transcripts = []
    for idx, temp in enumerate(TEMP_LIST):
        doc_log, transcript = run_single_doctor(scenario, total_inferences, max_consultation_turns, idx, temp)
        doctor_logs.append(doc_log)
        transcripts.append(transcript)
        time.sleep(0.5)

    num_doctors = len(doctor_logs)
    presentations = [format_presentation(d) for d in doctor_logs]

    # --- Voting Phase: each diagnosing doctor, then the tiebreaker ---
    ballots = []
    ballots_raw = []
    for idx in range(num_doctors):
        vote, raw = cast_doctor_vote(idx, transcripts[idx], presentations, num_doctors)
        ballots.append(vote)
        ballots_raw.append(raw)
        doctor_logs[idx]["vote_cast"] = vote

    tiebreaker_vote, tiebreaker_raw = cast_tiebreaker_vote(transcripts, presentations, num_doctors)
    winner_num, tally, decided_by_tiebreaker, tiebreaker_pivotal = tally_votes(ballots, tiebreaker_vote, num_doctors)
    winner = doctor_logs[winner_num - 1]

    run_log["doctors"] = doctor_logs
    run_log["votes"] = {
        "doctor_ballots": ballots,
        "doctor_ballots_raw": ballots_raw,
        "tiebreaker_vote": tiebreaker_vote,
        "tiebreaker_vote_raw": tiebreaker_raw,
        "tally": {str(k): v for k, v in tally.items()},
        "decided_by_tiebreaker": decided_by_tiebreaker,
        "tiebreaker_pivotal": tiebreaker_pivotal,
    }
    run_log["winning_doctor_index"] = winner_num
    run_log["winning_doctor_temperature"] = winner["temperature"]

    # --- Redundancy / vote-quality metrics ---
    run_log["oracle_is_correct"] = any(bool(d.get("is_correct")) for d in doctor_logs)
    run_log["all_doctors_correct"] = all(bool(d.get("is_correct")) for d in doctor_logs)
    run_log["vote_selected_correct"] = bool(winner.get("is_correct"))
    run_log["doctors_agree"] = len({tuple(d.get("diagnoses") or []) for d in doctor_logs}) == 1

    # --- Surface the winning doctor's metrics at top level (comparable to other baselines) ---
    for k in K_Values:
        run_log[f"Top_{k}"] = winner.get(f"Top_{k}")
        run_log[f"Top_{k} is_correct"] = winner.get(f"Top_{k} is_correct")
        if f"Top_{k} correct rank" in winner:
            run_log[f"Top_{k} correct rank"] = winner[f"Top_{k} correct rank"]

    for key in [
        "is_correct", "final_diagnosis_is_correct", "final_doctor_diagnosis",
        "embedding_similarity", "best_embedding_similarity", "best_embedding_similarity_rank",
        "info_density_score", "consultation_analysis",
        "patient_interaction_turns", "doctor_questions",
        "requested_tests", "tests_requested_count",
    ]:
        run_log[key] = winner.get(key)
    run_log["top_K diagnoses"] = winner.get("diagnoses")

    for i, transcript in enumerate(transcripts):
        debugg_log[f"doctor_{i + 1}_hist"] = transcript

    return run_log, run_log.get("is_correct", False)


def run_redundant_experiment(dataset, total_inferences, consultation_turns, max_scenarios=1):
    """Run a single dataset combination test"""

    scenario_loader = ScenarioLoader(dataset=dataset)
    scenarios_to_run = 1

    total_simulated_current_session = 0
    total_correct_current_session = 0

    scenario_idx = 0


    log_file = get_log_file(dataset)
    completed_scenario_ids = get_completed_scenarios(log_file)

    for scenario_idx in _shard_range(min(NUM_SCENARIOS, max_scenarios)):
        if scenario_idx in completed_scenario_ids:
            #print(f"Completed, skipping scenario: {scenario_idx}", scenario_idx)
            continue

        scenario = scenario_loader.get_scenario(id=scenario_idx)

        if scenario is None:
            #print(f"Error loading scenario {scenario_idx}, skipping.")
            continue


        total_simulated_current_session += 1
        run_log, is_correct = run_redundant_scenario(
            scenario, dataset, total_inferences, consultation_turns, scenario_idx
        )

        if is_correct:
            total_correct_current_session += 1

        log_scenario_data(run_log, log_file)

    # Update progress
    if total_simulated_current_session > 0:
        accuracy_current_session = (total_correct_current_session / total_simulated_current_session) * 100

        # Calculate overall progress including previously completed scenarios
        overall_completed_count = len(completed_scenario_ids) + total_simulated_current_session
        overall_correct_count = total_correct_current_session

        overall_accuracy_so_far = (overall_correct_count / overall_completed_count) * 100 if overall_completed_count > 0 else 0

    # Calculate final statistics for this combination
    final_completed_count = len(completed_scenario_ids) + total_simulated_current_session
    if final_completed_count > 0:
        # Load all results to get accurate count
        all_results = []
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                try:
                    all_results = json.load(f)
                    if not isinstance(all_results, list): # Ensure it's a list
                        all_results = []
                except json.JSONDecodeError:
                    #print(f"Warning: Could not parse final log file {log_file} for final stats. Results may be inaccurate.")
                    all_results = []

        correct_count_total = sum(1 for entry in all_results if entry.get("is_correct")) # Ensure entry.get("is_correct") is True

        # Ensure final_completed_count matches the number of entries if all were logged correctly
        # This uses the actual number of entries in the log file for accuracy if possible.
        actual_entries_in_log = len(all_results)

        final_accuracy = (correct_count_total / actual_entries_in_log) * 100 if actual_entries_in_log > 0 else 0

    return final_completed_count >= scenarios_to_run

def main():
    # Create argument parser for optional parameters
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

    # Determine which datasets to test
    datasets_to_test = ['MedQA', 'NEJM_Ext'] if args.dataset == 'all' else [args.dataset]

    # Create summary report structures
    summary = {
        "start_time": datetime.now().isoformat(),
        "completed_combinations": 0,
        "total_combinations": len(datasets_to_test),
        "results_by_combination": {}
    }

    # Run each combination
    for dataset in datasets_to_test:

        completed = False
        try:
            completed = run_redundant_experiment(
                dataset, TOTAL_INFERENCES, CONSULTATION_TURNS, args.scenarios
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            # Continue with next combination even if this one fails

        # Update summary
        combination_key = f"{dataset}_redundant"
        log_file = get_log_file(dataset)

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


    # Save summary report
    summary["end_time"] = datetime.now().isoformat()
    summary["total_duration_seconds"] = (datetime.fromisoformat(summary["end_time"]) -
                                        datetime.fromisoformat(summary["start_time"])).total_seconds()

    with open(os.path.join(BASE_LOG_DIR, "redundant_testing_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)

    debug_log(debugg_log)


if __name__ == "__main__":
    main()
