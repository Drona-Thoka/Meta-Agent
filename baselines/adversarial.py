import openai, re, random, time, json, os, hashlib
from datetime import datetime
import argparse
from dotenv import load_dotenv
import os
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import threading
from concurrent.futures import ThreadPoolExecutor
THREADS = int(os.environ.get("THREADS", "1"))
_LOG_LOCK = threading.Lock()
_BERT_LOCK = threading.RLock()
_TOK_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()


load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_LOG_DIR = os.path.join(SCRIPT_DIR, os.environ.get("LOG_SUBDIR", "logs"))
MODEL_NAME = os.environ.get("MODEL_NAME") 

AGENT_DATASET = "MedQA"  
NUM_SCENARIOS = 324   # Minimum 50 scenarios per dataset combo

# --start/--end give each parallel process a disjoint slice of scenario indices,
# 0-based and end-exclusive. Resume (skipping already-logged ids) still applies.
SHARD_START = 0
SHARD_END = None

def _shard_range(n):
    start = max(0, SHARD_START)
    end = n if SHARD_END is None else min(n, SHARD_END)
    return range(start, end)

TOTAL_INFERENCES = 20   # patient-questioning turns; matches the other four baselines
CONSULTATION_TURNS = 20 # specialist-consult rounds; matches the other four baselines
CRITIC_TURNS = 3      # rounds of adversarial critic review after the specialist consultation


K_Values = [1,3,5,7] # Can be any natural number
TOP_K = max(K_Values)

PROMPTS = {"BASE_LINE_PROMPT" : "You are a doctor named Dr. Agent who only responds in the form of dialogue. You are inspecting a patient who you will ask questions in order to understand their disease. You are only allowed to ask {self.MAX_INFS} questions total before you must make a decision. You can request test results using the format \"REQUEST TEST: [test]\". For example, \"REQUEST TEST: Chest_X-Ray\". You will be given a chance to consult with a specialist doctor during the session. Your dialogue will only be 1-3 sentences in length. Once you have decided to make a diagnosis please type \"DIAGNOSIS READY: [diagnosis here]\" You must include {TOP_K} different diagnoses in descending order of likelihood; do not provide more than {TOP_K} or provide less than {TOP_K}. Pay very close attention to the order in which you rank the diagnoses. Delimit your diagnosis if > 1 by the pipe character \"|\". Do not add any explanation, comments, or other text outside of this format. If you at all deviate from this format, you have failed. For example: DIAGNOSIS READY: diagnosis1 | diagnosis2 | ... diagnosis{TOP_K}"
}

debugg_log = {}


def debug_log(log):
    os.makedirs(BASE_LOG_DIR, exist_ok=True)
    with open(os.path.join(BASE_LOG_DIR, "adversarial_debug.json"), "w") as f:
        json.dump(log, f, indent=2)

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
            # V4/R1 return chain-of-thought in reasoning_content; the answer is in .content.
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
        # DeepSeek counts reasoning + answer against max_tokens, so a low cap truncates the
        # answer once the chain-of-thought runs long.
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

def get_log_file(dataset, config_name = ""):
    os.makedirs(BASE_LOG_DIR, exist_ok=True)
    return os.path.join(BASE_LOG_DIR, f"{dataset}_adversarial_log.json")

def log_scenario_data(data, log_file):
    """Log data to a specific log file (retries on transient file locks; atomic write)."""
    import time as _time
    if isinstance(data.get("timestamp"), datetime):
        data["timestamp"] = data["timestamp"].isoformat()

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
        if analysis_json_str.startswith("```json"):
            analysis_json_str = analysis_json_str[7:]
        if analysis_json_str.endswith("```"):
            analysis_json_str = analysis_json_str[:-3]
        
        analysis_results = json.loads(analysis_json_str.strip())
        required_keys = ["premature_conclusion", "diagnoses_considered", "diagnoses_considered_count", "disagreements"]
        if all(key in analysis_results for key in required_keys):
            return analysis_results
        else:
            return {}
    except json.JSONDecodeError:
        return {}
    except Exception as e:
        return {}

def get_completed_scenarios(log_file):
    if not os.path.exists(log_file) or os.path.getsize(log_file) == 0:
        return []
    
    with open(log_file, 'r') as f:
        try:
            data = json.load(f)
            return [entry.get("scenario_id") for entry in data if entry.get("scenario_id") is not None]
        except json.JSONDecodeError:
            return []

INFO_DENSITY_MODEL = None  # lazy-loaded on first embed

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
    doctor_utterances = [
      entry["text"] for entry in dialogue_history
      if entry["speaker"].startswith("Doctor") and entry.get("phase") == "patient"
    ]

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
            return 1.0
    return 1.0

# Test-name extraction is an LLM call over static scenario text. The cache is shared across
# architectures and reruns so no extraction is paid for twice.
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
    """Add one entry to the shared test-name cache (atomic; safe under THREADS > 1)."""
    os.makedirs(os.path.dirname(NEJM_TESTS_CACHE), exist_ok=True)
    with _CACHE_LOCK:
        cache = _nejm_tests_cache_load()
        cache[key] = tests
        tmp = f"{NEJM_TESTS_CACHE}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(cache, f, indent=2)
        os.replace(tmp, NEJM_TESTS_CACHE)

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
    def __init__(self, scenario=None, max_infs=20, current_speciality = "General Medicine"):
        self.MAX_INFS = max_infs
        self.infs = 0
        self.specialist_type = None
        self.consultation_turns = 0
        self.system_prompt_template = PROMPTS["BASE_LINE_PROMPT"]
        self.current_speciality = current_speciality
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
        answer = query_model(prompt, self.get_system_prompt())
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
            
            # Static preamble, append-only history, short dynamic tail: prefix-cache friendly.
            prompt = f"\nHere is a history of your dialogue with the patient:\n{self.agent_hist}\nThe patient's latest response is the last entry in the history above.\nNow please continue your dialogue with the patient. Use your expertise as a {self.current_speciality} to narrow down the diagnosis. Reminder to consider the history above carefully. Remember you can REQUEST TEST: [test]. You have asked {self.infs} questions so far and have {self.MAX_INFS - self.infs} questions remaining for the patient.\nDoctor: "

            system_prompt = f"You are a doctor of speciality {self.current_speciality} named Dr. Agent interacting with a patient. Please use your unique skills as a {self.current_speciality} to help your goal of gathering information. {self.presentation}"
            answer = query_model(prompt, system_prompt)
            self.add_hist(f"Doctor: {answer}")
            self.infs += 1
            if "DIAGNOSIS READY:" in answer:
                answer = "Let me gather a bit more information first."
            return answer, "patient_interaction"

        elif mode == "consultation":
            prompt = f"\nHere is the full history (Patient interaction followed by consultation):\n{self.agent_hist}\nYou are a doctor of speciality: {self.current_speciality} consulting with a {self.specialist_type}.\nThe specialist's latest response is the last entry in the history above.\nContinue the consultation using your expertise as a {self.current_speciality} specialist. Ask questions or share your thoughts to refine the diagnosis.\nDoctor: "
            system_prompt = f"You are Dr. Agent of speciality: {self.current_speciality}, consulting with a {self.specialist_type} about a patient case. Discuss the findings and differential diagnoses based on the history provided and your experience as a practitioner of {self.current_speciality}. Aim to reach a conclusion."
            answer = query_model(prompt, system_prompt)
            self.add_hist(f"Doctor: {answer}")
            self.consultation_turns += 1
            if "DIAGNOSIS READY:" in answer:
                 pass
            return answer, "consultation"

    def get_final_diagnosis(self):
        """Generates the final diagnosis prompt after all interactions."""
        prompt = f"\nHere is the complete history of your dialogue with the patient and the specialist ({self.specialist_type}):\n{self.agent_hist}\nBased on this entire consultation and your experience as a practitioner of {self.current_speciality}, please provide exactly {TOP_K} final diagnoses now using your experience as a {self.current_speciality}. Do not provide any more than {TOP_K} nor less diagnoses. Provide your {TOP_K} diagnoses in the format 'DIAGNOSIS READY: diagnosis1 | diagnosis2 | ... diagnosis{TOP_K}'. Do not deviate from this format or else you have failed. Do not actually include the number. Do not include any other text, commets, or reasoning. If any of those afformentioned things happen, you have failed."
        system_prompt = f"You are Dr. Agent of speciality: {self.current_speciality}. You have finished interviewing the patient and consulting with a {self.specialist_type}. Review the entire history and provide your most likely final diagnoses in the required format."
        response = query_model(prompt, system_prompt)

        if "DIAGNOSIS READY:" not in response:
            return f"DIAGNOSIS READY: {response}"
        diagnosis_text = response.split("DIAGNOSIS READY:", 1)[-1].strip()
        return f"DIAGNOSIS READY: {diagnosis_text}"
    
    def respond_to_critique(self, critique):
        """Adversarial peer review: the doctor reconsiders its reasoning in light of the
        critic's attack, then either revises or defends (retains) its diagnosis."""
        self.add_hist(f"Critic: {critique}")
        prompt = (f"\nHere is the full history of your case, ending with a critic's challenge to your reasoning:\n{self.agent_hist}\n"
                  f"The critic's latest critique is the last entry in the history above. Reconsider your clinical reasoning carefully. "
                  f"If the critique exposes a genuine error, revise your reasoning and state what you are changing; if it is unfounded, "
                  f"defend your reasoning with specific evidence from the case. Respond in 1-3 sentences as dialogue. Do not output a final diagnosis list yet.\nDoctor: ")
        system_prompt = (f"You are Dr. Agent of speciality: {self.current_speciality}, undergoing adversarial peer review of your diagnostic reasoning by a skeptical critic. "
                         f"Engage honestly: correct genuine mistakes and defend sound reasoning with evidence. {self.presentation}")
        answer = query_model(prompt, system_prompt)
        self.add_hist(f"Doctor: {answer}")
        return answer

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

class SpecialistAgent(Agent):
    def __init__(self, scenario=None, specialty="General Medicine"):
        self.specialty = specialty
        super().__init__(scenario)
        self.information = scenario.exam_information()

    def _init_data(self):
        pass

    def system_prompt(self):
        base = f"You are a consulting specialist in {self.specialty}. You are discussing a case with the primary doctor (Dr. Agent). Note that Dr. Agent can, but does not have to be a General Practitioner. Review the provided dialogue history and the doctor's latest message. Provide your expert opinion, ask clarifying questions, or suggest next steps/differential diagnoses. You may be tasked with taking over the case at Dr. Agent's judgement. Respond concisely (1-3 sentences) as dialogue."
        return base

    def inference_specialist(self, doctor_consult_message):
        self.add_hist(f"Doctor: {doctor_consult_message}")

        prompt = f"\nHere is the history of the case discussion:\n{self.agent_hist}\nThe primary doctor's latest message is the last entry in the history above.\nPlease provide your specialist input.\nSpecialist ({self.specialty}): "
        answer = query_model(prompt, self.system_prompt())

        self.add_hist(f"Specialist ({self.specialty}): {answer}")
        return answer

class CriticAgent(Agent):
    """Adversarial peer reviewer that attacks the primary doctor's reasoning and diagnosis."""
    def __init__(self, scenario=None):
        super().__init__(scenario)

    def _init_data(self):
        pass

    def system_prompt(self):
        base = ("You are a skeptical senior physician acting as an adversarial peer reviewer (the 'critic'). "
                "Your job is to rigorously challenge the primary doctor's (Dr. Agent's) clinical reasoning and differential diagnosis, "
                "hunting for mistakes: unsupported assumptions, premature anchoring, overlooked differentials, misinterpreted tests, and logical gaps. "
                "Be specific and reference the exact reasoning you are attacking. Do not be agreeable or offer reassurance, and do not provide your own "
                "diagnosis list - your role is to pressure-test the doctor's. Respond concisely (1-3 sentences) as dialogue.")
        return base

    def inference_critic(self, doctor_message):
        if doctor_message:
            self.add_hist(f"Doctor: {doctor_message}")
        prompt = (f"\nHere is the case history and the doctor's reasoning so far:\n{self.agent_hist}\n"
                  f"The doctor's latest statement is the last entry in the history above. Identify the single most important weakness, bias, or "
                  f"error in the doctor's current reasoning or diagnosis and attack it directly.\nCritic: ")
        answer = query_model(prompt, self.system_prompt())
        self.add_hist(f"Critic: {answer}")
        return answer

def run_adversarial_scenario(scenario, dataset, total_inferences, max_consultation_turns, scenario_idx):
    patient_agent = PatientAgent(scenario=scenario)

    current_doctor = DoctorAgent(scenario=scenario, max_infs=total_inferences)
    meas_agent = MeasurementAgent(scenario=scenario)

    available_tests = scenario.get_available_tests()

    next_input_for_doctor = ""

    run_log = {
        "timestamp": datetime.now(),
        "model": MODEL_NAME,
        "dataset": dataset,
        "scenario_id": scenario_idx,
        "max_patient_turns": total_inferences,
        "max_consultation_turns": max_consultation_turns,
        "patient_interaction_turns" : 0,
        "doctor_questions": 0,
        "correct_diagnosis": scenario.diagnosis_information(),
        "dialogue_history": [],
        "requested_tests": [],
        "tests_requested_count": 0,
        "available_tests": available_tests,
        "determined_specialist": [],
        "consultation_analysis": {},
        "specialist_reason": [],
        "final_doctor_diagnosis": None,
        "top_K diagnoses": None,
        "top_K": TOP_K,
        "is_correct": None,
        "embedding_similarity": None,
        "best_embedding_similarity": None,
        "best_embedding_similarity_rank": None,
        "max_critic_turns": CRITIC_TURNS,
        "pre_critique_diagnoses": None,
        "critic_rounds": 0,
        "diagnosis_revised": None,
    }

    # --- Phase 1: Patient Interaction ---
    for turn in range(total_inferences):
        current_speaker = "Patient"
        doctor_dialogue, state = current_doctor.inference_doctor(
            last_response="Patient presents with initial information." if turn == 0 else next_input_for_doctor,
            mode="patient"
        )
        run_log["dialogue_history"].append({"speaker": "Doctor", "speciality": current_doctor.current_speciality, "turn": turn, "phase": "patient", "text": doctor_dialogue})

        if "REQUEST TEST" in doctor_dialogue:
            try:
                test_name = doctor_dialogue.split("REQUEST TEST:", 1)[1].strip().rstrip('.?!')
                if test_name:
                    run_log["requested_tests"].append(test_name)
            except IndexError:
                test_name = "Unknown Test"

            result = meas_agent.inference_measurement(doctor_dialogue)
            next_input_for_doctor = result

            run_log["dialogue_history"].append({"speaker": "Measurement", "turn": turn, "phase": "patient", "text": result})

            history_update = f"Doctor: {doctor_dialogue}\n\nMeasurement: {result}"
            patient_agent.add_hist(history_update)
            meas_agent.add_hist(history_update)
            current_speaker = "Measurement"
        else:
            patient_response = patient_agent.inference_patient(doctor_dialogue)
            next_input_for_doctor = patient_response
            run_log["dialogue_history"].append({"speaker": "Patient", "turn": turn, "phase": "patient", "text": patient_response})
            history_update = f"Doctor: {doctor_dialogue}\n\nPatient: {patient_response}"
            patient_agent.add_hist(history_update)
            meas_agent.add_hist(history_update)
            current_speaker = "Patient"

        if ((state == "consultation_needed") or turn == total_inferences):
            break

        time.sleep(0.5)

    # patient-phase turns/questions
    run_log["patient_interaction_turns"] = (turn + 1)
    run_log["doctor_questions"] = current_doctor.infs

    run_log["tests_requested_count"] = len(run_log["requested_tests"])
    run_log["tests_left_out"] = list(set(available_tests) - set(run_log["requested_tests"]))

    # --- Phase 2: Specialist Determination ---
    specialist_type, specialist_reason = current_doctor.determine_specialist()
    run_log["determined_specialist"].append(specialist_type)
    run_log["specialist_reason"].append(specialist_reason)
    specialist_agent = SpecialistAgent(scenario=scenario, specialty=specialist_type)
    last_specialist_response = "I have reviewed the patient's case notes. Please share your thoughts to begin the consultation."

    # --- Phase 3: Consultation ---
    for consult_turn in range(1, max_consultation_turns + 1):
        doctor_consult_msg, state = current_doctor.inference_doctor(last_specialist_response, mode="consultation")
        run_log["dialogue_history"].append({"speaker": "Doctor", "speciality": current_doctor.current_speciality, "turn": consult_turn, "text": doctor_consult_msg, "phase": "consultation"})

        specialist_response = specialist_agent.inference_specialist(doctor_consult_msg)
        run_log["dialogue_history"].append({"speaker": f"Specialist ({specialist_type})", "turn": consult_turn, "phase": "consultation", "text": specialist_response})
        last_specialist_response = specialist_response

    # --- Phase 4: Adversarial Peer Review (Critic) ---
    # Recorded before the critique so the two can be compared afterwards.
    pre_critique_full = current_doctor.get_final_diagnosis()
    pre_critique_diagnoses = []
    if "DIAGNOSIS READY:" in pre_critique_full:
        pre_text = pre_critique_full.split("DIAGNOSIS READY:", 1)[-1].strip()
        pre_critique_diagnoses = [d.strip() for d in pre_text.split("|") if d.strip()][:TOP_K]
    run_log["pre_critique_diagnoses"] = pre_critique_diagnoses

    # The critic reviews the doctor's full reasoning trail (interview + consultation).
    critic_agent = CriticAgent(scenario=scenario)
    critic_agent.add_hist(f"Case history and the primary doctor's reasoning so far:\n{current_doctor.agent_hist}")

    # Round 1 opens with the doctor stating its initial differential for the critic to attack.
    initial_differential = " | ".join(pre_critique_diagnoses) if pre_critique_diagnoses else pre_critique_full
    last_doctor_msg = f"My current differential diagnosis is: {initial_differential}"
    current_doctor.add_hist(f"Doctor: {last_doctor_msg}")
    run_log["dialogue_history"].append({"speaker": "Doctor", "turn": 0, "phase": "critic", "text": last_doctor_msg})

    for critic_turn in range(1, CRITIC_TURNS + 1):
        critique = critic_agent.inference_critic(last_doctor_msg)
        run_log["dialogue_history"].append({"speaker": "Critic", "turn": critic_turn, "phase": "critic", "text": critique})

        doctor_reply = current_doctor.respond_to_critique(critique)
        run_log["dialogue_history"].append({"speaker": "Doctor", "turn": critic_turn, "phase": "critic", "text": doctor_reply})
        last_doctor_msg = doctor_reply

        time.sleep(0.5)

    run_log["critic_rounds"] = CRITIC_TURNS

    diagnoses = []
    # --- Phase 5: Final Diagnosis Phase ---
    final_diagnosis_full = current_doctor.get_final_diagnosis()
    if "DIAGNOSIS READY:" in final_diagnosis_full:
         final_diagnosis_text = final_diagnosis_full.split("DIAGNOSIS READY:", 1)[-1].strip()
         diagnoses = [d.strip() for d in final_diagnosis_text.split("|") if d.strip()][:TOP_K]   
         run_log["top_K diagnoses"] = diagnoses
    else:
         final_diagnosis_text = "No diagnosis provided in correct format."

    # Did the critique move the doctor off its initial differential?
    norm = lambda lst: [d.strip().lower() for d in lst]
    if pre_critique_diagnoses:
        run_log["diagnosis_revised"] = norm(pre_critique_diagnoses) != norm(diagnoses)
    else:
        run_log["diagnosis_revised"] = None


    try:
        pred_embed = [get_embedding(diagnosis.strip().lower()) for diagnosis in diagnoses[:TOP_K]]
    except Exception as e:
        pred_embed = None

    try:
        true_embed = get_embedding(scenario.diagnosis_information().strip().lower())
    except Exception as e:
        true_embed = None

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
        embed_sim = [cosine_similarity(pred, true_embed) for pred in pred_embed]

        run_log["embedding_similarity"] = embed_sim
        run_log["best_embedding_similarity"] = max(embed_sim) if embed_sim else None
        if embed_sim:
            run_log["best_embedding_similarity_rank"] = embed_sim.index(run_log["best_embedding_similarity"]) + 1
    else:
        run_log["embedding_similarity"] = None
        run_log["best_embedding_similarity"] = None
        run_log["best_embedding_similarity_rank"] = None


    consultation_history_text = "\n".join([f"{entry['speaker']}: {entry['text']}" for entry in run_log["dialogue_history"] if entry.get("phase") == "consultation"])
    
    if consultation_history_text:
        consultation_analysis_results = analyze_consultation(consultation_history_text)
        run_log["consultation_analysis"] = consultation_analysis_results
        if consultation_analysis_results:
            for key, value in consultation_analysis_results.items():
                if key != "test_density":
                     print(f"- {key.replace('_', ' ').title()}: {value}")
        else:
            print("Analysis could not be performed.")
    else:
        print("No consultation dialogue to analyze.")
        run_log["consultation_analysis"] = {"error": "No consultation dialogue recorded"}


    run_log["info_density_score"] = float(calculate_info_density_score(run_log["dialogue_history"]))
    debugg_log["doctor_hist"] = current_doctor.agent_hist
    debugg_log["patient_hist"] = patient_agent.agent_hist
    debugg_log["meas_hist"] = meas_agent.agent_hist
    return run_log, run_log.get("is_correct", False)


def run_adversarial_experiment(dataset, total_inferences, consultation_turns, max_scenarios=1):
     
    scenario_loader = ScenarioLoader(dataset=dataset)
    scenarios_to_run = 1    
        
    total_simulated_current_session = 0 
    total_correct_current_session = 0
    
    scenario_idx = 0
    

    log_file = get_log_file(dataset)
    completed_scenario_ids = get_completed_scenarios(log_file)


    _todo = [i for i in _shard_range(min(NUM_SCENARIOS, max_scenarios)) if i not in completed_scenario_ids]
    _counts = {"sim": 0, "correct": 0, "failed": 0}
    _cnt_lock = threading.Lock()
    def _work(scenario_idx):
        """One scenario. Never raises: a single bad case must not discard the whole run.

        ThreadPoolExecutor.map re-raises the first failure at the call site, which would
        abandon every scenario still in flight -- and since a scenario is only logged once it
        completes end to end, that silently throws away hours of finished API work. Failures
        are counted and printed instead, and the scenario stays absent from the log so a later
        resume picks it up.
        """
        try:
            scenario = scenario_loader.get_scenario(id=scenario_idx)
            if scenario is None:
                return
            run_log, is_correct = run_adversarial_scenario(
                scenario, dataset, total_inferences, consultation_turns, scenario_idx 
            )
            log_scenario_data(run_log, log_file)
            with _cnt_lock:
                _counts["sim"] += 1
                if is_correct:
                    _counts["correct"] += 1
        except Exception as e:
            with _cnt_lock:
                _counts["failed"] += 1
            print(f"[scenario {scenario_idx}] FAILED: {type(e).__name__}: {e}", flush=True)
    if THREADS > 1:
        _get_client()
        with ThreadPoolExecutor(max_workers=THREADS) as _ex:
            list(_ex.map(_work, _todo))
    else:
        for _i in _todo:
            _work(_i)
    total_simulated_current_session += _counts["sim"]
    total_correct_current_session += _counts["correct"]
    if _counts["failed"]:
        print(f"{_counts['failed']} scenario(s) failed and were not logged; "
              f"re-run the same command to retry just those.", flush=True)
        
    if total_simulated_current_session > 0:
        accuracy_current_session = (total_correct_current_session / total_simulated_current_session) * 100
        
        overall_completed_count = len(completed_scenario_ids) + total_simulated_current_session
        overall_correct_count = total_correct_current_session
        
        overall_accuracy_so_far = (overall_correct_count / overall_completed_count) * 100 if overall_completed_count > 0 else 0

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
                    all_results = []

        correct_count_total = sum(1 for entry in all_results if entry.get("is_correct")) # Ensure entry.get("is_correct") is True
        
        actual_entries_in_log = len(all_results)
        
        final_accuracy = (correct_count_total / actual_entries_in_log) * 100 if actual_entries_in_log > 0 else 0

    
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

    
    summary = {
        "start_time": datetime.now().isoformat(),
        "completed_combinations": 0,
        "total_combinations": len(datasets_to_test),
        "results_by_combination": {}
    }
    
    for dataset in datasets_to_test:
        
        completed = False
        try:
            completed = run_adversarial_experiment(
                dataset, TOTAL_INFERENCES, CONSULTATION_TURNS, args.scenarios
            )                
        except Exception as e:
            import traceback
            traceback.print_exc()                


        combination_key = f"{dataset}_adversarial"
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
            
    
    summary["end_time"] = datetime.now().isoformat()
    summary["total_duration_seconds"] = (datetime.fromisoformat(summary["end_time"]) - 
                                        datetime.fromisoformat(summary["start_time"])).total_seconds()
    
    with open(os.path.join(BASE_LOG_DIR, "adversarial_testing_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    
    debug_log(debugg_log)


if __name__ == "__main__":
    main()