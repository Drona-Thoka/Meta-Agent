import openai, re, random, json, os, hashlib
from datetime import datetime
import argparse
from dotenv import load_dotenv
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Import the baseline MODULES (not just their runners): Dynamic-Alteration tunes some
# parameters that each baseline reads from its own module globals, so we need the module
# objects to set those globals before dispatching.
import baselines.solo as solo_mod
import baselines.handoff as handoff_mod
import baselines.redundant as redundant_mod
import baselines.hierarchical as hierarchical_mod
import baselines.adversarial as adversarial_mod

load_dotenv()

# --- Constants ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_LOG_DIR = os.path.join(SCRIPT_DIR, os.environ.get("LOG_SUBDIR", "logs"))
MODEL_NAME = os.environ.get("MODEL_NAME")

# --- Simulation Configuration Constants + Metrics---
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


debugg_log = {}

# --- Dynamic-Alteration parameter space ---
# Per architecture: param -> (type, default, min, max). The controller picks values within
# these ranges per case; every value is type-coerced and clamped before use. Knobs in
# ARG_KNOBS are passed to the runner; the rest are baseline module globals that must be set
# on the baseline module before the call (each runner reads its own module's globals).
ARG_KNOBS = ("total_inferences", "max_consultation_turns")
PARAM_SPEC = {
    "solo":         {"total_inferences": (int, 20, 5, 30)},
    "handoff":      {"total_inferences": (int, 20, 5, 30),
                     "max_consultation_turns": (int, 20, 1, 30),
                     "SWITCH_CAP": (int, 4, 1, 8),
                     "CONFIDENCE_EPSILON": (float, 0.5, 0.0, 1.0)},
    "redundant":    {"total_inferences": (int, 20, 5, 30),
                     "max_consultation_turns": (int, 20, 1, 30),
                     "NUM_DOCTORS": (int, 2, 2, 5)},
    "hierarchical": {"total_inferences": (int, 20, 5, 30),
                     "max_consultation_turns": (int, 20, 1, 30),
                     "NUM_WORKERS": (int, 2, 2, 4)},
    "adversarial":  {"total_inferences": (int, 10, 5, 30),
                     "max_consultation_turns": (int, 5, 1, 30),
                     "CRITIC_TURNS": (int, 3, 1, 6)},
}
# Architecture -> (baseline module, its single-scenario runner attribute) for global tuning.
# solo is handled separately (different signature, no tunable globals).
ARCH_MODULES = {
    "handoff": handoff_mod,
    "redundant": redundant_mod,
    "hierarchical": hierarchical_mod,
    "adversarial": adversarial_mod,
}
ARCH_RUNNER_ATTR = {
    "handoff": "run_dynamic_scenario",
    "redundant": "run_redundant_scenario",
    "hierarchical": "run_hierarchical_scenario",
    "adversarial": "run_adversarial_scenario",
}


# --- Utility Functions ---
def debug_log(log):
    with open(os.path.join(BASE_LOG_DIR, "debug.json"), "w") as f:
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

def get_log_file(dataset, config_name = ""):
    """Create a log file name based on dataset"""
    os.makedirs(BASE_LOG_DIR, exist_ok=True)
    return os.path.join(BASE_LOG_DIR, f"{dataset}_adjust_log.json")

def log_scenario_data(data, log_file):
    """Log data to a specific log file"""
    # Ensure datetime is serializable
    if isinstance(data.get("timestamp"), datetime):
        data["timestamp"] = data["timestamp"].isoformat()

    existing_data = []
    if os.path.exists(log_file) and os.path.getsize(log_file) > 0:
        with open(log_file, 'r') as f:
            existing_data = json.load(f)
            if not isinstance(existing_data, list):
                existing_data = []

    existing_data.append(data)
    with open(log_file, 'w') as f:
        json.dump(existing_data, f, indent=2)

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

# --- NEJM test-list disk cache ---
# Test-name extraction is an LLM call over static scenario text; cache it on disk (shared
# with the baselines' cache) so the same extraction is never paid twice. adjust.py passes
# its own scenario objects into the baseline runners, so this copy is the one they call.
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

# --- Controller Agent class ---
# This agent gets case metadata, a descriptions of each archiecture in baslines, and qualitative advantages and disadvantages of each
class ControllerAgent(Agent):
    """Meta-level router that selects which baseline architecture should handle a case
    AND tunes that architecture's hyperparameters for it (Dynamic-Alteration).

    It reads the case presentation (deliberately not the ground-truth diagnosis),
    weighs it against a catalogue of the available architectures and their documented
    trade-offs, and returns the architecture name plus per-case parameter values it
    judges most likely to reach a correct diagnosis. Names match the files in baselines/.
    """

    def __init__(self, scenario=None):
        self.last_raw_response = None
        self.last_choice = None
        self.last_params = None
        self.last_parsed = None
        super().__init__(scenario)

    def _init_data(self):
        # Case metadata is pulled lazily from the scenario; nothing to precompute.
        pass

    def case_metadata(self):
        """Extract the case metadata the controller is allowed to see.

        Reuses the scenario's existing accessors and deliberately omits
        diagnosis_information() so the ground-truth answer never leaks to the router."""
        return (
            f"Objective for doctor: {self.scenario.examiner_information()}\n"
            f"Patient presentation: {self.scenario.patient_information()}"
        )

    def architecture_descriptions(self):
        """Name -> qualitative description with advantages/disadvantages.

        Keys are the architecture names, matching their files in baselines/."""
        return {
            "solo": (
                "A single doctor interviews the patient over several rounds and then commits to a ranked "
                "differential, with no second opinion, consultation, or cross-checking. "
                "Advantages: fastest and cheapest, no coordination overhead, strong on straightforward and common presentations. "
                "Disadvantages: a single point of failure with no safeguard against anchoring, confirmation bias, or premature closure."
            ),
            "handoff": (
                "A single primary doctor interviews the patient (ordering tests) and consults a specialist; based on a "
                "confidence judgement it may hand the case off to that specialist, who then takes over, up to a capped number of switches. "
                "Advantages: routes the case to the most fitting expertise, strong on rare or clearly organ-/system-specific presentations. "
                "Disadvantages: adds switching overhead and depends on well-calibrated confidence and correct specialist routing."
            ),
            "redundant": (
                "Several doctors independently work up the same patient -- each with its own interview, tests, and specialist "
                "consult occurs -- then a first-past-the-post vote (the doctors plus a tiebreaker) picks the winning ranked list. "
                "Advantages: diversity plus voting cancels idiosyncratic errors and reduces variance, strong on ambiguous cases where independent opinions help. "
                "Disadvantages: the most expensive option (several full work-ups) and a correct minority view can be outvoted."
            ),
            "hierarchical": (
                "Two worker doctors independently interview the same patient while a senior coordinator gives shared mid-interview "
                "guidance, then integrates both work-ups into one analysis and produces the final ranked diagnosis. "
                "Advantages: supervised synthesis of two perspectives that reconciles agreement and adjudicates disagreement, strong on complex multi-system cases. "
                "Disadvantages: costly (two workers plus a coordinator) and the outcome hinges on the coordinator's judgement."
            ),
            "adversarial": (
                "A single doctor performs the standard work-up (interview, tests, specialist consult) and then undergoes several "
                "rounds of critic peer review that attack its reasoning, after which it revises or retains its diagnosis before finalizing. "
                "Advantages: stress-tests the reasoning and catches anchoring, overconfidence, and premature closure, strong on cases prone to cognitive error. "
                "Disadvantages: the critique adds rounds and can talk the doctor out of an already-correct answer."
            ),
        }

    def system_prompt(self):
        base = (
            "You are the Controller, a meta-level medical AI orchestrator. You do NOT diagnose the patient yourself. "
            "Your job is to read a new patient case, decide which ONE diagnostic architecture should handle it, AND "
            "tune that architecture's parameters -- all to maximize the chance of a correct diagnosis while not "
            "unnecessarily draining cost. Weigh the nature of the case -- its complexity, its ambiguity, how common or "
            "rare it is, whether it needs specialized expertise, how prone it is to cognitive bias or premature closure, "
            "and the cost/benefit of more doctors and more turns -- against the documented strengths and weaknesses of "
            "each architecture. Choose exactly one architecture and set its parameters within the allowed ranges. "
            "Respond ONLY with a single JSON object and nothing else."
        )
        return base

    def parameter_menu(self):
        """Render the tunable parameters (name, type, range, default) per architecture."""
        lines = []
        for arch, spec in PARAM_SPEC.items():
            knobs = ", ".join(
                f"{name} ({typ.__name__} {lo}-{hi}, default {default})"
                for name, (typ, default, lo, hi) in spec.items()
            )
            lines.append(f"- {arch}: {knobs}")
        return "\n".join(lines)

    def inference_controller(self):
        """Query the controller LLM; return the chosen architecture and store its parameters.

        The reply is expected as a JSON object {architecture, parameters, justification}. The
        raw reply, parsed choice, and clamped parameters are stored on the instance
        (last_raw_response / last_choice / last_params / last_parsed) so the experiment driver
        can log them without re-querying."""
        descriptions = self.architecture_descriptions()
        catalogue = "\n\n".join(f"- {name}:\n{desc}" for name, desc in descriptions.items())
        # Static catalogue/menu first, per-case metadata after: keeps the large invariant
        # block a stable prefix across scenarios (prefix-cache friendly).
        prompt = (
            f"Available architectures and their trade-offs:\n{catalogue}\n\n"
            f"Tunable parameters per architecture (pick values within the stated range):\n"
            f"{self.parameter_menu()}\n\n"
            f"Here is the case you must route:\n{self.case_metadata()}\n\n"
            f"Choose the SINGLE architecture best suited to THIS case and tune its parameters. "
            f"Respond ONLY with a JSON object: "
            f'{{"architecture": "<name>", "parameters": {{"PARAM": value, ...}}, "justification": "<one sentence>"}} '
            f"using one of: {', '.join(descriptions.keys())}."
        )
        raw = query_model(prompt, self.system_prompt(), max_tokens=300)
        self.last_raw_response = raw
        self.last_choice, self.last_params, self.last_parsed = self._parse_decision(
            raw, list(descriptions.keys())
        )
        return self.last_choice

    def _parse_decision(self, text, valid):
        """Resolve (architecture, clamped_params, parsed) from a free-text JSON reply.

        `parsed` is False when we couldn't recover a valid architecture and fell back to the
        first/simplest one, so a genuine 'solo' choice is never confused with a parse failure.
        Parameters are always returned fully populated and clamped to PARAM_SPEC ranges."""
        obj = None
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
            except json.JSONDecodeError:
                obj = None

        if not isinstance(obj, dict):
            choice = valid[0]
            return choice, self._clamp_params(choice, {}), False

        raw_arch = str(obj.get("architecture", "")).strip().lower()
        if raw_arch in valid:
            choice, parsed = raw_arch, True
        else:
            hits = [name for name in valid if name in raw_arch]
            choice, parsed = (hits[0], True) if len(hits) == 1 else (valid[0], False)

        raw_params = obj.get("parameters")
        if not isinstance(raw_params, dict):
            raw_params = {}
        return choice, self._clamp_params(choice, raw_params), parsed

    def _clamp_params(self, arch, raw):
        """Return a complete, type-coerced, range-clamped parameter dict for `arch`."""
        out = {}
        for name, (typ, default, lo, hi) in PARAM_SPEC[arch].items():
            value = raw.get(name, default)
            try:
                value = typ(value)
            except (TypeError, ValueError):
                value = default
            out[name] = max(lo, min(hi, value))
        return out


def _redundant_temp_list(num_doctors):
    """Build TEMP_LIST for a tuned doctor count.

    redundant spins up one doctor per entry in TEMP_LIST, so changing NUM_DOCTORS only takes
    effect if TEMP_LIST is recomputed too (it is frozen at import). Sampling-only diversity
    (decision 2026-07-22): every doctor runs at temperature 1.0 -- reasoning models (e.g. o3)
    force temperature 1, so all tiers use identical-temperature doctors that diverge through
    sampling alone, keeping redundant's mechanism comparable across models."""
    return [1.0] * max(1, num_doctors)


def _run_chosen(choice, params, scenario, dataset, scenario_idx):
    """Run the chosen architecture live with the controller's per-case parameters.

    Argument knobs (total_inferences, max_consultation_turns) are passed to the runner; the
    rest are set on the baseline module as globals before the call and restored after, since
    each runner reads its own module's globals. Set + restore leaves the baseline modules
    pristine and keeps each case isolated ACROSS PROCESSES and for SEQUENTIAL in-process runs.
    It is NOT thread-safe: the baseline modules are shared objects, so running scenarios
    concurrently on threads within one interpreter would let cases clobber each other's globals
    (and each other's restores). Parallelize across processes, not threads."""
    total_inferences = params["total_inferences"]

    # solo has a different signature and no tunable globals.
    if choice == "solo":
        solo_config = {"name": "Minimalist", "prompt_type": "MINIMALIST_PROMPT"}
        return solo_mod.run_single_scenario(scenario, dataset, total_inferences, scenario_idx, solo_config)

    max_consultation_turns = params["max_consultation_turns"]
    module = ARCH_MODULES[choice]
    runner = getattr(module, ARCH_RUNNER_ATTR[choice])
    overrides = {k: v for k, v in params.items() if k not in ARG_KNOBS}

    # Snapshot every global we touch (plus redundant's import-time-derived TEMP_LIST) so the
    # finally block can restore the module exactly as we found it.
    snapshot = {name: getattr(module, name) for name in overrides}
    if choice == "redundant":
        snapshot["TEMP_LIST"] = list(module.TEMP_LIST)
    try:
        for name, value in overrides.items():
            setattr(module, name, value)
        if choice == "redundant":
            module.TEMP_LIST = _redundant_temp_list(module.NUM_DOCTORS)
        return runner(scenario, dataset, total_inferences, max_consultation_turns, scenario_idx)
    finally:
        for name, value in snapshot.items():
            setattr(module, name, value)


def run_adjust_scenario(scenario, dataset, scenario_idx):
    """Dynamic-Alteration single scenario.

    The ControllerAgent picks one architecture AND tunes its parameters for this case; we run
    that architecture live with those parameters and return its (run_log, is_correct),
    augmented with the controller's decision."""
    controller = ControllerAgent(scenario=scenario)
    choice = controller.inference_controller()
    params = controller.last_params

    run_log, is_correct = _run_chosen(choice, params, scenario, dataset, scenario_idx)

    # Record the routing + tuning decision alongside the architecture's own metrics.
    # routing_fallback flags an unparseable controller reply that defaulted to solo.
    run_log["selected_architecture"] = choice
    run_log["selected_parameters"] = params
    run_log["routing_fallback"] = not controller.last_parsed
    run_log["controller_response"] = controller.last_raw_response

    return run_log, is_correct


def run_adjust_experiment(dataset, max_scenarios=NUM_SCENARIOS):
    """Run one dataset combination with controller-routed, per-case parameter tuning.

    Resumable loop over scenarios; each case is dispatched through run_adjust_scenario and
    logged (the chosen architecture's full metrics plus the controller's selection and
    parameters) to the dataset log file main() reads for its summary."""
    scenario_loader = ScenarioLoader(dataset=dataset)
    log_file = get_log_file(dataset)
    completed_scenario_ids = get_completed_scenarios(log_file)
    total_simulated = 0

    for scenario_idx in _shard_range(min(NUM_SCENARIOS, max_scenarios)):
        if scenario_idx in completed_scenario_ids:
            continue

        scenario = scenario_loader.get_scenario(id=scenario_idx)
        if scenario is None:
            continue

        # Isolate per-scenario failures: a single bad case (controller/API error, a runner
        # blow-up) is logged and skipped so the rest of the dataset still runs, rather than
        # aborting the whole batch. Re-run resumes cleanly since nothing was logged for it.
        try:
            run_log, _ = run_adjust_scenario(scenario, dataset, scenario_idx)
        except Exception:
            import traceback
            debugg_log[f"{dataset}_scenario_{scenario_idx}_error"] = traceback.format_exc()
            continue

        log_scenario_data(run_log, log_file)
        total_simulated += 1

    return (len(completed_scenario_ids) + total_simulated) > 0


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
    #datasets_to_test = ['MedQA'] if args.dataset == 'all' else [args.dataset]

    #print(f"Base settings: {args.scenarios} scenarios per combination, {TOTAL_INFERENCES} patient interactions, {CONSULTATION_TURNS} consultation turns")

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
            completed = run_adjust_experiment(dataset, args.scenarios)
        except Exception as e:
            import traceback
            #print(f"Error running {dataset} with dynamic-alteration: {e}")
            traceback.print_exc()
            # Continue with next combination even if this one fails


        #print(f"\n\n{'='*80}")
        #print(f"TESTING: Dataset={dataset} Config= \"Dynamic-Alteration\"")
        #print(f"{'='*80}")

        # Update summary
        combination_key = f"{dataset}_adjust"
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

    with open(os.path.join(BASE_LOG_DIR, "adjust_testing_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)

    debug_log(debugg_log)
    #print("\n\n=== Dynamic-Alteration TESTING COMPLETE ===")
    #print(f"Completed {summary['completed_combinations']}/{summary['total_combinations']} combinations")
    #print(f"Total duration: {summary['total_duration_seconds']/3600:.2f} hours")
    #print(f"Full results saved to {os.path.join(BASE_LOG_DIR, 'adjust_testing_summary.json')}")


if __name__ == "__main__":
    main()
