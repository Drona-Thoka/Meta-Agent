"""Oracle Selection: the upper-bound ablation of dynamic_selection.py.

The same single-call selector over the same precomputed grid, except the controller is
shown the case's ground-truth diagnosis and asked which baseline architecture is most
likely to reach it. Against dynamic_selection this measures what the blind controller
loses by not knowing where the case ends up; against oracle_ceiling_accuracy (any
architecture correct) it measures how much of that privileged knowledge an LLM selector
converts into the right pick.

The baseline experiments must already have been run: this module only reads their logs
(baselines/logs/{dataset}_{arch}_log.json). The controller and scenario classes are
copied rather than imported, as in dynamic_selection.py.
"""

import openai, re, random, json, os
from datetime import datetime
import threading
from concurrent.futures import ThreadPoolExecutor
THREADS = int(os.environ.get("THREADS", "1"))
_LOG_LOCK = threading.Lock()
_TOK_LOCK = threading.Lock()
import argparse
from dotenv import load_dotenv

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
BASE_LOG_DIR = os.path.join(SCRIPT_DIR, os.environ.get("LOG_SUBDIR", "logs"))
# Baselines log next to themselves, not under orchestration/.
BASELINE_LOG_DIR = os.path.join(REPO_ROOT, "baselines", os.environ.get("LOG_SUBDIR", "logs"))
MODEL_NAME = os.environ.get("MODEL_NAME")

NUM_SCENARIOS = 324   # Minimum 50 scenarios per dataset combo

# Architecture -> baseline log filename. Keys match the controller's
# architecture_descriptions(); solo's baseline ran under the "Minimalist" config.
ARCH_LOG_NAMES = {
    "solo": "{dataset}_Minimalist_log.json",
    "handoff": "{dataset}_handoff_log.json",
    "redundant": "{dataset}_redundant_log.json",
    "hierarchical": "{dataset}_hierarchical_log.json",
    "adversarial": "{dataset}_adversarial_log.json",
}
ARCH_ORDER = ["solo", "handoff", "redundant", "hierarchical", "adversarial"]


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
                tmp = log_file + ".tmp"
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
            return []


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
            filename = os.path.join(REPO_ROOT, filename)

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


# --- Oracle Controller Agent class ---
# This agent gets case metadata INCLUDING the ground-truth diagnosis, a description of each
# architecture in baselines, and qualitative advantages and disadvantages of each.
class OracleControllerAgent(Agent):
    """Privileged meta-level router that selects which baseline architecture should handle a case.

    Unlike the blind controller in dynamic_selection.py, it IS shown the ground-truth final
    diagnosis. It does not diagnose; it weighs the case AND its known answer against the
    catalogue of architectures and returns the single architecture name it judges most likely
    to arrive at that same conclusion on its own. The architecture names match the files in
    baselines/.
    """

    def __init__(self, scenario=None):
        self.last_raw_response = None
        self.last_choice = None
        self.last_parsed = None
        super().__init__(scenario)

    def _init_data(self):
        pass

    def case_metadata(self):
        """Extract the case metadata the oracle sees.

        Unlike the blind controller's version this includes diagnosis_information(), so
        the router knows the conclusion the chosen architecture has to reach. That is the
        point of the oracle variant."""
        return (
            f"Objective for doctor: {self.scenario.examiner_information()}\n"
            f"Patient presentation: {self.scenario.patient_information()}\n"
            f"Correct final diagnosis (oracle knowledge): {self.scenario.diagnosis_information()}"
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
            "You are the Oracle Controller, a meta-level medical AI orchestrator with privileged knowledge: "
            "for each case you are shown the correct final diagnosis. You do NOT diagnose the patient yourself, "
            "and the architecture you choose will NOT be told the answer -- it must reach it on its own. "
            "Your only job is to decide which ONE diagnostic architecture is most likely to arrive at exactly "
            "this diagnosis. Work backwards from the answer: how obvious or obscure is it given the presentation, "
            "does reaching it demand specialized expertise, is the presentation likely to tempt a doctor toward a "
            "different (wrong) anchor, would independent opinions or supervised synthesis help converge on it -- and "
            "weigh that against the documented strengths and weaknesses of each architecture. Choose exactly one. "
            "Respond with a architecture name, followed by a pipe, followed by a one-sentence (no more no less) "
            "justification of your choice. Use the format:"
            "'ARCHITECTURE: <name> | <justification>'."
        )
        return base

    def inference_controller(self):
        """Query the oracle LLM and return the chosen architecture name.

        The reply is expected as 'ARCHITECTURE: <name>'. The raw reply and parsed
        choice are stored on the instance (last_raw_response / last_choice) so the
        experiment driver can log them without re-querying."""
        descriptions = self.architecture_descriptions()
        catalogue = "\n\n".join(f"- {name}:\n{desc}" for name, desc in descriptions.items())
        # Static catalogue first, per-case metadata after: keeps the large invariant block a
        # stable prefix across scenarios (prefix-cache friendly).
        prompt = (
            f"Here are the available architectures and their trade-offs:\n{catalogue}\n\n"
            f"Here is the case you must route, INCLUDING its correct final diagnosis:\n{self.case_metadata()}\n\n"
            f"Choose the SINGLE architecture most likely to arrive at that same correct diagnosis on its own "
            f"(remember: it will not be told the answer). "
            f" Respond with a architecture name, followed by a pipe, followed by a one-sentence (no more no less) justification of your choice. Use the format:"
            f"'ARCHITECTURE: <name> | <justification>' using one of: {', '.join(descriptions.keys())}."
        )
        raw = query_model(prompt, self.system_prompt())
        self.last_raw_response = raw
        self.last_choice, self.last_parsed = self._parse_choice(raw, list(descriptions.keys()))
        return self.last_choice

    def _parse_choice(self, text, valid):
        """Resolve the chosen architecture from a free-text reply.

        Returns (name, parsed): `parsed` is True when the name was actually found in
        the reply, False when we fell back to the first/simplest architecture because
        the reply was unparseable. The caller logs that flag so a genuine 'solo' choice
        is never confused with a parse failure that defaulted to solo.

        Prefer the name following the 'ARCHITECTURE:' tag (earliest-mentioned wins);
        otherwise accept a single architecture named anywhere in the reply; otherwise
        fall back to the first/simplest architecture so the caller always gets a valid name."""
        lowered = text.lower()
        if "architecture:" in lowered:
            tail = lowered.split("architecture:", 1)[-1]
            hits = [(tail.find(name), name) for name in valid if name in tail]
            if hits:
                return min(hits)[1], True
        mentioned = [name for name in valid if name in lowered]
        if len(mentioned) == 1:
            return mentioned[0], True
        return valid[0], False


def get_oracle_log_file(dataset):
    """Per-dataset output log for the oracle-selection run (in orchestration/logs)."""
    os.makedirs(BASE_LOG_DIR, exist_ok=True)
    return os.path.join(BASE_LOG_DIR, f"{dataset}_oracle_selection_log.json")


def load_grid(dataset):
    """Load every architecture's baseline log into grid[arch][scenario_id] = entry.

    Returns (grid, common_ids):
      grid        {arch: {scenario_id: log_entry}}
      common_ids  sorted scenario_ids present for every architecture, so whichever
                    architecture the oracle picks has a cached result to look up.

    Raises ValueError naming the missing baselines if any architecture log is absent --
    the grid can only be built once every baseline experiment has been run."""
    grid = {}
    missing = []
    for arch in ARCH_ORDER:
        path = os.path.join(BASELINE_LOG_DIR, ARCH_LOG_NAMES[arch].format(dataset=dataset))
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            missing.append(arch)
            grid[arch] = {}
            continue
        with open(path, "r") as f:
            try:
                entries = json.load(f)
            except json.JSONDecodeError:
                missing.append(arch)
                grid[arch] = {}
                continue
        grid[arch] = {
            e["scenario_id"]: e
            for e in entries
            if e.get("scenario_id") is not None
        }

    if missing:
        raise ValueError(
            f"Cannot build grid for '{dataset}': missing/empty baseline logs for "
            f"{missing}. Run those baseline experiments first so their logs exist in "
            f"{BASELINE_LOG_DIR}."
        )

    id_sets = [set(grid[arch].keys()) for arch in ARCH_ORDER]
    common_ids = sorted(set.intersection(*id_sets)) if id_sets else []
    return grid, common_ids


def _is_correct(entry):
    """Coerce a baseline log entry's is_correct to a clean bool."""
    return bool(entry.get("is_correct"))


# --- Single case: oracle picks, grid supplies the outcome ---
def run_oracle_selection_scenario(scenario, scenario_idx, grid):
    """Route one case through the oracle, then read the outcome from the grid.

    Returns (run_log, is_correct): the oracle, having seen the answer, picks an
    architecture, and that architecture's cached result is looked up.
    correct_architectures records which picks would have been right, so oracle regret
    can be computed per case."""
    oracle = OracleControllerAgent(scenario=scenario)
    choice = oracle.inference_controller()

    is_correct = _is_correct(grid[choice][scenario_idx])
    correct_architectures = [
        arch for arch in ARCH_ORDER if _is_correct(grid[arch][scenario_idx])
    ]

    run_log = {
        "scenario_id": scenario_idx,
        "timestamp": datetime.now().isoformat(),
        "selected_architecture": choice,
        # routing_fallback flags an unparseable oracle reply that defaulted to solo,
        # so it is not counted as a genuine solo choice.
        "routing_fallback": not oracle.last_parsed,
        "oracle_response": oracle.last_raw_response,
        "correct_architectures": correct_architectures,
        "is_correct": is_correct,
    }
    return run_log, is_correct


def run_oracle_selection_experiment(dataset, max_scenarios=NUM_SCENARIOS):
    """Resumable loop: for each complete-grid case, the oracle picks and we look up.

    Logs one entry per case to orchestration/logs/{dataset}_oracle_selection_log.json. Returns
    True if at least one case for this dataset has been completed (across sessions)."""
    grid, common_ids = load_grid(dataset)
    scenario_loader = ScenarioLoader(dataset=dataset)

    log_file = get_oracle_log_file(dataset)
    completed_scenario_ids = get_completed_scenarios(log_file)

    total_simulated_current_session = 0
    eligible_ids = [sid for sid in common_ids if sid < max_scenarios]

    _todo = [i for i in eligible_ids if i not in completed_scenario_ids]
    _cnt = {"sim": 0}
    _cl = threading.Lock()
    def _work(scenario_idx):
        scenario = scenario_loader.get_scenario(id=scenario_idx)
        if scenario is None:
            return
        run_log, _ = run_oracle_selection_scenario(scenario, scenario_idx, grid)
        log_scenario_data(run_log, log_file)
        with _cl:
            _cnt["sim"] += 1
    if THREADS > 1:
        try:
            _get_client()
        except Exception:
            pass
        with ThreadPoolExecutor(max_workers=THREADS) as _ex:
            list(_ex.map(_work, _todo))
    else:
        for _i in _todo:
            _work(_i)
    total_simulated_current_session = _cnt["sim"]

    final_completed_count = len(completed_scenario_ids) + total_simulated_current_session
    return final_completed_count > 0


def _summarize(results):
    """Compute oracle-selection metrics from a dataset's logged entries."""
    total = len(results)
    if total == 0:
        return {"scenarios_run": 0}

    oracle_correct = sum(1 for e in results if e.get("is_correct"))
    fallbacks = sum(1 for e in results if e.get("routing_fallback"))
    # The true best-possible selector: a case is winnable when ANY architecture got it right.
    winnable = sum(1 for e in results if e.get("correct_architectures"))

    # Distribution of what the oracle actually picked.
    choice_dist = {arch: 0 for arch in ARCH_ORDER}
    for e in results:
        c = e.get("selected_architecture")
        if c in choice_dist:
            choice_dist[c] += 1

    return {
        "scenarios_run": total,
        "oracle_accuracy": (oracle_correct / total) * 100,
        "oracle_ceiling_accuracy": (winnable / total) * 100,
        "oracle_choice_distribution": choice_dist,
        "routing_fallbacks": fallbacks,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Oracle controller selection (selector sees the answer; reads baseline logs, no live runs)"
    )
    parser.add_argument('--dataset', choices=['MedQA', 'NEJM', 'NEJM_Ext', 'all'], default='all',
                        help='Which dataset to use (default: all)')
    parser.add_argument('--scenarios', type=int, default=NUM_SCENARIOS,
                        help=f'Max scenario id to consider (default: {NUM_SCENARIOS})')
    args = parser.parse_args()

    datasets_to_test = ['MedQA', 'NEJM_Ext'] if args.dataset == 'all' else [args.dataset]

    summary = {
        "start_time": datetime.now().isoformat(),
        "completed_combinations": 0,
        "total_combinations": len(datasets_to_test),
        "results_by_combination": {},
    }

    for dataset in datasets_to_test:
        completed = False
        try:
            completed = run_oracle_selection_experiment(dataset, args.scenarios)
        except Exception:
            import traceback
            traceback.print_exc()
            # Continue with the next dataset even if this one fails (e.g. missing logs).

        combination_key = f"{dataset}_oracle_selection"
        log_file = get_oracle_log_file(dataset)

        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                results = json.load(f)
            combo = {"completed": completed}
            combo.update(_summarize(results))
            summary["results_by_combination"][combination_key] = combo

            if completed:
                summary["completed_combinations"] += 1

    summary["end_time"] = datetime.now().isoformat()
    summary["total_duration_seconds"] = (
        datetime.fromisoformat(summary["end_time"])
        - datetime.fromisoformat(summary["start_time"])
    ).total_seconds()

    with open(os.path.join(BASE_LOG_DIR, "oracle_selection_testing_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
