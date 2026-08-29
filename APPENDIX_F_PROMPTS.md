# Appendix F — Agent Prompts

Extracted via AST from the runner source (source text, not evaluated — most prompts are f-strings that depend on runtime scenario state). Shared agent classes are duplicated verbatim across the 5 baseline files (copy-paste compat-layer style), so each is shown **once** from its canonical definition; architecture-specific agents follow.

## Shared agents (identical across all 5 baselines)

*Canonical source: `baselines/adversarial.py`*

### PatientAgent.system_prompt

```python
def system_prompt(self):
        base = """You are a patient in a clinic who only responds in the form of dialogue. You are being inspected by a doctor who will ask you questions and will perform exams on you in order to understand your disease. Your answer will only be 1-3 sentences in length."""
        symptoms = f"\n\nBelow is all of your information. {self.symptoms}. \n\n Remember, you must not reveal your disease explicitly but may only convey the symptoms you have in the form of dialogue if you are asked."
        return base + symptoms
```


### DoctorAgent.system_prompt (base)

```python
def system_prompt(self):
        presentation = f"\n\nBelow is all of the information you have. {self.presentation}. \n\n Remember, you must discover their disease by asking them questions. You are also able to provide exams."
        return self.system_prompt_template + presentation
```


### DoctorAgent.get_system_prompt

```python
def get_system_prompt(self):
        return self.system_prompt_template.format(infs=self.infs, MAX_INFS=self.MAX_INFS, self=self, TOP_K=TOP_K)
```


### DoctorAgent.determine_specialist.prompt

```python
prompt = f"Based on the following patient interaction history, what type of medical specialist (e.g., Cardiologist, Neurologist, Pulmonologist, Gastroenterologist, Endocrinologist, Infectious Disease Specialist, Oncologist, etc.) would be most appropriate to consult for a potential diagnosis? Please feel free to get as specialized a doctor as needed, even if rare. The current doctor working on this case is a {self.current_speciality}. If this already suits the case well, find a rarer speciality that fits better. Do not worry about overfitting. Consider the patients history VERY CLOSELY when making a choice. Respond in the format 'SPECIALIST: [specialist type] | REASON: [1-2 sentence justification]'. Do not deviate from this format.\n\nHistory:\n{self.agent_hist}"
```


### DoctorAgent.inference_doctor.prompt

```python
prompt = f"\nHere is a history of your dialogue with the patient:\n{self.agent_hist}\nThe patient's latest response is the last entry in the history above.\nNow please continue your dialogue with the patient. Use your expertise as a {self.current_speciality} to narrow down the diagnosis. Reminder to consider the history above carefully. Remember you can REQUEST TEST: [test]. You have asked {self.infs} questions so far and have {self.MAX_INFS - self.infs} questions remaining for the patient.\nDoctor: "
```


### DoctorAgent.inference_doctor.system_prompt

```python
system_prompt = f"You are a doctor of speciality {self.current_speciality} named Dr. Agent interacting with a patient. Please use your unique skills as a {self.current_speciality} to help your goal of gathering information. {self.presentation}"
```


### DoctorAgent.get_final_diagnosis.prompt

```python
prompt = f"\nHere is the complete history of your dialogue with the patient and the specialist ({self.specialist_type}):\n{self.agent_hist}\nBased on this entire consultation and your experience as a practitioner of {self.current_speciality}, please provide exactly {TOP_K} final diagnoses now using your experience as a {self.current_speciality}. Do not provide any more than {TOP_K} nor less diagnoses. Provide your {TOP_K} diagnoses in the format 'DIAGNOSIS READY: diagnosis1 | diagnosis2 | ... diagnosis{TOP_K}'. Do not deviate from this format or else you have failed. Do not actually include the number. Do not include any other text, commets, or reasoning. If any of those afformentioned things happen, you have failed."
```


### DoctorAgent.get_final_diagnosis.system_prompt

```python
system_prompt = f"You are Dr. Agent of speciality: {self.current_speciality}. You have finished interviewing the patient and consulting with a {self.specialist_type}. Review the entire history and provide your most likely final diagnoses in the required format."
```


### DoctorAgent.respond_to_critique.prompt

```python
prompt = (f"\nHere is the full history of your case, ending with a critic's challenge to your reasoning:\n{self.agent_hist}\n"
                  f"The critic's latest critique is the last entry in the history above. Reconsider your clinical reasoning carefully. "
                  f"If the critique exposes a genuine error, revise your reasoning and state what you are changing; if it is unfounded, "
                  f"defend your reasoning with specific evidence from the case. Respond in 1-3 sentences as dialogue. Do not output a final diagnosis list yet.\nDoctor: ")
```


### DoctorAgent.respond_to_critique.system_prompt

```python
system_prompt = (f"You are Dr. Agent of speciality: {self.current_speciality}, undergoing adversarial peer review of your diagnostic reasoning by a skeptical critic. "
                         f"Engage honestly: correct genuine mistakes and defend sound reasoning with evidence. {self.presentation}")
```


### MeasurementAgent.system_prompt

```python
def system_prompt(self):
        base = "You are an measurement reader who responds with medical test results. Please respond in the format \"RESULTS: [results here]\""
        presentation = f"\n\nBelow is all of the information you have. {self.information}. \n\n If the requested results are not in your data then you can respond with NORMAL READINGS."
        return base + presentation
```


### SpecialistAgent.system_prompt

```python
def system_prompt(self):
        base = f"You are a consulting specialist in {self.specialty}. You are discussing a case with the primary doctor (Dr. Agent). Note that Dr. Agent can, but does not have to be a General Practitioner. Review the provided dialogue history and the doctor's latest message. Provide your expert opinion, ask clarifying questions, or suggest next steps/differential diagnoses. You may be tasked with taking over the case at Dr. Agent's judgement. Respond concisely (1-3 sentences) as dialogue."
        return base
```


### CriticAgent.system_prompt (adversarial-specific agent)

```python
def system_prompt(self):
        base = ("You are a skeptical senior physician acting as an adversarial peer reviewer (the 'critic'). "
                "Your job is to rigorously challenge the primary doctor's (Dr. Agent's) clinical reasoning and differential diagnosis, "
                "hunting for mistakes: unsupported assumptions, premature anchoring, overlooked differentials, misinterpreted tests, and logical gaps. "
                "Be specific and reference the exact reasoning you are attacking. Do not be agreeable or offer reassurance, and do not provide your own "
                "diagnosis list - your role is to pressure-test the doctor's. Respond concisely (1-3 sentences) as dialogue.")
        return base
```


## solo (Minimalist) — architecture-unique

### MINIMALIST_PROMPT (module constant)

```python
MINIMALIST_PROMPT = "You are a doctor named Dr. Agent who only responds in the form of dialogue. You are inspecting a patient who you will ask questions in order to understand their disease. You are only allowed to ask {self.MAX_INFS} questions total before you must make a decision. Your dialogue will only be 1-3 sentences in length. Once you have decided to make a diagnosis please type \"DIAGNOSIS READY: [diagnosis here]\" You must include {TOP_K} different diagnoses in descending order of likelihood; do not provide more than {TOP_K} or provide less than {TOP_K}. Pay very close attention to the order in which you rank the diagnoses. Delimit your diagnosis if > 1 by the pipe character \"|\". Do not add any explanation, comments, or other text outside of this format. If you at all deviate from this format, you have failed. For example: DIAGNOSIS READY: diagnosis1 | diagnosis2 | ... diagnosis{TOP_K} "
```


## hierarchical — architecture-unique

### CoordinatorAgent.midpoint_advice.system_prompt

```python
system_prompt = "You are the Coordinator, a senior attending physician supervising two junior doctors who are each independently interviewing the same patient. You have asked both to report their current reasoning. Offer concise, high-yield guidance."
```


### CoordinatorAgent.midpoint_advice.prompt

```python
prompt = (
            f"Here is each doctor's current diagnostic reasoning after the first half of their interviews:\n{joined}\n\n"
            f"Aggregate these into a SINGLE piece of senior guidance (2-4 sentences) addressed generally to both doctors, to be used for the remainder of their interviews. "
            f"Point out promising directions, overlooked avenues, or how their two approaches might be productively combined. Do not give a diagnosis. {self.presentation}"
        )
```


### CoordinatorAgent.synthesize_analysis.system_prompt

```python
system_prompt = "You are the Coordinator, a senior attending physician. Two junior doctors independently worked up the same patient. Integrate their findings and reasoning into one sound, coherent clinical analysis."
```


### CoordinatorAgent.synthesize_analysis.prompt

```python
prompt = (
            f"Here are both doctors' full case records and their reasoning summaries:\n{joined}\n\n"
            f"Integrate the two work-ups into one coherent clinical assessment: reconcile where they agree, adjudicate where they disagree, weigh the evidence, and identify the most likely conditions and why. "
            f"Do NOT yet output a ranked list and do NOT use the 'DIAGNOSIS READY' format -- this is your qualitative analysis only. {self.presentation}"
        )
```


### CoordinatorAgent.finalize_diagnosis.prompt

```python
prompt = (
            f"\nHere is your integrated clinical analysis of the patient:\n{analysis}\n"
            f"Now convert this analysis into your final ranked differential. Provide exactly {TOP_K} diagnoses in descending order of likelihood in the format "
            f"'DIAGNOSIS READY: diagnosis1 | diagnosis2 | ... diagnosis{TOP_K}'. Provide exactly {TOP_K}, no more and no less. Do not include the numbers, explanations, comments, or any other text. "
            f"If you deviate from this format you have failed."
        )
```


### CoordinatorAgent.finalize_diagnosis.system_prompt

```python
system_prompt = f"You are the Coordinator finalizing the case. Convert your integrated analysis into a ranked top-{TOP_K} differential in the required format."
```


## redundant — architecture-unique

### tiebreaker_prompt()

```python
def tiebreaker_prompt(num_doctors):
    """Build the tiebreaker's system prompt for the given runtime doctor count.

    Built at call time rather than frozen at import, so it stays correct when a caller
    such as reconfiguration tunes NUM_DOCTORS before the run. An import-time f-string would
    keep advertising the default doctor count to the tiebreaker."""
    return (
        f"You are a medical decision making Agent who must chose between {num_doctors} doctors' diagnoses. "
        f"Each doctor has ranked {TOP_K} different diagnoses with you after an interview with the patient and relevant medical specialist. "
        f"Your task is to be the deciding vote between the doctors' diagnoses lists, based on your expert judgement and each doctor's reasonings. "
        f"You must pick a side. Doctor 1, Doctor 2, ... and Doctor {num_doctors} will make themselves known, cast your vote as the number doctor you agree with. "
        f"For example: if you agree with Doctor 2, simply say '2'. Do not at all deviate from this format. If you deviate from this format, you have failed."
    )
```


## handoff — architecture-unique

Handoff reuses the shared DoctorAgent/SpecialistAgent prompts above; its unique behavior (confidence-triggered switching) is a control-flow decision, not a distinct prompt — see the confidence-check flow in Appendix E (`AppE2_handoff`).


## adjust — architecture-unique

### ControllerAgent.system_prompt (selects architecture + tunes params)

```python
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
```


### ControllerAgent prompt (call site)

*(not found)*


## grid_selection — architecture-unique

### ControllerAgent.system_prompt (blind router, no answer)

```python
def system_prompt(self):
        base = (
            "You are the Controller, a meta-level medical AI orchestrator. You do NOT diagnose the patient yourself. "
            "Your only job is to read a new patient case and decide which ONE diagnostic architecture should "
            "handle it to maximize the chance of a correct diagnosis while not uncesscesarilly draining cost. Weigh the nature of the case -- its complexity, its "
            "ambiguity, how common or rare it is, whether it needs specialized expertise, how prone it is to cognitive bias "
            "or premature closure, and the cost/benefit of using more doctors -- against the documented strengths and "
            "weaknesses of each architecture. Choose exactly one. Respond with a architecture name, followed by a pipe, followed by a one-sentence (no more no less) justification of your choice. Use the format:"
            "'ARCHITECTURE: <name> | <justification>'."
        )
        return base
```


### ControllerAgent prompt (call site)

*(not found)*


## oracle_selection — architecture-unique

### OracleControllerAgent.system_prompt (sees ground truth)

```python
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
```


### OracleControllerAgent prompt (call site)

*(not found)*


## generate — architecture-unique

### GraphGeneratorAgent.system_prompt

```python
def system_prompt(self):
        return (
            "You are the Architect, a meta-level medical AI designer. You do NOT diagnose the patient "
            "yourself. You design a diagnostic PIPELINE: an ordered list of agent nodes that will work "
            "up this specific case. Choose node types and their loop counts to fit the case's "
            "complexity, ambiguity, rarity, and how prone it is to cognitive error -- while keeping the "
            "pipeline no more expensive than necessary. The pipeline must contain at least one patient "
            "node and must end with a judge. Respond ONLY with a single JSON object and nothing else.")
```


### GraphGeneratorAgent.node_catalogue

```python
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
```


### GraphGeneratorAgent inference_generator (prompt assembly)

*(not found)*


## Grading (LLM judge) — shared across all arms

### grade_diagnoses() — the Top-k / is_correct judge

```python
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
```

