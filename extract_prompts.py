#!/usr/bin/env python
"""Appendix F — extracts every prompt-construction site (source text, not evaluated strings, since
most are f-strings depending on runtime state) via AST and writes a clean markdown reference.

The shared agent classes (Patient/Doctor/Measurement/Specialist) are duplicated verbatim
across the five baseline files, so they are extracted once from a canonical file.
Architecture-unique agents (Coordinator, Critic, Controller, OracleController,
GraphGeneratorAgent, tiebreaker) are extracted from the file that defines them.
Output: APPENDIX_F_PROMPTS.md in the repo root.
"""
import ast
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

CANONICAL = "baselines/adversarial.py"  # richest file: has Patient/Doctor/Measurement/Specialist/Critic


def load(path):
    p = os.path.join(ROOT, path)
    src = open(p, encoding="utf-8").read()
    return src, ast.parse(src)


def get_class_members(src, tree, cls_name, member_names):
    """Return {member_name: source_text} for FunctionDefs or Assigns inside class cls_name."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in member_names:
                    out[item.name] = ast.get_source_segment(src, item)
                if isinstance(item, ast.Assign):
                    for t in item.targets:
                        if isinstance(t, ast.Name) and t.id in member_names:
                            out[t.id] = ast.get_source_segment(src, item)
                if isinstance(item, ast.FunctionDef):
                    # constants set inside methods (e.g. DoctorAgent.get_final_diagnosis's prompt/system_prompt)
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Assign):
                            for t in sub.targets:
                                if isinstance(t, ast.Name) and t.id in member_names:
                                    key = f"{item.name}.{t.id}"
                                    out.setdefault(key, ast.get_source_segment(src, sub))
    return out


def get_module_const(src, tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.get_source_segment(src, node)
    return None


def md_block(title, code, level=3):
    hashes = "#" * level
    return f"{hashes} {title}\n\n```python\n{code.strip()}\n```\n\n" if code else f"{hashes} {title}\n\n*(not found)*\n\n"


def main():
    out = ["# Appendix F — Agent Prompts\n",
           "Extracted via AST from the runner source (source text, not evaluated — most prompts are "
           "f-strings that depend on runtime scenario state). Shared agent classes are duplicated "
           "verbatim across the 5 baseline files (copy-paste compat-layer style), so each is shown "
           "**once** from its canonical definition; architecture-specific agents follow.\n"]

    # --- Shared agents (canonical: adversarial.py has Patient/Doctor/Measurement/Specialist/Critic)
    src, tree = load(CANONICAL)
    out.append("## Shared agents (identical across all 5 baselines)\n")
    out.append(f"*Canonical source: `{CANONICAL}`*\n")

    pa = get_class_members(src, tree, "PatientAgent", {"system_prompt", "prompt"})
    out.append(md_block("PatientAgent.system_prompt", pa.get("system_prompt")))

    da = get_class_members(src, tree, "DoctorAgent",
                           {"system_prompt", "get_system_prompt", "prompt",
                            "inference_doctor.prompt", "inference_doctor.system_prompt",
                            "determine_specialist.prompt", "determine_specialist.system_prompt",
                            "get_final_diagnosis.prompt", "get_final_diagnosis.system_prompt"})
    out.append(md_block("DoctorAgent.system_prompt (base)", da.get("system_prompt")))
    out.append(md_block("DoctorAgent.get_system_prompt", da.get("get_system_prompt")))
    for k, v in da.items():
        if "." in k:
            out.append(md_block(f"DoctorAgent.{k}", v))

    ma = get_class_members(src, tree, "MeasurementAgent", {"system_prompt", "prompt"})
    out.append(md_block("MeasurementAgent.system_prompt", ma.get("system_prompt")))

    sa = get_class_members(src, tree, "SpecialistAgent", {"system_prompt", "prompt"})
    out.append(md_block("SpecialistAgent.system_prompt", sa.get("system_prompt")))

    ca = get_class_members(src, tree, "CriticAgent", {"system_prompt", "prompt"})
    out.append(md_block("CriticAgent.system_prompt (adversarial-specific agent)", ca.get("system_prompt")))

    minimal_src, minimal_tree = load("baselines/solo.py")
    mp = get_module_const(minimal_src, minimal_tree, "MINIMALIST_PROMPT")
    out.append("## solo (Minimalist) — architecture-unique\n")
    out.append(md_block("MINIMALIST_PROMPT (module constant)", mp))

    # --- hierarchical: CoordinatorAgent
    src2, tree2 = load("baselines/hierarchical.py")
    coa = get_class_members(src2, tree2, "CoordinatorAgent",
                            {"system_prompt", "prompt", "integrate.prompt", "integrate.system_prompt",
                             "finalize.prompt", "finalize.system_prompt"})
    out.append("## hierarchical — architecture-unique\n")
    for k, v in coa.items():
        out.append(md_block(f"CoordinatorAgent.{k}", v))

    # --- redundant: tiebreaker
    src3, tree3 = load("baselines/redundant.py")
    tb = None
    for node in ast.walk(tree3):
        if isinstance(node, ast.FunctionDef) and node.name == "tiebreaker_prompt":
            tb = ast.get_source_segment(src3, node)
    out.append("## redundant — architecture-unique\n")
    out.append(md_block("tiebreaker_prompt()", tb))

    # --- handoff: consultation-specific pieces already covered by DoctorAgent (shared); note it.
    out.append("## handoff — architecture-unique\n")
    out.append("Handoff reuses the shared DoctorAgent/SpecialistAgent prompts above; its unique "
               "behavior (confidence-triggered switching) is a control-flow decision, not a distinct "
               "prompt — see the confidence-check flow in Appendix E (`AppE2_handoff`).\n\n")

    # --- reconfiguration: ControllerAgent
    src4, tree4 = load("orchestration/reconfiguration.py")
    cta = get_class_members(src4, tree4, "ControllerAgent", {"system_prompt", "prompt"})
    out.append("## adjust — architecture-unique\n")
    out.append(md_block("ControllerAgent.system_prompt (selects architecture + tunes params)", cta.get("system_prompt")))
    out.append(md_block("ControllerAgent prompt (call site)", cta.get("prompt")))

    # --- dynamic_selection: ControllerAgent (blind router)
    src5, tree5 = load("orchestration/dynamic_selection.py")
    gca = get_class_members(src5, tree5, "ControllerAgent", {"system_prompt", "prompt"})
    out.append("## grid_selection — architecture-unique\n")
    out.append(md_block("ControllerAgent.system_prompt (blind router, no answer)", gca.get("system_prompt")))
    out.append(md_block("ControllerAgent prompt (call site)", gca.get("prompt")))

    # --- oracle_selection: OracleControllerAgent
    src6, tree6 = load("orchestration/oracle_selection.py")
    oca = get_class_members(src6, tree6, "OracleControllerAgent", {"system_prompt", "prompt"})
    out.append("## oracle_selection — architecture-unique\n")
    out.append(md_block("OracleControllerAgent.system_prompt (sees ground truth)", oca.get("system_prompt")))
    out.append(md_block("OracleControllerAgent prompt (call site)", oca.get("prompt")))

    # --- generate: GraphGeneratorAgent
    src7, tree7 = load("orchestration/generate.py")
    ga = get_class_members(src7, tree7, "GraphGeneratorAgent",
                           {"system_prompt", "node_catalogue", "_default_pipeline",
                            "inference_generator.prompt"})
    out.append("## generate — architecture-unique\n")
    out.append(md_block("GraphGeneratorAgent.system_prompt", ga.get("system_prompt")))
    out.append(md_block("GraphGeneratorAgent.node_catalogue", ga.get("node_catalogue")))
    out.append(md_block("GraphGeneratorAgent inference_generator (prompt assembly)", ga.get("inference_generator.prompt")))

    # --- shared: the LLM-judge grading prompt (is_correct definition) + info-density metric note
    out.append("## Grading (LLM judge) — shared across all arms\n")
    solo_src, solo_tree = load("baselines/solo.py")
    for node in ast.walk(solo_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "grade_diagnoses":
            out.append(md_block("grade_diagnoses() — the Top-k / is_correct judge", ast.get_source_segment(solo_src, node)))

    text = "\n".join(out)
    with open(os.path.join(ROOT, "APPENDIX_F_PROMPTS.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote APPENDIX_F_PROMPTS.md ({len(text)} chars, {text.count('```python')} code blocks)")


if __name__ == "__main__":
    main()
