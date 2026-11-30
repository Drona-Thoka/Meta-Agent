#!/usr/bin/env python
"""Build the project website into a separate checkout of the site repo.

    python build_site.py --out ../evaluation-of-routing-LLM-MAS-clinical.github.io

The hand-written page lives in site_src/. This script copies it, renders the paper's main
figures to PNG, and writes every data file the page reads:

  data/results.json         accuracy + Wilson 95% interval per model x dataset x arm x k
  data/wall_<model>.json    per-case correctness for every arm and router (the case wall)
  data/cases/<model>/<dataset>_<id>.json.gz   every arm's transcript for one case (replay)
  data/pipelines.json       the Generating Architecture's designs, grouped by shape
  data/paper.json           title, abstract, captions and prompt tables, taken from paper.tex

Numbers come from _figdata.py, the same layer behind the paper's figures and tables. Text comes
from the camera-ready LaTeX, so the site quotes the paper instead of paraphrasing it. Rebuilding
needs the raw run logs under baselines/logs*/ and orchestration/logs*/.
"""
import argparse
import gzip
import html
import json
import os
import re
import shutil
from collections import Counter, defaultdict

import _figdata as fd

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "site_src")
# Body text, captions and figures come from the submitted paper, which carries the 20-turn
# adversarial results. The local camera-ready clone predates that fix (its numbers come from the
# 10-turn logs), so only its title and venue line are used. Pass --paper <dir> to take everything
# from one source instead, e.g. the camera-ready downloaded from Overleaf.
PAPER_DIR = os.path.join(os.path.dirname(ROOT), "Meta-Agent-NuerIPS")
META_DIR = os.path.join(os.path.dirname(ROOT), "Meta-Agent-NuerIPS---Interactions-2026")

BASE = [a for a, _ in fd.BASE_ARMS]                    # solo handoff hierarchical redundant adversarial
DYN = [a for a, _ in fd.DYN_ARMS]                      # adjust generate
ROUTERS = [("dynamic", "grid"), ("oracle", "oracle"), ("random", "random")]
MODEL_SLUG = {"o4-mini": "o4-mini", "Flash-Lite": "flash-lite", "v4-pro": "v4-pro"}
DATASETS = [d for d, _ in fd.DSETS]

# Main-paper figures, by \label in paper.tex. The PNG is rendered from the camera-ready PDF.
MAIN_FIGURES = [
    ("fig:A1-F13", "M1_complementarity"),
    ("fig:H1", "H1_generate_deficit"),
    ("fig:E2", "E2_rank_bump"),
    ("fig:I1", "I1_phi_matrix"),
    ("fig:F28", "F28_forest_ci"),
]


# ----------------------------------------------------------------------------- LaTeX -> text
REFS, CITES = {}, {}   # filled by read_paper(): label -> printed number, bib key -> "Liu et al."


def delatex(s):
    """Strip the LaTeX this paper actually uses down to plain text.

    citet becomes the authors' names, cite/citep are dropped, and ref becomes the number LaTeX
    would print, so a sentence reads as it does in the PDF minus the bracketed citations."""
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = s.replace("\\ ", " ")                                   # LaTeX control space, "Avg.\ x"
    s = re.sub(r"\\citet\{([^}]*)\}",
               lambda m: " and ".join(CITES.get(k.strip(), "") for k in m.group(1).split(",")), s)
    s = re.sub(r"\\(?:cite|citep)\{[^}]*\}", "", s)
    s = re.sub(r"(?:~|\s)?\\ref\{([^}]*)\}", lambda m: " " + REFS.get(m.group(1), ""), s)
    s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
    for cmd in ("textbf", "textit", "emph", "texttt", "textsc", "mathrm", "text"):
        s = re.sub(r"\\%s\{([^{}]*)\}" % cmd, r"\1", s)
    s = s.replace(r"\times", "×").replace(r"\geq", "≥").replace(r"\leq", "≤").replace(r"\pm", "±")
    s = s.replace(r"\phi", "φ").replace(r"\ldots", "…").replace(r"\dots", "…")
    s = re.sub(r"\{,\}", ",", s)                                   # $1{,}002$
    s = s.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&").replace(r"\#", "#")
    s = s.replace(r"\{", "\x00L").replace(r"\}", "\x00R")
    s = s.replace("$", "").replace("``", "\u201c").replace("''", "\u201d")
    s = s.replace("---", "\u2014").replace("--", "\u2013")
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)                         # leftover commands
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\x00L", "{").replace("\x00R", "}").replace("~", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([.,;:)])", r"\1", s)                         # space left by a dropped \cite
    s = re.sub(r"\(\s*\)", "", s)                                 # "( )" left by a dropped \citep
    s = s.replace("et al..", "et al.")                            # citet at the end of a sentence
    s = s.replace("( ", "(")                                      # "(\ref{x})" leaves "( 4.1)"
    return re.sub(r"\s{2,}", " ", s).strip()


def brace_arg(text, start):
    """Return (content, end) of the {...} group opening at text[start]."""
    assert text[start] == "{"
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    raise ValueError("unbalanced braces")


def number_labels(tex):
    """Map every label to what ref prints: section numbers (letters after appendix) and
    figure/table numbers, counted in document order as the article class does."""
    refs, sec, sub, fig, tab, appendix = {}, 0, 0, 0, 0, False
    current, in_float = "", None
    tok = re.compile(r"\\(section|subsection|appendix|begin\{(figure|table)\}|end\{(figure|table)\}|label)"
                     r"(?:\{([^}]*)\})?")
    for m in tok.finditer(tex):
        kind = m.group(1)
        if kind == "appendix":
            appendix, sec, sub = True, 0, 0
        elif kind == "section":
            sec, sub = sec + 1, 0
            current = chr(64 + sec) if appendix else str(sec)
        elif kind == "subsection":
            sub += 1
            current = f"{chr(64 + sec) if appendix else sec}.{sub}"
        elif kind.startswith("begin"):
            in_float = m.group(2)
            fig, tab = (fig + 1, tab) if in_float == "figure" else (fig, tab + 1)
        elif kind.startswith("end"):
            in_float = None
        elif kind == "label" and m.group(4):
            refs[m.group(4)] = (str(fig if in_float == "figure" else tab)) if in_float else current
    return refs


def bib_names(bib_path):
    """bib key -> "Surname et al." / "Surname and Surname" / "Surname", as natbib's citet prints."""
    out = {}
    if not os.path.exists(bib_path):
        return out
    bib = open(bib_path, encoding="utf-8").read()
    for m in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", bib, re.S):
        a = re.search(r"author\s*=\s*[{\"](.*?)[}\"]\s*,?\s*\n", m.group(2), re.S)
        if not a:
            continue
        people = [p.strip() for p in re.split(r"\s+and\s+", a.group(1).replace("\n", " ")) if p.strip()]
        sur = [(p.split(",")[0] if "," in p else p.split()[-1]).strip("{} ") for p in people]
        out[m.group(1).strip()] = (sur[0] if len(sur) == 1 else f"{sur[0]} and {sur[1]}"
                                   if len(sur) == 2 else f"{sur[0]} et al.")
    return out


def latex_table(tex, label):
    """The tabular in the float labelled `label`: header rows as [[text, colspan], ...] and body
    rows as lists of plain cells."""
    t = tex[tex.index(r"\label{%s}" % label):]
    head = t[t.index(r"\toprule") + 8:t.index(r"\midrule")]
    body = t[t.index(r"\midrule") + 8:t.index(r"\bottomrule")]
    header = []
    for line in head.split(r"\\"):
        line = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", line).strip()
        if "&" not in line:
            continue
        cells = []
        for c in line.split("&"):
            m = re.match(r"\s*\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}\s*$", c)
            cells.append([delatex(m.group(2)), int(m.group(1))] if m else [delatex(c), 1])
        header.append(cells)
    rows = []
    for line in body.split(r"\\"):
        line = re.sub(r"\\(rowcolor|cellcolor)\{[^}]*\}", "", line).strip()
        if "&" in line:
            rows.append([delatex(c) for c in line.split("&")])
    return dict(header=header, rows=rows)


def read_paper(paper_dir, meta_dir):
    tex = open(os.path.join(paper_dir, "paper.tex"), encoding="utf-8").read()
    meta = open(os.path.join(meta_dir, "paper.tex"), encoding="utf-8").read()
    REFS.clear(); REFS.update(number_labels(tex))
    CITES.clear(); CITES.update(bib_names(os.path.join(paper_dir, "references.bib")))
    out = {}
    out["title"] = delatex(brace_arg(meta, meta.index("{", meta.index(r"\title")))[0])
    out["venue"] = delatex(brace_arg(meta, meta.index("{", meta.index(r"\workshoptitle")))[0])
    author = brace_arg(tex, tex.index("{", tex.index(r"\author")))[0]
    lines = [delatex(x) for x in author.split(r"\\")]
    out["author"], out["affiliation"] = lines[0], lines[1]
    abstract = tex[tex.index(r"\begin{abstract}") + 16:tex.index(r"\end{abstract}")]
    out["abstract"] = delatex(abstract)

    # every captioned float, keyed by its label
    caps = {}
    for m in re.finditer(r"\\begin\{(figure|table)\}(.*?)\\end\{\1\}", tex, re.S):
        body = m.group(2)
        if r"\caption" not in body:
            continue
        cap = delatex(brace_arg(body, body.index("{", body.index(r"\caption")))[0])
        lab = re.search(r"\\label\{([^}]*)\}", body)
        if lab:
            caps[lab.group(1)] = cap
    out["captions"] = caps

    # the Results subsections, as plain paragraphs (figure/table floats removed)
    res = tex[tex.index(r"\section{Results}"):tex.index(r"\section{Limitations")]
    sections = []
    for m in re.finditer(r"\\subsection\{([^}]*)\}\s*\\label\{([^}]*)\}(.*?)(?=\\subsection|\Z)", res, re.S):
        body = re.sub(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", "", m.group(3), flags=re.S)
        paras = [delatex(p) for p in re.split(r"\n\s*\n", body)]
        paras = [p for p in paras if len(p) > 40]
        sections.append(dict(title=m.group(1), label=m.group(2), paragraphs=paras))
    out["results"] = sections

    # Methods paragraphs for each architecture, keyed by the bold name that opens them
    meth = tex[tex.index(r"\section{Methods}"):tex.index(r"\section{Results}")]
    arch_text = {}
    for p in re.split(r"\n\s*\n", meth):
        m = re.match(r"\s*The \\textbf\{([^}]*)\}", p)
        if m:
            arch_text[m.group(1)] = delatex(p)
    agent_para = next(p for p in re.split(r"\n\s*\n", meth) if r"\textbf{Patient Agent}" in p)
    out["architecture_text"] = arch_text
    out["agent_system"] = delatex(agent_para)
    out["conclusion"] = delatex(tex[tex.index(r"\section{Conclusion}") + 19:tex.index(r"\bibliographystyle")])

    # Appendix F prompt tables: caption + (role, text) rows, verbatim
    appf = tex[tex.index(r"\label{appendix:F}"):]
    prompts = []
    for m in re.finditer(r"\\begin\{table\}(.*?)\\end\{table\}", appf, re.S):
        body = m.group(1)
        cap = delatex(brace_arg(body, body.index("{", body.index(r"\caption")))[0])
        inner = body[body.index(r"\midrule") + 8:body.rindex(r"\bottomrule")]
        rows = []
        for row in re.split(r"\\\\\s*(?:\\midrule)?", inner):
            if "&" not in row:
                continue
            role, text = row.split("&", 1)
            rows.append([delatex(role), delatex(text)])
        prompts.append(dict(caption=cap, rows=rows))
    out["prompts"] = prompts
    out["tables"] = {k: dict(number=REFS.get(k), caption=caps.get(k), **latex_table(tex, k))
                     for k in ("tab:J1", "tab:B1")}
    lim = tex[tex.index(r"\section{Limitations"):tex.index(r"\section{Conclusion}")]
    out["limitations"] = [delatex(p) for p in re.split(r"\n\s*\n", lim.split("\n", 1)[1]) if p.strip()]
    return out


# ----------------------------------------------------------------------------- index.html
# Which floats sit in which Results subsection, in the paper's order.
RESULT_FLOATS = {
    "section:Results-Baseline": ["tab:J1", "fig:A1-F13"],
    "section:Results-Orchestrating": ["tab:B1", "fig:H1"],
    "section:Results-Synchronization": ["fig:E2", "fig:I1"],
    "section:Results-Robustness": ["fig:F28"],
}
SITE_URL = "https://evaluation-of-routing-llm-mas-clinical.github.io/"
LINKS = {
    "paper": "https://openreview.net/forum?id=KBFxkm2o7e",
    "pdf": "https://openreview.net/pdf?id=KBFxkm2o7e",
    "code": "https://github.com/Drona-Thoka/Meta-Agent",
    "logs": "https://github.com/Drona-Thoka/Meta-Agent/releases/tag/v1.0",
}
ICONS = {
    "paper": '<path d="M6 2h9l5 5v15H6z" fill="none" stroke="currentColor" stroke-width="2"/>'
             '<path d="M15 2v5h5" fill="none" stroke="currentColor" stroke-width="2"/>',
    "code": '<path d="M9 7l-5 5 5 5M15 7l5 5-5 5" fill="none" stroke="currentColor" stroke-width="2"/>',
    "logs": '<path d="M12 3v12M7 10l5 5 5-5M5 20h14" fill="none" stroke="currentColor" stroke-width="2"/>',
    "bib": '<path d="M6 3h12v18l-6-4-6 4z" fill="none" stroke="currentColor" stroke-width="2"/>',
}


def esc(s):
    return html.escape(s or "", quote=True)


def button(kind, label, href):
    icon = f'<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">{ICONS[kind]}</svg>'
    return f'<a class="pub-button" href="{esc(href)}">{icon}<span>{esc(label)}</span></a>'


def table_html(t):
    head = "".join("<tr>" + "".join(f'<th colspan="{span}">{esc(txt)}</th>' if span > 1 else f"<th>{esc(txt)}</th>"
                                    for txt, span in row) + "</tr>" for row in t["header"])
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in t["rows"])
    return (f'<figure class="paper-table"><figcaption><b>Table {esc(t["number"])}.</b> {esc(t["caption"])}'
            f'</figcaption><div class="table-scroll"><table class="table is-narrow">'
            f"<thead>{head}</thead><tbody>{body}</tbody></table></div></figure>")


def figure_html(f):
    return (f'<figure class="paper-figure"><img src="{esc(f["file"])}" loading="lazy" '
            f'alt="Figure {esc(f["number"])}: {esc(f["caption"])}"><figcaption><b>Figure {esc(f["number"])}.</b> '
            f'{esc(f["caption"])}</figcaption></figure>')


def results_html(paper):
    figs = {f["label"]: f for f in paper["figures"]}
    parts = []
    for sec in paper["results"]:
        floats = [paper["tables"][k] if k.startswith("tab:") else figs[k]
                  for k in RESULT_FLOATS.get(sec["label"], [])]
        number = REFS.get(sec["label"], "")
        parts.append(f'<div class="result-block"><h3 class="title is-4">{esc(number)} {esc(sec["title"])}</h3>')
        paras = list(sec["paragraphs"])
        for i, fl in enumerate(floats):
            parts.append(table_html(fl) if "rows" in fl else figure_html(fl))
            if i < len(paras):
                parts.append(f'<div class="content"><p>{esc(paras[i])}</p></div>')
        for p in paras[len(floats):]:
            parts.append(f'<div class="content"><p>{esc(p)}</p></div>')
        parts.append("</div>")
    return "\n".join(parts)


def bibtex(paper):
    surname = paper["author"].split()[-1]
    first = " ".join(paper["author"].split()[:-1])
    return (f"@inproceedings{{{surname.lower()}2026evaluation,\n"
            f"  title     = {{{paper['title']}}},\n"
            f"  author    = {{{surname}, {first}}},\n"
            f"  booktitle = {{{paper['venue']}}},\n"
            f"  year      = {{2026}},\n"
            f"  url       = {{{LINKS['paper']}}}\n}}")


def data_html(paper):
    seeds = next((s for p in paper["limitations"] for s in sentences(p) if "seed" in s), "")
    logs = (f'<a href="{esc(LINKS["logs"])}">the run logs</a>' if LINKS["logs"]
            else "the run logs (release in preparation)")
    return (f'<p>Code: <a href="{esc(LINKS["code"])}">{esc(LINKS["code"])}</a>. Raw data: {logs}.</p>'
            f"<p>Every number, transcript and pipeline on this page is generated from those logs by "
            f"<code>build_site.py</code> in the code repository, and the build stops if its numbers "
            f"disagree with the paper's Tables 1 and 2.</p>"
            f"<p>{esc(seeds)}</p>")


def render_index(out_dir, paper):
    links = [button("paper", "Paper", LINKS["paper"]), button("code", "Code", LINKS["code"])]
    if LINKS["logs"]:
        links.append(button("logs", "Logs", LINKS["logs"]))
    links.append(button("bib", "BibTeX", "#BibTeX"))
    # One abstract sentence, short enough that search results show it whole.
    description = sentences(paper["abstract"])[2]
    ld = {"@context": "https://schema.org", "@type": "ScholarlyArticle",
          "headline": paper["title"], "name": paper["title"], "abstract": paper["abstract"],
          "author": [{"@type": "Person", "name": paper["author"]}], "datePublished": "2026",
          "url": SITE_URL, "image": SITE_URL + "static/images/card.png",
          "sameAs": [LINKS["paper"]], "isPartOf": {"@type": "Event", "name": paper["venue"]}}
    fill = {
        "title": esc(paper["title"]), "venue": esc(paper["venue"]), "author": esc(paper["author"]),
        "affiliation": esc(paper["affiliation"]), "abstract": esc(paper["abstract"]),
        "description": esc(description),
        "site_url": SITE_URL, "pdf_url": LINKS["pdf"],
        "jsonld": json.dumps(ld, ensure_ascii=False).replace("</", "<\\/"), "citation_author": esc(paper["author"]),
        "links": "".join(links), "results": results_html(paper), "bibtex": esc(bibtex(paper)),
        "data_section": data_html(paper),
    }
    page = open(os.path.join(SRC, "index.html"), encoding="utf-8").read()
    for k, v in fill.items():
        page = page.replace("{{%s}}" % k, v)
    left = re.findall(r"\{\{\w+\}\}", page)
    if left:
        raise SystemExit(f"unfilled placeholders in index.html: {left}")
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)


# ----------------------------------------------------------------------------- results.json
def kpct(entries, k):
    n = len(entries)
    c = sum(1 for e in entries if e.get(f"Top_{k} is_correct"))
    p, lo, hi = fd.wilson_ci(c, n)
    return dict(c=c, n=n, p=round(p, 2), lo=round(lo, 2), hi=round(hi, 2))


def results_json():
    out = {"models": [m for m, _, _ in fd.MODELS], "datasets": DATASETS + ["pooled"],
           "ds_display": {**fd.DS_DISPLAY, "pooled": "Both"}, "k": fd.K_VALUES,
           "static": BASE, "orchestrating": DYN, "routers": [r for r, _ in ROUTERS], "cells": {}}
    for model, _, _ in fd.MODELS:
        for ds in DATASETS + ["pooled"]:
            get = (lambda a: fd.load_both(model, a)) if ds == "pooled" else (lambda a: fd.load(model, a, ds))
            rget = ((lambda kind: fd.router_load_both(model, kind)) if ds == "pooled"
                    else (lambda kind: fd.router_entries(model, kind, ds)))
            cell = {"arms": {}, "ref": {}}
            for a in BASE + DYN:
                cell["arms"][a] = {k: kpct(get(a), k) for k in fd.K_VALUES}
            for name, kind in ROUTERS:
                cell["arms"][name] = {k: kpct(rget(kind), k) for k in fd.K_VALUES}
            for k in fd.K_VALUES:
                vals = [cell["arms"][a][k]["p"] for a in BASE]
                dsets = DATASETS if ds == "pooled" else [ds]
                hit = n = 0
                for d in dsets:
                    sids, per = fd.aligned(model, d, BASE, key=f"Top_{k} is_correct")
                    n += len(sids)
                    hit += sum(1 for s in sids if any(per[a][s] for a in BASE))
                cell["ref"][k] = dict(mean=round(sum(vals) / len(vals), 2), best=max(vals),
                                      ceiling=round(100.0 * hit / n, 2))
            out["cells"][f"{model}|{ds}"] = cell
    return out


def check_against_paper(tex, res):
    """Compare results.json with the paper's Table 1 (tab:J1) and Table 2 (tab:B1).

    Table 1 is each static arm's pooled accuracy averaged over the three models; Table 2 is
    Top-7 per model x dataset. Returns a list of mismatch strings (empty when they agree)."""
    bad = []
    j1 = tex[tex.index(r"\label{tab:J1}"):]
    j1 = j1[:j1.index(r"\bottomrule")]
    for line in j1.splitlines():
        m = re.search(r"\}\s*(%s)\s*&(.*)" % "|".join(BASE), line)
        if not m:
            continue
        vals = [float(x) for x in m.group(2).replace("\\\\", "").split("&")[:4]]
        for k, v in zip(fd.K_VALUES, vals):
            cells = [res["cells"][f"{mod}|pooled"]["arms"][m.group(1)][k] for mod in res["models"]]
            got = sum(100.0 * c["c"] / c["n"] for c in cells) / len(cells)   # unrounded, as the paper
            if abs(got - v) > 0.006:
                bad.append(f"Table 1 {m.group(1)} Top-{k}: paper {v}, logs {got:.2f}")
    b1 = tex[tex.index(r"\label{tab:B1}"):]
    b1 = b1[:b1.index(r"\bottomrule")]
    rows = {"mean baseline": ("ref", "mean"), "best baseline": ("ref", "best"), "ceiling": ("ref", "ceiling"),
            "dynamic": ("arm", "dynamic"), "reconfiguration": ("arm", "adjust"),
            "oracle": ("arm", "oracle"), "random": ("arm", "random")}
    cols = [(mod, ds) for mod in res["models"] for ds in DATASETS]
    for line in b1.splitlines():
        name = line.split("&")[0].strip()
        if name not in rows:
            continue
        kind, key = rows[name]
        for (mod, ds), v in zip(cols, [float(x) for x in re.findall(r"\}(\d+\.\d+)", line)]):
            cell = res["cells"][f"{mod}|{ds}"]
            got = cell["ref"][7][key] if kind == "ref" else cell["arms"][key][7]["p"]
            if abs(got - v) > 0.006:
                bad.append(f"Table 2 {name} {mod} {ds}: paper {v}, logs {got:.2f}")
    return bad


# ----------------------------------------------------------------------------- per-case data
def first_k(e):
    """Smallest k at which the correct diagnosis is in the list, 0 if never."""
    for k in fd.K_VALUES:
        if e.get(f"Top_{k} is_correct"):
            return k
    return 0


def turns(dh):
    rows = []
    for x in dh or []:
        if not isinstance(x, dict):
            continue
        r = [x.get("speaker") or "", x.get("phase") or "", (x.get("text") or "").strip()]
        if x.get("worker") is not None:
            r.append(x["worker"])
        rows.append(r)
    return rows


def justification(raw):
    try:
        return json.loads(raw).get("justification")
    except (TypeError, ValueError, AttributeError):
        return None


def arm_record(arm, e):
    rank = e.get("Top_7 correct rank")
    rec = dict(dx=e.get("top_K diagnoses") or [], k=first_k(e),
               rank=rank if isinstance(rank, int) and not isinstance(rank, bool) else None)
    if arm == "redundant":
        rec["doctors"] = [dict(d=turns(doc.get("dialogue_history")), dx=doc.get("diagnoses") or [],
                               k=first_k(doc)) for doc in e.get("doctors") or []]
        v = e.get("votes") or {}
        rec["votes"] = dict(ballots=v.get("doctor_ballots"), tiebreak=v.get("tiebreaker_vote"),
                            winner=e.get("winning_doctor_index"))
    else:
        rec["d"] = turns(e.get("dialogue_history"))
    if arm == "handoff":
        rec["switches"] = e.get("doctors_switched")
        rec["confidence"] = e.get("confidence")
    if arm == "hierarchical":
        rec["advice"] = e.get("coordinator_advice")
        rec["analysis"] = e.get("coordinator_analysis")
    if arm == "adversarial":
        rec["pre"] = e.get("pre_critique_diagnoses")
        rec["revised"] = e.get("diagnosis_revised")
    if arm == "adjust":
        rec["chose"] = e.get("selected_architecture")
        rec["params"] = e.get("selected_parameters")
        rec["why"] = justification(e.get("controller_response"))
        rec["fallback"] = e.get("routing_fallback")
    if arm == "generate":
        rec["pipeline"] = e.get("generated_pipeline")
        rec["repairs"] = e.get("builder_adjustments")
        rec["fallback"] = e.get("generation_fallback")
        rec["why"] = justification(e.get("generator_response"))
    return rec


def load_router_logs(model, ds):
    dyn = next(d for m, _, d in fd.MODELS if m == model)
    out = {}
    for name, kind in ROUTERS:
        p = os.path.join(ROOT, dyn, f"{ds}_{kind}_selection_log.json")
        rows = fd._dedupe(json.load(open(p, encoding="utf-8")))
        out[name] = {r["scenario_id"]: r for r in rows}
    return out


EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def write_cases(out_dir):
    """Per-case gz files + the wall. Returns {model: wall}."""
    walls = {}
    total = 0
    for model, _, _ in fd.MODELS:
        slug = MODEL_SLUG[model]
        os.makedirs(os.path.join(out_dir, "data", "cases", slug), exist_ok=True)
        wall = {"arms": BASE + DYN, "routers": [r for r, _ in ROUTERS], "datasets": {}}
        for ds in DATASETS:
            by_arm = {a: {x["scenario_id"]: x for x in fd.load(model, a, ds)} for a in BASE + DYN}
            routers = load_router_logs(model, ds)
            sids = sorted(set.intersection(*[set(v) for v in by_arm.values()]))
            rows = []
            for sid in sids:
                case = {"model": model, "dataset": ds, "id": sid,
                        "dx": by_arm["solo"][sid].get("correct_diagnosis"), "arms": {}, "routers": {}}
                for a in BASE + DYN:
                    case["arms"][a] = arm_record(a, by_arm[a][sid])
                picks = []
                for name, _ in ROUTERS:
                    r = routers[name].get(sid) or {}
                    chose = r.get("selected_architecture")
                    case["routers"][name] = dict(chose=chose, fallback=r.get("routing_fallback"),
                                                 why=justification(r.get("controller_response")))
                    picks.append(chose)
                text = json.dumps(case, ensure_ascii=False, separators=(",", ":"))
                # Simulated patients sometimes invent contact details; the addresses could belong
                # to real people, so the published copy drops them. The raw logs are unchanged.
                text = EMAIL.sub("[email removed]", text)
                blob = text.encode("utf-8")
                path = os.path.join(out_dir, "data", "cases", slug, f"{ds}_{sid}.json.gz")
                with open(path, "wb") as f:
                    f.write(gzip.compress(blob, compresslevel=9, mtime=0))
                total += os.path.getsize(path)
                rows.append([sid, case["dx"], [case["arms"][a]["k"] for a in BASE + DYN],
                             picks, by_arm["adjust"][sid].get("selected_architecture")])
            wall["datasets"][ds] = rows
        walls[slug] = wall
        with open(os.path.join(out_dir, "data", f"wall_{slug}.json"), "w", encoding="utf-8") as f:
            json.dump(wall, f, ensure_ascii=False, separators=(",", ":"))
    print(f"  case files: {total / 1e6:.1f} MB")
    return walls


# ----------------------------------------------------------------------------- pipelines.json
def shape_of(pipeline):
    return " > ".join(n.get("type", "?") for n in pipeline or [])


def pipelines_json():
    out = {"models": {}}
    for model, _, _ in fd.MODELS:
        shapes = defaultdict(lambda: dict(n=0, c1=0, c7=0, example=None, cases=[]))
        fallback = repaired = total = 0
        for ds in DATASETS:
            for e in fd.load(model, "generate", ds):
                total += 1
                fallback += bool(e.get("generation_fallback"))
                repaired += bool(e.get("builder_adjustments"))
                s = shapes[shape_of(e.get("generated_pipeline"))]
                s["n"] += 1
                s["c1"] += bool(e.get("Top_1 is_correct"))
                s["c7"] += bool(e.get("Top_7 is_correct"))
                s["example"] = s["example"] or e.get("generated_pipeline")
                if len(s["cases"]) < 12:
                    s["cases"].append([ds, e["scenario_id"]])
        ranked = sorted(shapes.items(), key=lambda kv: -kv[1]["n"])
        out["models"][model] = dict(total=total, fallback=fallback, repaired=repaired,
                                    shapes=[dict(shape=k, **v) for k, v in ranked])
    return out


# ----------------------------------------------------------------------------- figures + copy
def render_figures(out_dir, paper_dir):
    import fitz
    dst = os.path.join(out_dir, "figs")
    os.makedirs(dst, exist_ok=True)
    for _, name in MAIN_FIGURES:
        doc = fitz.open(os.path.join(paper_dir, "images", f"{name}.pdf"))
        doc[0].get_pixmap(dpi=200).save(os.path.join(dst, f"{name}.png"))


def font(size, bold=False):
    from PIL import ImageFont
    for name in (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold
                 else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]):
        for d in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu", "/Library/Fonts"):
            if os.path.exists(os.path.join(d, name)):
                return ImageFont.truetype(os.path.join(d, name), size)
    return ImageFont.load_default(size)


def render_card(out_dir, paper):
    """1200x630 link-preview image: the title over Figure 1."""
    from PIL import Image, ImageDraw
    W, H, pad = 1200, 630, 48
    card = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(card)
    f_title, f_small = font(40, bold=True), font(24)
    words, lines, cur = paper["title"].split(), [], ""
    for w in words:
        if d.textlength((cur + " " + w).strip(), font=f_title) > W - 2 * pad:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    y = pad - 8
    for line in lines:
        d.text((pad, y), line, font=f_title, fill="#1a1a1a"); y += 50
    d.text((pad, y + 4), paper["venue"], font=f_small, fill="#555555"); y += 52
    fig = Image.open(os.path.join(out_dir, "figs", f"{MAIN_FIGURES[0][1]}.png")).convert("RGB")
    box_w, box_h = W - 2 * pad, H - y - 24
    scale = min(box_w / fig.width, box_h / fig.height)
    fig = fig.resize((int(fig.width * scale), int(fig.height * scale)), Image.LANCZOS)
    card.paste(fig, ((W - fig.width) // 2, y))
    card.save(os.path.join(out_dir, "static", "images", "card.png"), optimize=True)


def write_crawl_files(out_dir):
    import datetime
    today = datetime.date.today().isoformat()
    with open(os.path.join(out_dir, "robots.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"User-agent: *\nAllow: /\n\nSitemap: {SITE_URL}sitemap.xml\n")
    with open(os.path.join(out_dir, "sitemap.xml"), "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                f"  <url><loc>{SITE_URL}</loc><lastmod>{today}</lastmod></url>\n</urlset>\n")


def copy_source(out_dir):
    for dirpath, _, files in os.walk(SRC):
        rel = os.path.relpath(dirpath, SRC)
        os.makedirs(os.path.join(out_dir, rel), exist_ok=True)
        for f in files:
            shutil.copy2(os.path.join(dirpath, f), os.path.join(out_dir, rel, f))
    open(os.path.join(out_dir, ".nojekyll"), "w").close()


def sentences(paragraph):
    return re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraph)


def check_architectures(paper):
    """Every agent in site_src/data/architectures.json must resolve to real paper text: its
    paragraph must exist, its regex must pick at least one sentence, and each prompt caption must
    be an Appendix F table. Returns a list of problems."""
    spec = json.load(open(os.path.join(SRC, "data", "architectures.json"), encoding="utf-8"))
    paras = dict(paper["architecture_text"], agent_system=paper["agent_system"])
    captions = {p["caption"] for p in paper["prompts"]}
    bad = []
    for key, a in spec["agents"].items():
        para = paras.get(a["text"]["para"])
        if para is None:
            bad.append(f"{key}: no paper paragraph '{a['text']['para']}'")
        elif not [s for s in sentences(para) if re.search(a["text"]["match"], s, re.I)]:
            bad.append(f"{key}: '{a['text']['match']}' matches no sentence")
        bad += [f"{key}: no prompt table '{c}'" for c in a["prompts"] if c not in captions]
    for arch in spec["architectures"]:
        if arch["paper"] not in paras:
            bad.append(f"{arch['id']}: no paper paragraph '{arch['paper']}'")
        if arch["figure"] not in paper["captions"]:
            bad.append(f"{arch['id']}: no caption for {arch['figure']}")
        ids = {n["id"] for n in arch["nodes"]}
        bad += [f"{arch['id']}: unknown agent {n['agent']}" for n in arch["nodes"] if n["agent"] not in spec["agents"]]
        bad += [f"{arch['id']}: edge to unknown node" for e in arch["edges"] if {e["from"], e["to"]} - ids]
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="checkout of the site repo to build into")
    ap.add_argument("--paper", help="one paper source dir (paper.tex + images/) for all text and figures")
    ap.add_argument("--no-cases", action="store_true", help="skip the per-case files (fast rebuild)")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    paper_dir = os.path.abspath(args.paper) if args.paper else PAPER_DIR
    meta_dir = paper_dir if args.paper else META_DIR
    os.makedirs(os.path.join(out, "data"), exist_ok=True)

    print("copying site_src"); copy_source(out)
    print("rendering figures from", paper_dir); render_figures(out, paper_dir)
    print("reading paper.tex")
    paper = read_paper(paper_dir, meta_dir)
    paper["figures"] = [dict(label=l, number=REFS.get(l), file=f"figs/{n}.png",
                             caption=paper["captions"].get(l)) for l, n in MAIN_FIGURES]
    results = results_json()
    bad = check_against_paper(open(os.path.join(paper_dir, "paper.tex"), encoding="utf-8").read(), results)
    if bad:
        print("\nThe logs disagree with the paper's tables; not building:")
        for b in bad:
            print("  ", b)
        raise SystemExit(1)
    print("Tables 1 and 2 match the logs")
    bad = check_architectures(paper)
    if bad:
        print("\narchitectures.json does not resolve against the paper; not building:")
        for b in bad:
            print("  ", b)
        raise SystemExit(1)
    jobs = [("paper.json", paper), ("results.json", results), ("pipelines.json", pipelines_json())]
    for name, obj in jobs:
        print("writing", name)
        with open(os.path.join(out, "data", name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=None, separators=(",", ":"))
    print("writing index.html"); render_index(out, paper)
    render_card(out, paper); write_crawl_files(out)
    if not args.no_cases:
        print("writing case files"); write_cases(out)
    print("done:", out)


if __name__ == "__main__":
    main()
