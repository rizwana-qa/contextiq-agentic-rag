"""Write web/playbook.html from the recorded evaluation and contrast results.

Usage: python tools/build_playbook.py   (then tools/export_assets.py for the PDF)
Every score in the playbook is read from eval/*.json, so it cannot drift from the runs.
"""
from __future__ import annotations

import html
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EVAL = ROOT / "eval"
TARGET = ROOT / "web" / "playbook.html"


def read(name: str):
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def e(value: object) -> str:
    return html.escape(str(value), quote=True)


def table(headers, rows, classes="") -> str:
    head = "".join(f"<th scope=\"col\">{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<table class="{classes}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def chip(text: str, tone: str) -> str:
    return f'<span class="chip {tone}">{text}</span>'


def score(summary: dict, key: str = "overall") -> str:
    return f'{summary[key]["passed"]} of {summary[key]["total"]}'


def test_counts() -> dict[str, int]:
    counts: dict[str, int] = {}

    def walk(suite):
        for item in suite:
            if isinstance(item, unittest.TestSuite):
                walk(item)
            else:
                module = type(item).__module__.split(".")[-1]
                counts[module] = counts.get(module, 0) + 1

    walk(unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT)))
    return counts


def architecture() -> str:
    def box(x, y, w, h, title, lines, fill="#FFFFFF", stroke="#C9A45C", ink="#0C1B33", sub="#47526A", dashed=False):
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        text = f'<text x="{x + 14}" y="{y + 24}" class="d-title" fill="{ink}">{title}</text>'
        for i, line in enumerate(lines):
            text += f'<text x="{x + 14}" y="{y + 43 + i * 16}" class="d-text" fill="{sub}">{line}</text>'
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{dash}/>{text}'

    def arrow(path, dashed=False):
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        return f'<path d="{path}" fill="none" stroke="#0F766E" stroke-width="2" marker-end="url(#head)"{dash}/>'

    parts = [
        '<svg class="diagram" viewBox="0 0 680 470" role="img" aria-label="Browser talks to a local server, which uses the assistant, the policy data and the planner. An optional call goes to OpenRouter.">',
        '<defs><marker id="head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 Z" fill="#0F766E"/></marker></defs>',
        '<rect x="4" y="4" width="672" height="362" rx="16" fill="#F8F5EF" stroke="#D8CCB0"/>',
        '<text x="20" y="28" class="d-zone" fill="#7A5C1E">YOUR COMPUTER (127.0.0.1)</text>',
        box(20, 46, 190, 92, "Browser", ["Workspace and evidence", "Text inserted safely", "Strict content policy"]),
        box(245, 46, 190, 92, "Local server", ["Host and origin checks", "Size and rate limits", "No question logging"]),
        box(470, 46, 190, 92, "Notice planner", ["Fixed rules from", "sections 3.3 to 3.5", "No AI involved"]),
        box(20, 184, 190, 76, "1. Clean the question", ["Length and control", "character checks"]),
        box(245, 184, 190, 76, "2. Find clauses", ["Keyword ranking (BM25)", "plus topic and synonym map"]),
        box(470, 184, 190, 76, "3. Gate", ["Answer, ask for detail,", "or return the fixed refusal"]),
        box(20, 282, 190, 70, "Policy data", ["42 clauses with pages,", "built from the PDF"], fill="#0C1B33", ink="#F8F5EF", sub="#C6CEDF"),
        box(245, 282, 190, 70, "4a. Policy text answer", ["Default. Word for word.", "No network, no cost"]),
        box(470, 282, 190, 70, "4b. Output checks", ["Citation and figure checks,", "else show policy text"]),
        box(470, 390, 190, 70, "OpenRouter (optional)", ["Only when AI wording is", "on and the gate passes"], dashed=True),
        arrow("M210 92 H243"), arrow("M435 92 H468"), arrow("M340 138 V158 H115 V182"),
        arrow("M210 222 H243"), arrow("M435 222 H468"), arrow("M210 316 H226 V248 H243"),
        arrow("M565 260 V270 H340 V280"), arrow("M600 352 V388", True), arrow("M540 390 V354", True),
        "</svg>",
    ]
    return "".join(parts)


def pages() -> list[tuple[str, str]]:
    final = read("results.json")
    first = read("results_first_run.json")
    contrast = read("contrast.json")
    embedding = read("embedding_results.json")["methods"]
    kw_latest = embedding["keyword search (app today)"]["unseen"]
    emb_latest = embedding["embeddings: whole clause"]["unseen"]
    s = final["by_split"]
    tests = test_counts()
    total_tests = sum(tests.values())
    contrast_pass = sum(r["passes"] for r in contrast)
    failed = [c for c in final["cases"] if not c["passed"]]
    unseen = s["holdout2"]
    missed = [c for c in failed if c["split"] == "holdout2"]
    miss_refused = sum(c["expected"] == "answered" and c["status"] == "not_found" for c in missed)
    miss_clause = sum(c["expected"] == "answered" and c["status"] == "answered" for c in missed)
    miss_offpolicy = sum(c["expected"] == "not_found" for c in missed)
    miss_clarify = sum(c["expected"] == "clarify" for c in missed)
    first_set = [c for c in first["cases"] if c["split"] == "holdout" and c["expected"] == "answered"]
    first_refused = sum(c["status"] == "not_found" for c in first_set)
    first_wrong = [c["id"] for c in first_set if c["status"] == "answered" and not c["passed"]]
    first_passed = first["by_split"]["holdout"]["answerable"]

    out: list[tuple[str, str]] = []

    out.append(("Executive summary", f"""
<p class="lead">{{{{brand.name}}}} turns a workshop notebook into a local HR policy assistant that shows the clause and page behind each answer. It is ready to demonstrate. It is not ready for real employees.</p>
<p>Parts of this playbook describe the 28 November release, before the signed-in leave records agent was added, and the README describes the current build.</p>
<div class="verdicts">
  <div class="verdict go"><p class="v-label">Local demo</p><p class="v-value">GO</p><p>Labelled as a sample, on synthetic data.</p></div>
  <div class="verdict cond"><p class="v-label">Internal pilot</p><p class="v-value">CONDITIONAL</p><p>After the retrieval, privacy and ownership gaps close.</p></div>
  <div class="verdict no"><p class="v-label">Production</p><p class="v-value">NO-GO</p><p>No sign-in, audit trail or security review.</p></div>
</div>
<div class="metrics">
  <div><strong>{total_tests}</strong><span>automated tests in the suite</span></div>
  <div><strong>{unseen["overall"]["passed"]}/{unseen["overall"]["total"]}</strong><span>unseen questions passed</span></div>
  <div><strong>{unseen["false_answers"]}</strong><span>unseen off-policy questions wrongly answered, of {unseen["should_refuse"]["total"]}</span></div>
  <div><strong>{contrast_pass}/{len(contrast)}</strong><span>colour pairs meet the contrast target</span></div>
</div>
<h3>What the evidence says</h3>
<ul>
  <li>Questions used for tuning pass completely ({score(s["dev"])} and {score(s["holdout"])}). Those scores overstate real performance.</li>
  <li>On questions written before the final redesign and run once after it, the engine passed {score(unseen)}. Answerable questions: {score(unseen, "answerable")}.</li>
  <li>Of the {len(missed)} misses on that set: {miss_refused} were refused, {miss_clause} showed another clause, {miss_offpolicy} off-policy questions were answered and {miss_clarify} should have asked for detail. This is why the app labels results as the closest clause and keeps the source one click away.</li>
</ul>
"""))

    out.append(("Product", """
<p class="lead">Employees ask about leave in plain English. The assistant finds the clause, shows it with its page number, and says so when it finds nothing.</p>
<h3>Who it serves</h3>
""" + table(["Person", "Need", "What the product gives"], [
        ["Employee", "A quick, correct leave answer", "Clause wording, page, notice planner"],
        ["People and Culture", "Fewer repeat questions without invented rules", "Fixed refusal line that points back to HR"],
        ["Quality lead", "Evidence before release", "Question sets, tests, findings register, release gates"],
    ]) + """
<h3>What it does and does not do</h3>
<div class="two">
  <div class="panel ok"><h4>Does</h4><ul>
    <li>Answers from one policy: ContextIQ-HR-POL-001 version 2.0</li>
    <li>Quotes clauses word for word by default</li>
    <li>Names clause and page on every policy answer</li>
    <li>Usually asks which leave type when a question is vague</li>
    <li>Calculates annual leave notice dates with fixed rules</li>
    <li>Optionally rewords answers with an AI model, then checks them</li>
  </ul></div>
  <div class="panel warn"><h4>Does not</h4><ul>
    <li>Give legal advice or interpret contracts</li>
    <li>Know your leave balance or submit requests</li>
    <li>Account for public holidays in date planning</li>
    <li>Support Arabic or other languages yet</li>
    <li>Authenticate users or keep an audit trail</li>
    <li>Understand every paraphrase (see evaluation)</li>
  </ul></div>
</div>
<h3>Experience principles</h3>
<ul>
  <li>Proof before polish: the source is one click away from every answer.</li>
  <li>Fail safely: refusing is better than guessing.</li>
  <li>Cost stays visible: AI wording is off until the user switches it on.</li>
</ul>
"""))

    out.append(("Workspace design", """
<p class="lead">This release puts each answer beside its proof. AI wording behaviour was tested against a local stub only, never a live model.</p>
""" + table(["Area", "What it does"], [
        ["Workspace", "Question and answer next to an evidence panel: cited clause, page, document details and a link to the source PDF"],
        ["Knowledge sources", "The indexed policy, its version and checksum status, page and clause counts, and the clause list. No upload, embeddings or vector store"],
        ["AI Quality &amp; Trust", "Recorded results by question set, the first unseen run, failed cases, contrast results and capability status. States that no human evaluation exists"],
        ["Settings", "User preferences in one place. AI wording stays off until the user switches it on"],
        ["Stage trace", "Retrieve, gate, generate and validate, each with status and time, plus the gate reason and check results"],
        ["Streaming progress", "Stages are reported as the work happens, with no artificial delay, under the same guards and rate limit as a normal question"],
        ["Stricter AI reply checks", "Citation, character, link, clause and page reference, figure, negative wording and word-use checks against the cited clauses. Each reports pass, fail or not run; a reply that fails is replaced with policy wording"],
    ]) + """
<h3>Stated limits</h3>
<div class="two">
  <div class="panel ok"><h4>What the checks are for</h4><ul>
    <li>Catch some missing or unknown citations and some invented figures</li>
    <li>Show the reader which stage ran, failed or was skipped</li>
    <li>Keep the evidence next to the answer for a person to verify</li>
  </ul></div>
  <div class="panel warn"><h4>What they cannot show</h4><ul>
    <li>That every invented figure is caught; some can pass</li>
    <li>That a genuine figure, eligibility rule or approver is applied correctly</li>
    <li>Accuracy: a retrieval score only ranks clauses</li>
    <li>Meaning in general, or human judgement: automated checks are not human evaluation</li>
  </ul></div>
</div>
"""))

    out.append(("Brand system", """
<div class="brand-hero"><img src="/assets/brand/lockup-dark.svg" alt="{{brand.name}} logo on navy"></div>
<div class="brand-hero light"><img src="/assets/brand/lockup-light.svg" alt="{{brand.name}} logo on ivory"></div>
<div class="two">
  <div><h3>Idea</h3><p>Layers of context around a single answer. The outer gold arc is the whole policy, the inner ivory arc is the relevant clause, and the teal point is the answer. The two arcs also read as the C in Context.</p>
  <h3>Voice</h3><p>Calm, plain and specific. Cite the clause. Admit gaps. No hype.</p></div>
  <div><h3>Tagline</h3><p class="tagline">{{brand.tagline}}</p>
  <h3>Type</h3><p class="type-serif">Lora for headings</p><p>Inter for interface and body text. Both are bundled under the SIL Open Font License.</p></div>
</div>
<h3>Colour</h3>
<div class="swatches">
  <div class="sw navy"><span>Navy</span><small>#0C1B33</small></div>
  <div class="sw gold"><span>Gold</span><small>#D4AF63</small></div>
  <div class="sw deep"><span>Deep gold</span><small>#7A5C1E</small></div>
  <div class="sw ivory"><span>Ivory</span><small>#F6F2EA</small></div>
  <div class="sw teal"><span>Teal</span><small>#5EEAD4</small></div>
</div>
<p class="small">The logo files also use #8A6A22 (gold lettering on light backgrounds) and #F4EFE4 (ivory on navy).</p>
<h3>Use</h3>
<ul>
  <li>Use the dark lockup on navy and the light lockup on ivory or white. Keep clear space of half the mark around it.</li>
  <li>Gold #D4AF63 is for navy backgrounds. For small text on light backgrounds use deep gold.</li>
  <li>The name has not been trademark or domain cleared. Treat the identity as provisional until it is.</li>
</ul>
"""))

    out.append(("Architecture", architecture() + table(["Decision", "Why", "Trade-off"], [
        ["Standard library only, written for Python 3.9+", "Runs without installing packages", "3.9 is grammar-checked only; its runtime is untested"],
        ["Keyword ranking instead of embeddings", "Offline, free, repeatable", "Weaker on paraphrases"],
        ["Refusal gate in front of the model", "Rejected questions never reach a paid model", "Some off-policy questions pass it; a refused one gets no AI wording"],
        ["Bound to 127.0.0.1, not configurable", "There is no sign-in", "Colleagues cannot open it over the network"],
        ["Clause-level data with page numbers", "Citations come from data, not from the model", "Data must be rebuilt when the policy changes"],
    ], "compact")))

    out.append(("From notebook to product", """
<p class="lead">The Day 2 workshop notebook proves the idea. These changes make it something you can hand to someone else.</p>
""" + table(["Area", "This edition"], [
        ["Interface", "Purpose-built web interface, light and dark"],
        ["Access", "This computer only"],
        ["Search", "42 clauses with pages, keyword and topic ranking"],
        ["Answer", "Policy wording by default, AI wording optional"],
        ["Citations", "Attached from the data"],
        ["Refusal", "Code gate plus a fixed line; model may also refuse"],
        ["Model output", "Citation and figure checks with fallback; limits apply"],
        ["Cost control", "Off by default, 350 token cap, 50 call session cap"],
        ["Quality", f"{total_tests} automated tests and a {len(final['cases'])} question golden set"],
        ["Added", "Deterministic notice planner and policy summary"],
    ]) + f"""
<h3>Embedding search, tested</h3>
<p>Tested on 30 November 2026 on the latest question set ({kw_latest["questions"]} answerable questions): embedding search over whole clauses put the right clause first for {emb_latest["top1"]}, keyword search for {kw_latest["top1"]}. A gap that small is within noise, and a similarity cut-off alone was not a safe refusal rule (eval/EMBEDDINGS.md). The app still uses keyword search.</p>
""" + """
<h3>Attribution</h3>
<p>The workshop, its notebook and the synthetic policy belong to the bootcamp provider, named in NOTICE.md. This edition is a derivative learning project built by {{brand.owner}} with AI assistance.</p>
"""))

    med, low = chip("Medium", "amber"), chip("Low", "grey")
    out.append(("Findings: policy and product", """
<h3>Policy document (for the policy owner)</h3>
""" + table(["ID", "Severity", "Finding"], [
        ["P-01", med, "Section 1 sends readers to “section 4.4” for further sick leave. No 4.4 exists; the rule is in 5.4."],
        ["P-02", med, "Section 1 bereavement leaves out grandchild, which section 8.1 includes."],
        ["P-03", med, "Half days are allowed (3.3) but the notice table (3.4) has no band for 2.5 or 9.5 days, or under 1."],
        ["P-04", med, "Section 1 states notice or evidence rules for parental, paternity and unpaid leave that the detailed clauses do not repeat. Precedence is not defined."],
        ["P-05", low, "Probation is referred to but never defined."],
        ["P-06", low, "Fixed in this copy: Section 12 named an earlier assistant. It now says ContextIQ bot."],
    ], "compact findings") + """
<h3>Product defects open in this edition</h3>
""" + table(["ID", "Severity", "Defect", "Evidence"], [
        ["C-01", med, "Some paraphrased questions are refused", ", ".join(c["id"] for c in failed if c["status"] == "not_found" and c["expected"] == "answered")],
        ["C-02", med, "Some questions show a different clause from the expected one", ", ".join(c["id"] for c in failed if c["status"] == "answered" and c["expected"] == "answered")],
        ["C-03", med, "Some off-policy questions show a loosely related clause", ", ".join(c["id"] for c in failed if c["expected"] == "not_found")],
        ["C-04", low, "A vague question can be answered instead of clarified", ", ".join(c["id"] for c in failed if c["expected"] == "clarify")],
        ["C-05", med, "The figure check misses some invented figures and cannot tell whether a genuine one is applied correctly", "Stated limit"],
        ["C-06", med, "AI wording has not been run against the live service in this edition", "Tested with a stand-in only"],
    ], "compact findings")))

    labels = {
        "test_agent": "Screening, rules engine, model loop, reply checks",
        "test_agent_checks": "Invented evidence, claimed actions, wrong statuses and balances",
        "test_agent_rules": "Months, statuses, year ends, overlaps, notice, other people",
        "test_agentic_server": "Demo sign-in and the agent over HTTP",
        "test_assistant": "Retrieval, answers, model guardrails",
        "test_database": "Own records only, read-only SQL, attacks and limits",
        "test_embeddings": "Embedding experiment against a local stand-in",
        "test_planner": "Notice rules and input boundaries",
        "test_server": "Pages, API, security controls, logging",
        "test_llm": "Model client, failures, settings, key handling",
        "test_project": "Data against PDF, score floors, contrast, layout rules, hygiene",
        "test_tools": "Tool registry, policy search, own records, notice planner",
    }
    out.append(("Test strategy", table(["Layer", "What it protects", "Tests"], [
        [e(name), labels.get(name, "See the module for its scope"), str(count)] for name, count in sorted(tests.items())
    ] + [["<strong>Total</strong>", "", f"<strong>{total_tests}</strong>"]], "compact dense") + """
<h3>Approach</h3>
<ul>
  <li><strong>Facts are checked against the source.</strong> Each stored clause must appear on its cited PDF page, and key figures are asserted.</li>
  <li><strong>Failure paths come first.</strong> Invented figures, missing or unknown citations, service errors, redirects, oversized and cross-site requests.</li>
  <li><strong>No paid calls in tests.</strong> The model client runs against a local stand-in server.</li>
  <li><strong>Score floors.</strong> The build fails if a change lowers the recorded question-set results.</li>
  <li><strong>Known skip.</strong> The PDF page test is skipped on machines without <code>pdftotext</code>. A pass there does not confirm page numbers.</li>
</ul>
<h3>Release gates for the next version</h3>
""" + table(["Gate", "Threshold proposed for pilot"], [
        ["Independent question set (written by someone else)", "At least 100 questions"],
        ["Correct clause on answerable questions", "90% or higher"],
        ["Off-policy questions wrongly answered", "2% or lower"],
        ["AI wording: unsupported claims in human review", "None in the reviewed sample"],
        ["Automated and manual accessibility check", "No serious issues open"],
        ["Security and privacy review", "Signed off"],
    ], "compact dense") + """
<p class="small">These thresholds are proposals for the owner to agree, not industry standards.</p>
"""))

    def line(label, report, note):
        o, a, r = report["overall"], report["answerable"], report["should_refuse"]
        return [label, f'{o["passed"]}/{o["total"]}', f'{a["passed"]}/{a["total"]}', f'{r["passed"]}/{r["total"]}', str(report["false_answers"]), note]

    reasons = {"not_found": "Refused", "answered": "Answered", "clarify": "Asked for detail"}
    out.append(("Evaluation results", f"""
<p>All questions were written by the builder, so none of these sets is independent. A pass on an answerable question needs the expected clause cited first and the key wording in the answer.</p>
""" + table(["Run", "Overall", "Answerable", "Refusals", "False answers", "Status"], [
        line("Set 1, first run", first["by_split"]["holdout"], "Unseen. Exposed over-refusal."),
        line("Development set, final", s["dev"], "Used for tuning"),
        line("Set 1, final", s["holdout"], "Regression only"),
        line("<strong>Set 2, final</strong>", unseen, "<strong>Best estimate</strong>"),
    ], "compact") + f"""
<p>The first unseen run passed {first_passed["passed"]} of {first_passed["total"]} answerable questions: {first_refused} were refused and {len(first_wrong)} cited the wrong clause ({", ".join(first_wrong)}). Ordinary phrasing contains words a policy never uses, and the gate punished them. The gate was redesigned to recognise named subjects. Set 2 was written before that change.</p>
<p class="small">After the set 2 run, only the list of extra sources shown under an answer was tightened. Pass and fail results and cited clauses were identical on rerun; the count of set 2 cases with an expected clause among the listed sources moved from 9 to {unseen["right_clause_shown"]}. Retrieval was not changed for the later trace and reply check work, and the recorded results were re-run on the final code and match.</p>
<p class="small"><strong>Chunking study</strong> (eval/CHUNKING.md): 57 settings compared with one keyword scorer. One chunk per clause with no overlap was kept; the best alternative differed within noise. The AI wording step now receives three clauses instead of four, with the same hit count on these sets. That study used keyword scoring only; embeddings were tested separately (eval/EMBEDDINGS.md).</p>
<h3>Every failed case in the shipped engine</h3>
""" + table(["ID", "Question", "Result", "Clause shown"], [
        [c["id"], e(c["question"]), reasons[c["status"]], e(c["cited"] or "none")] for c in failed
    ], "compact")))

    out.append(("Responsible AI and guardrails", """
<div class="flow">
  <div><span>1</span><h4>Input</h4><p>Length limit of 500 characters, control characters removed.</p></div>
  <div><span>2</span><h4>Gate</h4><p>Questions rejected by the gate never reach a model; some off-policy ones pass the gate.</p></div>
  <div><span>3</span><h4>Prompt</h4><p>Answer only from supplied excerpts, cite tags, ignore instructions inside the question.</p></div>
  <div><span>4</span><h4>Verify</h4><p>Compares citations, references, figures and wording with the cited clauses.</p></div>
  <div><span>5</span><h4>Fallback</h4><p>Most model failures show the policy wording and say why.</p></div>
</div>
<h3>Known limits</h3>
<ul>
  <li>The figure check catches some invented figures; others can pass. It does not catch a real number used in the wrong rule.</li>
  <li>Wording and negation checks compare words, not meaning. A reply can pass and still misstate eligibility or an approver.</li>
  <li>The checks are strict on purpose, so some acceptable replies will fall back to policy wording.</li>
  <li>Prompt injection is reduced by the gate and prompt, not eliminated.</li>
  <li>Model behaviour can change with model updates. Re-run the question sets after any change.</li>
</ul>
<p class="small">This page and Workspace design describe the reply checks as designed. The release owner verifies them before release.</p>
<h3>Human oversight</h3>
<p>The answer carries its source so a person can verify it. Decisions about leave stay with the line manager and People and Culture. The policy states that greater benefits under a contract or UAE Labour Law prevail.</p>
"""))

    out.append(("Security and privacy", table(["Risk", "Control in this edition"], [
        ["Others on the network open the app", "Listens on 127.0.0.1 only"],
        ["A website calls the local app (CSRF, DNS rebinding)", "Host and Origin allow lists, JSON only, no cross-site requests"],
        ["Script injection", "Strict content security policy; text inserted without HTML parsing"],
        ["Reading project files through the web server", "Only files listed at start-up are served"],
        ["Flooding or oversized requests", "30 a minute, applied only to POST /api/ask, /api/ask/stream and /api/notice; 4 KB bodies; socket timeout"],
        ["API key exposure", "Read from .env or environment, never sent to the browser or logged"],
        ["Key sent to the wrong host", "OpenRouter or local addresses only; redirects refused"],
        ["Unexpected spend", "Off by default, call cap and token cap"],
        ["Question text in logs", "Logs hold method, path and status only"],
    ], "compact") + """
<h3>Data flow</h3>
<p>In policy text mode nothing leaves the computer. With AI wording on, the question and up to three policy excerpts go to OpenRouter and the model provider under their terms. Do not type personal or health details.</p>
<h3>Not covered</h3>
<ul>
  <li>No sign-in, roles, audit log or central monitoring.</li>
  <li>No HTTPS on the local app. The optional OpenRouter call uses HTTPS.</li>
  <li>No penetration test or third-party review.</li>
  <li>No data protection assessment. Before real employee data is processed, assess duties under the UAE Personal Data Protection Law (Federal Decree-Law No. 45 of 2021) and any free zone rules with qualified counsel.</li>
</ul>
"""))

    worst = min(contrast, key=lambda r: r["ratio"] - r["minimum"])
    text_rows = [r for r in contrast if r["minimum"] >= 4.5]
    out.append(("Accessibility and readiness", f"""
<p><strong>Measured:</strong> {contrast_pass} of {len(contrast)} colour pairs meet their target across both themes. Lowest text ratio {min(r["ratio"] for r in text_rows)}:1 (target 4.5:1). Closest to its target: {e(worst["pair"].lower())} at {worst["ratio"]}:1 against {worst["minimum"]}:1.</p>
<p><strong>Checked in headless Chrome:</strong> 19 screen sizes from 320x568 to 2560x1300 with no sideways scroll, a pinned footer, focus kept in the question box after asking and no looping animation. The question box is visible on load on screens taller than 520 pixels. Keyboard focus stayed clear of the fixed bars at five sizes.</p>
<p><strong>Not tested:</strong> screen readers, automated rule scanning, zoom to 400%, testing with disabled users. No conformance claim is made.</p>
<h3>Readiness scorecard</h3>
""" + table(["Area", "Rating", "Basis"], [
        ["Citations", chip("Green", "green"), "Every answered response carries clause and page; tested"],
        ["Local security", chip("Green", "green"), "Controls tested for a single local user"],
        ["Answer quality", chip("Amber", "amber"), f"{score(unseen)} on the unseen set"],
        ["Refusal safety", chip("Amber", "amber"), f"{unseen['should_refuse']['passed']} of {unseen['should_refuse']['total']} unseen off-policy questions refused"],
        ["Accessibility", chip("Amber", "amber"), "Contrast measured; no assistive technology testing"],
        ["Policy content", chip("Amber", "amber"), "Synthetic document with five open findings"],
        ["AI wording", chip("Unverified", "grey"), "Not run against the live service"],
        ["Sign-in and audit", chip("Red", "red"), "Absent"],
        ["Privacy", chip("Red", "red"), "No assessment"],
        ["Brand and content rights", chip("Red", "red"), "Name not cleared; policy reuse needs permission"],
    ], "compact")))

    out.append(("Runbook and cost", """
<h3>Start</h3>
<ul class="commands">
  <li><span>Windows</span><code>double-click start.bat</code></li>
  <li><span>macOS or Linux</span><code>python3 run.py</code></li>
  <li><span>Open</span><code>http://127.0.0.1:8000</code></li>
  <li><span>Test</span><code>python -m unittest discover -s tests -t .</code></li>
  <li><span>Questions</span><code>python tools/evaluate.py</code></li>
</ul>
<h3>Optional AI wording</h3>
<ol>
  <li>Copy <code>.env.example</code> to <code>.env</code> and add your OpenRouter key. Never commit or share that file.</li>
  <li>Run <code>python run.py --check</code>. It sends one paid question and reports the result.</li>
  <li>Start the app and switch on AI wording.</li>
</ol>
<h3>Troubleshooting</h3>
""" + table(["Symptom", "Action"], [
        ["Port already in use", "The app tries 8000 to 8010, or pass --port"],
        ["“API key was rejected”", "Check the key on OpenRouter; use an OpenRouter key"],
        ["“Insufficient credit”", "Check balance and the key’s spending limit on OpenRouter"],
        ["Policy changed", "Replace the PDF, update the section list, run tools/build_policy.py, rerun tests"],
        ["New name or tagline", "Edit data/brand.json, then run the brand, playbook and export tools"],
    ], "compact") + """
<h3>Cost estimate</h3>
<p>Policy text mode has no API cost. For AI wording, assuming about 1,000 input and 150 output tokens per question, at the GPT-5.4 Mini rates seen on OpenRouter in November 2026 (US$0.75 and US$4.50 per million), one question costs about <strong>US$0.0014</strong>, or about US$1.43 per 1,000. This is an estimate, not a measurement. Confirm current rates before budgeting.</p>
"""))

    out.append(("Roadmap", table(["Horizon", "Work", "Exit evidence"], [
        ["Next", "Independent question set; hybrid keyword and embedding search; fix C-01 to C-04", "Pilot gates met"],
        ["Next", "Live AI evaluation with human review", "Reviewed sample, no unsupported claims"],
        ["Pilot", "Sign-in, roles, audit log, hosting, privacy assessment", "Security and privacy sign-off"],
        ["Pilot", "Customer’s own approved policy, with version control", "Policy owner accepts answers"],
        ["Later", "Arabic questions and answers, reviewed by native speakers", "Bilingual question set passes"],
        ["Later", "HR system link for balances and requests", "Integration and access tests"],
    ], "compact") + """
<div class="closing">
  <img src="/assets/brand/mark.svg" alt="">
  <p class="c-label">Created by</p>
  <p class="c-name">{{brand.owner}}</p>
  <p class="c-title">{{brand.owner_title}}</p>
  <p class="c-tag">{{brand.tagline}}</p>
</div>
"""))
    return out


def build() -> str:
    content = pages()
    total = len(content) + 2
    contents = "".join(
        f'<li><a href="#p{i}"><span>{e(title)}</span><b>{i}</b></a></li>' for i, (title, _) in enumerate(content, start=3)
    )

    def sheet(number: int, title: str, body: str) -> str:
        return f"""
<section class="page" id="p{number}" aria-labelledby="h{number}">
  <header class="run"><span class="run-brand"><img src="/assets/brand/mark.svg" alt="">{{{{brand.name}}}}</span><span>Quality playbook</span></header>
  <h2 id="h{number}">{e(title)}</h2>
  <div class="body">{body}</div>
  <footer class="run"><span>Created by {{{{brand.owner}}}}</span><span>{number} / {total}</span></footer>
</section>"""

    cover = """
<section class="page cover" id="p1">
  <img class="cover-logo" src="/assets/brand/lockup-dark.svg" alt="{{brand.name}}">
  <div class="cover-art" aria-hidden="true"><img src="/assets/brand/mark.svg" alt=""></div>
  <p class="cover-kicker">{{brand.descriptor}}</p>
  <h1>Quality Playbook</h1>
  <p class="cover-tag">{{brand.tagline}}</p>
  <div class="cover-foot">
    <div><p class="c-label">Created by</p><p class="c-name">{{brand.owner}}</p><p class="c-title">{{brand.owner_title}}</p></div>
    <p class="cover-meta">{{brand.edition}}<br>Sample project on synthetic data. Not legal advice.</p>
  </div>
</section>"""

    toc = sheet(2, "Contents", f'<ol class="toc">{contents}</ol><p class="small">Built from a bootcamp workshop, with AI assistance. Scores are generated from the recorded evaluation files in the project.</p>')
    body = cover + toc + "".join(sheet(i, t, b) for i, (t, b) in enumerate(content, start=3))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{{{brand.name}}}} | Quality playbook</title>
  <link rel="icon" href="/assets/brand/mark.svg" type="image/svg+xml">
  <link rel="stylesheet" href="/assets/playbook.css">
</head>
<body>
  <nav class="toolbar" aria-label="Playbook actions"><a href="/">Back to the assistant</a><a class="solid" href="/playbook.pdf">Download PDF</a></nav>
  <main>{body}
  </main>
</body>
</html>
"""


def main() -> int:
    TARGET.write_text(build(), encoding="utf-8")
    print("Wrote", TARGET.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
