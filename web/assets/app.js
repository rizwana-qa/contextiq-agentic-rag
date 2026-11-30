/* Front end for the local assistant. All server text is inserted with textContent. */
(function () {
  "use strict";

  var MAX_CHARS = 500;
  var TIMEOUT_MS = 45000;
  var HISTORY_KEY = "contextiq.history";
  var TOKEN_KEY = "contextiq.session";
  var SESSION_HEADER = "X-ContextIQ-Session";
  var SESSION_ENDED = "Your demo session ended. Sign in again.";
  var DETAIL_CLAUSE = {
    "1.annual": "3.1", "1.sick": "5.1", "1.maternity": "7.1", "1.paternity": "7.3", "1.parental": "7.4",
    "1.bereavement": "8.1", "1.marriage": "8.2", "1.study": "8.3", "1.hajj": "8.4", "1.unpaid": "8.5", "1.holidays": "6"
  };
  /* A stage label sent by the server (tool stages) replaces the text listed here. */
  var STAGES = {
    retrieve: ["retrieving", "Searching the policy"],
    gate: ["retrieving", "Checking whether the policy supports an answer"],
    plan: ["working", "Reading the question"],
    tool: ["retrieving", "Running a lookup"],
    generate: ["generating", "Writing AI wording"],
    validate: ["validating", "Checking the answer"]
  };
  var STATES = {
    ready: "Ready", retrieving: "Retrieving", generating: "Generating", validating: "Validating",
    completed: "Completed", not_found: "No relevant information", clarify: "Needs more detail",
    retrieval_failure: "Retrieval failure", model_failure: "Model failure: policy text shown",
    timeout: "Timed out", stopped: "Stopped", unsupported: "Unsupported request", unreachable: "Server unreachable",
    bad_response: "Unreadable response", working: "Working", refused: "Request declined",
    records_fallback: "AI answer not used", session_ended: "Demo session ended"
  };
  var BALANCE = [
    ["annual_entitlement", "Entitlement"], ["annual_used", "Used"], ["annual_remaining", "Remaining"],
    ["annual_pending", "Pending"], ["sick_days_taken", "Sick days taken"]
  ];
  var RECENT_REQUESTS = 5;
  var OPEN_FLAGS = 2;          /* a longer list of record checks starts folded, to keep the card short */
  var MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  var INTENTS = {
    personal: "Your records", mixed: "Your records and the policy", policy: "Policy question",
    refused_other: "About another person (declined)", refused_write: "Change to records (declined)",
    vague: "Needs more detail", off_topic: "Not covered by the leave policy"
  };
  var REFUSALS = { refused_other: "Only your own records are available", refused_write: "ContextIQ cannot change records" };

  var $ = function (id) { return document.getElementById(id); };
  var log = $("log"), form = $("ask-form"), input = $("question"), askButton = $("ask-button");
  var aiToggle = $("use-ai"), evidence = $("evidence"), evidenceBody = $("evidence-body"), evidenceToggle = $("evidence-toggle");
  var current = null;          /* the running request, if any */
  var history = [];
  var turnCount = 0;
  var selected = null;         /* the turn whose evidence is shown */
  var knowledge = null, knowledgePromise = null;
  var narrow = window.matchMedia("(max-width: 1099px)");
  var effort = $("effort");
  var SIGNED_OUT_LEDE = $("welcome-lede").textContent;
  var session = null;          /* the demo employee signed in here: token, employeeId, profile */
  var directory = null;        /* the employee list from the server */
  var loadingDirectory = false;
  var epoch = 0;               /* changes when the screen is wiped, so replies still on their way are ignored */
  var signingIn = false, restoring = false;
  var pendingReset = null;
  var aiHint = $("ai-hint").textContent;

  // The section sign reads like a currency symbol to many people, so spell it out on screen.
  function readable(text) { return String(text).replace(/\u00a7\s*/g, "Section "); }
  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined && text !== null) { node.textContent = readable(text); }
    return node;
  }
  function add(parent) {
    for (var i = 1; i < arguments.length; i += 1) { if (arguments[i]) { parent.appendChild(arguments[i]); } }
    return parent;
  }
  function button(className, text, action) {
    var node = el("button", className, text);
    node.type = "button";
    if (action) { node.addEventListener("click", action); }
    return node;
  }
  function link(href, text, className, newTab) {
    var node = el("a", className, text);
    node.href = href;
    if (newTab) { node.target = "_blank"; node.rel = "noopener"; add(node, el("span", "visually-hidden", " (opens in a new tab)")); }
    return node;
  }
  function announce(text) { $("announce").textContent = text; }
  function setState(state, silent) {
    var pill = $("status");
    pill.textContent = STATES[state] || state;
    pill.setAttribute("data-state", state);
    if (!silent) { announce(STATES[state] || state); }
  }

  /* ---- response validation ------------------------------------------------ */
  function isObject(v) { return v !== null && typeof v === "object" && !Array.isArray(v); }
  function isText(v) { return typeof v === "string"; }
  function isList(v, test) { return Array.isArray(v) && v.every(test); }
  function isNumber(v) { return typeof v === "number" && isFinite(v); }
  function isSource(s) { return isObject(s) && isText(s.id) && isText(s.ref) && isText(s.title) && isText(s.text) && isList(s.pages, isNumber); }
  function validAnswer(a) {
    return isObject(a) && ["answered", "not_found", "clarify", "refused"].indexOf(a.status) >= 0 && isText(a.mode) &&
      isText(a.text) && a.text.trim() !== "" && isList(a.citations, isText) && isList(a.sources, isSource) &&
      isList(a.notes, isText) && isList(a.suggestions, isText);
  }
  function validTrace(t) {
    return isObject(t) && isList(t.checks, function (c) { return isObject(c) && isText(c.label) && isText(c.result); }) &&
      isList(t.stages, function (s) { return isObject(s) && isText(s.name) && isText(s.status); }) &&
      isObject(t.retrieval) && isList(t.retrieval.hits, function (h) { return isObject(h) && isText(h.id) && isText(h.ref) && isNumber(h.score); }) &&
      isObject(t.gate);
  }

  /* The agent part of a trace, present only for signed-in answers. */
  function agentOf(trace) { return isObject(trace) && isObject(trace.agent) && isText(trace.agent.engine) && isText(trace.agent.intent) ? trace.agent : null; }
  function validProfile(p) {
    return isObject(p) && isObject(p.employee) && isNumber(p.employee.employee_id) && isText(p.employee.full_name) &&
      isNumber(p.leave_year) && isObject(p.balance) && BALANCE.every(function (b) { return isNumber(p.balance[b[0]]); }) &&
      isList(p.requests, function (r) { return isObject(r) && isText(r.leave_type) && isText(r.start_date) && isText(r.end_date) && isNumber(r.working_days) && isText(r.status); }) &&
      isList(p.flags, function (f) { return isObject(f) && isText(f.text); });
  }
  function validSession(d) { return isObject(d) && isText(d.session) && d.session !== "" && validProfile(d.profile); }
  function validDirectory(d) {
    return isObject(d) && typeof d.available === "boolean" &&
      isList(d.employees, function (e) { return isObject(e) && isNumber(e.employee_id) && isText(e.full_name); });
  }

  function problem(kind, message) { var e = new Error(message); e.kind = kind; return e; }
  function isJson(response) { return (response.headers.get("Content-Type") || "").indexOf("application/json") === 0; }

  function headersFor(payload, token) {
    var headers = {};
    if (payload !== undefined) { headers["Content-Type"] = "application/json"; }
    if (token) { headers[SESSION_HEADER] = token; }
    return headers;
  }

  /* Plain JSON requests with a time limit and shape checks. */
  function getJson(path, payload, signal, test, token) {
    var controller = new AbortController();
    var timer = window.setTimeout(function () { controller.abort(); }, TIMEOUT_MS);
    if (signal) { signal.addEventListener("abort", function () { controller.abort(); }); }
    var options = { signal: controller.signal, cache: "no-store", headers: headersFor(payload, token) };
    if (payload !== undefined) {
      options.method = "POST";
      options.body = JSON.stringify(payload);
    }
    return fetch(path, options).then(function (response) {
      if (!isJson(response)) { throw problem("bad_response", "The server sent a response this page cannot read (status " + response.status + ")."); }
      return response.json().catch(function (error) {
        if (error.name === "AbortError") { throw error; }
        throw problem("bad_response", "The server sent incomplete data.");
      }).then(function (data) {
        if (!response.ok) { throw httpProblem(response.status, data); }
        if (test && !test(data)) { throw problem("bad_response", "The server response is missing expected fields."); }
        return data;
      });
    }).catch(function (error) {
      if (error.kind) { throw error; }
      if (error.name === "AbortError") { throw problem("timeout", "The request took too long and was cancelled."); }
      throw problem("unreachable", "The local server is not responding. Check that it is still running.");
    }).finally(function () { window.clearTimeout(timer); });
  }
  function httpProblem(status, data) {
    var message = isObject(data) && isText(data.error) ? data.error : "The request failed (status " + status + ").";
    return problem(status === 401 ? "session_ended" : status >= 500 ? "retrieval_failure" : "unsupported", message);
  }

  /* ---- ask: streamed progress, plain endpoint only if the stream is absent -- */
  function requestAnswer(payload, token, signal, onStage) {
    var stageFailed = "";
    return fetch("/api/ask/stream", { method: "POST", headers: headersFor(payload, token), body: JSON.stringify(payload), signal: signal })
      .then(function (response) {
        if (response.status === 404) {
          onStage(null);
          return getJson("/api/ask", payload, signal, validAnswer, token);
        }
        var type = response.headers.get("Content-Type") || "";
        if (!response.ok) {
          if (!isJson(response)) { throw httpProblem(response.status, null); }
          return response.json().then(function (data) { throw httpProblem(response.status, data); });
        }
        if (type.indexOf("application/x-ndjson") !== 0 || !response.body) {
          throw problem("bad_response", "The server sent a response this page cannot read.");
        }
        var reader = response.body.getReader(), decoder = new TextDecoder(), buffer = "", result = null;
        function handle(line) {
          if (!line.trim()) { return; }
          var event;
          try { event = JSON.parse(line); } catch (error) { throw problem("bad_response", "The server sent a damaged progress update."); }
          if (!isObject(event)) { throw problem("bad_response", "The server sent a damaged progress update."); }
          if (event.event === "stage" && isText(event.name) && isText(event.state)) {
            if (event.state === "failed") { stageFailed = event.name; }
            onStage(event);
          } else if (event.event === "answer") {
            if (!validAnswer(event.answer)) { throw problem("bad_response", "The answer is missing expected fields, so it is not shown."); }
            result = event.answer;
          } else if (event.event === "error") {
            throw problem(stageFailed === "generate" || stageFailed === "validate" ? "model_failure" : "retrieval_failure",
              isText(event.message) ? event.message : "The server could not answer.");
          }
        }
        function pump() {
          return reader.read().then(function (chunk) {
            buffer += decoder.decode(chunk.value || new Uint8Array(), { stream: !chunk.done });
            var lines = buffer.split("\n");
            buffer = chunk.done ? "" : lines.pop();
            lines.forEach(handle);
            if (result) { reader.cancel().catch(function () {}); return result; }
            if (chunk.done) { throw problem("bad_response", "The connection closed before an answer arrived."); }
            return pump();
          });
        }
        return pump();
      });
  }

  /* ---- rendering ------------------------------------------------------------ */
  /* Policy text keeps its line breaks; lines starting with a bullet become a list. */
  function renderText(text) {
    var box = el("div", "answer-text"), list = null;
    String(text).split("\n").forEach(function (line) {
      if (/^\s*(•|- )/.test(line)) {
        if (!list) { list = el("ul"); box.appendChild(list); }
        list.appendChild(el("li", "", line.replace(/^\s*(•|- )\s*/, "")));
      } else if (line.trim()) {
        list = null;
        box.appendChild(el("p", "", line));
      }
    });
    return box;
  }
  function pageLabel(pages) { return (pages.length > 1 ? "pages " : "page ") + pages.join(", "); }

  function heading(answer) {
    var agent = agentOf(answer.trace), intent = agent ? agent.intent : "";
    if (answer.status === "refused") { return ["Request declined", "warn", REFUSALS[intent] || "This request is not supported"]; }
    if (answer.status === "not_found") { return ["Not found in policy", "warn", "No clause supports an answer"]; }
    if (answer.status === "clarify") { return ["One detail needed", "info", "Tell me a little more"]; }
    var first = answer.sources[0];
    var title = first ? first.ref + " " + first.title : "Policy answer";
    var own = intent === "mixed" ? "Your records and the policy" : "Your leave records";
    if (answer.mode === "records") { return ["From your records", "ok", own]; }
    if (answer.mode === "records_fallback") { return ["Records answer (AI not used)", "warn", own]; }
    if (answer.mode === "ai" && agent) { return ["AI answer", "ai", intent === "personal" || intent === "mixed" ? own : title]; }
    if (answer.mode === "ai") { return ["AI-worded answer", "ai", title]; }
    if (answer.mode === "policy_text_fallback") { return ["Policy text (AI not used)", "warn", title]; }
    return ["Closest policy clause", "ok", title];
  }

  function showAnswer(turn) {
    var answer = turn.answer, card = turn.card, info = heading(answer);
    card.textContent = "";
    var title = el("h2", "answer-title", info[2]);
    add(card, el("span", "badge " + info[1], info[0]), title);
    if (isObject(answer.failure) && isText(answer.failure.message)) { add(card, el("p", "note warn-note", answer.failure.message)); }
    add(card, renderText(answer.text));
    if (answer.citations.length) {
      var row = el("div", "citations");
      add(row, el("span", "row-label", "Sources"));
      answer.citations.forEach(function (citation) {
        var chip = button("cite", citation, function () { openEvidence(turn, citation, chip); });
        chip.setAttribute("aria-label", "Show evidence for " + citation);
        add(row, chip);
      });
      add(card, row);
    }
    answer.notes.forEach(function (note) { add(card, el("p", "note", note)); });
    if (answer.mode === "ai" && !agentOf(answer.trace)) {
      add(card, el("p", "note", "Automated checks on AI wording are limited. They do not prove the answer is correct. Read the cited clause."));
    } else if (answer.mode === "ai" && !answer.notes.some(function (note) { return /automated checks/i.test(note); })) {
      /* Signed-in answers normally carry this caution in their notes. It is added only if missing. */
      add(card, el("p", "note", "AI answer with limited automated checks. They do not prove it is correct. Check the evidence before you act."));
    }
    if (answer.suggestions.length) {
      var chips = el("div", "suggestions");
      answer.suggestions.forEach(function (text) { add(chips, button("chip", text, function () { input.focus(); ask(text); })); });
      add(card, chips);
    }
    var actions = el("div", "answer-actions");
    var view = button("quiet view-evidence", "View evidence and checks", function () { openEvidence(turn, null, view); });
    add(actions, view);
    if (isObject(answer.failure)) { add(actions, button("secondary retry", "Retry", function () { input.focus(); ask(turn.question); })); }
    add(card, actions);
  }

  function documentLine(answer) {
    var doc = isObject(answer.document) ? answer.document : (knowledge && knowledge.documents[0]);
    if (!doc || !isText(doc.title)) { return "Document details not available"; }
    return doc.title + ", " + (isText(doc.document_id) ? doc.document_id + ", " : "") + "version " + (doc.version || "not recorded");
  }
  function fact(list, term, value) { add(list, el("dt", "", term), el("dd", "", value)); }

  function amount(value) { return isNumber(value) ? String(value) : "not reported"; }
  function money(value) {
    if (!isNumber(value)) { return "not reported"; }
    var fixed = value.toFixed(6).replace(/\.?0+$/, "");
    return value > 0 && fixed === "0" ? "under USD 0.000001" : "USD " + fixed;
  }

  /* What the agent did for a signed-in answer: only what the server reported is shown. */
  function renderAgent(agent, answer) {
    add(evidenceBody, el("h3", "", "How this was answered"));
    var facts = el("dl", "facts");
    var unused = answer.mode === "records_fallback" || answer.mode === "policy_text_fallback";
    var engines = { rules: "Rules, no AI model", ai: unused ? "AI model with tools. Its reply was not used." : "AI model with tools" };
    fact(facts, "Engine", engines[agent.engine] || agent.engine);
    fact(facts, "Question type", INTENTS[agent.intent] || agent.intent);
    if (isObject(agent.employee) && isText(agent.employee.full_name)) { fact(facts, "Signed in as", agent.employee.full_name); }
    if (isText(agent.effort)) { fact(facts, "Thinking level", agent.effort); }
    if (isText(agent.model)) { fact(facts, "Model", agent.model); }
    add(evidenceBody, facts);
    var steps = Array.isArray(agent.steps) ? agent.steps.filter(function (s) { return isObject(s) && (isText(s.label) || isText(s.tool)); }) : [];
    add(evidenceBody, el("h3", "", "Tool steps (" + steps.length + ")"));
    if (!steps.length) { add(evidenceBody, el("p", "hint", "No tool was run for this reply.")); }
    var list = el("ol", "lookups");
    steps.forEach(function (step) {
      var row = el("li"), head = el("div", "lookup-head");
      add(head, el("strong", "", step.label || step.tool),
        typeof step.ok === "boolean" ? el("span", "result " + (step.ok ? "pass" : "fail"), step.ok ? "Done" : "Failed") : null);
      add(row, head);
      var detail = [isText(step.summary) ? step.summary : "", isNumber(step.ms) ? "(" + step.ms + " ms)" : ""].filter(Boolean).join(" ");
      if (detail) { add(row, el("p", "hint", detail)); }
      if (isText(step.sql) && step.sql) {
        var block = el("pre"), code = el("code");
        code.textContent = step.sql;          /* shown exactly as run */
        add(block, code);
        add(row, el("p", "row-label", "SQL query"), block);
      } else if (isText(step.arguments) && step.arguments) {
        add(row, el("p", "hint", "Input: " + step.arguments));
      }
      add(list, row);
    });
    if (steps.length) { add(evidenceBody, list); }
    add(evidenceBody, el("h3", "", "Model usage"));
    if (!isObject(agent.usage)) {
      add(evidenceBody, el("p", "hint", agent.engine === "rules" ? "No model call was made." : "Usage was not reported."));
      return;
    }
    var usage = el("dl", "facts");
    fact(usage, "Model calls", amount(agent.usage.model_calls));
    fact(usage, "Prompt tokens", amount(agent.usage.prompt_tokens));
    fact(usage, "Completion tokens", amount(agent.usage.completion_tokens));
    fact(usage, "Reasoning tokens", amount(agent.usage.reasoning_tokens));
    fact(usage, "Cost", money(agent.usage.cost_usd));
    add(evidenceBody, usage);
  }

  function renderEvidence(turn, citation) {
    selected = turn;
    var answer = turn.answer, trace = validTrace(answer.trace) ? answer.trace : null, target = null;
    var agent = agentOf(trace);
    /* For answers built from records the tool steps are the main evidence, so they come first. */
    var stepsFirst = agent && answer.mode !== "policy_text" && answer.mode !== "policy_text_fallback";
    evidenceBody.textContent = "";
    add(evidenceBody, el("p", "evidence-for", "For: " + turn.question));
    if (answer.mode === "ai") {
      add(evidenceBody, el("p", "note", agent ? "AI answer: compare it with the evidence below. The automated checks are limited." :
        "AI wording: compare it with the excerpt below. The automated checks are limited."));
    }
    if (stepsFirst) { renderAgent(agent, answer); }
    if (stepsFirst) { add(evidenceBody, el("h3", "", "Policy clauses")); }
    if (!answer.sources.length) { add(evidenceBody, el("p", "hint", "No clause is cited for this reply.")); }
    answer.sources.forEach(function (source, index) {
      var cited = answer.citations.some(function (c) { return c.indexOf(source.ref + " ") === 0; });
      var wanted = citation ? citation.indexOf(source.ref + " ") === 0 : (index === 0 || (answer.mode === "ai" && cited));
      var item = el("details", "source" + (cited ? " cited" : ""));
      item.open = wanted;
      var summary = el("summary");
      add(summary, el("span", "ref", source.ref), el("span", "source-title", source.title),
        el("span", "tag", cited ? "Cited" : "Related"));
      add(item, summary);
      var body = el("div", "source-body"), facts = el("dl", "facts");
      var hit = trace && trace.retrieval.hits.filter(function (h) { return h.id === source.id; })[0];
      fact(facts, "Document", documentLine(answer));
      fact(facts, "Clause", source.ref + " " + source.title);
      fact(facts, "Page", pageLabel(source.pages));
      fact(facts, "Retrieval score", hit ? String(hit.score) : "Not available");
      add(body, facts, el("p", "hint", "The score is a ranking signal from keyword search, not accuracy or confidence."));
      add(body, el("h3", "", "Excerpt"));
      if (source.text === answer.text) { add(body, el("p", "hint", "The answer repeats this clause word for word. Check the page in the PDF for surrounding context.")); }
      var quote = el("blockquote"); add(quote, renderText(source.text)); add(body, quote);
      var context = el("div", "context");
      add(body, context);
      addContext(context, source);
      add(body, link("/source.pdf#page=" + (source.pages[0] || 1), "Open PDF at page " + (source.pages[0] || 1), "button-link", true));
      add(item, body);
      add(evidenceBody, item);
      if (citation && wanted) { target = summary; }
    });
    if (agent && !stepsFirst) { renderAgent(agent, answer); }
    if (trace) { renderTrace(trace); } else { add(evidenceBody, el("h3", "", "Automated checks"), el("p", "hint", "No check trace was returned for this reply.")); }
    evidenceToggle.hidden = false;
    evidenceToggle.textContent = agent && !answer.sources.length ? "Evidence" : "Evidence (" + answer.sources.length + ")";
    log.querySelectorAll(".answer").forEach(function (c) { c.classList.toggle("selected", c === turn.card); });
    return target;
  }

  /* Neighbouring clauses from the same policy group give context beyond the excerpt. */
  function addContext(box, source) {
    loadKnowledge().then(function (data) {
      var here = data.clauses.filter(function (c) { return c.id === source.id; })[0];
      if (!here || here.group === "At a glance") { return; }
      var others = data.clauses.filter(function (c) { return c.group === here.group && c.id !== here.id; });
      if (!others.length) { return; }
      add(box, el("h3", "", "Also in " + here.group));
      var list = el("ul", "related");
      others.forEach(function (c) {
        var row = el("li");
        add(row, link("#/knowledge/" + encodeURIComponent(c.id), c.ref + " " + c.title));
        add(list, row);
      });
      add(box, list);
    }).catch(function () { /* context is optional */ });
  }

  function renderTrace(trace) {
    add(evidenceBody, el("h3", "", "Automated checks"), el("p", "hint", "Machine checks only. No person has reviewed this answer."));
    var checks = el("ul", "trace-checks");
    var labels = { pass: "Pass", fail: "Fail", not_run: "Not run" };
    trace.checks.forEach(function (check) {
      var row = el("li"), text = el("div");
      add(text, el("strong", "", check.label), el("span", "hint", check.detail || ""));
      add(row, el("span", "result " + (labels[check.result] ? check.result : "not_run"), labels[check.result] || "Not run"), text);
      add(checks, row);
    });
    if (!trace.checks.length) { add(checks, el("li", "", "No checks were reported.")); }
    add(evidenceBody, checks);
    var more = el("details", "source trace-more");
    add(more, el("summary", "", "Processing trace"));
    var body = el("div", "source-body"), facts = el("dl", "facts");
    fact(facts, "Decision", (trace.gate.decision || "Not recorded") + (trace.gate.reason ? ": " + trace.gate.reason : ""));
    trace.stages.forEach(function (s) { fact(facts, s.name, s.status + (isNumber(s.ms) ? ", " + s.ms + " ms" : "") + (s.detail ? ". " + s.detail : "")); });
    /* A signed-in answer built from records alone ran no policy search, so there are no search figures to show. */
    var searched = !agentOf(trace) || trace.retrieval.hits.length > 0;
    if (searched && isText(trace.retrieval.method)) { fact(facts, "Method", trace.retrieval.method); }
    if (searched && isNumber(trace.retrieval.coverage)) { fact(facts, "Word coverage", trace.retrieval.coverage + " (minimum " + trace.retrieval.min_coverage + ")"); }
    if (Array.isArray(trace.retrieval.unknown_words) && trace.retrieval.unknown_words.length) { fact(facts, "Unknown words", trace.retrieval.unknown_words.join(", ")); }
    trace.retrieval.hits.forEach(function (h) { fact(facts, h.ref, "score " + h.score + (h.used ? ", used" : ", not used")); });
    if (isNumber(trace.duration_ms)) { fact(facts, "Total time", trace.duration_ms + " ms"); }
    if (isText(trace.request_id)) { fact(facts, "Request", trace.request_id); }
    add(body, facts); add(more, body); add(evidenceBody, more);
  }

  /* While the phone sheet is open, everything behind it is inert so focus cannot leave it. */
  function sheetBackground(block) {
    for (var node = evidence; node && node !== document.body; node = node.parentElement) {
      Array.prototype.forEach.call(node.parentElement.children, function (other) {
        if (other !== node) { other.inert = block; }
      });
    }
  }
  function sheet(open, returnFocus) {
    evidence.classList.toggle("open", open);
    evidenceToggle.setAttribute("aria-expanded", String(open));
    sheetBackground(open && narrow.matches);
    if (!open && returnFocus) { (sheet.opener && sheet.opener.isConnected ? sheet.opener : input).focus(); }
  }
  function openEvidence(turn, citation, opener) {
    var target = renderEvidence(turn, citation);
    sheet.opener = opener;
    if (narrow.matches) { sheet(true); }
    evidence.scrollTop = 0;
    var focus = target || $("evidence-title");
    focus.focus({ preventScroll: true });
    if (target) { target.scrollIntoView({ block: "nearest" }); }
  }

  /* ---- conversation --------------------------------------------------------- */
  function newTurn(question) {
    $("welcome").hidden = true;
    $("clear-chat").hidden = false;
    turnCount += 1;
    var mine = el("div", "message mine");
    add(mine, el("span", "who", "You"), el("p", "", question));
    var card = el("article", "message answer");
    card.setAttribute("aria-label", "Answer " + turnCount);
    add(log, mine, card);
    return { question: question, card: card, mine: mine, answer: null };
  }
  /* Bring the answer to the top, but never scroll so far that the composer leaves the bottom edge. */
  function reveal(node) {
    window.requestAnimationFrame(function () {
      if ($("view-workspace").hidden) { return; }
      var covered = document.querySelector(".footer").offsetHeight + (window.innerWidth < 900 ? document.querySelector(".rail").offsetHeight : 0);
      var end = document.querySelector(".conversation").getBoundingClientRect().bottom - (window.innerHeight - covered);
      var want = node.getBoundingClientRect().top - document.querySelector(".topbar").offsetHeight - 8;
      window.scrollBy(0, Math.min(want, end));
    });
  }

  function setBusy(on) {
    askButton.textContent = on ? "Stop" : "Send";
    askButton.classList.toggle("stop", on);
  }

  function ask(question, retryTurn) {
    var text = String(question || "").trim();
    $("ask-error").textContent = "";
    input.removeAttribute("aria-invalid");
    if (current) { announce("A question is still running. Stop it first."); return; }
    if (signingIn || restoring) {
      $("ask-error").textContent = signingIn ? "Wait for sign-in to finish, then send." : "Checking your demo session. Send again in a moment.";
      return;
    }
    if (!text || text.length > MAX_CHARS) {
      var extra = text.length - MAX_CHARS;
      $("ask-error").textContent = text ? "Shorten the question by " + extra + (extra === 1 ? " character" : " characters") + ". The limit is " + MAX_CHARS + "." : "Type a question first.";
      input.setAttribute("aria-invalid", "true");
      input.focus();
      return;
    }
    var fromBox = input.value.trim() === text;
    var turn = retryTurn || newTurn(text);
    var mine = epoch, token = session ? session.token : "";
    $("session-error").textContent = "";
    sheet(false);
    var controller = new AbortController();
    var run = { controller: controller, reason: "", question: text };
    current = run;
    turn.card.textContent = "";
    turn.card.setAttribute("aria-busy", "true");
    var progress = el("ul", "progress"), rows = {};
    var waiting = el("p", "waiting", "Request sent. Waiting for the server.");
    add(turn.card, el("h2", "answer-title", "Working on your question"), waiting, progress);
    if (fromBox) { input.value = ""; count(); }
    setBusy(true);
    setState("working");
    input.focus({ preventScroll: true });
    reveal(turn.mine);
    var timer = window.setTimeout(function () { run.reason = "timeout"; controller.abort(); }, TIMEOUT_MS);

    var rows = [];             /* stages that have started and not yet finished */
    function onStage(event) {
      if (mine !== epoch) { return; }
      if (!event) { waiting.textContent = "Progress updates are not available. Waiting for the answer."; return; }
      var info = STAGES[event.name];
      if (!info) { return; }
      var label = isText(event.label) && event.label ? readable(event.label) : "";
      var found = null;
      rows.forEach(function (row) { if (row.name === event.name && (!label || row.label === label)) { found = row; } });
      if (!found) {
        var fallback = event.name === "generate" && token ? "Writing the answer" : info[1];
        found = { name: event.name, label: label, text: label || fallback, node: el("li") };
        add(progress, found.node);
        rows.push(found);
      }
      waiting.hidden = true;
      var words = { started: "in progress", done: "done", skipped: "skipped", failed: "failed" };
      found.node.textContent = found.text + ": " + (words[event.state] || event.state);
      found.node.className = event.state;
      if (event.state === "started") { setState(info[0]); } else { rows.splice(rows.indexOf(found), 1); }
    }
    var payload = { question: text, use_ai: aiToggle.checked, effort: effort.value };

    (pendingReset || Promise.resolve()).then(function () {
      return requestAnswer(payload, token, controller.signal, onStage);
    }).then(function (answer) {
      if (mine !== epoch) { return; }
      if (run.reason) { throw problem(run.reason, ""); }
      turn.answer = answer;
      showAnswer(turn);
      var failed = answer.mode === "policy_text_fallback" || isObject(answer.failure);
      setState(answer.mode === "records_fallback" ? "records_fallback" : failed ? "model_failure" : answer.status === "answered" ? "completed" : answer.status);
      renderEvidence(turn, null);
      remember(turn);
      if (aiToggle.checked) { refreshHealth(); }
      reveal(turn.card);
    }).catch(function (error) {
      if (mine !== epoch) { return; }
      if (error.kind === "session_ended") { sessionEnded(); return; }
      var kind = run.reason || error.kind || (error.name === "TypeError" ? "unreachable" : "bad_response");
      var messages = {
        timeout: "No answer after 45 seconds, so the request was cancelled.",
        stopped: "You stopped this request. Nothing was answered.",
        unreachable: "The local server is not responding. Check that it is still running."
      };
      turn.card.textContent = "";
      add(turn.card, el("span", "badge warn", STATES[kind] || "Could not answer"), el("h2", "answer-title", "No answer"));
      var message = el("p", "", messages[kind] || error.message || "Something went wrong.");
      if (kind !== "stopped") { message.setAttribute("role", "alert"); }
      add(turn.card, message);
      var actions = el("div", "answer-actions");
      add(actions, button("secondary retry", "Retry", function () { ask(text, turn); }));
      add(turn.card, actions);
      /* Give the question back only if nothing newer has been typed. */
      if (!input.value) { input.value = text; count(); }
      setState(kind);
      reveal(turn.card);
    }).finally(function () {
      window.clearTimeout(timer);
      turn.card.removeAttribute("aria-busy");
      if (mine !== epoch) { return; }
      if (current === run) { current = null; setBusy(false); }
      if (document.activeElement === document.body) { input.focus({ preventScroll: true }); }
    });
  }
  function stop() { if (current) { current.reason = "stopped"; current.controller.abort(); } }

  /* ---- storage (this tab only) ---------------------------------------------- */
  function readStore(key) {
    try { return JSON.parse(window.sessionStorage.getItem(key) || "null"); } catch (error) { return null; }
  }
  function writeStore(key, value) {
    try {
      if (value === null) { window.sessionStorage.removeItem(key); } else { window.sessionStorage.setItem(key, JSON.stringify(value)); }
    } catch (error) { /* storage may be blocked */ }
  }

  /* ---- history (this tab only) ---------------------------------------------- */
  function owner() { return session ? session.employeeId : null; }
  function save() {
    writeStore(HISTORY_KEY, history);
    $("history-state").textContent = history.length + " answered question" + (history.length === 1 ? "" : "s") + " kept in this browser tab only.";
  }
  function remember(turn) {
    history.push({ question: turn.question, answer: turn.answer, owner: owner() });
    history = history.slice(-20);
    save();
  }
  /* Only turns that belong to the person now on screen are brought back. */
  function restore() {
    var stored = readStore(HISTORY_KEY), who = owner();
    history = Array.isArray(stored) ? stored.filter(function (t) {
      return isObject(t) && isText(t.question) && validAnswer(t.answer) && (isNumber(t.owner) ? t.owner : null) === who;
    }) : [];
    history.forEach(function (item) {
      var turn = newTurn(item.question);
      turn.answer = item.answer;
      showAnswer(turn);
      selected = turn;
    });
    if (selected) { renderEvidence(selected, null); }
    save();
  }
  /* Removes everything on screen and in tab storage that came from earlier questions or records. */
  function wipeScreen() {
    epoch += 1;
    if (current) { current.controller.abort(); current = null; setBusy(false); }
    restoring = false;
    pendingReset = null;
    history = []; selected = null; turnCount = 0;
    log.textContent = "";
    evidenceBody.textContent = "";
    add(evidenceBody, el("p", "hint", "The cited clause, page, excerpt and automated checks appear here after you ask."));
    evidenceToggle.hidden = true;
    evidenceToggle.textContent = "Evidence";
    sheet(false);
    sheet.opener = null;
    $("welcome").hidden = false;
    $("clear-chat").hidden = true;
    $("ask-error").textContent = "";
    input.removeAttribute("aria-invalid");
    $("records").textContent = "";
    save();
  }
  function clearHistory() {
    if (signingIn) { return; }   /* the screen was already wiped when sign-in began */
    var running = current ? current.question : "";
    wipeScreen();
    $("session-error").textContent = "";
    setState("ready", true);
    announce("Conversation cleared");
    window.scrollTo(0, 0);
    /* Clearing while a question runs stops it and gives the question back, if nothing newer was typed. */
    if (running) {
      if (!input.value) { input.value = running; count(); }
      setState("stopped");
    }
    if (!session) { return; }
    var mine = epoch;
    session.profile = null;
    pendingReset = sessionPost({ action: "reset" }, session.token).then(function () {
      if (mine === epoch) { pendingReset = null; }
    }, function (error) {
      if (mine !== epoch) { return; }
      pendingReset = null;
      if (error.kind === "session_ended") { sessionEnded(); return; }
      $("session-error").textContent = "Cleared on this page, but the server could not reset its conversation memory.";
    });
    loadProfile(false);
  }

  /* ---- demo sign-in and the signed-in employee's own records ---------------- */
  function sessionPost(payload, token) { return getJson("/api/session", payload, null, null, token); }
  function endSession(token) { sessionPost({ action: "sign_out" }, token).catch(function () { /* the server forgets idle sessions */ }); }
  function storeSession() { writeStore(TOKEN_KEY, session ? { token: session.token, employee_id: session.employeeId } : null); }

  function showSignIn() {
    var select = $("employee"), go = $("sign-in");
    var ready = !!directory && directory.available;
    var other = select.value !== "" && (!session || Number(select.value) !== session.employeeId);
    select.disabled = !ready;
    go.textContent = signingIn ? "Signing in" : session ? "Switch user" : "Sign in";
    go.hidden = !!session && !other && !signingIn;
    go.disabled = !ready || (!other && !signingIn);
    $("sign-out").hidden = !session;
    $("employee-note").hidden = !!session && ready;
  }
  function showThinking() {
    $("thinking").hidden = !session;
    effort.disabled = !session || !aiToggle.checked || aiToggle.disabled;
  }
  function showAi() {
    var sends = session && aiToggle.checked ? " Your question and leave records go to the model provider." : "";
    $("ai-hint").textContent = aiHint + sends;
    showThinking();
  }
  function showIdentity() {
    var signed = !!session;
    document.querySelector(".conversation").classList.toggle("signed-in", signed);
    $("starters").hidden = signed;
    $("starters-own").hidden = !signed;
    $("welcome-lede").textContent = signed ? "Ask about the leave policy or your own leave records. Check the evidence before you act." : SIGNED_OUT_LEDE;
    $("ai-label").textContent = signed ? "AI answer" : "AI wording";
    if (!signingIn) { $("employee").value = session ? String(session.employeeId) : ""; }
    showSignIn();
    showRecords();
    showAi();
  }

  function day(iso, withYear) {
    var parts = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso);
    if (!parts || !MONTHS[parts[2] - 1]) { return iso; }
    return Number(parts[3]) + " " + MONTHS[parts[2] - 1] + (withYear ? " " + parts[1] : "");
  }
  function period(start, end) {
    if (start === end) { return day(start, true); }
    return day(start, start.slice(0, 4) !== end.slice(0, 4)) + " to " + day(end, true);
  }

  function showRecords(failure) {
    var box = $("records");
    box.textContent = "";
    box.hidden = !session;
    if (!session) { return; }
    var profile = session.profile;
    var head = el("div", "records-head");
    add(head, el("h2", "", "Your leave balance"), profile ? el("span", "tag", "Leave year " + profile.leave_year) : null);
    add(box, head);
    if (!profile) {
      if (!failure) { add(box, el("p", "hint", "Loading your leave records")); return; }
      var message = el("p", "form-error", "Your leave records could not be loaded. " + failure);
      message.setAttribute("role", "alert");
      add(box, message, button("secondary", "Retry", function () { $("employee").focus(); loadProfile(true); }));
      return;
    }
    var person = profile.employee;
    var about = [person.full_name, person.job_title, person.department].filter(isText).join(", ");
    add(head, el("p", "hint records-who", about + (isText(person.employment_type) ? " (" + person.employment_type + ")" : "")));
    var figures = el("dl", "balance");
    BALANCE.forEach(function (item) {
      var group = el("div", item[0]);
      add(group, el("dt", "", item[1]), el("dd", "", profile.balance[item[0]]));
      add(figures, group);
    });
    add(box, figures, el("p", "hint", "Days. Pending is not yet deducted from remaining."));
    if (profile.flags.length) {
      var flags = el("ul", "flags");
      flags.setAttribute("aria-label", "Record checks");
      profile.flags.forEach(function (flag) {
        var item = el("li");
        add(item, el("strong", "", "Check: "), el("span", "", flag.text));
        add(flags, item);
      });
      if (profile.flags.length > OPEN_FLAGS) {
        var fold = el("details", "source flag-fold");
        add(fold, el("summary", "", "Record checks to confirm (" + profile.flags.length + ")"), flags);
        add(box, fold);
      } else {
        add(box, flags);
      }
    }
    var latest = profile.requests.slice().sort(function (a, b) { return a.start_date < b.start_date ? 1 : a.start_date > b.start_date ? -1 : 0; });
    var shown = latest.slice(0, RECENT_REQUESTS);
    if (!shown.length) { add(box, el("p", "hint", "No leave requests on record.")); return; }
    var more = el("details", "source requests");
    var total = shown.length < latest.length ? shown.length + " of " + latest.length : String(shown.length);
    var body = el("div", "source-body");
    add(body, table("Latest by start date", ["Dates", "Type", "Days", "Status"], shown.map(function (r) {
      return [period(r.start_date, r.end_date), r.leave_type, r.working_days, r.status];
    })));
    add(more, el("summary", "", "Recent requests (" + total + ")"), body);
    add(box, more);
  }

  function loadProfile(first) {
    var mine = epoch, token = session.token;
    showRecords();
    getJson("/api/me", undefined, null, validProfile, token).then(function (profile) {
      if (mine !== epoch) { return; }
      restoring = false;
      session.profile = profile;
      session.employeeId = profile.employee.employee_id;
      storeSession();
      showIdentity();
      /* After a reload, bring back this person's conversation once the server accepts the session. */
      if (first && !log.firstChild) { restore(); }
    }).catch(function (error) {
      if (mine !== epoch) { return; }
      restoring = false;
      if (error.kind === "session_ended") { sessionEnded(); return; }
      showRecords(error.message);
    });
  }

  /* Every change of person starts from an empty screen, with AI off. */
  function changeUser(next) {
    session = next;
    wipeScreen();
    input.value = ""; count();
    aiToggle.checked = false;
    effort.value = "low";
    $("session-error").textContent = "";
    storeSession();
    showIdentity();
  }
  function sessionEnded() {
    signingIn = false;
    changeUser(null);
    $("session-error").textContent = SESSION_ENDED;
    setState("session_ended", true);
    announce(SESSION_ENDED);
    window.scrollTo(0, 0);
    if (!$("view-workspace").hidden) { $("employee").focus({ preventScroll: true }); }
  }
  function signOut() {
    var old = session;
    signingIn = false;
    changeUser(null);
    setState("ready", true);
    announce("Signed out. The conversation and leave records were cleared from this page.");
    $("employee").focus({ preventScroll: true });
    if (old) { endSession(old.token); }
  }
  function signIn(employeeId) {
    if (signingIn) { return; }
    var previous = session;
    signingIn = true;
    /* Clear the last person's data before the request leaves. */
    changeUser(previous ? { token: previous.token, employeeId: previous.employeeId, profile: null } : null);
    var mine = epoch;
    setState("working", true);
    announce("Signing in");
    getJson("/api/session", { employee_id: employeeId }, null, validSession, previous ? previous.token : "").then(function (data) {
      if (mine !== epoch) { endSession(data.session); return; }
      signingIn = false;
      changeUser({ token: data.session, employeeId: data.profile.employee.employee_id, profile: data.profile });
      setState("ready", true);
      announce("Signed in as " + data.profile.employee.full_name + ". Your leave balance is shown above the question box.");
      $("employee").focus({ preventScroll: true });
    }).catch(function (error) {
      if (mine !== epoch) { return; }
      signingIn = false;
      if (error.kind === "session_ended") { sessionEnded(); return; }
      showIdentity();
      $("session-error").textContent = "Sign-in failed. " + error.message;
      setState("ready", true);
      $("employee").focus({ preventScroll: true });
      if (session) { loadProfile(false); }
    });
  }

  function loadEmployees() {
    if (directory || loadingDirectory) { return; }
    loadingDirectory = true;
    $("employee-note").textContent = "Checking demo sign-in";
    getJson("/api/employees", undefined, null, validDirectory).then(function (data) {
      var select = $("employee"), retried = document.activeElement === $("employees-retry");
      directory = data;
      $("employees-retry").hidden = true;
      if (!data.available) {
        $("employee-note").textContent = "Demo sign-in is unavailable: the server has no leave database.";
        if (session) { changeUser(null); } else { showSignIn(); }
        return;
      }
      data.employees.forEach(function (e) {
        add(select, new Option(e.full_name + (isText(e.department) ? " (" + e.department + ")" : ""), String(e.employee_id)));
      });
      if (isList(data.thinking_levels, isText) && data.thinking_levels.length) {
        effort.textContent = "";
        data.thinking_levels.forEach(function (level) { add(effort, new Option(level.charAt(0).toUpperCase() + level.slice(1), level)); });
        effort.value = data.thinking_levels.indexOf("low") >= 0 ? "low" : data.thinking_levels[0];
      }
      $("employee-note").textContent = isText(data.note) ? data.note : "";
      if (!signingIn) { select.value = session ? String(session.employeeId) : ""; }
      showSignIn();
      if (retried) { select.focus(); }
    }).catch(function () {
      $("employee-note").textContent = "Demo sign-in is unavailable: the employee list could not be loaded.";
      $("employees-retry").hidden = false;
      showSignIn();
    }).finally(function () { loadingDirectory = false; });
  }

  /* ---- health --------------------------------------------------------------- */
  function refreshHealth() {
    return getJson("/api/health", undefined, null, function (h) { return isObject(h) && typeof h.ai_available === "boolean"; }).then(function (health) {
      aiToggle.disabled = !health.ai_available;
      var text;
      if (health.ai_available) {
        text = (health.model || "Model") + ": " + health.ai_calls_remaining + " paid calls left this session.";
      } else {
        aiToggle.checked = false;
        text = "Off: no API key set, or session limit reached.";
      }
      aiHint = text;
      showAi();
      if (health.records_available === true) { loadEmployees(); }
      $("ai-state").textContent = health.ai_available ? "Available. " + text : "Not available: no OpenRouter key is set, or the session limit is used up.";
      var state = $("status").getAttribute("data-state");
      if (!current && (state === "ready" || state === "unreachable")) { setState("ready", true); }
    }).catch(function (error) {
      aiToggle.checked = false; aiToggle.disabled = true;
      var text = error.kind === "unreachable" || error.kind === "timeout" ? "Unavailable: the server could not be reached." : "Unavailable: the server status could not be read.";
      aiHint = text;
      showAi();
      $("ai-state").textContent = text;
      if (!current) { setState(error.kind === "bad_response" ? "bad_response" : "unreachable"); }
    });
  }

  function loadError(box, message, again) {
    box.textContent = "";
    var panel = el("div", "card");
    var p = el("p", "form-error", message); p.setAttribute("role", "alert");
    add(panel, p, button("secondary", "Retry", again));
    add(box, panel);
  }

  /* ---- planner -------------------------------------------------------------- */
  var planRun = 0, planAbort = null;
  function clearPlan() {
    planRun += 1;
    if (planAbort) { planAbort.abort(); planAbort = null; }
    $("plan-result").textContent = "";
    $("plan-error").textContent = "";
  }
  function validPlan(p) {
    return isObject(p) && isNumber(p.notice_calendar_days) && isText(p.notice_ref) && isText(p.message) && isText(p.status) &&
      isList(p.checks, function (c) { return isObject(c) && isText(c.text) && isText(c.ref); });
  }
  function renderPlan(plan) {
    var panel = el("div", "plan " + plan.status.replace(/[^a-z_]/g, ""));
    var figure = el("p", "plan-figure");
    add(figure, el("strong", "", plan.notice_calendar_days), el("span", "", " calendar days’ notice (" + plan.notice_ref + ")"));
    var labels = { on_time: "In time: ", late: "Notice window missed: ", past_start: "Check the date: " };
    add(panel, figure, el("p", "plan-message", (labels[plan.status] || "") + plan.message));
    if (isText(plan.policy_gap)) { add(panel, el("p", "note", plan.policy_gap)); }
    var checks = el("ul", "checks");
    plan.checks.forEach(function (check) {
      var item = el("li", "", check.text + " ");
      add(item, el("span", "ref", check.ref));
      add(checks, item);
    });
    add(panel, checks);
    add($("plan-result"), panel);
  }
  $("plan-form").addEventListener("submit", function (event) {
    event.preventDefault();
    clearPlan();
    var days = $("days");
    if (days.validity.badInput || days.value === "") { $("plan-error").textContent = "Enter the number of working days."; days.focus(); return; }
    var mine = planRun;
    planAbort = new AbortController();
    getJson("/api/notice", { days: days.value, start_date: $("start").value }, planAbort.signal, validPlan)
      .then(function (plan) { if (mine === planRun) { renderPlan(plan); } })
      .catch(function (error) { if (mine === planRun) { $("plan-error").textContent = error.message; } });
  });
  ["days", "start"].forEach(function (id) { $(id).addEventListener("input", clearPlan); });

  var glanceLoaded = false;
  function loadGlance() {
    if (glanceLoaded) { return; }
    glanceLoaded = true;
    var list = $("glance");
    list.textContent = "";
    getJson("/api/overview", undefined, null, function (d) {
      return isObject(d) && isList(d.items, function (i) { return isObject(i) && isText(i.name) && isText(i.headline) && isSource(i.source); });
    }).then(function (data) {
      data.items.forEach(function (item) {
        var row = el("li"), text = el("div");
        var id = DETAIL_CLAUSE[item.source.id] || item.source.id;
        add(text, el("strong", "", item.name), el("span", "", item.headline));
        var open = link("#/knowledge/" + encodeURIComponent(id), "Open §" + id, "button-link");
        open.setAttribute("aria-label", "Open clause " + id + ", " + item.name);
        add(row, text, open);
        add(list, row);
      });
    }).catch(function () {
      glanceLoaded = false;
      var row = el("li");
      add(row, el("span", "form-error", "Could not load the summary."), button("secondary", "Retry", loadGlance));
      add(list, row);
    });
  }

  /* ---- knowledge sources ------------------------------------------------------ */
  function loadKnowledge() {
    if (!knowledgePromise) {
      knowledgePromise = getJson("/api/knowledge", undefined, null, function (d) {
        return isObject(d) && isList(d.documents, isObject) && isList(d.clauses, function (c) { return isSource(c) && isText(c.group); }) && isObject(d.retrieval) && isObject(d.ingestion);
      }).then(function (data) { knowledge = data; return data; })
        .catch(function (error) { knowledgePromise = null; throw error; });
    }
    return knowledgePromise;
  }
  function show(value) { return value === null || value === undefined || value === "" ? "Not recorded" : String(value); }
  var knowledgeBuilt = false;
  function showKnowledge(clauseId) {
    var box = $("knowledge-body");
    if (!knowledgeBuilt) { box.textContent = ""; add(box, el("p", "hint", "Loading knowledge sources")); }
    loadKnowledge().then(function (data) {
      if (!knowledgeBuilt) { buildKnowledge(box, data); knowledgeBuilt = true; }
      if (clauseId) { focusClause(clauseId); }
    }).catch(function (error) { loadError(box, "Knowledge sources could not be loaded. " + error.message, function () { $("page-title").focus(); showKnowledge(clauseId); }); });
  }
  function buildKnowledge(box, data) {
    box.textContent = "";
    var top = el("div", "two-col");
    data.documents.forEach(function (doc) {
      var card = el("section", "card"), facts = el("dl", "facts");
      add(card, el("h2", "", show(doc.title)));
      var integrity = { verified: "Verified: file matches the recorded fingerprint", mismatch: "Mismatch: file differs from the recorded fingerprint", missing: "Missing: source file not found" };
      [["Document ID", doc.document_id], ["Version", doc.version], ["Effective date", doc.effective_date], ["Classification", doc.classification],
        ["Format", doc.format], ["Pages", doc.page_count], ["Clauses", doc.clause_count], ["Integrity", integrity[doc.integrity] || doc.integrity],
        ["Last indexed", doc.indexed_at ? String(doc.indexed_at).replace("T", " ").replace("+00:00", " UTC") : null], ["SHA-256", doc.source_sha256]].forEach(function (f) { fact(facts, f[0], show(f[1])); });
      add(card, facts, link("/source.pdf", "Open source PDF", "button-link", true));
      add(top, card);
    });
    var method = el("section", "card"), m = el("dl", "facts");
    fact(m, "Method", show(data.retrieval.method));
    fact(m, "Embeddings", data.retrieval.embeddings ? "Yes" : "Not used");
    fact(m, "Vector store", data.retrieval.vector_store ? "Yes" : "Not used");
    fact(m, "Status", show(data.retrieval.status));
    fact(m, "Upload", data.ingestion.upload_supported ? "Supported" : "Not supported");
    fact(m, "Formats", Array.isArray(data.ingestion.formats) ? data.ingestion.formats.join(", ") : "Not recorded");
    add(method, el("h2", "", "Retrieval and ingestion"), m, el("p", "hint", data.ingestion.note || ""));
    add(top, method);
    var browse = el("section", "card clause-browser");
    add(browse, el("h2", "", "Clauses"));
    var filters = el("div", "filters");
    var searchBox = el("div"), label = el("label", "", "Filter by words or clause number"), search = el("input");
    search.type = "search"; search.id = "clause-filter"; label.htmlFor = search.id; add(searchBox, label, search);
    var groupBox = el("div"), groupLabel = el("label", "", "Group"), group = el("select");
    group.id = "clause-group"; groupLabel.htmlFor = group.id; add(groupBox, groupLabel, group);
    add(group, new Option("All groups", ""));
    data.clauses.map(function (c) { return c.group; }).filter(function (g, i, all) { return all.indexOf(g) === i; }).forEach(function (g) { add(group, new Option(g, g)); });
    add(filters, searchBox, groupBox);
    var total = el("p", "hint"); total.setAttribute("role", "status");
    var list = el("div", "clauses");
    var items = data.clauses.map(function (c) {
      var item = el("details", "source"); item.setAttribute("data-id", c.id);
      var summary = el("summary");
      add(summary, el("span", "ref", c.ref), el("span", "source-title", c.title), el("span", "tag", pageLabel(c.pages)));
      var body = el("div", "source-body");
      add(body, el("p", "hint", "Group: " + c.group), renderText(c.text), link("/source.pdf#page=" + (c.pages[0] || 1), "Open PDF at page " + (c.pages[0] || 1), "button-link", true));
      add(item, summary, body); add(list, item);
      var searchable = c.ref + " " + c.title + " " + c.text;
      return { node: item, group: c.group, words: (searchable + " " + readable(searchable)).toLowerCase() };
    });
    function filter() {
      var words = search.value.trim().toLowerCase(), shown = 0;
      items.forEach(function (i) {
        var match = (!group.value || i.group === group.value) && (!words || i.words.indexOf(words) >= 0);
        i.node.hidden = !match; if (match) { shown += 1; }
      });
      total.textContent = shown ? shown + " of " + items.length + " clauses shown" : "No clause matches. Try other words or choose All groups.";
    }
    search.addEventListener("input", filter); group.addEventListener("change", filter);
    add(browse, filters, total, list); add(box, top, browse); filter();
  }
  function focusClause(id) {
    var item = Array.prototype.filter.call(document.querySelectorAll(".clauses details"), function (n) { return n.getAttribute("data-id") === id; })[0];
    if (!item) { return; }
    var search = $("clause-filter"), group = $("clause-group");
    search.value = ""; group.value = ""; search.dispatchEvent(new Event("input"));
    item.open = true;
    var summary = item.querySelector("summary");
    summary.focus({ preventScroll: true });
    item.scrollIntoView({ block: "start" });
  }

  /* ---- quality and trust ------------------------------------------------------ */
  var SPLITS = [
    ["dev", "Tuned set", "Used to tune retrieval, so it flatters the system."],
    ["holdout", "Regression set", "Set 1: unseen once, now used only to catch regressions."],
    ["holdout2", "Unseen set (best estimate)", "Set 2: the best estimate of performance on new questions."]
  ];
  function count_(c) { return isObject(c) && isNumber(c.passed) && isNumber(c.total) ? c.passed + " / " + c.total : "Not available"; }
  function table(caption, columns, rows) {
    var wrap = el("div", "table-wrap"), t = el("table"), head = el("tr"), body = el("tbody"), thead = el("thead");
    wrap.tabIndex = 0; wrap.setAttribute("role", "region"); wrap.setAttribute("aria-label", caption);
    add(t, el("caption", "", caption));
    columns.forEach(function (c) { var th = el("th", "", c); th.scope = "col"; add(head, th); });
    add(thead, head);
    rows.forEach(function (r) {
      var tr = el("tr");
      r.forEach(function (v, i) { var cell = el(i ? "td" : "th", "", v); if (!i) { cell.scope = "row"; } cell.setAttribute("data-label", columns[i]); add(tr, cell); });
      add(body, tr);
    });
    add(t, thead, body); add(wrap, t); return wrap;
  }
  function section(title, note) { var s = el("section", "card"); add(s, el("h2", "", title), note ? el("p", "hint", note) : null); return s; }
  var qualityBuilt = false;
  function showQuality() {
    if (qualityBuilt) { return; }
    var box = $("quality-body");
    box.textContent = ""; add(box, el("p", "hint", "Loading evaluation evidence"));
    getJson("/api/quality", undefined, null, function (d) {
      return isObject(d) && isObject(d.evaluation) && isObject(d.evaluation.by_split) && Array.isArray(d.evaluation.cases) &&
        isList(d.capabilities, isObject) && isObject(d.human_evaluation) && isObject(d.first_run);
    }).then(function (data) { buildQuality(box, data); qualityBuilt = true; })
      .catch(function (error) { loadError(box, "Quality evidence could not be loaded. " + error.message, function () { $("page-title").focus(); showQuality(); }); });
  }
  function buildQuality(box, data) {
    box.textContent = "";
    var splits = data.evaluation.by_split, first = data.first_run.by_split || data.first_run;
    var banner = el("div", "card human");
    add(banner, el("h2", "", "Human evaluation: " + show(data.human_evaluation.status)), el("p", "", data.human_evaluation.detail || ""),
      el("p", "hint", "Everything below is automated checking against written test questions. It is not human evaluation."));
    var tiles = el("div", "tiles");
    SPLITS.forEach(function (s) {
      var r = splits[s[0]] || {}, tile = el("div", "card tile");
      add(tile, el("h2", "", s[1]), el("p", "figure", count_(r.overall)), el("p", "hint", "cases passed. " + s[2]));
      add(tiles, tile);
    });
    function per(fn) { return SPLITS.map(function (s) { return [s[1]].concat(fn(splits[s[0]] || {})); }); }
    var retrieval = section("Retrieval quality", "Whether the expected clause was shown for questions the policy answers.");
    add(retrieval, table("Right clause shown", ["Set", "Shown / answerable"], per(function (r) {
      return [isNumber(r.right_clause_shown) && r.answerable ? r.right_clause_shown + " / " + r.answerable.total : "Not available"];
    })));
    var response = section("Response quality", "Policy text mode. A false answer means the assistant answered when it should have refused.");
    add(response, table("Response results", ["Set", "Answerable passed", "Should refuse passed", "False answers"], per(function (r) {
      return [count_(r.answerable), count_(r.should_refuse), show(r.false_answers)];
    })));
    var reliability = section("Validation and reliability", "Capabilities as implemented in this build.");
    var statuses = { implemented: "Implemented", partial: "Partial", not_implemented: "Not implemented" };
    add(reliability, el("p", "", "Colour contrast pairs passing: " + count_(data.contrast) + ". This checks colour pairs only, not full accessibility."));
    add(reliability, table("Capabilities", ["Capability", "Area", "Status", "Detail"], data.capabilities.map(function (c) {
      return [show(c.name), show(c.area), statuses[c.status] || show(c.status), show(c.detail)];
    })));
    var proof = section("Evaluation evidence", data.authorship_note || "");
    add(proof, table("First recorded run, before later changes", ["Set", "Passed / total", "False answers"], SPLITS.filter(function (s) { return first[s[0]]; }).map(function (s) {
      return [s[0] === "holdout2" ? "Set 2, first unseen run" : s[0] === "holdout" ? "Set 1, first unseen run" : "Tuned set, first run", count_(first[s[0]].overall), show(first[s[0]].false_answers)];
    })));
    var failed = data.evaluation.cases.filter(function (c) { return isObject(c) && c.passed === false; });
    add(proof, el("h3", "", "Failed cases in the current run (" + failed.length + ")"));
    failed.forEach(function (c) {
      var item = el("details", "source"), summary = el("summary"), body = el("div", "source-body"), facts = el("dl", "facts");
      add(summary, el("span", "ref", c.id), el("span", "source-title", c.question));
      var name = SPLITS.filter(function (s) { return s[0] === c.split; })[0];
      [["Set", name ? name[1] : c.split], ["Expected", c.expected], ["Got", c.status], ["Cited", c.cited], ["Reason", c.reason]].forEach(function (f) { fact(facts, f[0], show(f[1])); });
      add(body, facts); add(item, summary, body); add(proof, item);
    });
    if (!failed.length) { add(proof, el("p", "", "No failed cases recorded.")); }
    add(box, banner, tiles, retrieval, response, reliability, proof);
  }

  /* ---- views ------------------------------------------------------------------ */
  var TITLES = { workspace: "Policy workspace", planner: "Notice planner", knowledge: "Knowledge sources", quality: "AI Quality & Trust", settings: "Settings" };
  function route(moveFocus) {
    var parts = window.location.hash.replace(/^#\/?/, "").split("/");
    var view = TITLES[parts[0]] ? parts[0] : "workspace";
    var navName = view === "planner" ? "workspace" : view;
    document.body.setAttribute("data-view", view);
    Object.keys(TITLES).forEach(function (name) { $("view-" + name).hidden = name !== view; });
    document.querySelectorAll("[data-nav]").forEach(function (a) {
      if (a.getAttribute("data-nav") === navName) { a.setAttribute("aria-current", "page"); } else { a.removeAttribute("aria-current"); }
    });
    document.querySelectorAll("[data-tab]").forEach(function (a) {
      if (a.getAttribute("data-tab") === view) { a.setAttribute("aria-current", "true"); } else { a.removeAttribute("aria-current"); }
    });
    $("workspace-tools").hidden = navName !== "workspace";
    $("page-title").textContent = TITLES[view];
    sheet(false);
    window.scrollTo(0, 0);
    if (moveFocus) { $("page-title").focus({ preventScroll: true }); }
    if (view === "planner") { loadGlance(); }
    if (view === "knowledge") { var id = ""; try { id = decodeURIComponent(parts[1] || ""); } catch (error) { id = ""; } showKnowledge(id); }
    if (view === "quality") { showQuality(); }
    if (view === "settings") { refreshHealth(); }
  }

  /* ---- wiring ----------------------------------------------------------------- */
  function count() {
    var length = input.value.length;
    $("counter").textContent = length + " / " + MAX_CHARS;
    $("counter").classList.toggle("over", length > MAX_CHARS);
  }
  form.addEventListener("submit", function (event) {
    event.preventDefault();
    if (current) { stop(); input.focus({ preventScroll: true }); } else { ask(input.value); }
  });
  input.addEventListener("input", function () { count(); $("ask-error").textContent = ""; input.removeAttribute("aria-invalid"); });
  /* The question box stays pinned, so lift a keyboard-focused control that would sit behind it. */
  document.querySelector(".conversation").addEventListener("focusin", function (event) {
    var target = event.target, dock = document.querySelector(".dock");
    if (dock.contains(target) || !target.matches(":focus-visible")) { return; }
    window.requestAnimationFrame(function () {
      if (window.getComputedStyle(dock).position !== "sticky") { return; }
      var hidden = target.getBoundingClientRect().bottom + 8 - dock.getBoundingClientRect().top;
      if (hidden > 0) { window.scrollBy(0, hidden); }
    });
  });
  input.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      ask(input.value);
    }
  });
  ["starters", "starters-own"].forEach(function (id) {
    $(id).addEventListener("click", function (event) {
      var chip = event.target.closest("button");
      if (chip) { input.focus({ preventScroll: true }); ask(chip.textContent); }
    });
  });
  aiToggle.addEventListener("change", function () {
    announce($("ai-label").textContent + (aiToggle.checked ? " on" : " off"));
    showAi();
    refreshHealth();
  });
  $("signin-form").addEventListener("submit", function (event) {
    event.preventDefault();
    var choice = $("employee").value;
    if (choice && (!session || Number(choice) !== session.employeeId)) { signIn(Number(choice)); }
  });
  $("employee").addEventListener("change", function () { $("session-error").textContent = ""; showSignIn(); });
  $("sign-out").addEventListener("click", signOut);
  $("employees-retry").addEventListener("click", loadEmployees);
  evidenceToggle.addEventListener("click", function () {
    var open = !evidence.classList.contains("open");
    sheet.opener = evidenceToggle;
    sheet(open);
    if (open) { $("evidence-title").focus({ preventScroll: true }); }
  });
  $("evidence-close").addEventListener("click", function () { sheet(false, true); });
  narrow.addEventListener("change", function () { sheet(evidence.classList.contains("open")); });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && evidence.classList.contains("open")) { sheet(false, true); }
  });
  $("clear-chat").addEventListener("click", function () { clearHistory(); input.focus(); });
  $("clear-history").addEventListener("click", function () { clearHistory(); });
  $("ai-refresh").addEventListener("click", refreshHealth);
  $("skip").addEventListener("click", function (event) {
    event.preventDefault();
    if (document.body.getAttribute("data-view") !== "workspace") { window.history.pushState(null, "", "#/workspace"); route(false); }
    input.focus();
  });
  window.addEventListener("hashchange", function () { route(true); });

  function isDark() { return document.documentElement.getAttribute("data-theme") === "dark"; }
  function showTheme() {
    $("theme-toggle").textContent = isDark() ? "Light mode" : "Dark mode";
    $("theme-setting").textContent = isDark() ? "Switch to light mode" : "Switch to dark mode";
    $("theme-state").textContent = "Current theme: " + (isDark() ? "dark" : "light") + ".";
  }
  function flipTheme() {
    var next = isDark() ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { window.localStorage.setItem("theme", next); } catch (error) { /* storage may be blocked */ }
    showTheme();
  }
  $("theme-toggle").addEventListener("click", flipTheme);
  $("theme-setting").addEventListener("click", flipTheme);

  var tomorrow = new Date(Date.now() + 86400000);
  $("start").min = tomorrow.getFullYear() + "-" +
    String(tomorrow.getMonth() + 1).padStart(2, "0") + "-" +
    String(tomorrow.getDate()).padStart(2, "0");

  showTheme();
  var saved = readStore(TOKEN_KEY);
  if (isObject(saved) && isText(saved.token) && saved.token && isNumber(saved.employee_id)) {
    /* Nothing personal is shown until the server accepts the stored session. */
    session = { token: saved.token, employeeId: saved.employee_id, profile: null };
    restoring = true;
    showIdentity();
    loadProfile(true);
  } else {
    writeStore(TOKEN_KEY, null);
    showIdentity();
    restore();
  }
  setState("ready", true);
  route(false);
  loadEmployees();
  refreshHealth();
  count();
}());
