# ContextIQ

**Context-Driven Intelligence. Trusted Answers.**

ContextIQ is a local demo of an HR leave-policy assistant. Ask a question in plain English and it shows policy wording with the clause and page, or says it could not find an answer. Sign in as a demo employee and a small agent can also read that person's leave records and combine them with the policy. It needs Python 3.9 or newer and no packages, and AI wording is optional and off by default.

> **Status:** demo only. Not production ready. Its answers are not legal advice and can be wrong. Live AI chat has never been tested.

| At a glance | |
| --- | --- |
| Retrieval | BM25 over 42 policy clauses, with synonym and topic rules. No embeddings |
| Default answer | Policy wording, produced locally with no model call |
| Latest evaluation set | 14 of 23 passed |
| Tests | 357 run, 0 failed. Windows: 355 passed, 2 skipped. Linux: 354 passed, 3 skipped |
| Experiments | 57 chunking settings and one live embedding run, both below |
| Run it | `python3 run.py` (Windows: `py -3 run.py`) |

## Author and how this was built

- Created by Rizwana Zahoor, Principal Software Quality Engineer.
- Built with Claude, an AI model from Anthropic, as the coding assistant. Every commit in this repository's history is authored by Claude. Check with `git log --format=%an`.
- Rizwana chose to build it from the Decoding Data Science "Agentic RAG Leave Assistant" notebook design. No notebook code or packages are included ([mapping](docs/AGENTIC_RAG.md)).
- She ran the embedding experiment live on Windows on 30 November 2026 ([Embedding test](#embedding-test)), and started the app with `start.bat` on Windows the same day.
- Decoding Data Science approved publishing the project on GitHub. Reusing or redistributing the policy elsewhere still needs its permission ([NOTICE.md](NOTICE.md)).
- [CONFIRM: add what you directed, reviewed or tested yourself, or delete this line. Add only what is true and can be checked.]

## What this project shows

Each point names the file or result to check.

- A test set written before the refusal gate was redesigned: `holdout2` has 23 questions. It was written before the redesign and run once after it, with no further tuning. 14 of 23 passed. The 9 failures are listed by case in [eval/NOTES.md](eval/NOTES.md) and [eval/results.json](eval/results.json). The same builder wrote the questions and the system.
- The first run, recorded: on its first run, `holdout` passed 4 of 16, and 0 of its 12 answerable questions. That run is kept as the historical record in [eval/results_first_run.json](eval/results_first_run.json). The gate was changed afterwards, so the later 16 of 16 on `holdout` is a regression check and not a result on new questions.
- The refusal gate compared with a similarity cut-off: on the 10 tuned questions that should be refused, the cut-off answered 4 and the gate answered 0. On the latest set the gate refused 4 of 14 answerable questions and the cut-off refused none. The gate answered 2 of 8 questions that should be refused and the cut-off answered 1. The cut-off value was chosen on the tuned questions only. The app keeps the gate. See [eval/EMBEDDINGS.md](eval/EMBEDDINGS.md) and [eval/embedding_results.json](eval/embedding_results.json).
- A chunking study with its caveats: 57 chunking settings were compared on 31 questions, and three setups were also scored on 14 later questions. No setting beat whole clauses by more than 2 of 31 questions at any single `k`, and the app uses one chunk per clause. The caveats are one synthetic policy, small sets, questions written by the builder, and picking from 57 settings. See [eval/CHUNKING.md](eval/CHUNKING.md) and [eval/chunking_results.json](eval/chunking_results.json).
- A test suite and checks on model replies: 357 tests, run on Windows and Linux (see [Tests](#tests)). Model behaviour is tested only with local stand-ins. A model reply is shown only if it passes 9 checks (AI wording) or 8 checks (agent). The checks are patterns and cannot verify meaning. [docs/AGENTIC_RAG.md](docs/AGENTIC_RAG.md) lists replies that pass them although they are false or unproven.
- Known defects are listed in this README: the failing `holdout2` questions and other defects in [Evaluation and tests](#evaluation-and-tests), and the limits in [Known limitations](#known-limitations). Not evaluated: the agent, AI wording and human judgement of answers. Live AI chat has never been tested.

## Architecture

```mermaid
flowchart TD
    UI["Browser UI"] -->|"HTTP on 127.0.0.1"| SRV["Local Python server: request checks"]
    SRV --> WHO{"Demo session?"}
    WHO -->|"signed out"| CLEAN
    WHO -->|"signed in"| SCR
    subgraph POLICY["Policy question path"]
        CLEAN["Input cleaning and script check"] --> RET["BM25 retrieval over policy clauses"]
        RET --> GATE{"Support gate"}
        GATE -->|"no topic named"| CLAR["Ask which leave type"]
        GATE -->|"unsupported"| NF["Fixed not-found reply"]
        GATE -->|"supported"| MODE{"AI wording on?"}
        MODE -->|"no: default"| PW["Policy wording with clause and page"]
        MODE -.->|"yes: opt-in"| WORD["Model words an answer from 3 clauses"]
        WORD -.-> WCHK{"9 reply checks"}
        WCHK -.->|"pass"| WOK["AI-worded answer"]
        WCHK -.->|"fail"| PW
    end

    subgraph AGENT["Leave-records agent: off without a leave database"]
        SCR{"Screening"}
        SCR -->|"other person or record change"| REF["Refusal"]
        SCR -->|"allowed"| PLAN{"Route the question"}
        PLAN -->|"records, AI off: default"| RULES["Rules engine and templates"]
        PLAN -.->|"AI on: opt-in"| LOOP["Model tool loop"]
        RULES --> REG["Tool registry"]
        LOOP -.-> REG
        LOOP -.-> ACHK{"8 reply checks"}
        ACHK -.->|"pass"| AOK["AI answer"]
        ACHK -.->|"fail"| FALL["Rules answer or policy wording"]
        REG --> T1["search_leave_policy"]
        REG --> T2["query_leave_database"]
        REG --> T3["notice_planner"]
    end

    PLAN -->|"policy only with AI off, vague, off-topic or non-English"| CLEAN
    T1 --> RET
    T2 --> MEM["In-memory copy of one employee's rows"]
    DB[("SQLite leave file, read only")] --> MEM

    classDef optional stroke-dasharray: 5 5;
    class WORD,WCHK,WOK,LOOP,ACHK,AOK,FALL optional;
```

Dashed boxes and arrows are optional and run only when AI is switched on. The records path needs a leave database and a demo sign-in, so it is off in a fresh clone. The model loop stops at 5 turns, 6 tool calls or about 40 seconds, and tools always run for the session's employee.

## Decisions

| Selected | Alternative | Evidence or reason |
| --- | --- | --- |
| Standard-library-only runtime | LlamaIndex, pandas, Gradio and OpenAI embeddings | Avoids new dependencies. A test checks the imports in `run.py` and `app/` (Python 3.10 or newer) |
| BM25 with synonym and topic rules | Embeddings, alone or fused with BM25 | Offline and repeatable. A later embedding test showed a small ranking gain, within noise |
| One chunk per clause, 0 overlap | 56 other settings: word, sentence and page chunks | The study's best pick gained 1 question of 31 and lost 1 of 14 |
| 3 clauses for optional AI wording (`top_k`) | 4, the earlier value | Same hits at 3, 4 and 5 with the app's search; 22 to 23% less evidence text than at 4 |
| Rule-based refusal gate | A similarity cut-off | The cut-off answered 4 of 10 tuned questions that should be refused (gate: 0). It did better on the latest set |
| Policy wording by default, AI opt-in | Model wording by default (no recorded comparison) | Works offline at no model cost. Live AI is untested |
| Rules engine first, model tool loop optional | A model-driven agent only, as in the notebook | Works without a key, and is the fallback when a model reply fails a check |
| Read-only SQLite on a scoped copy | "Own data only" requested in a prompt | Other employees' rows are not in the database that model-written SQL runs against |
| The notebook's agentic RAG pattern, built into this app | Its LlamaIndex and OpenAI stack | BM25 was already in place. No notebook code or packages are included |

### What the notebook used, and what ContextIQ uses instead

The agent design follows the bootcamp notebook "Agentic RAG Leave Assistant" ([full mapping](docs/AGENTIC_RAG.md)). The app does not run LlamaIndex, pandas, Gradio or an embedding model.

| Notebook | What it did there | In ContextIQ |
| --- | --- | --- |
| LlamaIndex | Read the PDF, split it (`SentenceSplitter`, `chunk_size=300`, `chunk_overlap=40`), searched it (`VectorStoreIndex`, top 4) and ran the agent (`FunctionTool`, `FunctionAgent`, `Context`) | Prepared clauses in `data/policy.json`, BM25 in `app/retrieval.py`, and its own tools, agent loop and session memory in `app/tools.py`, `app/agent.py` and `app/sessions.py` |
| pandas | Read SQL results into tables, displayed test results and held chart data | `sqlite3` in `app/database.py`. The chart was not carried over |
| Gradio | Chat screen with demo sign-in, thinking level, balance table and public share link | The app's own pages in `web/`, served locally. No share link |
| OpenAI `text-embedding-3-small` | Turned policy chunks and questions into vectors for search | Not used in the app. The same model was tested separately through OpenRouter ([Embedding test](#embedding-test)) and not adopted |

**Why:** no packages to install to run the app, search works offline, and each cited source is one clause. **Trade-off:** keyword search can miss differently worded questions. On the latest test set the app refused 4 of 14 questions it should have answered. The notebook's splitter settings were not among the 57 tested, so these results don't rank ContextIQ against the notebook.

**Mapped:** its policy and SQL tools, tool registry, agent loop, streamed events, reasoning effort levels, usage figures (now as reported by the model service) and short memory. Notice reasoning it left to the model became the fixed-rule `notice_planner`. **Not carried over:** team analytics chart, availability bar, "Encrypted" and "Secure Session" labels, external logo and public share link.

## How it is implemented

### Request flow

**Signed-out policy question**

1. The page posts to `/api/ask/stream`. The server checks host, origin headers, content type, size and rate.
2. Control characters are removed and the length is limited to 500 characters. Text largely in a non-Latin script gets an English-only message.
3. Retrieval keeps the top 5 clauses, and the gate decides: clarify, refuse or answer.
4. AI off: the top clause is returned word for word, after a check that it matches the stored clause, with up to 3 sources.
5. AI on: the top 3 clauses and the question go to the model. A reply that fails any check is replaced by the policy wording, with the reason.
6. When leave records are loaded, a question about your own records also gets a sign-in note.

**Signed-in question**

1. Demo sign-in posts an employee ID and gets a random session token. The server takes the employee from that token, never from the question or the model. An expired token gets an error, not a signed-out answer.
2. Questions about other people, and requests to book, change or approve records, are refused before any model or tool call.
3. Pattern rules decide whether the question needs records, policy or both. Vague, off-topic and non-English questions never reach a model, and a policy-only question with AI off uses the signed-out path.
4. Records with AI off: rules call the tools and fill templates, showing the arithmetic.
5. AI on with calls left: the model chooses the tools. A failed call, limit or check falls back to the rules answer or policy wording.
6. Answered questions are added to the session's short memory.

### Modules

| Module in `app/` | Responsibility |
| --- | --- |
| [`server.py`](app/server.py) | Local HTTP server, routes, headers, rate limit, streaming |
| [`config.py`](app/config.py), [`__init__.py`](app/__init__.py) | Paths, settings, `.env` parsing, model address validation; version number |
| [`knowledge.py`](app/knowledge.py) | Loads clause sections with references and pages |
| [`retrieval.py`](app/retrieval.py) | Tokenizer, BM25, expansion rules, support gate |
| [`assistant.py`](app/assistant.py) | Policy pipeline: retrieve, gate, answer, validate, trace |
| [`guardrails.py`](app/guardrails.py) | Input cleaning and checks on AI wording |
| [`llm.py`](app/llm.py) | OpenRouter chat client |
| [`agent.py`](app/agent.py) | `Agent` class, model tool loop, limits, fallback |
| [`agent_screen.py`](app/agent_screen.py) | Refusals for other people and record changes |
| [`agent_questions.py`](app/agent_questions.py), [`agent_periods.py`](app/agent_periods.py) | Dates, day counts and record topics; periods and working-day counts |
| [`agent_rules.py`](app/agent_rules.py) | Rules engine and answer templates |
| [`agent_checks.py`](app/agent_checks.py), [`agent_claims.py`](app/agent_claims.py) | Agent reply checks; claimed actions, statuses, balances and other people |
| [`agent_run.py`](app/agent_run.py), [`agent_common.py`](app/agent_common.py) | Stages, tool steps, usage and trace; shared names and text helpers |
| [`tools.py`](app/tools.py) | Tool definitions, argument validation, registry |
| [`database.py`](app/database.py) | Read-only records access and restricted SQL runner |
| [`sessions.py`](app/sessions.py) | Demo sessions and conversation memory |
| [`planner.py`](app/planner.py) | Annual leave notice rules |
| [`catalog.py`](app/catalog.py) | Data for the Knowledge and Quality views |

### Retrieval

The 4-page sample PDF was prepared offline into [`data/policy.json`](data/policy.json): 42 sections, of which 11 are one-line "at a glance" rows. Each section is one chunk holding its title and text. Chunks do not overlap, and there are no vectors or vector store.

Text is lowercased, hyphens become spaces, stopwords are dropped and a small suffix stemmer is applied. Numbers are ignored in queries. 22 topic patterns and 14 synonym patterns add policy wording to the query.

| Constant | Value | Effect |
| --- | --- | --- |
| `K1`, `B` | 1.5, 0.75 | BM25 term saturation and length normalisation |
| `TITLE_WEIGHT`, `GLANCE_PENALTY` | 3, 0.85 | Title words count three times; summary rows score lower than detail |
| `TOPIC_WEIGHT`, `EXPANSION_WEIGHT` | 1.6, 0.8 | Weight of terms added by topic and synonym patterns |
| `MIN_SCORE`, `MIN_COVERAGE` | 1.0, 0.6 | Support gate thresholds |
| `TRACE_HITS`, `MAX_SOURCES`, `CLOSE_RATIO` | 5, 3, 0.85 | Clauses traced, and which of the top ones are shown as sources |
| `CONTEXT_SECTIONS` | 3 | Clauses sent for AI wording and returned by the policy tool |

### Refusal rule

The gate checks in this order. With no informative word and no named subject, it asks which leave type. With no hit, or a top score below 1.0, it says not found. It answers if the top clause contains wording for a named subject, or coverage is at least 0.6. Otherwise it says not found.

Coverage is the share of the question's informative words that the policy uses, directly or through a rule, weighted by rarity. General leave words and numbers are ignored, and a word the policy never uses weighs the most. The rule makes mistakes in both directions (see the evaluation).

### Model client

| Control | Behaviour |
| --- | --- |
| Destination | `openrouter.ai` over HTTPS, or a local address. Credentials in the URL and redirects are refused |
| Key | Read in `config.py`, left out of the settings printout and error messages |
| Time | 30 seconds in total per call. Agent calls get less when little of the run's time remains |
| Response size | 200,000 bytes for wording, 1,000,000 for the agent |
| Reply length | Default limits: 350 tokens for wording (reasoning off), 1,500 per agent turn (low effort unless changed) |
| Call budget | 50 per app run, shared. Each agent turn uses one. No automatic retries |
| Bad replies | Cut off, empty or malformed replies are rejected and the app falls back |

### Agent tools and answer checks

| Tool | What it does | Limits |
| --- | --- | --- |
| `search_leave_policy` | Same retriever and gate as the policy path | Up to 3 clauses, or `found: false` |
| `query_leave_database` | One `SELECT` or `WITH ... SELECT` on your records | 2,000 characters, 50 rows, 20 columns, 1 second, instruction budget, SQLite memory cap of 64 MiB |
| `notice_planner` | Notice period, latest submission date, approvals to check | 0.5 to 60 working days. Fixed rules. Submits nothing |

Both engines call tools through one registry, which validates arguments and returns failures as results.

| Reply path | Checks that must all pass |
| --- | --- |
| AI wording (9) | Sensible length, citation present, citation supplied, plain characters, no added links, clause and page references, figures, negative wording, words found in cited clauses |
| AI agent (8) | Content, based on a successful tool call, figures and dates traced, arithmetic, clause references, no other person, no added links, no claimed actions or wrong statuses |

A model's fixed "not found" sentence is shown as a refusal. The checks are pattern rules and **cannot verify meaning**. The design note lists [false or unproven replies that pass](docs/AGENTIC_RAG.md).

### Sessions

Sessions live in server memory: up to 100, expiring after 8 idle hours, least recently used dropped first. Each keeps the last 4 answered turns (1,500 characters per answer), sent to the model only in AI mode. Restarting the app clears them. The browser tab keeps the token and up to 20 turns in `sessionStorage`.

### HTTP API

| Route | Purpose |
| --- | --- |
| `GET /api/health`, `/api/overview`, `/api/knowledge`, `/api/quality` | Status, entitlements summary, clauses, recorded evaluation |
| `GET /api/employees`, `/api/me` | Demo employee list; signed-in profile, balance, requests and flags |
| `POST /api/ask`, `/api/ask/stream` | `question`, optional `use_ai` and `effort`. The stream sends one JSON event per line |
| `POST /api/notice` | `days`, optional `start_date` |
| `POST /api/session` | `employee_id` to sign in, or `action`: `sign_out` or `reset` |
| `GET /source.pdf`, `/playbook.pdf` | Policy source and playbook PDF |

The session token travels in the `X-ContextIQ-Session` header.

### UI pages

- **Workspace:** questions, AI switch, demo sign-in, balance and requests, and an evidence panel with sources, checks and tool calls.
- **Notice planner:** when an annual leave request is due, plus entitlements at a glance.
- **Knowledge sources** and **AI Quality & Trust:** the indexed document and clauses; recorded evaluation including failures, contrast results and what is not implemented.
- **Settings:** theme, AI availability and clear history. `/playbook` serves the quality playbook ([PDF](docs/playbook.pdf)), parts of which describe the earlier 28 November release.

### Security controls and their limits

| Control | Limit |
| --- | --- |
| Binds to `127.0.0.1` only | Local HTTP, no HTTPS |
| Host allow-list; cross-site `POST` headers rejected | Does not stop another program or user on the same computer |
| JSON only, 4,096-byte body, 5-second body deadline | Applies to `POST` requests |
| 30 `POST` requests a minute (sign-out and reset exempt) | One shared limit; `GET` is not limited |
| Content Security Policy and other security headers; static file allow-list | Not penetration tested |
| Request logs hold method, path and status; unexpected errors get a generic reply | There is no audit trail |
| Page scripts do not inject HTML (a test checks this) | The test looks for known risky calls only |
| `.env` and `data/*.db` are git-ignored | Both are still inside a zip of your folder |
| Random session token; server chooses the employee | **No authentication.** Anyone using the app can pick any employee and see all names and departments |
| Source records opened read-only; SQL runs on an in-memory copy with an authorizer and caps | Some SQLite limits need Python 3.11 or newer |
| Screening of questions about others and record changes | Pattern rules; row isolation does not depend on them |

With AI on, your question and up to 3 policy excerpts go to the model service. Signed in, your name, recent questions and answers, tool results and queried record values (which can include notes or email) can be sent too. Stopping a request in the browser does not cancel a model call already sent.

## How chunking was tested

Source: [eval/CHUNKING.md](eval/CHUNKING.md), [full results](eval/chunking_results.json), [script](tools/experiment_chunking.py).

**Method.** One plain BM25 scorer (the app's tokenizer, `K1` and `B`, without title weight or rules) ran over 57 settings. A **hit** means more than half of a retrieved chunk's words come from an expected clause and the chunk contains every required phrase. For "at a glance" rows, only the row on the same subject counts. Settings were chosen on 31 answerable questions (`dev` plus `holdout`). The 14 answerable `holdout2` questions were not used to choose.

| Strategy | Sizes | Overlap | Settings |
| --- | --- | --- | --- |
| Whole clause | One per clause | None | 1 |
| Windows inside a clause | 20, 30, 40, 60 words | 0, 10, 20, 30% | 16 |
| Same, heading repeated | 20, 30, 40, 60 words | 0, 10, 20, 30% | 16 |
| Fixed windows ignoring clauses | 30, 50, 80, 120 words | 0, 10, 20, 30% | 16 |
| Sentence windows | 1 to 4 sentences | 0 or 1 sentence | 7 |
| Whole page | One page | None | 1 |

**Selected results.** "Mixed" counts chunks that span more than one clause, which makes a citation ambiguous. The study scored only three setups on the 14 questions.

| Setup | Mixed / chunks | Top 1 / 3 / 5 (of 31) | MRR@3 (31) | Words in top 3 (31) | Top 1 / 3 / 5 (of 14) |
| --- | --- | --- | --- | --- | --- |
| Whole clause, plain BM25 | 0 / 42 | 19 / 24 / 25 | .688 | 124 | 8 / 11 / 11 |
| Clause window 60, 30% (rule's pick) | 0 / 49 | 19 / 25 / 25 | .699 | 110 | 6 / 10 / 11 |
| Clause window 20, 20% | 0 / 120 | 14 / 22 / 26 | .575 | 54 | not scored |
| Clause window 40 with heading, 20% | 0 / 61 | 19 / 23 / 24 | .677 | 94 | not scored |
| One sentence | 0 / 102 | 14 / 23 / 24 | .575 | 52 | not scored |
| Fixed 30 words, 20% | 49 / 74 | 9 / 21 / 22 | .473 | 85 | not scored |
| Fixed 80 words, 20% | 27 / 28 | 7 / 9 / 10 | .253 | 229 | not scored |
| Fixed 120 words, 20% | 18 / 19 | 2 / 4 / 5 | .091 | 336 | not scored |
| Whole page | 4 / 4 | 1 / 1 / 1 | .032 | 1424 | not scored |
| The app's retriever (tuned on the 31) | 0 / 42 | 31 / 31 / 31 | 1.000 | 141 | 10 / 13 / 13 |

**Overlap.** Mean hits in the top 3 (of 31), averaged over four chunk sizes:

| Overlap | 0% | 10% | 20% | 30% |
| --- | --- | --- | --- | --- |
| Clause windows | 22.5 | 23.0 | 22.75 | 22.75 |
| Clause windows with heading | 22.25 | 23.25 | 23.5 | 23.25 |
| Fixed windows | 10.5 | 12.25 | 13.5 | 12.5 |

**Number of clauses (`top_k`)** with the app's retriever, shown as hits (mean evidence words):

| Questions | k=1 | k=2 | k=3 | k=4 | k=5 |
| --- | --- | --- | --- | --- | --- |
| 31 tuned | 31 (48) | 31 (89) | 31 (141) | 31 (182) | 31 (223) |
| 14 latest | 10 (54) | 11 (104) | 13 (158) | 13 (206) | 13 (248) |

**Chosen: one chunk per clause, no overlap, 3 clauses.** Clause boundaries mattered most. The rule picked 60-word windows with 30% overlap, which found one more question than whole clauses at top 3 on the 31 (D16) and one fewer on the 14 (N06), exact paired p = 1.0 each. At any single k, no setting beat the plain whole-clause baseline by more than 2 questions of 31. Overlap gave no dependable gain for clause chunks. Moving from 4 clauses to 3 trimmed text without changing hits.

**Caveats**

- One synthetic policy and small sets: one question is about 3 points on 31 and 7 on 14.
- The project builder wrote the questions, and expected answers follow clause units. The hit rule penalises large chunks by design.
- Picking from 57 settings rewards luck, and no gain over whole clauses stands out from noise.
- The app's retriever was tuned or redesigned on the 31 questions, so its 31 of 31 is not a fair comparison. Its rules were not applied to the other settings.
- A hit needs one expected clause. It does not show that every exception was retrieved, and it does not measure answers or refusals.

Re-run offline with `python tools/experiment_chunking.py`. It overwrites `eval/chunking_results.json`.

## Embedding test

**The app uses no embeddings.** This was a separate experiment. Source: [eval/EMBEDDINGS.md](eval/EMBEDDINGS.md), [recorded scores](eval/embedding_results.json), [script](tools/experiment_embeddings.py).

It was run live once, on 30 November 2026, through OpenRouter. The owner ran it on Windows with Python 3.14.

| Model | Dimensions | Texts | Tokens | Requests | Reported cost |
| --- | --- | --- | --- | --- | --- |
| `openai/text-embedding-3-small` | 1,536 | 146 (83 unique chunk texts, 63 questions) | 6,737 | 3 | 0.000135 credits |

Chunks were ranked by cosine similarity. The hybrid combined the app's keyword ranking with the whole-clause embedding ranking by reciprocal rank fusion (k = 60), untuned. "Tuned" is `dev` plus `holdout`; "latest" is `holdout2`.

| Method | Tuned top 1 / 3 (of 31) | Latest top 1 / 3 (of 14) | MRR@5 tuned / latest |
| --- | --- | --- | --- |
| Keyword search (the app) | 31 / 31 | 10 / 13 | 1.000 / .798 |
| Embeddings, whole clause | 29 / 31 | 12 / 14 | .968 / .917 |
| Embeddings, 60 words, 30% | 28 / 31 | 12 / 13 | .952 / .893 |
| Embeddings, fixed 80 words, 20% | 10 / 14 | 7 / 8 | .387 / .536 |
| Hybrid, whole clause | 30 / 31 | 12 / 14 | .984 / .917 |

- **For embeddings:** on the latest set, whole-clause embeddings ranked the right clause first 12 times against 10. They got four that keyword search missed (N06, N08, N10, N12) and missed two that it got (N09, N13), p = 0.69. In the top 3 the gap was one question.
- **Against:** on the tuned set they ranked first 29 times against 31. The hybrid did no better than embeddings alone on the latest set. Fixed windows did far worse, partly because only 14 of 31 and 9 of 14 questions could be satisfied by any such chunk.

**Answer or refuse.** A cut-off answered when the best whole-clause similarity was at least 0.387, a value chosen on the tuned questions only. "Answered" here ignores which clause would be cited.

| Set | Rule | Answered but should refuse | Refused but should answer |
| --- | --- | --- | --- |
| Tuned | The app's gate | 0 of 10 | 0 of 31 |
| Tuned | Similarity cut-off | 4 of 10 | 1 of 31 |
| Latest | The app's gate | 2 of 8 | 4 of 14 |
| Latest | Similarity cut-off | 1 of 8 | 0 of 14 |

On the latest set all five disagreements favoured the cut-off (p = 0.06), including the four questions the app wrongly refused. On the tuned set all five favoured the app. Across 63 questions each made 6 errors, and the app's gate had been tuned on 41 of them.

**Why embeddings were not adopted**

- The ranking gain cannot be told apart from noise on 14 questions.
- Uncovered but related questions scored high: Umrah leave 0.64, resignation notice 0.53, dress code 0.46. The weakest answerable question scored 0.38, so no single cut-off separates them.
- Each question would go to an external service, adding cost and a network dependency to answers that now work offline.

Limits: one policy, English, one model, one run, questions by the project builder. The keyword results on `holdout2` were already known before this run.

**Re-run (paid):** `python tools/experiment_embeddings.py`. It needs an OpenRouter key, shows the size and estimated cost, and sends the policy chunks and test questions only if you answer `y`. A completed run overwrites `eval/embedding_results.json`.

## Evaluation and tests

From [eval/results.json](eval/results.json): signed-out, policy-wording mode. A pass needs the expected status, and for answers the expected clause cited first with the required phrases. Read [eval/NOTES.md](eval/NOTES.md) before quoting a score.

| Set | How to read it | Passed | Answerable | Should refuse | Right clause shown |
| --- | --- | --- | --- | --- | --- |
| `dev` | Used for tuning | 26 of 26 | 19 of 19 | 6 of 6 | 19 of 19 |
| `holdout` | Regression only | 16 of 16 | 12 of 12 | 4 of 4 | 12 of 12 |
| `holdout2` | Best estimate, small sample | **14 of 23** | 8 of 14 | 6 of 8 | 8 of 14 |

On its [first run](eval/results_first_run.json), `holdout` passed only 4 of 16: 11 of 12 answerable questions were refused and the other cited the wrong clause. The gate was then redesigned. `holdout2` was written before that change and first run after it.

| What went wrong in `holdout2` | Cases and questions |
| --- | --- |
| Said "not found" although the policy has an answer | N05 "Can leftover days from this year be used in April?" N08 "Is a doctor's certificate needed if I'm out for three days?" N09 "Can my manager force me to cancel approved leave?" N10 "What happens to my balance if I cancel leave that was already approved?" |
| Cited the wrong clause | N06 "How early should I request two weeks off?" (§3.5, expected §3.4). N12 "Which dates does the leave year run?" (§10, expected §2) |
| Answered when it should refuse | N16 "How do I get a salary certificate?" (§3.1). N21 "Who is the CEO of ContextIQ?" (§3.3) |
| Answered when it should clarify | N23 "How much time off can I take?" (§3.1) |

Other known defects:

- "How much annual leave does ContextIQ give?" cites section 6, on public holidays.
- "What is my salary?" is answered from section 4.3 when signed out.
- The planner's notice bands and CEO approval threshold are hardcoded in `app/planner.py`. A policy change would not update them.

Not evaluated: the agent (it has automated tests but no evaluation set), AI wording, and human judgement of answers.

### Tests

```sh
python -m unittest discover -s tests   # python3 on macOS and Linux
python tools/evaluate.py               # prints results
python tools/check_contrast.py         # checks colour pairs
```

Run on 30 November 2026, with no failures or errors on either system:

| System | Run | Passed | Skipped | Why skipped |
| --- | --- | --- | --- | --- |
| Windows, Python 3.14, sample database present | 357 | 355 | 2 | Memory-use check does not run on Windows; `pdftotext` not installed |
| Linux, Python 3.13.18, no sample database | 357 | 354 | 3 | The sample database tests |

On Python 3.14 the run also prints one deprecation warning (`PurePath.as_uri`), raised by a test of Windows path handling.

By area: records access and SQL limits 63; agent, rules engine, agent checks and agent server routes 119; policy assistant and planner 55; HTTP server 34; tools 32; model client 27; project integrity 18; embedding script 9.

Model behaviour is tested only with local stand-ins. The contrast results (39 of 39 pairs, [recorded](eval/contrast.json)) are not an accessibility audit. Add `--save` to `evaluate.py` or `check_contrast.py` only to overwrite recorded results.

**Platform status.** The test suite has been run on Windows and Linux. On Windows (Python 3.14) the owner also ran the embedding script, and on 30 November 2026 started the app with `start.bat`, which reported it running at `http://127.0.0.1:8000`. Nothing has been run on Python 3.9. **Live AI chat, both wording and agent, has never been tested.**

## Setup and options

Download or clone the repository and open its folder. There is nothing to install.

- **macOS or Linux:** `sh start.sh`, or `python3 run.py`.
- **Windows:** double-click `start.bat`, or run `py -3 run.py`.

Open the printed address if the browser does not. Press Ctrl+C to stop.

### A fresh clone has no leave database

`data/*.db` is git-ignored, so `data/contextiq_leave.db` is not in the repository. The app still starts and prints `Leave records: off. No database found at ...`. The sign-in picker is disabled with "Demo sign-in is unavailable: the server has no leave database.", and sign-in requests return 404. Policy questions, the planner and the other pages work. A question about your own balance gets a policy answer, with no sign-in note. The signed-in path is covered by tests that build a small invented database ([tests/leave_fixture.py](tests/leave_fixture.py)).

### Run options

`start.bat` and `start.sh` pass these to `run.py`.

| Flag | Effect |
| --- | --- |
| `--port PORT` | Use this port. Default: first free port from 8000 to 8010 |
| `--no-browser` | Do not open the browser |
| `--no-ai` | Ignore any API key |
| `--check` | Send one paid AI question and exit |
| `--check-agent` | Run one paid agent question as the first demo employee and exit. Needs records; usually two or more model calls |
| `-h`, `--help` | Show help |

### Optional AI wording

Copy [.env.example](.env.example) to `.env`, set `OPENROUTER_API_KEY`, start the app and switch AI on next to the question box. To test the key first, run `python run.py --check` (paid). **Never share or commit `.env`.** Environment variables override it.

| Variable | Default | Notes |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | empty | Needed for AI |
| `OPENAI_API_KEY` | empty | Fallback, used only for an OpenRouter-style key (`sk-or-`) |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter over HTTPS, or a local address |
| `LLM_MODEL` | `openai/gpt-5.4-mini` | Model name |
| `LLM_MAX_TOKENS` | `350` | Up to 1000. 0 means default |
| `MAX_AI_CALLS` | `50` | Per run, up to 1000. 0 turns AI off |
| `AGENT_MAX_TOKENS` | `1500` | Per agent turn, up to 4000. 0 means default |
| `LEAVE_DB_PATH` | `data/contextiq_leave.db` | Relative paths start at the project folder |

`.env.example` lists the first six.

## Project structure

```text
run.py          launcher
start.bat       Windows start script
start.sh        macOS and Linux start script
app/            server, retrieval, agent, tools, records access, checks, model client
web/            pages, styles, scripts, fonts and brand files
data/           brand settings, clause data and source PDF; local leave database (ignored)
eval/           questions, recorded results, experiment notes
tests/          automated tests and the invented test database builder
tools/          evaluation, experiments and maintenance scripts
docs/           playbook PDF and agent design note
.env.example    template for AI settings
NOTICE.md       content, records, name and font notices
```

## Maintenance scripts

The app does not need these to run.

| Script | Purpose | Extra needs |
| --- | --- | --- |
| [`tools/evaluate.py`](tools/evaluate.py) | Run the question sets offline | None |
| [`tools/check_contrast.py`](tools/check_contrast.py) | Measure colour contrast | None |
| [`tools/experiment_chunking.py`](tools/experiment_chunking.py) | Chunking study | None |
| [`tools/experiment_embeddings.py`](tools/experiment_embeddings.py) | Embedding study | OpenRouter key; paid |
| [`tools/build_policy.py`](tools/build_policy.py) | Rebuild clause data from the PDF | `pypdf` |
| [`tools/build_brand.py`](tools/build_brand.py) | Rebuild logo files | `fontTools`, Playwright, local Chrome |
| [`tools/build_playbook.py`](tools/build_playbook.py) | Rebuild the playbook page | None |
| [`tools/export_assets.py`](tools/export_assets.py) | Export the playbook PDF | Playwright, local Chrome (`--chrome PATH`) |

## Known limitations

- Keyword search can cite the wrong clause, refuse covered questions or answer uncovered ones.
- A question with several parts is not split. One fixed document, with no upload.
- English only. Latin-script questions in other languages are not detected.
- The agent understands a limited set of phrasings. It cannot create, change or approve requests.
- Records have no carried-over column or public holidays, and the balance view covers one leave year. The sample records also disagree with the policy in places ([data notes](docs/AGENTIC_RAG.md)).
- AI checks cannot verify meaning, and live AI is untested.
- No authentication, HTTPS or audit trail. A local demo, not production ready.

## Credits and notices

Built with AI assistance for a bootcamp, using a synthetic sample leave policy adapted for ContextIQ. Read [NOTICE.md](NOTICE.md) before sharing anything. No software licence is included.

The bundled fonts have their own licence: [web/assets/fonts/OFL.txt](web/assets/fonts/OFL.txt).

Created by Rizwana Zahoor, Principal Software Quality Engineer
