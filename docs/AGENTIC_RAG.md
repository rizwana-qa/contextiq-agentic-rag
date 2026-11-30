# Agentic RAG in ContextIQ

How the pattern from the bootcamp notebook "Agentic RAG Leave Assistant" (LlamaIndex and OpenAI) is built into ContextIQ. The notebook was used for its design. No notebook code or packages are included, and ContextIQ still needs only the Python standard library.

## Mapping

| Notebook | ContextIQ |
| --- | --- |
| PDF reader, sentence splitter, `VectorStoreIndex`, embeddings | `app/knowledge.py` and `app/retrieval.py`: BM25 over policy clauses. No embeddings or vector store |
| Policy query engine tool | `search_leave_policy` in `app/tools.py`, using the same retriever and refusal gate |
| SQL tool over `contextiq_leave.db` | `query_leave_database`, backed by `app/database.py` |
| Date and notice reasoning left to the model | `notice_planner`, the existing `app/planner.py` |
| `FunctionTool` | `Tool` and `ToolRegistry` in `app/tools.py` |
| `FunctionAgent` and its event stream | `app/agent.py`, with streamed stages |
| OpenAI client with reasoning effort | `OpenRouterClient.chat()` in `app/llm.py`, levels low, medium and high |
| Usage tracker with hardcoded prices | Token and cost figures returned by the model service |
| `Context` memory | `app/sessions.py`: the last few turns of a session |
| "Own data only", requested in the prompt | Enforced by the data layer |
| Gradio interface | The existing web interface, extended |

## Agent modules

| Module | What it holds |
| --- | --- |
| `app/agent.py` | The `Agent` class, the model loop and its limits |
| `app/agent_screen.py` | Refusals: other people, and requests to change records |
| `app/agent_questions.py` | Reading dates, day counts and which records a question is about |
| `app/agent_periods.py` | Months, weeks and date ranges, and counting the working days in them |
| `app/agent_rules.py` | The rules engine and its answer templates |
| `app/agent_checks.py` | Checks on a model reply |
| `app/agent_claims.py` | What a reply claims: actions, request statuses, balances and other people |
| `app/agent_run.py` | Stages, tool steps, token usage and the trace |
| `app/agent_common.py` | Tool names, shared messages and text helpers |

## Flow

1. The question is validated.
2. Signed out: the policy assistant answers as before. A question about your own records adds a sign-in note.
3. Signed in: requests about other people and requests to change records are refused before any tool or model runs.
4. The agent decides whether the question needs the policy, the records or both. Off-topic, vague and non-English questions are not sent to a model.
5. Tools run. Each call and its result are recorded in the evidence panel.
6. The answer is checked, then shown with its clauses, tool steps and, in AI mode, usage.

## Two engines, one set of tools

| | Rules engine | AI engine |
| --- | --- | --- |
| Used when | AI is off, unavailable or has failed | AI is switched on and calls remain |
| Chooses tools | Pattern rules | The model |
| Writes the answer | Templates with the arithmetic shown | The model |
| Cost | None | Each model turn uses one call of `MAX_AI_CALLS` |
| If a check fails | Not applicable | The rules answer is shown with the reason |

The AI engine stops after 5 model turns or 6 tool calls, and works to a time limit of about 40 seconds.

## What the AI answer checks cover

A model reply is shown only if all eight checks pass. Otherwise the rules answer is shown with the reason.

| Check | Rejects a reply that |
| --- | --- |
| Content | is empty, too short, over 2,000 characters or not plain English |
| Tool use | is not based on a successful tool call |
| Figures | has a figure or date with no source, or a remaining, used or pending figure that differs from the records |
| Arithmetic | shows a calculation that does not add up |
| References | cites a clause or page no tool returned, or gives policy wording with no clause reference |
| Names | names or describes another person |
| Links | adds a link or contact detail no tool returned |
| Actions | says something was submitted, booked, approved or changed, or gives a request status the records do not show |

The app compares the reply with its own copy of the signed-in employee's record, balance and requests. A value in a query the model wrote counts only if those records hold it too, so a number or name typed into the SQL proves nothing. Request notes are free text and are never trusted. Dates from the notice planner count only if the start date came from your question or your records.

These are pattern rules. They do not verify meaning. Replies confirmed to pass although they are false or unproven:

| Gap | Example that passes |
| --- | --- |
| False negative statement | "Your request from 16 November has not been submitted yet." |
| Wording the rules do not list | "You now have the days off." |
| True figure under a label that is not checked | "Your entitlement is 17 days." |
| Wrong day count for a real request | "Your leave from 16 November to 18 November was 5 days." |
| New figure made with shown arithmetic | "... and you have 22 + 17 = 39 days." |
| Conditional wording | "You could say request 7 is approved." |
| Your own figure repeated back | "Yes, you have 40 days." after "I have 40 days, right?" |

Also open: a name that is also an everyday word written in lowercase, a link that is part of a longer allowed one, and the number of days the model passes to the notice planner.

The rules also reject some true replies, which then show as the rules answer. Examples: "You have 1 request that is pending.", "Your manager is \<manager name>, who approves your requests.", "You have not used 22 days." and any figure worked out without showing the arithmetic.

Read the cited clause and the records shown before you act.

## What the rules engine does not handle

- It reads a limited set of phrasings. Unusual wording can get a policy clause, "not found" or a narrower answer than asked, for example "I took 3 days last week, why is my balance unchanged?".
- Some policy questions get the wrong clause. This comes from the existing keyword search, for example "Can I cancel approved leave?".
- "Enough days: yes" refers to the balance only. Notice, overlap and month warnings are listed separately in the same answer.
- Public holidays are not in the records. Working days are counted Monday to Friday. A request given as a number of days that ends before 31 December gets no holiday warning.
- A month with no year is read from the wording. "Did I take" means the past one, while "Can I take" and "booked" mean the next one to come.

## Records and access

- `data/contextiq_leave.db` is only ever opened read-only. If it is missing or has a different layout, the records feature switches off and the rest of the app works.
- Every SQL query runs on a new in-memory copy that holds only the signed-in employee's own record and requests, plus the names of their manager and approvers. Other people's rows are not there to be read.
- The employee comes from a random session token held by the server. Neither the question nor the model can change it.
- The sign-in is a demo picker with no password. It is not authentication. The list of employee names and departments is visible to anyone using the app.
- Before real use: single sign-on, a managed database, audit logging, a privacy review and a check of the AI provider's data terms.

### Query limits

| Limit | Value |
| --- | --- |
| Statement | One `SELECT`, or `WITH` followed by `SELECT`. No recursion, parameters or `\|\|` |
| Length | 2,000 characters, quoted values 100 |
| `SELECT` and `VALUES` keywords | 8 (2 if the SQLite build cannot enforce the memory cap) |
| Functions | A short allow list. No `printf`, `replace`, `group_concat` or JSON functions |
| Result | 50 rows, 20 columns, 200 characters per value |
| Work | 1 second and a fixed instruction budget |
| Memory | 64 MiB for SQLite in the whole process |

Because the memory cap applies to the whole process, database work runs one query at a time. A slow query delays others by up to its own limit. Some extra SQLite limits are applied only on Python 3.11 or newer.

## AI mode and personal data

When AI is on and you are signed in, your question, recent turns, policy excerpts, your name and the results of queries on your records are sent to the configured model service. Leave AI off to keep records on this computer.

## Data notes

The sample records disagree with the policy in places. The app reports what the record says and flags some of these without correcting them. Details are left out of this repository because the records are private.

- There is no column for carried-over days, so the app cannot tell which days expire on 31 March.
- The balance view covers leave year 2026 only.

## Left out of the notebook, and why

| Item | Reason |
| --- | --- |
| LlamaIndex, pandas, Gradio, OpenAI embeddings | New dependencies, and the existing retrieval already serves the policy |
| Team analytics chart | Needs data beyond the signed-in employee's own records |
| Availability percentage bar | Not measured |
| "Encrypted" and "Secure Session" labels | This app does not provide them |
| External logo and public share link | Not part of ContextIQ, which runs on your own computer |
