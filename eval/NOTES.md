# Evaluation notes

The numbers below come from `results.json` and `results_first_run.json`. The questions are in `golden_set.json` and were written by the project builder. All runs use the offline policy text mode, so they say nothing about AI wording.

## What a pass means

The status must match (`answered`, `not_found` or `clarify`). An answered case must also cite an expected clause first and contain the required phrases.

## The splits

| Split | Meaning | How to read it |
| --- | --- | --- |
| `dev` | Used for tuning | Shows that tuned behaviour still works. |
| `holdout` (set 1) | Unseen on its first run, then used to redesign the refusal gate | Regression check only. |
| `holdout2` (set 2) | Written before that redesign and run once after it, without further tuning | The best estimate available, from a small sample. |

## History: first unseen run

From `results_first_run.json`:

| Split | Overall | Answerable | Should refuse | False answers | Right clause shown |
| --- | --- | --- | --- | --- | --- |
| `dev` | 26 of 26 | 19 of 19 | 6 of 6 | 0 | 19 of 19 |
| `holdout` | 4 of 16 | 0 of 12 | 4 of 4 | 0 | 1 of 12 |

The first unseen run refused 11 of the 12 answerable questions and cited the wrong clause for the other (H07). The refusal gate was redesigned afterwards, so later `holdout` scores are not evidence about new questions.

## Current numbers

From `results.json`:

| Split | Overall | Answerable | Should refuse | False answers | Right clause shown |
| --- | --- | --- | --- | --- | --- |
| `dev` | 26 of 26 | 19 of 19 | 6 of 6 | 0 | 19 of 19 |
| `holdout` | 16 of 16 | 12 of 12 | 4 of 4 | 0 | 12 of 12 |
| `holdout2` | 14 of 23 | 8 of 14 | 6 of 8 | 2 | 8 of 14 |

"Right clause shown" counts answerable cases where an expected clause appears among the displayed sources. The combined total (56 of 65) mixes tuned and unseen questions, so do not quote it as performance.

## Failing cases (all in `holdout2`)

| Case | Question | Expected | What happened |
| --- | --- | --- | --- |
| N05 | Can leftover days from this year be used in April? | answered | not found |
| N06 | How early should I request two weeks off? | answered, §3.4 | cited §3.5 |
| N08 | Is a doctor's certificate needed if I'm out for three days? | answered | not found |
| N09 | Can my manager force me to cancel approved leave? | answered | not found |
| N10 | What happens to my balance if I cancel leave that was already approved? | answered | not found |
| N12 | Which dates does the leave year run? | answered, §2 | cited §10 |
| N16 | How do I get a salary certificate? | not found | answered from §3.1 |
| N21 | Who is the CEO of ContextIQ? | not found | answered from §3.3 |
| N23 | How much time off can I take? | clarify | answered from §3.1 |

## Why this is not a quality guarantee

- The sets are small and cover one short synthetic policy in English.
- The same builder wrote the questions and the system. An independent tester should add cases.
- Once a failure in `holdout2` is used to change the system, that set becomes a regression set and a new unseen set is needed.
- Phrase and clause checks do not show that an answer is complete, correct in context or helpful.
- A retrieval score is a ranking signal, not accuracy.
- **No human evaluation has been done.** Automated checks do not replace it.
- Live AI has not been tested.

## Running it

```sh
python tools/evaluate.py          # print results, change nothing
python tools/evaluate.py --save   # overwrite results.json
```

`frozen_checksums.txt` records the files as they were for the second unseen run. At that point `retrieval.py` and `golden_set.json` still matched it. `assistant.py` has changed since (trace, reply checks, evidence reduced from 4 clauses to 3); the offline policy-text results were re-run and are unchanged.

On 30 November 2026 the organisation and assistant names in the sample policy were changed to ContextIQ and ContextIQ bot. `retrieval.py` (one ignored word) and `golden_set.json` (three question texts) were edited for that rename, so neither matches `frozen_checksums.txt` now. The offline results were re-run: every status, cited clause and pass or fail is the same as before. The organisation name in the question texts of `results_first_run.json` and in the table above was changed too. No recorded result changed.

Do not tune against `golden_set.json` and then report the result as unseen. Keep `results_first_run.json` as the historical record.
