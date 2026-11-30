# Embedding retrieval test

**Result:** the app stays on keyword search. Embeddings ranked the right clause first slightly more often on the
latest question set, but the gap is within noise, and a similarity cut-off is not a safe way to refuse questions.

Run once on 30 November 2026 with `openai/text-embedding-3-small` (1,536 values) through OpenRouter: 146 texts,
6,737 tokens, 3 requests, reported cost 0.000135 credits. Full numbers are in `embedding_results.json`.

Re-run: `python tools/experiment_embeddings.py`. It is paid, shows the size and estimated cost, and sends nothing
unless you answer `y`. It needs an OpenRouter key, in `.env` or an environment variable. The policy chunks and test questions leave your computer.

## Method

- Cosine similarity between the question vector and each chunk vector. Three chunk settings from
  [CHUNKING.md](CHUNKING.md): whole clause, 60-word clause windows with 30% overlap, and fixed 80-word windows with
  20% overlap.
- Hybrid: reciprocal rank fusion (k = 60) of the app's keyword ranking and the whole-clause embedding ranking.
  Nothing was tuned.
- Hit: the same definition as in the chunking study.
- Tuned: `dev` plus `holdout`. Latest: `holdout2`. Nothing in this test was chosen on `holdout2`, but its keyword
  results were already known before the run.

## Retrieval (hits on answerable questions)

| Method | Tuned top 1 | Tuned top 3 | Latest top 1 | Latest top 3 |
| --- | --- | --- | --- | --- |
| Keyword search (the app) | 31 of 31 | 31 of 31 | 10 of 14 | 13 of 14 |
| Embeddings, whole clause | 29 of 31 | 31 of 31 | 12 of 14 | 14 of 14 |
| Embeddings, 60 words, 30% | 28 of 31 | 31 of 31 | 12 of 14 | 13 of 14 |
| Embeddings, fixed 80 words, 20% | 10 of 31 | 14 of 31 | 7 of 14 | 8 of 14 |
| Keyword plus embeddings, whole clause | 30 of 31 | 31 of 31 | 12 of 14 | 14 of 14 |

- Keyword search was tuned on the first 31 questions, so its 31 of 31 flatters it.
- At top 1 on the latest set, whole-clause embeddings found 4 questions that keyword search missed and missed 2 that it
  found (exact paired test p = 0.69). At top 3 the gap is one question.
- The hybrid did no better than embeddings alone on the latest set.
- Fixed windows are limited by the scoring: only 14 of 31 and 9 of 14 questions can be satisfied by any of those
  chunks, because they run across clause boundaries.

## Answer or refuse

The cut-off answers a question when its best whole-clause similarity is at least 0.387. The value was chosen on the
tuned questions only. "Answer" here means the cut-off was passed; it does not check which clause was cited.

| Set | Rule | Wrong answers | Missed answers |
| --- | --- | --- | --- |
| Tuned | The app today | 0 of 10 | 0 of 31 |
| Tuned | Similarity cut-off | 4 of 10 | 1 of 31 |
| Latest | The app today | 2 of 8 | 4 of 14 |
| Latest | Similarity cut-off | 1 of 8 | 0 of 14 |

- Over all 63 questions each rule makes 6 errors. The app's rule was tuned on 41 of them.
- Related topics that the policy does not cover score high: "Is there Umrah leave?" 0.64, "What is the notice period
  if I resign?" 0.53 and "What is the dress code at ContextIQ?" 0.46. The weakest answerable question scored 0.38, so
  no single cut-off separates the two groups.
- On the latest set the cut-off answered all four questions that the app wrongly refused (N05, N08, N09, N10). The
  five questions where the rules differ all favour the cut-off (p = 0.06), while the tuned set points the other way.

## Why the app was not changed

- The retrieval gain cannot be told apart from noise on 14 questions.
- The cut-off would answer some questions the policy does not cover.
- Embeddings in the app would send each question to OpenRouter and add a cost and a network dependency. Policy text
  answers currently work offline.

## Next

- Write a new question set with an independent author, including more related-but-uncovered questions.
- Then test the app's current rule combined with a similarity check. Do not tune it on `holdout2` and report the
  result as unseen.

## Limits

One synthetic policy, 42 short clauses, English only, one embedding model, one run. The questions were written by the
project builder. Answer wording and AI answer modes were not tested.
