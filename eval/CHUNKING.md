# Chunking, overlap and top_k

**Recommendation:** keep one chunk per clause, use no overlap, and send 3 clauses as evidence (now applied; it was 4).
No tested chunking setting beats the current one by more than noise. Moving from 4 to 3 trims context; it does not improve hits.

Re-run: `python3 tools/experiment_chunking.py` (offline, deterministic). Full numbers are in `chunking_results.json`.

## Method

- 57 configurations over the same clause headings and text: whole clause; clause windows of 20, 30, 40 and 60 words
  (with and without a repeated heading); fixed windows of 30, 50, 80 and 120 words that ignore structure;
  windows of 1 to 4 sentences; whole pages. Word windows use 0, 10, 20 and 30% overlap.
  Sentence windows overlap by 0 or 1 whole sentence.
- One scorer for all: BM25 with the app's tokenizer, K1 and B. No title weight, synonyms or topic rules.
- **Hit:** more than half of a retrieved chunk's words come from an expected clause, and the chunk contains every
  required phrase. For the "At a glance" table (§1), only the row on the same subject counts.
- Only answerable questions. Settings were chosen on `dev` plus `holdout` (31 questions). `holdout2` (14) was not used to choose.
- Choice rule: at each k, most hits, then MRR, fewer words, less mixing. top_k is the smallest k within one hit of the best.

## Results on dev plus holdout (hits out of 31)

"Mixed" counts chunks holding text from more than one clause, which makes the citation ambiguous.

| Setup | Mixed chunks | @1 | @2 | @3 | @4 | @5 | MRR@3 | Words@3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Whole clause, plain BM25 (baseline) | 0/42 | 19 | 23 | 24 | 24 | 25 | .688 | 124 |
| Clause window 60, 30% (picked by rule) | 0/49 | 19 | 23 | 25 | 25 | 25 | .699 | 110 |
| Clause window 60, 0% | 0/48 | 18 | 24 | 25 | 25 | 25 | .688 | 109 |
| Clause window 20, 20% | 0/120 | 14 | 21 | 22 | 26 | 26 | .575 | 54 |
| Clause window 40 + heading, 20% | 0/61 | 19 | 23 | 23 | 23 | 24 | .677 | 94 |
| One sentence | 0/102 | 14 | 19 | 23 | 23 | 24 | .575 | 52 |
| Fixed 30 words, 20% | 49/74 | 9 | 19 | 21 | 22 | 22 | .473 | 85 |
| Fixed 50 words, 10% | 33/40 | 12 | 17 | 20 | 21 | 22 | .500 | 144 |
| Fixed 120 words, 20% | 18/19 | 2 | 3 | 4 | 5 | 5 | .091 | 336 |
| Whole page | 4/4 | 1 | 1 | 1 | 1 | 1 | .032 | 1424 |
| **Production Retriever** (clauses, title weight, rules) | 0/42 | 31 | 31 | 31 | 31 | 31 | 1.000 | 141 |

Production's 31/31 is not a fair estimate: these two splits were used to tune it or redesign its gate.

## Independent check on holdout2 (hits out of 14)

| Setup | @1 | @2 | @3 | @4 | @5 | Words@3 |
| --- | --- | --- | --- | --- | --- | --- |
| Production Retriever | 10 | 11 | 13 | 13 | 13 | 158 |
| Whole clause, plain BM25 | 8 | 9 | 11 | 11 | 11 | 168 |
| Clause window 60, 30% | 6 | 9 | 10 | 11 | 11 | 124 |

Production finds N10 at rank 2, N06 and N08 at rank 3, and misses N12 in the top 5.

## Answers

- **Chunking:** clause boundaries matter most. Fixed windows lose hits and often mix clauses. The rule's pick gains
  one question over whole clauses at k=3 (D16; exact paired test p = 1.0) and loses one on holdout2 (N06; p = 1.0).
  That is noise, so a change is not justified. At any single k, the largest gain over the baseline by any of the
  57 settings on dev plus holdout is 2 questions.
- **Overlap:** 0. Mean hits@3 for clause windows at 0/10/20/30% were 22.5, 23.0, 22.75 and 22.75 of 31. Overlap helped
  fixed windows more (10.5, 12.25, 13.5, 12.5), but they stayed far behind. At 60 words, 0% and 30% both found 25.
- **top_k:** 3, now applied (`CONTEXT_SECTIONS` in `app/assistant.py`, previously 4). With plain BM25, whole clauses rise from 19 (k=1) to 24 (k=3) and stay there at k=4; the picked
  window also levels off at 3. Production shows the same hits at 3, 4 and 5 on every split. Average evidence falls
  from 182 to 141 words on dev plus holdout, and from 206 to 158 on holdout2. Do not drop to 1 on the strength of 31/31.

## Limits

- Tiny corpus: one synthetic policy, 42 short clauses. Longer documents could behave differently.
- Small sample. One question is 3 points on 31 and 7 on 14. Picking from 57 configurations also rewards luck.
- Expected answers were written around clause units. The majority rule penalises large chunks by design: a page may
  contain the answer yet still miss, because it cannot point to one clause. A two-page clause counts on its first page.
- A hit needs one expected clause only. It does not show that all supporting clauses (exceptions, limits) were sent,
  which is the main risk in sending 3 instead of 4.
- Keyword retrieval only. Embeddings were tested separately on three chunk settings: see [EMBEDDINGS.md](EMBEDDINGS.md).
- Retrieval metrics are not answer accuracy. AI wording, the refusal gate and should-refuse questions were not measured.
- Production uses one chunk per clause; its rules were not applied to the other chunking setups.
