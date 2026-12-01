# Question-splitting experiment: 50 questions

Completed November 30, 2026 (America/Chicago). Production and main remain unchanged.

## Design fixed before the comparison

- Baseline: unchanged main commit `6ef0e7b84daea4f514f0dfd7faf127e0d1347287`, imported from a separate checkout.
- Treatments: `hybrid_split` (hybrid search plus decomposition and clause-slot selection) and the existing `dense_split` (dense search plus decomposition and heading diversity).
- All arms retain the same routing and source-excerpt response code, model settings, five-passage budget, and live Supabase index. Hybrid splitting falls back exactly to main when no valid split is produced. The application default remains hybrid.
- Dataset: 50 unique questions: 15 original, 10 previous holdout, 4 previous fresh, and 21 new. There are 36 answerable questions and 14 routing/abstention cases. The new set has 14 answerable and 7 routing cases. Previously used questions are regression cases; only the 21 newly authored cases are new to this experiment.
- Labels: explicit required fact/procedure groups with accepted chunk IDs, frozen in `eval_50.json` before scoring. A section heading alone cannot earn credit for missing a required chunk. Labels are agent-authored and have not been independently adjudicated by a policy owner.
- Corpus: original November 8 snapshot, 119 chunks. A read-only table check confirmed identical chunk IDs and content in Supabase; live metadata additionally contains the embedding-model identity.
- Execution: real route → retrieve → respond graph; serial requests, rotating arm order for each question. Source content, URLs, and server-rendered answers are compared against the saved snapshot. This tests the application graph against real providers, rather than Vercel/browser transport or concurrent load.

## Measures and decision rule

Primary measure: number of the 36 answerable questions whose final citations cover **every** required evidence group. Retrieval completeness and mean per-question evidence recall are recorded separately. Routing is measured on all 50 questions; six cases also require explicit clarification fields. Exact source-text fidelity is a separate integrity check and is not a claim of universal answer correctness.

A strong merge candidate should gain at least four complete cited answers overall and at least two on the 14 new answerable cases, preserve routing/clarification/source fidelity, and keep the measured 95th-percentile graph time below ten seconds. Any regression requires inspection. These are practical decision criteria for this small demo, not a statistically validated production guarantee. A repeat run will check the new cases before recommending a runtime change.

The comparison reports decomposition/model calls as a cost proxy. Monetary cost, cold starts, concurrency, full Workday coverage, and independent human answer adjudication are outside this experiment.

## Reproduce

Use the locked project environment and an unchanged main checkout:

```powershell
python -m unittest test_grounding test_splitting
python evaluate_50.py --env PATH_TO_ENV --snapshot PATH_TO_CHUNKS --baseline PATH_TO_MAIN_POLICY_DESK --output data/question-splitting-50-results.json
```

Use `--ids N01 N02 ... N21` and a separate output path for the new-case repeat. `--resume` skips completed case/arm pairs after an interrupted run. Keep suite, snapshot, models and baseline unchanged when resuming.

## Results and recommendation

**Keep this branch experimental. Do not change the production retrieval default yet.** Dense search with question splitting is the leading candidate, but its gain on genuinely new questions is only one additional complete answer in each pass, below the two-answer threshold specified before the runs. The test also exposes unstable evidence selection and shared routing/clarification weaknesses.

There are 50 distinct questions, tested twice in each of three arms: **300 real graph invocations**. Repeating questions does not create 100 independent test questions.

| Measure | Main hybrid | Hybrid plus splitting | Dense plus splitting |
|---|---:|---:|---:|
| Complete expected final citations, pass 1 | 23/36 (63.9%) | 25/36 (69.4%) | 30/36 (83.3%) |
| Complete expected final citations, pass 2 | 23/36 (63.9%) | 25/36 (69.4%) | 29/36 (80.6%) |
| Mean required-evidence recall, pass 1 | 76.4% | 80.6% | 88.9% |
| Mean required-evidence recall, pass 2 | 76.4% | 80.6% | 87.5% |
| Complete new answerable cases, both passes separately | 11/14 | 12/14 | 12/14 |
| Correct response type, both passes separately | 48/50 | 49/50 | 49/50 |
| Complete clarification, pass 1 then pass 2 | 5/6, 6/6 | 5/6, 5/6 | 5/6, 6/6 |
| Exact cited-source fidelity, both passes combined | 68/68 | 70/70 | 70/70 |
| Mean graph seconds, both passes | 2.36 | 3.07 | 2.99 |
| 95th-percentile seconds, pass 1 then pass 2 | 4.86, 4.80 | 5.54, 5.23 | 5.41, 5.89 |
| Mean model calls per question | 1.70 | 2.12 | 2.12 |
| Runtime/provider errors | 0 | 0 | 0 |

Dense splitting gains six to seven complete expected-citation cases overall, adding about 0.63 seconds on average. Most gains are on previously used cases. On the 21 new questions, all arms choose the expected response type, and the treatments improve only N09 (equity vesting plus reduced-capacity return) among the 14 answerable cases.

The hybrid treatment changes decomposition and passage allocation while retaining hybrid search. Its net gain is two cases in each pass. Dense splitting additionally changes search mode and heading diversity, so its whole gain cannot be attributed to splitting. In particular F04 is a single-lookup question: its improvement comes from dense search/diversity. A dense-only control would help identify which additional component is worthwhile.

### Equivalent-source sensitivity

Source review found that strict labels can penalize valid facts supplied by a different chunk. The original labels remain frozen. `eval_50_equivalents.json` documents a separate exploratory review, applied identically to all arms and both passes.

| Complete citations with equivalent passages accepted | Main | Hybrid split | Dense split |
|---|---:|---:|---:|
| Pass 1 | 25/36 | 27/36 | 32/36 |
| Pass 2 | 25/36 | 27/36 | 31/36 |
| New answerable cases, each pass | 12/14 | 13/14 | 13/14 |

This does not change the recommendation: the gain on new questions remains one. Neither measure is an independently adjudicated answer-accuracy score. The labels and equivalent-source review were authored by the coding agent.

### Failure review

- **H02, every arm in both passes:** the router rejects a legitimate Time Off by Deel / Slack availability question as out of scope. Retrieval is never reached. Explicit policy-related supporting-tool routing examples are needed.
- **H08:** all arms in pass 1, and hybrid splitting in pass 2, ask for the leave reason but omit the missing U.S. state. Main and dense splitting ask for the needed fields in pass 2. Routing runs before retrieval and is unchanged between arms, so this is shared model variability rather than evidence that splitting changes the clarification logic.
- **H06:** dense splitting misses both expected global parental-pay and medical-privacy passages in both passes. Main supplies parental pay but misses privacy. Hybrid splitting supplies both. A whole quoted passage can be faithful while failing to answer the requested facts.
- **H07:** hybrid splitting misses the return-position/exception chunk in both passes. Dense splitting finds both reinstatement chunks in pass 1 but loses the position chunk in pass 2. Main finds both in both passes. Heading diversity and one reserved hit per clause do not ensure that a clause requiring two chunks is complete.
- **N14:** all arms omit the time-off-versus-leave definition while answering the volunteer workflow. The generated split queries express both parts, but the first clause's top hit is wrong and remaining slots favor full-question results.
- **X04:** all arms still lose one requested part. Dense splitting finds the definition but misses the parental-initiation procedure; the other arms show the opposite gap.
- **Partial disclosure:** missing expected evidence often does not trigger the remaining-part notice. The selector's partial-answer flag needs a stronger per-fact completeness check.
- **Label issues:** X02's fuller extended-sickness procedure is valid evidence even without the short Leave Types link section. X03 has team-notification guidance in the Workday overview and PTO protocols. N10 has the summons-documentation instruction in the civic request-process passage. These are recognized by the separate sensitivity analysis rather than silently rewriting the primary score.

### Merge recommendation and next steps

1. Keep `question-splitting-50` unmerged while reviewing the runtime change. The default remains `hybrid`; no production deployment was made.
2. The 50-case fixtures, scorer, failure analysis and fallback regressions are useful candidates for a separate evaluation-only merge.
3. For the next runtime iteration, rank candidates against each requested fact and reserve enough room for multiple chunks under one heading. Check completeness before declaring an answer complete or deciding whether to show the partial-answer notice.
4. Address the supporting-tool route and state-clarification failures as separate routing fixes. Compare dense-only retrieval with dense splitting before paying for an extra decomposition call.
5. Freeze a further unseen set after these changes. The original 29 questions and these 21 new questions should then be treated as regression cases.

### Validation and provenance

- Thirteen automated regressions pass: eight existing grounding/clarification tests and five split/fallback/budget tests.
- No provider/runtime errors occurred in 300 graph invocations. Every factual answer exactly matches selected source text and source URLs from the frozen snapshot. This is an integrity measure, not a guarantee of completeness, applicability or freshness.
- Suite file line endings were normalized from CRLF to LF after pass 1 began. Both original byte hashes are retained in `comparison-summary.json`; the summarizer requires exact parsed question/label equality for every arm and pass and also records a canonical fixture hash. No question or label changed between passes.
- The unchanged baseline was imported from its own checkout. GitHub main was verified identical to `6ef0e7b84daea4f514f0dfd7faf127e0d1347287` before the experiment.
- The final report is in [Google Sheets](https://docs.google.com/spreadsheets/d/1R0O0y9gfYftEBYYVVa9cmBLVNeQj8EXnV7QlNuahbyg/edit), owned in the connected admin@gyst-now.com Drive account, under ChatGPT.
- `experiment-results/` contains the recomputed summary and compressed raw responses, retrieved/cited passage IDs, split queries, timestamps and timings. The frozen public handbook snapshot is included for auditing.
- This is a small, agent-labeled offline comparison against real providers. There was no independent policy-owner review, load test, browser/Vercel transport measurement, source refresh, or database schema change.
