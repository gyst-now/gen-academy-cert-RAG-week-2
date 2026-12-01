# Evidence selection and clarification follow-up

Branch: `question-splitting-50`. No merge or production deployment is authorized for this experiment.

## Frozen comparison design

Baseline is unchanged main `6ef0e7b84daea4f514f0dfd7faf127e0d1347287`. The candidate uses `fact_coverage` and the branch's updated context checks. Models and the original 119-chunk Supabase index stay the same.

The router now emits standalone requests for each fact and identifies the jurisdiction level needed. A server guard checks for a missing state/province, preserves known location-only follow-ups, and asks for missing residence/service facts in personal CFRA/FMLA eligibility assessments. General policy questions do not require personal details. Policy-related supporting tools are explicitly in scope.

For evidence selection, full-question and per-fact searches use hybrid and dense retrieval. The candidates are interleaved by rank, deduplicated by chunk ID, and capped at 48. An evidence selector assesses each fact independently, including conditions that span multiple chunks under the same heading. A deterministic allocator preserves whole evidence bundles within five final passages. Any incomplete fact or fact omitted by the budget triggers the partial-answer notice. Invalid plans cannot produce a factual answer. The response still consists only of server-rendered source excerpts.

This changes more than the previous splitting treatment: it adds a larger candidate pool, fact-level reranking and clarification fixes. Final response passages remain capped at five, but the selector can read up to 48 candidate passages. Input tokens and latency must therefore be reported alongside quality; this is not an equal-token comparison or an isolated test of splitting alone.

## Suites and scoring

- Development pilots: only previously known failures from the old 50-question suite. Pilot results are excluded from the formal comparison.
- Regression: all 50 old questions, one paired pass against main. Original labels and the separately documented equivalent-source sensitivity remain intact.
- Fresh: `eval_validation_50.json`, frozen before its first candidate evaluation. Fifty distinct new questions: 34 answerable (30 fully supported, 4 deliberately partly unsupported) and 16 routing cases. Eight require particular clarification fields. Two paired passes use alternating arm order. These are 50 distinct fresh questions, not 100 independent questions.
- Primary coverage measure: all labeled, supported evidence groups appear in final citations. For the four partial cases this only measures the supported part; correct disclosure of the unsupported part is scored separately.
- Additional measures: retrieved evidence completeness, average required-evidence recall, response type, missing-field completeness, partial disclosure, source-text fidelity, provider errors, model calls, input/output tokens, mean and 95th-percentile graph time.
- Source fidelity is not independent policy-owner adjudication of accuracy or applicability. Labels are agent-authored against the frozen snapshot. The snapshot is not refreshed during this comparison.

Before considering a later runtime merge, look for at least four additional complete fresh cases per pass, no source-text fidelity regression, all eight fresh clarification checks passing, all four partial-disclosure cases passing, and a measured 95th-percentile graph time under ten seconds. Inspect any regression, including returning-position exceptions and medical privacy. The user's instruction to leave the branch unmerged applies regardless of the result.

## Reproduce

```powershell
python -m unittest test_grounding test_splitting test_fact_coverage
python evaluate_50.py --variants main fact_coverage --suite eval_50.json --env PATH_TO_ENV --snapshot PATH_TO_SNAPSHOT --baseline PATH_TO_UNCHANGED_MAIN --output data/coverage-fix-regression.json
python evaluate_50.py --variants main fact_coverage --suite eval_validation_50.json --env PATH_TO_ENV --snapshot PATH_TO_SNAPSHOT --baseline PATH_TO_UNCHANGED_MAIN --output data/coverage-fix-fresh-1.json
python evaluate_50.py --variants main fact_coverage --suite eval_validation_50.json --order-offset 1 --env PATH_TO_ENV --snapshot PATH_TO_SNAPSHOT --baseline PATH_TO_UNCHANGED_MAIN --output data/coverage-fix-fresh-2.json
```

## Preflight correction and untouched replacement set

The first fresh-set preflight reached U01–U18 and exposed an over-clarification bug: a named policy jurisdiction was treated as a missing personal work location during general handbook lookups. That preflight was stopped and excluded from the formal scores. Those 18 questions are development cases. The final set retains the untouched U19–U50 questions and adds 18 newly authored V01–V18 questions. Exact question text and labels are frozen in `eval_validation_50.json`. No final-set question was used to choose or tune this correction. The original preflight fixture and archived responses are retained for audit.

## Results

Pending the frozen comparison runs.
