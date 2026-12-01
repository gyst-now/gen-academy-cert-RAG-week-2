# Evidence selection and clarification fixes

The updated `question-splitting-50` branch finds more of the evidence needed for compound questions and handles missing context more reliably than main. It remains **unmerged and undeployed**. Two evidence-selection gaps remain, and the additional model work increases latency and token use.

The [Google Sheet](https://docs.google.com/spreadsheets/d/1R0O0y9gfYftEBYYVVa9cmBLVNeQj8EXnV7QlNuahbyg/edit#gid=19001100) adds Fix Summary, Fix Questions, Fix Runs and Fix Failures. Historical experiment tabs are preserved.

## Implementation

This branch defaults to `POLICY_RETRIEVAL_VARIANT=fact_coverage`. Main retains its existing behavior.

- The router identifies requested facts and missing context. Each fact and the original question receive hybrid and dense searches. Results are interleaved and deduplicated into at most 48 candidate passages.
- A per-fact selector builds evidence bundles, allowing multiple chunks under one heading. The final allocator retains at most five passages and marks facts incomplete when their needed evidence is omitted.
- An independent verifier references numbered source paragraphs. The server resolves actual text, rejects invalid references and substantively unrelated evidence, and ignores model-written factual prose. Numbered references replace a copied-quote format that caused false refusals when the model abbreviated long quotations.
- Responses display exact source excerpts with section and scope. Incomplete facts receive the explicit notice: “The available handbook passages do not verify the remaining part of your question.”
- Clarification checks retain supplied location and leave reason. Personal eligibility requests ask for relevant state, residence, service or actual hours. General named-policy lookups do not require personal eligibility details. Surgery and family medical-care reasons are not repeatedly requested. Missing structured values are normalized before validation.
- A final guard also recognizes general handbook comparisons across locations. If the router extracts more than six facts, overflow is grouped rather than silently dropped. This last change was tested separately after the full comparison, as disclosed below.

These changes address needed same-heading chunks being excluded, relevant clauses losing the top-five competition, unrelated sick-pay text being used to certify a tuition cap, unnecessary location prompts, repeated reasons and failure to distinguish missing actual hours from known service duration. They add no policy documents and do not authorize guessing from model memory.

## Full comparison

Main was pinned to `6ef0e7b84daea4f514f0dfd7faf127e0d1347287`. The full-comparison candidate runtime was `0b619080f2e4ccfd463cca9fce08a8ab613efa10`. Both used `gpt-4.1-mini`, `text-embedding-3-small`, and the same 119-chunk November 8 snapshot. Live Supabase IDs/content matched that snapshot; no corpus or database changes were made.

| Measure | Main | Updated branch |
|---|---:|---:|
| Old 50: complete expected evidence, 36 answerable | 23/36 | 35/36 |
| Old 50: previously accepted equivalent sources | 25/36 | 36/36 |
| Old 50: correct clarification fields | 5/6 | 6/6 |
| Newer 50 retest: complete supported evidence | 22/34 | 32/34 |
| Newer 50 retest: correct clarification fields | 3/8 | 8/8 |
| Newer 50 retest: required partial disclosure | 1/4 | 4/4 |
| Held-out 15 pass 1: complete supported evidence | 6/9 | 9/9 |
| Held-out 15 pass 2: complete supported evidence | 6/9 | 9/9 |
| Held-out clarification, each pass | 1/3 | 3/3 |
| Held-out partial disclosure, each pass | 1/2 | 2/2 |
| Held-out mean graph seconds, both passes | 1.91 | 3.17 |
| Held-out worst per-pass nearest-rank p95 seconds | 3.89 | 5.78 |
| Held-out mean chat input tokens | 1,928.8 | 6,283.9 |
| Runtime/provider errors across 260 calls | 1 | 0 |

The full comparison covers 115 distinct questions and 260 graph invocations: old 50 once per arm, newer 50 once per arm, held-out 15 twice per arm. There were no paired losses in complete expected citations. Main's U19 `ValueError` remains scored as a failure; it was not silently retried.

Complete supported evidence means every pre-labeled group for the answerable portion is cited. Four newer-50 and two held-out questions intentionally combine supported and unsupported requests. Their evidence scores cover only supported parts; disclosure of missing information is scored separately. The seven wholly supported held-out questions passed 7/7 on the candidate in each pass.

X02 on the old 50 misses the strict short-link chunk but cites the fuller sick-leave procedure. The previously documented equivalent-source analysis accepts that source. Primary labels remain unchanged; equivalent-source sensitivity is reported separately.

## Freshness and development history

This is not a claim that the final implementation passed 50 unseen questions without iteration.

1. `eval_fresh_50.json` initially contained U01–U50. A preflight used U01–U18 and exposed unnecessary personal-jurisdiction questions on general CFRA/NYPFL lookups. Those 18 cases were retired to development.
2. `eval_validation_50.json` combined untouched U19–U50 with new V01–V18. Its first fresh pass on `b5ef676` covered labeled supported evidence in 34/34 cases, but clarification passed 6/8 and partial disclosure 3/4. U36/U40 repeated known reasons; U33 incorrectly certified an unsupported tuition cap using unrelated text. This set became development data after inspection and fixes.
3. `eval_holdout_15.json` W01–W15 was frozen before first use. It was then reused after paragraph-reference format hardening driven by older regression cases. Both final passes passed the measured evidence, clarification and disclosure checks. Two passes measure some variability; they are not 30 independent questions or an untouched final blind study.
4. The final candidate is more conservative than the first fresh-50 version. Assess its 32/34 result alongside the improved disclosure; the earlier 34/34 alone did not establish better accuracy.

Complete outputs and intermediate runs are archived in `coverage-fix-results/`. Superseded development runs are excluded from formal totals. Fixtures, code/corpus hashes and `score_revision.py` make labels and provenance auditable.

## Remaining failures and final targeted check

**U24: CFRA versus global military reinstatement.** CFRA and a short military summary were retained, but the fuller escalator-position and exception clauses (`fb5e9f6a9efcfa0911b5`) were missed. The candidate marked those facts unverified and disclosed the incomplete answer. This remains a real evidence-selection gap.

**V17: general comparison of six-day sick/caregiver absences inside and outside the U.S.** The full comparison unnecessarily asked for the employee's location. A subsequent generic comparison guard and overflow-fact fix removed the prompt. A separate real graph test on the final code now answers and marks missing evidence explicitly, but still misses the expected extended-caregiver routing passage. It scores 3/4 evidence groups, not a complete answer. Main also scored 3/4 in that targeted test, missing a different group. This follow-up is excluded from 260-call totals and does not revise 32/34 upward.

Replaying the old and new pure guards on all 130 saved treatment routes changed only V17. V17 was also the only saved route with over six requested facts. This is replay of recorded inputs, not another end-to-end evaluation. All **40 unit regressions pass** on the final code, including general comparisons and personal-location checks.

Across the full runs and targeted follow-up, a mechanical audit verified 352 exact snapshot excerpts and 409 valid source-paragraph references in 262 calls, with no five-source cap or incomplete-notice violations. This establishes text integrity, not policy applicability or complete answers.

## Interpretation

Evidence and clarification improve materially on these fixtures. The additional verifier catches unsupported certification and exposes missing coverage. The tradeoff is roughly 1.65 times held-out latency and 3.26 times chat input tokens. Candidate held-out p95 remained below the ten-second project target in this small sequential run.

Labels are agent-authored and lack independent policy-owner adjudication. The corpus is a public handbook snapshot, not complete employer policies or a live Workday tenant. Timing includes model and database networking but excludes Vercel HTTP transport, browser rendering, cold starts and concurrency. No deployment or browser test was performed in this revision. Exact citation fidelity does not establish universal accuracy.

**Keep the branch unmerged as requested.** Before a future merge, review the two clause-selection misses and independently adjudicate labels. A separately authored acceptance set would provide stronger evidence of generalization than further tuning on these questions.

## Reproduce

Use a checkout of pinned main, the frozen snapshot and server-side model/read-only Supabase credentials. Never commit `.env` files.

```powershell
python -m unittest test_grounding test_splitting test_fact_coverage
python evaluate_50.py --variants main fact_coverage --suite eval_validation_50.json --baseline PATH_TO_PINNED_MAIN --env PATH_TO_ENV --snapshot PATH_TO_FROZEN_CHUNKS --output data/retest.json
```

`score_revision.py --help` documents the four-run scorer. `--runtime-snapshot` uses exact archived runtime files; `--targeted-followup` records the later test separately. Raw outputs include routes, citations, facts, proof references, errors, timings and chat token usage.
