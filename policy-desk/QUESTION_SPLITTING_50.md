# Question-splitting experiment: 50 questions

Status: evaluation in progress. Production and main remain unchanged.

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

Pending completion of the paired runs and failure review.
