# Clarification loop hotfix — December 1, 2026

On main `6ef0e7b`, the three-turn conversation “Which policy applies to my two-week absence?” → a state → a leave reason repeatedly requested the reason. A real-model reproduction failed for vacation, surgery and personal reasons. The browser was carrying prior messages correctly; the router continued returning `leave_reason` as missing. Its state-only follow-up instruction was not constrained to the current message. Earlier checks covered a state-only follow-up, but did not continue to the reason reply.

The router now extracts supplied reasons and locations, distinguishes the current reply from older state-only messages, and accepts a decision not to share a reason. A bounded clarification context passes accepted information and the last requested fields between browser and API. The server removes accepted/declined reasons from missing fields and accepts free-text replies to a reason-only prompt, rather than relying on a list of medical keywords. A second-stage guard prevents the answer selector from restarting the generic reason loop.

People who decline to share receive general information with an explicit explanation that the bot cannot determine their personal policy or entitlement. It does not make a claim that an employer never needs documentation. Additional jurisdiction or eligibility facts can still require clarification; a known country does not automatically satisfy a state-specific question. Inappropriate requests retain their priority.

The JavaScript asset URL was versioned so reloading fetches the corrected client. The existing two-field request format remains supported. Context is bounded, treated as untrusted user data, and is not stored in a new server session or database.

Validation before staging:

- Four API regressions reproduced the repeated prompt before the repair and passed afterward.
- All 19 grounding and conversation tests passed, including retained reasons, free-text replies, refusal, country/state precision, safety priority and observed model JSON normalization.
- Four real-model graph conversations using Illinois finished with cited answers: vacation, life-saving surgery, caring for a sick relative and declining a reason.
- A real Edge browser against the local app completed the three reported Illinois cases through the actual UI, API, model and database. It verified the browser passed the clarification context and the final response did not repeat the prompt.

Run `python -m unittest test_grounding test_conversation` to repeat the deterministic regressions. This hotfix changes conversation handling only; it does not merge the question-splitting experiment or change retrieval, embeddings, corpus or schema. It does not claim perfect policy coverage.

Staging additionally exposed the same loop in the legacy two-field request format. The fallback now accepts a substantive reason-only reply without the new context field; duration-only replies remain unresolved rather than being mistaken for a reason. Two additional regressions cover those paths.

## Follow-up: named policy rules versus personal eligibility

The exact example “Can I use PTO to extend parental leave?” still entered personal-reason clarification. The first repair covered supplying a reason, but missed avoiding an unnecessary reason request. General combinations of named benefits and PTO procedures now bypass missing-personal-detail prompts, while personal eligibility questions still ask for applicable facts. A short “No” to a reason request counts as declining to share. General policy answers do not display an irrelevant inability-to-determine-entitlement message.

The search retains the full original question and adds the canonical parental/PTO handbook heading for common parental/bonding synonyms. This prevents a paraphrase from retrieving only generic PTO-entry instructions instead of the supplementation rule. All factual text still comes from validated source excerpts.

Validation: 23 deterministic tests pass. Five real-model cases passed with the actual Supplement with Paid Time Off passage (f3ed83df9ab3ccad2661): the exact question twice, a bonding-leave paraphrase, and recovery from old reason prompts with “No” or an explicit refusal. The actual browser example button returned the cited policy and cleared prior clarification context.
