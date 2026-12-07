# Pre-registered analysis plan: E10 confirmatory replication

Written and committed on 2026-11-14 while E10 was running. E10 results for the confirmatory questions had not been analysed at the time of writing.

## Design
- **Questions.** The first 500 items of the seed-1 shuffle of the 1,000 labelled PubMedQA questions.
  - Items 1–150 were the exploratory E8/E9 sample, already analysed.
  - Items 151–500 (n=350) are the **confirmatory sample**.
  - All confirmatory tests below use only items 151–500.
- **Arms.** Every question is asked in all three arms, with the same pool size (17 passages):
  - **gold:** the source abstract plus 16 textbook passages.
  - **none:** 17 textbook passages, no abstract.
  - **swap:** the abstract replaced by the most question-similar other PubMedQA study (Jaccard over content words) whose conclusion differs.
- **Models.** Answer model gpt-4.1, scout gpt-4o-mini, verifier claude-sonnet-5.5. Temperature 0, and prompts unchanged from E8/E9.
- **Fallback.** A rejected answer falls back to the answer model's closed-book answer.
- **Unit of analysis.** The question. Accuracy is the per-question mean across arms. CIs come from a percentile bootstrap over questions (10k resamples). p-values come from a sign-flip permutation test, two-sided.

## Primary hypotheses
Holm-corrected at family-wise α=0.05.
- **H1 (verification helps).** "Verify disagreements" is more accurate than gpt-4.1 naive on the three-arm mixture. This policy verifies the gpt-4.1 naive answer only when it differs from the gpt-4.1 closed-book answer.
- **H2 (the trigger matters).** At an equal verification budget, set to the scout's realised admission rate, the answer-movement trigger is more accurate than the scout-admission trigger. Test: a paired per-question comparison of the two policies' correctness, with ties within a trigger level broken by a fixed random seed (seed 0).
- **H3 (influence is not support).** The verifier's acceptance rate of gpt-4.1 naive answers is higher in the gold arm than in the swap arm. Test: exact McNemar.

## Secondary and descriptive analyses
No correction; reported as descriptive.
- Scout admission and gpt-4.1 answer movement rates per arm, with pairwise McNemar tests. We expect movement in the swap arm to be at least as frequent as in the none arm. The study is not powered for equivalence, so we report rates and intervals only.
- Accuracy of all policies by arm, with cost relative to gpt-4.1 naive:
  - closed-book, naive, 4o-mini flip, cascade flip;
  - 4o-mini flip + verifier, cascade flip + verifier;
  - verify all, verify disagreements;
  - the condition-aware reference.
- Gated verifier policies vs verify-all.
- The full budget curve, with random and oracle triggers.
- The same analyses on all 500 questions, labelled as including the exploratory sample.

## Deviations
Any deviation from this plan will be reported in the paper as a deviation.
