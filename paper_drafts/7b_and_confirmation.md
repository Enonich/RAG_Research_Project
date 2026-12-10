# Draft text: 7B answer model and pre-registered confirmation

Draft additions to *Evidence_Adaptive_Retrieval_Paper.docx*. Each part names where it goes. The two new
sections go after Section 6 (Robustness); the current Sections 7 and 8 become 9 and 10.

Sources: `results_7b_answer/` (sections 7.1–7.4), `results_gate_confirmation/` (Section 8),
`rag_scaled_results/compute_cost.csv` (limitation on compute).

---

## Abstract: add after the fourth paragraph

The finding depends on the answer model. With Qwen2.5-7B-Instruct as the answer model, decomposition
gains 6–9 EM points on both datasets, but the threshold fitted for the 1.5B pipeline no longer matches
always decomposing (−2.1 points, 95% CI [−3.7, −0.5]). The 7B answer model often replies "Insufficient
evidence", and this abstention is itself a gate signal. A gate that decomposes when the calibrated score
or the answer model's abstention says so was specified after this analysis, then pre-registered and
tested on 1,000 new questions. It is non-inferior to always decomposing at a 2-point margin (−0.5 EM
points, 90% CI lower bound −1.5) and uses 28% fewer retrieval calls.

## 1. Introduction: add to Contributions

**A stronger answer model and a pre-registered confirmation.** Replacing the 1.5B answer model with a
7B model shows that the gate's threshold must be fitted for the answer model it serves. A gate that adds
the answer model's own abstention restores the result, and a pre-registered test on 1,000 new questions
confirms it.

---

## 7. A stronger answer model

Section 5.4 found that most remaining errors occur with every gold paragraph in context, which points to
the 1.5B answer model. This section replaces it with Qwen2.5-7B-Instruct (4-bit NF4, greedy) and asks
whether the gate still matches always decomposing.

### 7.1 Setup

The same 1,000 evaluation questions are used in two settings.

- **Setting A, 7B reader.** The 7B model answers from the evidence the 1.5B pipeline retrieved. Retrieval,
  decomposition and gate decisions are unchanged, so any difference comes from the answer step alone.
- **Setting B, full 7B.** The 7B model also decomposes and rewrites queries, and serves as the judge. One
  model does every step.

All thresholds are frozen at the values fitted for the 1.5B pipeline (Section 3.3). Prompts are
unchanged.

### 7.2 The answer model was the bottleneck

**Table 12. Pooled EM with the 1.5B and 7B answer models (1,000 questions). Gains are paired, with 95%
bootstrap CIs.**

| System | 1.5B | 7B (setting B) | Gain |
|---|---|---|---|
| Standard RAG | 0.254 | 0.324 | +7.0 [+4.1, +9.9] |
| Always-decompose + initial | 0.270 | 0.399 | +12.9 [+9.8, +16.1] |
| Qwen-adaptive (generated verdict) | 0.271 | 0.397 | +12.6 [+9.5, +15.7] |
| Qwen-score-adaptive (calibrated, 1.5B τ) | 0.280 | 0.378 | +9.8 [+6.6, +13.0] |
| Oracle-adaptive | 0.278 | 0.407 | +12.9 [+9.7, +16.1] |

Three results follow.

- **The 7B model reads complete evidence far better.** EM on questions whose context holds every gold
  paragraph rises from 0.336 to 0.563 for Standard RAG. The ceiling identified in Section 5.4 was the
  answer model, not retrieval.
- **Decomposition now pays off on both datasets.** Always-decompose + initial gains +8.6 points over
  Standard RAG on HotpotQA [+5.6, +11.8] and +6.4 on 2WikiMultiHopQA [+3.2, +9.6]. With the 1.5B model the
  2WikiMultiHopQA gain was −1.0 [−3.6, +1.4]. The extra evidence that decomposition retrieves is useful
  once the answer model can compose it.
- **Most of the gain comes from reading, not retrieval.** Setting A, which keeps the 1.5B pipeline's
  evidence, already reaches 0.391 for Always-decompose + initial. The 7B decomposition in setting B adds
  0.8 points and needs fewer retrieval calls (2.90 vs 3.67), because the 7B model writes fewer
  sub-questions.

### 7.3 The frozen threshold no longer matches always decomposing

In setting B, the calibrated gate with the 1.5B threshold falls 2.1 EM points below Always-decompose +
initial (95% CI [−3.7, −0.5]); its 90% lower bound (−3.5) fails non-inferiority at 2 points. The
generated verdict is non-inferior (−0.2 [−1.2, +0.8]) but saves only 0.51 calls (18%).

The calibrated gate still decides as it did; what changed is the value of its decisions. A stronger
answer model gains more from decomposition, so the questions the gate accepts lose more than before. The
threshold that balanced cost and accuracy for the 1.5B model is too permissive for the 7B model.

The 7B answer model also behaves differently when evidence is missing. Under Standard RAG it replies
"Insufficient evidence" to 27% of HotpotQA and 47% of 2WikiMultiHopQA questions, against 5% and 12% for
the 1.5B model. An abstention is a direct report that the initial evidence is not enough for this answer
model, which is the information the gate is meant to estimate.

### 7.4 Post hoc gates

Two gates were derived from these results. Because they were designed on the evaluation questions, they
are reported here as hypotheses and tested on new questions in Section 8.

- **Abstention gate.** Answer from the initial evidence; decompose only if the answer abstains. It needs no
  judge, but questions it decomposes pay for one extra answer-model call.
- **Calibrated OR abstention.** Decompose when the calibrated score is below the 1.5B threshold, or else
  when the standard answer abstains.
- **Calibrated, 7B-refit τ.** The calibrated score with a threshold refitted on setting B: the lowest τ
  whose EM is within 0.5 points of Always-decompose + initial on each dataset (−2.25 for HotpotQA, −3.25
  for 2WikiMultiHopQA).

On the setting-B questions, Calibrated OR abstention reached 0.406 EM (+0.7 against Always-decompose +
initial, 95% CI [−0.6, +1.9]) with 2.07 retrieval calls, and the abstention gate 0.396 with 1.68 calls.
These numbers are optimistic by construction.

---

## 8. Pre-registered confirmation

### 8.1 Design

The post hoc gates were tested on 1,000 new questions: positions 501–1,000 of the same seed-42 shuffle of
each validation split (500 per dataset), disjoint from the questions used so far. The pipeline is the
full 7B setting B. Before any model ran, a pre-registration file fixed the questions, prompts, both sets
of thresholds, the abstention rule and the decision rules below; the notebook refuses to run if the file
changes afterwards. Before the run, the calibrated score was recomputed for 32 questions from the first study
and compared with the stored values: the largest difference was 0.125 (mean 0.012), small against the
distance from either threshold to zero, so the frozen thresholds apply to the same score.

- **H1 (primary).** Calibrated OR abstention is non-inferior to Always-decompose + initial in pooled EM at
  a 2-point margin (lower bound of the 90% paired, dataset-stratified bootstrap interval above −2) **and**
  uses fewer retrieval calls (upper bound of the 95% interval of the difference below 0).
- **H2.** The calibrated gate with the 7B-refit threshold is non-inferior with fewer calls.
- **H3.** The abstention gate is non-inferior with fewer calls.
- **H4.** The calibrated gate with the 1.5B threshold is *not* non-inferior (a replication of Section 7.3).

H2 and H3 use Holm-adjusted one-sided bootstrap p-values (20,000 resamples).

### 8.2 Results

**Table 13. Confirmation on 1,000 new questions (full 7B pipeline). Retrieval calls are per question;
answer-model calls include the extra standard answer that abstention-based gates pay for.**

| System | HotpotQA EM | 2Wiki EM | Pooled EM | Retrieval calls | Answer-model calls | Judge calls | Decomposed |
|---|---|---|---|---|---|---|---|
| Standard RAG | 0.342 | 0.234 | 0.288 | 1.00 | 1.00 | 0 | 0% |
| Always-decompose + initial | 0.428 | 0.308 | 0.368 | 2.95 | 2.95 | 0 | 100% |
| Generated verdict | 0.412 | 0.316 | 0.364 | 2.49 | 2.49 | 1 | 76% |
| Calibrated, 1.5B τ | 0.398 | 0.280 | 0.339 | 1.89 | 1.89 | 1 | 51% |
| Calibrated, 7B-refit τ | 0.408 | 0.302 | 0.355 | 2.29 | 2.29 | 1 | 69% |
| Abstention | 0.406 | 0.322 | 0.364 | 1.76 | 2.17 | 0 | 41% |
| **Calibrated OR abstention** | 0.410 | 0.316 | **0.363** | **2.12** | 2.21 | 1 | 60% |
| Oracle (reference) | 0.430 | 0.324 | 0.377 | 2.27 | 2.27 | 0 | 62% |

**Table 14. Pre-registered tests against Always-decompose + initial, pooled. EM in points.**

| | Gate | EM diff [95% CI] | 90% lower bound | Retrieval calls diff (95% upper) | One-sided p | Outcome |
|---|---|---|---|---|---|---|
| H1 | Calibrated OR abstention | −0.5 [−1.7, +0.7] | −1.5 | −0.84 (−0.76) | 0.008 | **Supported** |
| H2 | Calibrated, 7B-refit τ | −1.3 [−2.5, −0.1] | −2.3 | −0.67 (−0.60) | 0.148 (Holm) | Not supported |
| H3 | Abstention | −0.4 [−1.8, +1.0] | −1.6 | −1.19 (−1.11) | 0.032 (Holm) | **Supported** |
| H4 | Calibrated, 1.5B τ | −2.9 [−4.4, −1.4] | −4.2 | −1.07 (−0.98) | 0.886 | **Supported** (not non-inferior) |

- **The primary hypothesis holds.** Calibrated OR abstention is within half an EM point of always
  decomposing and saves 0.84 retrieval calls per question (28%) and 0.75 answer-model calls (25%).
- **The abstention gate alone is non-inferior and the cheapest.** It saves 1.19 retrieval calls (40%) and
  needs no judge call. Its answer-model saving is smaller (0.78 calls) because the questions it decomposes
  also pay for the standard answer. Its selection is precise: on the 411 questions it decomposed,
  decomposition fixed 76 answers and broke none.
- **The refitted threshold does not replicate.** The 7B-refit gate misses non-inferiority by 0.3 points.
  A threshold refitted on 1,000 questions with a 0.5-point tolerance did not transfer to new questions;
  the abstention signal did.
- **The negative result replicates.** The 1.5B threshold loses 2.9 points with the 7B pipeline, as in
  Section 7.3.

The generated verdict was not a pre-registered hypothesis. As an exploratory result, it is also
non-inferior (−0.4 [−1.4, +0.6]) but saves only 0.47 retrieval calls (16%).

### 8.3 By dataset

The pooled test was pre-registered, but the two datasets differ. On 2WikiMultiHopQA every abstention-based
gate is non-inferior on its own (Calibrated OR abstention +0.8 [−1.0, +2.6]; abstention +1.4 [−0.6,
+3.4]). On HotpotQA none is: Calibrated OR abstention loses 1.8 points [−3.4, −0.4] and the abstention gate
2.2 [−4.2, −0.2], with 500 questions per dataset giving 90% lower bounds of −3.0 and −4.0. The 7B model
abstains less on HotpotQA (31% vs 52% of standard answers), so abstention adds fewer decompositions
there: it raises the decomposition rate over the 1.5B-τ gate by 6 points on HotpotQA and 12 points on
2WikiMultiHopQA. On HotpotQA, the questions the gates accept still contain answers that decomposition
would fix (12 fixes against 3 breaks for Calibrated OR abstention). The pooled saving should therefore not
be read as a guarantee for each dataset.

### 8.4 Deviation from the pre-registration

The pre-registration states a Holm correction over H2–H4. The analysis code applied it to H2 and H3 only,
because H4 predicts the absence of non-inferiority and is decided by its own interval. Applying Holm to all
three p-values as written gives adjusted p-values of 0.048 for H3, 0.296 for H2 and 0.886 for H4. The
outcomes do not change, but H3 passes only narrowly under the stated correction.

---

## 9. Discussion: changes to the current Section 7

**7.1, first paragraph: replace the last two sentences with:**
Here the calibrated gate saves a third of retrieval calls with the 1.5B answer model. With a 7B answer
model, the threshold must be refitted or combined with the answer model's abstention; the combined gate
saves 28% of retrieval calls on new questions (Section 8).

**7.1, add a paragraph at the end:**
**A gate's operating point belongs to its answer model.** The same score, prompt and judge gave a
non-inferior gate with the 1.5B answer model and an inferior one with the 7B model, because a stronger
answer model gains more from each decomposition. Thresholds should be fitted for the pipeline they serve.
The answer model's own abstention offers an operating point that adapts by itself: a model that knows when
its evidence is missing tells the gate when to decompose, at no extra judge cost.

**7.1, third paragraph ("Decomposition pays off only when retrieval is the bottleneck"): replace the last
sentence with:**
With a 7B answer model, decomposition gains on 2WikiMultiHopQA as well (Section 7.2), which confirms that
the 1.5B answer model, not the dataset, limited the gain.

## Limitations: changes

- **Small models**: replace with: "The main study uses a 1.5B answer model. Sections 7 and 8 repeat it
  with a 4-bit 7B model; larger and unquantised models were not tested."
- **Design order**: append: "The 7B-specific gates of Section 7.4 were likewise designed on evaluation
  questions; they were then confirmed on 1,000 new questions under a pre-registration (Section 8)."
- **Cost of the gate**: replace the last sentence with: "Counted in floating-point operations, the
  calibrated gate is more expensive than always decomposing in the 1.5B pipeline: scoring the initial
  evidence with the 7B judge accounts for 83% of its compute, about 20 TFLOPs per question against 5.6 for
  Always-decompose + initial. Its saving is in retrieval and answer-model calls and in sequential steps,
  not in total compute. When the judge and the answer model are the same model, as in Section 8, the
  abstention gate removes the judge call entirely."
- **Variation not covered**: replace the last sentence with: "Intervals in Sections 5–7 are not corrected
  for multiple comparisons; the secondary tests in Section 8 are Holm-corrected."
- **Dataset-level power**: add: "The confirmation was powered for the pooled test. At 500 questions per
  dataset, the HotpotQA result is not non-inferior on its own (Section 8.3)."

## 10. Conclusion: replace the first paragraph with

An evidence-sufficiency check after the first retrieval can decide when to decompose a multi-hop question,
provided its decision is calibrated for the answer model it serves. With a 1.5B answer model, a 7B judge's
log-probability score with a threshold fitted on 200 training questions matches always decomposing with
36% fewer retrieval calls. With a 7B answer model, that threshold is too permissive, and decomposition
helps on both datasets. Adding the answer model's own "Insufficient evidence" reply as a second trigger
restores the result: on 1,000 new questions, under a pre-registered test, the combined gate is
non-inferior to always decomposing at a 2-point margin and saves 28% of retrieval calls.

**Add to the practical lessons:** Refit the gate when the answer model changes, and use the answer model's
abstention as a free signal of missing evidence.

**Future work: replace "pair it with a stronger answer model;" with:** "test whether abstention-based gating
holds for larger answer models and on HotpotQA with more questions;"
