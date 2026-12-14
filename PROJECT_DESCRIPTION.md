# Project Description

## Evidence-Adaptive Retrieval for Multi-Hop Question Answering: Calibrated Sufficiency Gating for Adaptive Query Decomposition in RAG Systems

### Overview

Retrieval-augmented generation (RAG) systems often fail on **multi-hop questions**, where the answer depends on linking facts from more than one document. For example, "What nationality was Oliver Reed's character in *Royal Flash*?" first needs the character (Otto von Bismarck) and then that character's nationality (Prussian). A single retrieval step on the original question rarely finds both pieces of evidence.

**Question decomposition** is a common fix. It splits the question into sub-questions and retrieves evidence for each one in turn. Doing this for every question is expensive, though, because many questions can already be answered from the first retrieval. This project asks whether a RAG system can **judge whether its first retrieval is sufficient, and decompose only when it is not**.

### Research question

Can an evidence-sufficiency check placed after the first retrieval trigger decomposition only when needed, matching the accuracy of always decomposing while using fewer retrieval calls?

The project ran in two stages with the same question:

1. **Preliminary study:** 100 HotpotQA questions, four systems and a gold-label oracle. An LLM judge matched the accuracy of always decomposing but saved no retrieval calls, and a similarity gate barely triggered.
2. **Scaled study (reported in the paper):** 1,000 questions over two datasets, six systems plus an oracle, and a new **calibrated** gate. This stage answers the question: yes, with calibration.
3. **7B answer model:** the same questions with Qwen2.5-7B-Instruct as the answer model. Decomposition helps on both datasets, but the threshold fitted for the 1.5B pipeline no longer works; the 7B model's own "Insufficient evidence" replies turn out to be a gate signal.
4. **Pre-registered confirmation:** the abstention-based gates tested on 1,000 new questions. Decomposing only when the answer model abstains matches always decomposing with 40% fewer retrieval calls and 30% less compute.

### Objectives

1. Measure how much question decomposition improves multi-hop QA over single-step RAG, on more than one dataset.
2. Compare three **evidence-sufficiency gates** for deciding when to decompose:
   - a similarity gate, with its threshold calibrated on training questions;
   - a generated verdict, where Qwen2.5-7B-Instruct writes `SUFFICIENT` or `INSUFFICIENT`;
   - a calibrated score from the same judge: the log-probability margin between the two labels, with a threshold fitted on training questions.
3. Find out whether an adaptive system can match always-decompose accuracy with fewer retrieval calls, and compare it with an oracle gate that knows whether the gold evidence was retrieved.
4. Test how robust the result is, and analyse where the remaining errors come from.

### Methodology

- **Datasets:** HotpotQA (distractor setting) and 2WikiMultiHopQA, 500 validation questions each for evaluation and 200 training questions each for calibration, sampled with seed 42. Each question comes with about ten candidate paragraphs.
- **Retrieval:** dense retrieval of the top-3 paragraphs with all-MiniLM-L6-v2 embeddings.
- **Generation:** Qwen2.5-1.5B-Instruct (4-bit) answers, decomposes questions (at most six sub-questions) and rewrites each follow-up into a standalone query from the evidence so far.
- **Systems compared:** Standard RAG, Always-decompose, Always-decompose + initial, Similarity-adaptive, Qwen-adaptive (generated verdict), Qwen-score-adaptive (calibrated), and an Oracle-adaptive reference. All systems are composed exactly from shared, cached components, so they differ only in the gate's decision.
- **Evaluation:**
  - Exact Match and token F1, plus a lenient answer-containment metric.
  - Paragraph-level evidence recall against the gold supporting paragraphs.
  - Cost: retrieval calls per question, plus one 7B judge call for the LLM gates.
  - Gate accuracy: sensitivity, specificity and balanced accuracy against the incomplete-evidence label.
  - Paired bootstrap 95% confidence intervals, 20,000 resamples, stratified by dataset.
  - Robustness: question subsets, the lenient metric, threshold variants, 300 threshold resamples and cross-dataset transfer.
  - Error analysis: errors by evidence completeness, fixes and breaks relative to Standard RAG, and case studies.

### Key Results (1,000 questions)

| System | HotpotQA EM | 2Wiki EM | Pooled EM | Retrieval calls |
|---|---|---|---|---|
| Standard RAG | 0.278 | 0.230 | 0.254 | 1.00 |
| Always-decompose + initial | 0.320 | 0.220 | 0.270 | 3.67 |
| Similarity-adaptive | 0.284 | 0.230 | 0.257 | 1.40 |
| Qwen-adaptive (generated verdict) | 0.316 | 0.226 | 0.271 | 2.99 |
| **Qwen-score-adaptive (calibrated)** | **0.326** | **0.234** | **0.280** | **2.35** |
| Oracle-adaptive (reference) | 0.326 | 0.230 | 0.278 | 2.51 |

- **The calibrated gate matches always decomposing with 36% fewer retrieval calls** (+1.0 EM points [−0.4, +2.4]; 2.35 vs 3.67 calls), and its accuracy is indistinguishable from the oracle's.
- **It has the largest gain over Standard RAG:** +2.6 EM points [+1.4, +3.9]. The generated verdict's gain is smaller and only just significant (+1.7 [+0.1, +3.3]); always decomposing is not significant. All significant gains come from HotpotQA.
- **The generated verdict over-decomposes.** Its specificity is 0.35–0.51 and it saves only 18.5% of calls. Fitting a threshold on the judge's score, not the score alone, is what saves cost.
- **The similarity gate carries no useful signal.**
- **The result is robust:** it holds under the lenient metric, transfers between datasets, and holds in all 300 threshold resamples, with savings of 16–52%.
- **The answer model is now the bottleneck.** Decomposition turns retrieval errors into reading errors: 379 of the calibrated gate's 720 errors occur with every gold paragraph in context.
- **Small evaluations overstate effects.** The preliminary 100 questions gave +9 to +14 EM points for decomposition; the next 400 give +1.5 to +3.
- **The judge's savings are in calls, not compute.** Scoring with the 7B judge costs more than the decompositions it avoids (about 20 against 5.6 TFLOPs per question).

### Follow-up results (7B answer model, 1,000 new questions, pre-registered)

- **The abstention gate** (decompose only when the answer model replies "Insufficient evidence") is non-inferior to always decomposing at a 2-point margin (−0.4 EM points), with 40% fewer retrieval calls, 30% less compute and no judge.
- **Calibrated OR abstention**, the primary hypothesis, is also non-inferior and saves 28% of retrieval calls, but costs 1.53× the compute of always decomposing.
- **A threshold refitted for the 7B pipeline did not replicate**, and the 1.5B threshold was not non-inferior, as predicted.
- **The pooled result does not hold for HotpotQA alone.**

### Contributions

- A scaled, two-dataset evaluation of adaptive question decomposition that runs on a single Tesla T4 GPU with 4-bit open models.
- A calibrated sufficiency gate: an LLM judge's verdict treated as a score with a threshold fitted on held-out questions, with no new prompts, training or models.
- Gate-level evaluation against the incomplete-evidence label, an oracle comparison, robustness checks and an error analysis.
- Exact composition of all systems from shared cached components, so every analysis can be rerun without a GPU.

### Limitations and Future Work

The models are small and 4-bit (1.5B and 7B), and each question is answered from about ten candidate paragraphs rather than an open corpus. Promising next steps are:

- testing the gate on MuSiQue and in open-domain retrieval;
- testing abstention-based gating with larger answer models, and on HotpotQA with more questions;
- decomposing only the missing hop the judge identifies;
- measuring latency directly, and trying smaller or cached judges so that judge-based gates save compute as well as calls.

### Tools and Technologies

Python · PyTorch · Hugging Face Transformers, Datasets and bitsandbytes · Sentence-Transformers · pandas · NumPy · scikit-learn · Google Colab (Tesla T4)
