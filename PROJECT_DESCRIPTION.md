# Project Description

## Evidence-Adaptive Question Decomposition for Multi-Hop Retrieval-Augmented Generation

### Overview

Retrieval-augmented generation (RAG) systems often fail on **multi-hop questions**, where the answer depends on linking facts from more than one document. For example, "What nationality was Oliver Reed's character in *Royal Flash*?" first needs the character (Otto von Bismarck) and then that character's nationality (Prussian). A single retrieval step on the original question rarely finds both pieces of evidence.

**Question decomposition** is a common fix. It splits the question into sub-questions and retrieves evidence for each one in turn. Doing this for every question is expensive, though, because many questions can already be answered from the first retrieval. This project asks whether a RAG system can **judge whether its first retrieval is sufficient, and decompose only when it is not**.

### Objectives

1. Measure how much question decomposition improves multi-hop QA over standard single-pass RAG.
2. Design and compare two **evidence-sufficiency gates** for deciding when to decompose:
   - a lightweight gate based on retrieval similarity scores, with its threshold calibrated on held-out data;
   - an LLM judge (Qwen2.5-7B-Instruct) that reads the retrieved evidence and returns a structured `SUFFICIENT`/`INSUFFICIENT` decision with reasons.
3. Find out whether an adaptive system can match always-decompose accuracy with fewer retrieval calls, and compare it with a gold-label oracle that represents a perfect gate.

### Methodology

- **Dataset:** HotpotQA, distractor setting. Each question comes with 10 Wikipedia paragraphs (2 gold, 8 distractors). 30 training questions are used for calibration and 100 validation questions for evaluation, all sampled with a fixed seed.
- **Retrieval:** dense retrieval of the top-3 paragraphs using MiniLM-L6-v2 embeddings and a FAISS inner-product index.
- **Generation:** Qwen2.5-1.5B-Instruct, quantised to 4-bit, answers from the retrieved context, decomposes questions with few-shot prompting, and rewrites follow-up sub-questions into standalone queries. For example, "What was the nationality of *that character*?" becomes "What nationality was *Otto von Bismarck*?", using only the evidence already retrieved.
- **Systems compared:** Standard RAG, Always-decompose RAG, Similarity-adaptive RAG, Qwen-adaptive RAG, and a Gold-evidence oracle.
- **Evaluation:**
  - Exact Match and token F1 for answers.
  - Paragraph-level evidence recall and precision against HotpotQA's supporting facts.
  - Retrieval calls per question as the cost measure.
  - Paired bootstrap 95% confidence intervals, 20,000 resamples.
  - A manual answerability audit of the calibration set to score each gate's decisions directly.
  - Question-level error analysis that separates retrieval failures from answer-generation failures.

### Key Results

| System | EM | F1 | Evidence recall | Retrieval calls |
|---|---|---|---|---|
| Standard RAG | 0.22 | 0.35 | 0.69 | 1.00 |
| Always-decompose RAG | 0.40 | 0.50 | 0.83 | 2.87 |
| Similarity-adaptive RAG | 0.27 | 0.39 | 0.69 | 1.17 |
| Qwen-adaptive RAG | 0.38 | 0.51 | 0.84 | 3.05 |
| Gold-evidence oracle | 0.37 | 0.48 | 0.85 | 2.01 |

- **Decomposition gives a large, statistically significant gain:** +18 EM points over Standard RAG, 95% CI [+9, +27].
- **Retrieval similarity cannot tell whether evidence is sufficient.** Its ROC AUC was about 0.6, close to chance, and the similarity-adaptive system did not significantly beat Standard RAG.
- **The LLM judge keeps the accuracy of decomposition** and is statistically indistinguishable from both Always-decompose and the oracle. It is also far more reliable than the similarity gate (balanced accuracy 0.69 vs 0.56, precision 0.92). However, it is too cautious: it flagged 73% of questions as insufficient, so it did **not** save any retrieval calls.
- **The oracle shows what a well-calibrated gate could achieve:** the same accuracy with about **30% fewer retrieval calls**.
- **Retrieval is no longer the main source of error.** More than half of the remaining wrong answers already had all the gold evidence in context. The answer-generation step is now the limiting factor.

### Contributions

- A complete, reproducible multi-hop RAG pipeline that runs on a single consumer-grade GPU (Tesla T4) using 4-bit quantised open-weight models.
- An evidence-grounded query-rewriting step that resolves references such as "that character" in sub-questions before each retrieval.
- An empirical comparison of similarity-based and LLM-based sufficiency gates, including direct evaluation against manually labelled answerability.
- An oracle analysis that measures how much retrieval cost adaptive decomposition could save.
- Statistical testing and error analysis that separate retrieval failures from generation failures.

### Limitations and Future Work

The study uses a modest sample (100 evaluation questions) and a closed, per-question retrieval pool, so the absolute numbers should be read as indicative. Promising next steps are:

- calibrating the LLM judge's confidence so it stops on more answerable questions;
- counting LLM inference calls and latency alongside retrieval calls;
- scaling to the full HotpotQA validation set and to open-corpus retrieval;
- using a stronger answer generator to recover the errors made despite complete evidence.

### Tools and Technologies

Python · PyTorch · Hugging Face Transformers, Datasets and bitsandbytes · Sentence-Transformers · FAISS · pandas · NumPy · scikit-learn · Google Colab (Tesla T4)
