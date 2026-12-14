# Evidence-Adaptive Retrieval for Multi-Hop Question Answering

Code and results for the paper **"Evidence-Adaptive Retrieval for Multi-Hop Question Answering: Calibrated and Abstention-Based Gating for Adaptive Query Decomposition."**

Decomposing a multi-hop question into sub-questions improves retrieval, but doing it for every question multiplies retrieval and generation calls. This project tests whether an **evidence-sufficiency gate**, placed after a single initial retrieval, can trigger decomposition only when the retrieved evidence is incomplete.

Everything runs on a single Tesla T4 GPU with small 4-bit open models: Qwen2.5-1.5B-Instruct answers, and Qwen2.5-7B-Instruct judges sufficiency.

---

## Research question

> Can an evidence-sufficiency check placed after the first retrieval trigger decomposition *only when needed*, matching the accuracy of always decomposing while using fewer retrieval calls?

The question is the same as in the preliminary study (Sections 1–8 of the notebook). What changed is the scale (1,000 questions over two datasets instead of 100 from one), the addition of a calibrated gate, and the answer: the preliminary study's LLM gate matched the accuracy but saved no calls, while the calibrated gate saves about a third of them.

---

## Main result

On 1,000 questions (500 HotpotQA, 500 2WikiMultiHopQA), a **calibrated sufficiency gate** matches the accuracy of always decomposing while using **36% fewer retrieval calls** (2.35 vs 3.67 per question). Its accuracy is indistinguishable from an oracle gate that knows whether the gold evidence was retrieved.

The calibrated gate uses the 7B judge's log-probability margin, `s = log P(SUFFICIENT) − log P(INSUFFICIENT)`, and decomposes when `s < τ`. The threshold `τ` is fitted on 200 training questions per dataset by balanced accuracy. Asking the same judge for a generated SUFFICIENT/INSUFFICIENT verdict over-decomposes and saves only 18.5% of calls.

| System | HotpotQA EM | 2Wiki EM | Pooled EM | Pooled F1 | Retrieval calls | Decomposed |
|---|---|---|---|---|---|---|
| Standard RAG | 0.278 | 0.230 | 0.254 | 0.350 | 1.00 | 0% |
| Always-decompose | 0.314 | 0.222 | 0.268 | 0.372 | 2.67 | 100% |
| Always-decompose + initial | 0.320 | 0.220 | 0.270 | 0.378 | 3.67 | 100% |
| Similarity-adaptive | 0.284 | 0.230 | 0.257 | 0.354 | 1.40 | 14% |
| Qwen-adaptive (generated verdict) | 0.316 | 0.226 | 0.271 | 0.379 | 2.99 | 75% |
| **Qwen-score-adaptive (calibrated)** | **0.326** | **0.234** | **0.280** | 0.385 | **2.35** | 51% |
| *Oracle-adaptive (reference)* | *0.326* | *0.230* | *0.278* | *0.388* | *2.51* | *57%* |

Key findings (paired stratified bootstrap, 20,000 resamples, 95% CIs):

1. **Calibrated gate vs always decomposing:** +1.0 EM points [−0.4, +2.4], i.e. no loss of accuracy, while saving 1.32 retrieval calls per question.
2. **Calibrated gate vs Standard RAG:** +2.6 EM points [+1.4, +3.9], the largest gain of any system. All significant gains come from HotpotQA.
3. **Gate accuracy:** calibration raises the judge's specificity from 0.51 to 0.74 (HotpotQA) and from 0.35 to 0.67 (2Wiki). The similarity gate carries no useful signal.
4. **Robustness:** the result holds under a lenient answer-containment metric, when the threshold is transferred between datasets, and in all 300 threshold resamples (EM always within 1 point of always decomposing, with savings of 16–52%).
5. **Error analysis:** decomposition turns retrieval errors into reading errors. 379 of the calibrated gate's 720 errors occur with every gold paragraph in context, so the 1.5B answer model is now the bottleneck.

Both LLM gates make one 7B judge call per question, which the other systems do not. Counted in floating-point operations, that call costs more than the decompositions it avoids: the calibrated gate needs about 20 TFLOPs per question against 5.6 for always decomposing (`rag_scaled_results/compute_cost.csv`). Its saving is in retrieval and answer-model calls, not in compute.

---

## Follow-up: a 7B answer model and a pre-registered confirmation

**7B answer model (`RAG_7B_Answer_Study.ipynb`, `results_7b_answer/`).** Replacing the 1.5B answer model with Qwen2.5-7B-Instruct on the same 1,000 questions raises EM on questions with complete evidence from 0.336 to 0.563, and decomposition now helps on both datasets (+8.6 EM points on HotpotQA, +6.4 on 2Wiki). The threshold fitted for the 1.5B pipeline no longer matches always decomposing (−2.1 points [−3.7, −0.5]). The 7B model answers "Insufficient evidence" far more often (27% of HotpotQA and 47% of 2Wiki questions), which suggested using that abstention as a gate (`analysis/gate_7b_posthoc.py`).

**Pre-registered confirmation (`RAG_Gate_Confirmation.ipynb`, `results_gate_confirmation/`).** The post hoc gates were tested on 1,000 new questions (positions 501–1,000 of the same shuffles) with the full 7B pipeline, under a pre-registration written before any model ran. Non-inferiority margin: 2 EM points, pooled.

| System | Pooled EM | Retrieval calls | Compute vs always decomposing | Pre-registered outcome |
|---|---|---|---|---|
| Always-decompose + initial | 0.368 | 2.95 | 1.00× (21.1 TFLOPs) | baseline |
| **Abstention** (decompose when the answer abstains) | 0.364 | **1.76** | **0.70×** | H3 supported |
| Calibrated OR abstention | 0.363 | 2.12 | 1.53× | H1 (primary) supported |
| Calibrated, 7B-refit τ | 0.355 | 2.29 | 1.57× | H2 not supported |
| Calibrated, 1.5B τ | 0.339 | 1.89 | 1.42× | H4 supported (not non-inferior, as predicted) |

The abstention gate is the practical result: as accurate as always decomposing, with 40% fewer retrieval calls, 30% less compute and no judge. The combined gate saves calls but not compute. On HotpotQA alone, no gate is non-inferior; the pooled test is the one that was pre-registered. Compute is computed by `analysis/cost_confirmation.py`.

---

## Pipeline

```
Question ──► Initial retrieval (MiniLM-L6-v2, top-3 of the question's ~10 paragraphs)
                │
                ▼
        Sufficiency gate ── none / similarity threshold / 7B generated verdict /
                │            7B calibrated score / oracle (gold labels)
     sufficient │ insufficient
                │       └──► Decompose (Qwen-1.5B, capped at 6 sub-questions)
                │            └──► For each sub-question:
                │                   rewrite into a standalone query from the evidence so far
                │                   retrieve top-3 and merge
                ▼
        Answer generation (Qwen2.5-1.5B, extractive prompt, greedy decoding)
                │
                ▼
        Evaluation: EM, token F1, answer containment, evidence recall, retrieval calls
```

All systems are composed exactly from shared, cached components (one initial retrieval, one decomposition chain and one answer per branch per question), so they differ only in the gate's decision.

---

## Repository contents

| Path | Description |
|---|---|
| `Evidence_Adaptive_Retrieval_Paper.docx` | **The paper.** |
| `RAG_Research_Project_V2.ipynb` | **The notebook for the paper.** Sections 1–8 hold the preliminary 100-question study; Section 9 holds the scaled study reported in the paper; Section 10 summarises the conclusions; Section 11 exports the results. |
| `rag_scaled_results/` | Everything the scaled study produced: the cached model outputs (`cache_*.jsonl`), the per-question components and question ids, the fitted thresholds, the summary and per-question tables, the paired bootstrap comparisons, gate accuracy, robustness checks (`robustness_*.csv`), the error analysis (`error_analysis_*.csv`) and the figures. |
| `RAG_7B_Answer_Study.ipynb` | The 7B answer-model study: setting A (7B reader on the 1.5B evidence) and setting B (full 7B pipeline), with the thresholds frozen. Results in `results_7b_answer/`. |
| `RAG_Gate_Confirmation.ipynb` | The pre-registered confirmation on 1,000 new questions, saved with the outputs of the run. Results, the pre-registration and Figure 3 in `results_gate_confirmation/`. |
| `analysis/cost_equiv.py` | Token counts, FLOPs per system and equivalence / non-inferiority tests for the scaled study (CPU only). |
| `analysis/gate_7b_posthoc.py` | The post hoc abstention gates and the 7B-refit threshold, from the 7B study. |
| `analysis/cost_common.py` | Shared by both cost scripts: the prompts (verbatim from the notebook), the tokenizers and the FLOPs accounting. |
| `analysis/cost_confirmation.py` | FLOPs and estimated time per system for the confirmation run (CPU only). |
| `analysis/plot_confirmation.py` | Draws Figure 3 from `results_gate_confirmation/summary.csv`. |
| `RAG_Research_Project.ipynb`, `RAG_Oracle_Analysis.ipynb` | The original notebooks of the preliminary study, kept for reference. |
| `RAG_Research_Paper1_2.docx` | The earlier write-up of the preliminary study (100 HotpotQA questions). |

Key parts of Section 9:

| Section | Content |
|---|---|
| 9.1–9.4 | Configuration, data loading (HotpotQA distractor and 2WikiMultiHopQA, seed 42), cached components for every question |
| 9.5–9.8 | System composition, gate calibration, the calibrated score gate, results and paired bootstrap |
| 9.10 | Consistency check against the preliminary study |
| 9.11 | Reload of all cached outputs, so every analysis can be rerun without a GPU |
| 9.12 | Robustness: question subsets, answer containment, threshold variants and resampling, question types |
| 9.14 | Error analysis: errors by evidence completeness, fixes and breaks, gate selection, case studies |

---

## Reproducing the results

The notebook was developed in **Google Colab on a Tesla T4 (16 GB)**. Both Qwen models fit in memory at once when loaded in 4-bit.

**Full run (GPU):** open the notebook in Colab with a GPU runtime and run Section 9 from the top. Generating the components takes about 45 minutes per dataset. Every model output is checkpointed to JSON-lines files keyed by question id, so a run resumes after a disconnection.

**Analysis only (no GPU):** with the cached outputs in place, run 9.1 → 9.2 → 9.11 → 9.5 → 9.6 → the second code cell of 9.8 → 9.12 → 9.14. The cache is the `rag_scaled_results/` folder in this repository. The notebook reads it from `MyDrive/rag_scaled_results/` on Google Drive, so upload the folder there, or point `OUT_DIR` in 9.1 to wherever you put it.

Dependencies (versions known to work together):

```bash
pip install -q sentence-transformers faiss-cpu bitsandbytes accelerate evaluate \
    pandas matplotlib seaborn scikit-learn tqdm
pip install -q --force-reinstall "transformers>=4.45.0,<4.46.0" \
    "huggingface-hub>=0.25.0,<0.26.0" "datasets>=3.0.0,<4.0.0"
```

Restart the runtime after the forced reinstall.

**Analysis scripts (CPU only, from the repository root):** these read the committed results folders and need `pandas`, `numpy`, `matplotlib`, `transformers`, `sentence-transformers` and `datasets`. The cost scripts download the Qwen2.5 tokenizers, the MiniLM embedder and the two validation sets from the Hugging Face Hub on first run.

```bash
python analysis/cost_equiv.py            # scaled study: rag_scaled_results/compute_cost.csv, equivalence_tests.csv
python analysis/gate_7b_posthoc.py       # 7B study: results_7b_answer/posthoc_*.csv, tau_7b_dev.json
python analysis/cost_confirmation.py     # confirmation: results_gate_confirmation/compute_cost.csv
python analysis/plot_confirmation.py results_gate_confirmation/summary.csv \
    results_gate_confirmation/figure3_accuracy_vs_cost.png
```

---

## Evaluation details

- **Exact Match / token F1:** SQuAD-style normalisation (lowercase, strip punctuation and articles, collapse whitespace), maximum over gold aliases.
- **Answer containment:** a lenient check that the normalised gold answer appears in the prediction, used as a robustness check.
- **Evidence recall:** paragraph level against the gold supporting paragraphs. *Complete evidence* means every gold paragraph is in the final context.
- **Cost:** retrieval calls per question (1 for accept, 1 + k for decompose, k for Always-decompose), plus one 7B judge call for the LLM gates. Compute is estimated as 2 × non-embedding parameters per token plus attention, from exact token counts of every prompt and output.
- **Gate accuracy:** sensitivity, specificity and balanced accuracy against the incomplete-evidence label, with decompose as the positive class.
- **Significance:** paired percentile bootstrap, 20,000 resamples, stratified by dataset for pooled results. Intervals are not adjusted for multiple comparisons, except the secondary tests of the confirmation, which are Holm-adjusted.

## Limitations

- **Small models:** a 1.5B answer model and a 4-bit 7B judge; the follow-up uses a 4-bit 7B answer model. Larger and unquantised models were not tested.
- **Distractor setting:** each question is answered from about ten candidate paragraphs, not an open corpus, so retrieval calls are cheap.
- **Cost of the judge:** gates that consult the 7B judge use more compute than always decomposing, in both pipelines. Only the abstention gate saves compute and time.
- **Proxy label:** gates are fitted and scored against "the initial retrieval missed a gold paragraph", which is not the same as "the answer will be wrong".
- **Design order:** the calibrated gate was introduced after the generated verdict was seen to over-decompose, and the abstention gates after the 7B study; the latter were then tested under a pre-registration, and two of three were confirmed.
- **Abstention signal:** it needs an answer model that abstains when evidence is missing; with the 1.5B model the abstention gate was not non-inferior.
- **MuSiQue** is not yet included.

## Preliminary study

Sections 1–8 of the notebook contain the earlier evaluation on 100 HotpotQA questions with four systems and a 30-question calibration set. It found that decomposition helped and that an LLM judge matched always decomposing but saved no retrieval calls. The scaled study shows that the first 100 questions are unusually favourable to decomposition (+9 to +14 EM points, against +1.5 to +3 on the next 400) and that a calibrated gate does save calls.

## Acknowledgements

- **HotpotQA:** Yang et al., EMNLP 2018. **2WikiMultiHopQA:** Ho et al., COLING 2020.
- **Qwen2.5:** Qwen Team, Alibaba Cloud.
- **Sentence-Transformers** and **FAISS** for retrieval.

## License

The code is released under the [MIT License](LICENSE).
