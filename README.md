# Evidence-Adaptive Question Decomposition for Multi-Hop RAG

A research project that tests whether a retrieval-augmented generation (RAG) system can **decide for itself when a multi-hop question needs to be decomposed**. If it can, it should keep the accuracy gains of question decomposition without paying the extra retrieval cost on every question.

Experiments run on **HotpotQA (distractor setting)** with small, 4-bit-quantised open models (Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct) on a single Tesla T4 GPU.

---

## Research question

> Can an evidence-sufficiency check placed after the first retrieval step trigger question decomposition *only when needed*, matching the accuracy of always decomposing while using fewer retrieval calls?

Four systems are compared on the same 100 questions, plus a gold-label oracle as an upper bound:

| System | What it does |
|---|---|
| **Standard RAG** | Retrieve the top-3 paragraphs for the original question once, then answer. |
| **Always-decompose RAG** | Split every question into sub-questions, rewrite each follow-up into a standalone query using earlier evidence, retrieve for each one, merge the evidence, then answer. |
| **Similarity-adaptive RAG** | Retrieve once. Decompose only if the lowest retrieval similarity score falls below a threshold set on calibration data. |
| **Qwen-adaptive RAG** | Retrieve once, then ask Qwen2.5-7B to judge (as JSON) whether the evidence is `SUFFICIENT` or `INSUFFICIENT`. Decompose only when it says insufficient. |
| **Gold-evidence oracle** *(analysis only)* | Uses Standard RAG's answer when the first retrieval already found every gold supporting paragraph, and Always-decompose's answer otherwise. This is the best a perfect gate could do. |

---

## Pipeline

```
Question ──► Dense retrieval (MiniLM-L6-v2 + FAISS, top-3 over the 10 HotpotQA paragraphs)
                │
                ▼
        Sufficiency gate ── none / similarity threshold / Qwen-7B judge
                │
     sufficient │ insufficient
                │       └──► Decompose (Qwen-1.5B, few-shot)
                │            └──► For each sub-question:
                │                   rewrite into a standalone query using the evidence so far
                │                   retrieve top-3 and merge (de-duplicated by title)
                ▼
        Answer generation (Qwen2.5-1.5B, extractive prompt, greedy decoding)
                │
                ▼
        Evaluation: EM, token F1, evidence recall/precision, retrieval calls
```

**Components**

- **Retriever:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, normalised) with a FAISS `IndexFlatIP` index.
- **Generator, decomposer and query rewriter:** `Qwen/Qwen2.5-1.5B-Instruct`, NF4 4-bit with double quantisation.
- **Sufficiency judge:** `Qwen/Qwen2.5-7B-Instruct`, NF4 4-bit, replying in JSON (`decision`, `reason`, `established_facts`, `missing_information`, `answer`).
- **Data:** `hotpotqa/hotpot_qa`, `distractor` config. 30 shuffled training examples are used for calibration and 100 shuffled validation examples for evaluation (`seed=42`).

---

## Results (100 HotpotQA validation questions)

| System | EM | F1 | Evidence recall | Evidence precision | Complete evidence | Mean retrieval calls | Decomposition rate |
|---|---|---|---|---|---|---|---|
| Standard RAG | 0.22 | 0.350 | 0.685 | 0.460 | 44/100 | 1.00 | 0% |
| Always-decompose RAG | **0.40** | 0.502 | 0.830 | 0.383 | 70/100 | 2.87 | 100% |
| Similarity-adaptive RAG | 0.27 | 0.395 | 0.685 | 0.449 | 44/100 | 1.17 | 6% |
| Qwen-adaptive RAG | 0.38 | **0.506** | 0.840 | 0.427 | 70/100 | 3.05 | 73% |
| *Gold-evidence oracle* | *0.37* | *0.477* | *0.845* | *0.480* | — | *2.01* | *56%* |

**Paired bootstrap, 20,000 resamples, 95% CIs (differences in percentage points):**

| Comparison | ΔEM [95% CI] | ΔF1 [95% CI] |
|---|---|---|
| Always vs Standard | +18.0 [+9.0, +27.0] | +15.2 [+6.8, +24.0] |
| Qwen-adaptive vs Standard | +16.0 [+8.0, +25.0] | +15.7 [+7.6, +24.0] |
| Similarity-adaptive vs Standard | +5.0 [−2.0, +12.0] | +4.5 [−1.7, +11.1] |
| Qwen-adaptive vs Always | −2.0 [−8.0, +4.0] | +0.5 [−6.0, +6.7] |
| Qwen-adaptive vs Similarity | +11.0 [+5.0, +18.0] | +11.1 [+5.2, +17.8] |
| Qwen-adaptive vs Oracle | −1.0 [−8.0, +6.0] | −2.9 [−10.4, +4.3] |

### Key findings

1. **Decomposition helps on multi-hop questions.** Always decomposing raises EM by 18 points and evidence recall from 0.685 to 0.830. The confidence interval for this gain does not include zero.
2. **Retrieval similarity is a poor sufficiency signal.** On the calibration set, every similarity statistic (min, max, mean, std, gap) separated "evidence complete" from "evidence incomplete" at roughly chance level (ROC AUC 0.43–0.60). The calibrated threshold triggered decomposition on only 6% of questions, and the EM gain over Standard RAG was not significant.
3. **The Qwen-7B judge keeps the accuracy but saves no retrieval calls.** Its EM and F1 are statistically indistinguishable from Always-decompose and from the oracle. However, it marked 73% of questions as insufficient, and the initial retrieval adds one call, so it averaged 3.05 calls against 2.87 for always decomposing. It was very precise but cautious: against 30 manually labelled calibration examples it scored precision 0.92, recall 0.50 and balanced accuracy 0.69, while the similarity gate scored 0.56 balanced accuracy.
4. **There is room for an efficient gate.** The oracle reaches Always-decompose accuracy (no significant difference) with **2.01 calls on average, about 30% fewer**. A better-calibrated judge could realise most of that saving.
5. **The answer generator is now the main bottleneck.** For Always-decompose and Qwen-adaptive, more than half of the wrong answers (36/60 and 35/62) had *every* gold paragraph in context. Some of these are formatting misses that strict EM penalises (for example "Oldham County, Kentucky" vs "Oldham County"). Others are reasoning errors made by the 1.5B model.

---

## Repository contents

| File | Description |
|---|---|
| `RAG_Research_Project.ipynb` | Main notebook: environment setup, data loading, retriever, generator, decomposition and query rewriting, all four systems, threshold calibration, the rule-based and Qwen-7B sufficiency judges, manual answerability audit, four-system comparison, paired bootstrap, and question-level error analysis. |
| `RAG_Oracle_Analysis.ipynb` | Follow-up analysis that loads the saved result CSVs, builds the gold-evidence oracle and runs the five-system paired bootstrap. |

The main notebook writes its outputs to `results/`:

```
results/
├── baseline_retrieval.csv
├── standard_rag_results.csv
├── always_decompose_results.csv
├── evidence_adaptive_results.csv           # similarity-adaptive
├── qwen_adaptive_results.csv / .json
├── paired_bootstrap_comparison.csv
├── question_level_error_analysis.csv
├── retrieval_generation_error_summary.csv
└── qwen_always_disagreements.csv
```

---

## Running the notebooks

The notebooks were developed in **Google Colab on a Tesla T4 (16 GB)**. Both Qwen models fit in memory at the same time when loaded in 4-bit.

1. Open `RAG_Research_Project.ipynb` in Colab and choose a GPU runtime.
2. Install the dependencies. These versions are known to work together:

   ```bash
   pip install -q sentence-transformers faiss-cpu bitsandbytes accelerate evaluate \
       pandas matplotlib seaborn scikit-learn tqdm
   pip install -q --force-reinstall "transformers>=4.45.0,<4.46.0" \
       "huggingface-hub>=0.25.0,<0.26.0" "datasets>=3.0.0,<4.0.0"
   ```

   Restart the runtime after the forced reinstall. Newer `datasets` releases have dropped `trust_remote_code`. If loading fails, remove that argument or clear `~/.cache/huggingface/datasets`.
3. Run the notebook from top to bottom. During development some functions (`generate_answer`, `decompose_question`, `contextualize_subquestion`, `always_decompose_rag`, `qwen_adaptive_rag`) were redefined as the prompts improved. **The last definition of each one is the version used for the reported results.**
4. To reproduce the oracle analysis, put the result CSVs in the working directory (or change the `/content/...` paths) and run `RAG_Oracle_Analysis.ipynb`.

Approximate runtime on a T4: under a minute for Standard RAG, tens of minutes for Always-decompose, and the longest for Qwen-adaptive, because the 7B judge runs once per question.

---

## Evaluation details

- **Exact Match / token F1:** SQuAD-style normalisation (lowercase, strip punctuation and articles, collapse whitespace).
- **Evidence recall / precision:** measured at paragraph-title level against HotpotQA `supporting_facts`. *Complete evidence* means every gold title was retrieved.
- **Retrieval calls:** the number of FAISS searches per question. Calls to the decomposer, query rewriter and judge are LLM calls and are not counted here.
- **Significance:** paired percentile bootstrap over questions, 20,000 resamples, `seed=42`.
- **Manual audit:** the 30 calibration questions were hand-labelled for answerability from the top-3 retrieved paragraphs. These labels are used to score the sufficiency gates directly.

## Limitations

- **Small sample:** 100 evaluation questions and 30 calibration questions, with one seed. The confidence intervals are wide.
- **Closed retrieval pool:** retrieval searches the 10 paragraphs (2 gold + 8 distractors) attached to each question, not an open Wikipedia corpus, so absolute recall is higher than it would be in open-domain use.
- **Small models:** answers come from a 1.5B model. A stronger generator would probably change the error profile.
- **Strict EM:** EM penalises correct but verbose answers. Token F1 partly corrects for this.
- **Gate failures:** 2 of the 100 Qwen-judge outputs could not be parsed as JSON. Those questions were treated as sufficient and not decomposed.
- **Notebook state:** the main notebook keeps its development history, including earlier prompt versions and diagnostic cells, rather than being a cleaned pipeline.

## Possible next steps

- Calibrate the 7B judge (for example, use a confidence score or token log-probabilities with a tuned threshold, or few-shot examples of borderline cases) so it stops on more questions that are already answerable.
- Count LLM calls and latency alongside retrieval calls to give a fuller picture of cost.
- Scale to the full validation set and to open-corpus retrieval.
- Add answer-span post-processing, or use a larger generator, to recover the errors made with complete evidence.

## Acknowledgements

- **HotpotQA:** Yang et al., *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*, EMNLP 2018.
- **Qwen2.5:** Qwen Team, Alibaba Cloud.
- **Sentence-Transformers** and **FAISS** for retrieval.
