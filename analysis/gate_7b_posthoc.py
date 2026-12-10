"""Post hoc gate analysis of the 7B-answer study (results_7b_answer/).

Exploratory: these gates were designed after the 7B results were seen. The
confirmation notebook (RAG_Gate_Confirmation.ipynb) tests them on fresh questions.

1. Reader-abstention gate: decompose when the standard answer is "Insufficient evidence".
2. Calibrated OR abstention: decompose when the frozen calibrated gate or the reader says so.
3. Descriptive sweep of the calibrated score's threshold (share of questions decomposed).
4. A 7B-refit threshold, fitted on these (now development) questions for setting B:
   per dataset, the lowest tau whose EM is within 0.5 points of always-decompose + initial.
   Written to results_7b_answer/tau_7b_dev.json and frozen into the confirmation notebook.

usage: python analysis/gate_7b_posthoc.py
Requirements: numpy, pandas.
"""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, OUT = f"{ROOT}/rag_scaled_results", f"{ROOT}/results_7b_answer"
DATASETS = ["hotpotqa", "2wiki"]
B, rng = 20000, np.random.default_rng(42)

df = pd.read_csv(f"{OUT}/per_question_all_settings.csv")
score = {}
for ds in DATASETS:
    with open(f"{RES}/cache_{ds}_judge_score_eval.jsonl") as f:
        for line in f:
            r = json.loads(line)
            score[r["key"]] = r["out"]


def get(s, ds, system):
    return df[(df.setting == s) & (df.dataset == ds) & (df.system == system)].reset_index(drop=True)


def is_abstention(answers):
    return answers.astype(str).str.lower().str.contains("insufficient evidence").to_numpy()


def boot(diffs):
    total, b = sum(len(d) for d in diffs), np.zeros(B)
    for d in diffs:
        b += d[rng.integers(0, len(d), (B, len(d)))].sum(1)
    b /= total
    return np.concatenate(diffs).mean(), *np.percentile(b, [2.5, 97.5, 5])


# ----------------------------------------------------------------------------
# 1-2. Gates
# ----------------------------------------------------------------------------
rows = []
for s in df.setting.unique():
    parts = {}
    for ds in DATASETS:
        std, plus = get(s, ds, "Standard RAG"), get(s, ds, "Always-decompose + initial")
        cal = get(s, ds, "Qwen-score-adaptive")["decomposed"].to_numpy(bool)
        abst = is_abstention(std["answer"])
        for name, dec in [("Calibrated (frozen tau)", cal), ("Abstention", abst),
                          ("Calibrated OR abstention", cal | abst), ("Always-decompose + initial", np.ones_like(cal))]:
            em = np.where(dec, plus["exact_match"], std["exact_match"])
            calls = np.where(dec, plus["retrieval_calls"], 1)
            parts.setdefault(name, []).append((em, calls, dec, plus["exact_match"].to_numpy()))
    for name, p in parts.items():
        obs, lo, hi, lo90 = boot([em - pe for em, _, _, pe in p])
        rows.append({"Setting": s, "Gate": name,
                     "EM": np.concatenate([x[0] for x in p]).mean(),
                     "Retrieval calls": np.concatenate([x[1] for x in p]).mean(),
                     "Decomposed": np.concatenate([x[2] for x in p]).mean(),
                     "EM vs always+initial": 100 * obs, "CI low": 100 * lo, "CI high": 100 * hi,
                     "90% low": 100 * lo90, "Non-inferior at 2": bool(100 * lo90 > -2)})
gates = pd.DataFrame(rows)
gates.to_csv(f"{OUT}/posthoc_gates.csv", index=False)

abst_rates = (df[df.system == "Standard RAG"].assign(abst=lambda d: is_abstention(d["answer"]))
              .groupby(["setting", "dataset"])["abst"].mean().rename("Standard RAG abstention rate"))
abst_rates.to_csv(f"{OUT}/posthoc_abstention_rates.csv")

# ----------------------------------------------------------------------------
# 3. Threshold sweep
# ----------------------------------------------------------------------------
sweep = []
for s in df.setting.unique():
    for q in np.round(np.arange(0.0, 1.0001, 0.05), 2):
        ems, calls = [], []
        for ds in DATASETS:
            std, plus = get(s, ds, "Standard RAG"), get(s, ds, "Always-decompose + initial")
            sc = std["uid"].map(score).to_numpy()
            dec = sc < np.quantile(sc, q) if q < 1 else np.ones(len(sc), bool)
            ems.append(np.where(dec, plus["exact_match"], std["exact_match"]))
            calls.append(np.where(dec, plus["retrieval_calls"], 1))
        sweep.append({"Setting": s, "Share decomposed": q, "EM": np.concatenate(ems).mean(),
                      "Retrieval calls": np.concatenate(calls).mean()})
pd.DataFrame(sweep).to_csv(f"{OUT}/posthoc_tau_sweep.csv", index=False)

# ----------------------------------------------------------------------------
# 4. 7B-refit threshold on the development questions (setting B)
# ----------------------------------------------------------------------------
TOL = 0.005
tau_dev = {}
for ds in DATASETS:
    std, plus = get("B: full 7B", ds, "Standard RAG"), get("B: full 7B", ds, "Always-decompose + initial")
    sc = std["uid"].map(score).to_numpy()
    target = plus["exact_match"].mean() - TOL
    cands = np.unique(np.concatenate([sc, [sc.max() + 1e-6]]))       # decompose when score < tau
    for t in cands:                                                     # ascending: fewest decompositions first
        dec = sc < t
        em = np.where(dec, plus["exact_match"], std["exact_match"]).mean()
        if em >= target:
            tau_dev[ds] = {"tau": float(t), "dev_EM": float(em), "dev_always_EM": float(plus["exact_match"].mean()),
                           "dev_decompose_rate": float(dec.mean()),
                           "rule": "lowest tau with dev EM >= always-decompose + initial EM - 0.5 points (setting B)"}
            break
with open(f"{OUT}/tau_7b_dev.json", "w") as f:
    json.dump(tau_dev, f, indent=2)

pd.set_option("display.width", 250)
print(gates.round(3).to_string(index=False))
print("\n", abst_rates.round(3).to_string())
print("\n7B-refit thresholds:", json.dumps(tau_dev, indent=2))
