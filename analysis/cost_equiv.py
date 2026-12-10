"""Compute-cost accounting and equivalence / non-inferiority tests for the scaled study.

Rebuilds every prompt exactly as RAG_Research_Project_V2.ipynb (section 9.3)
built it, from the checkpointed components in rag_scaled_results/, counts
tokens with the Qwen2.5 tokenizer and converts them to FLOPs. No language
model is run; a CPU is enough (the MiniLM retriever re-runs to rebuild the
hop evidence, which takes roughly 15-30 minutes on a laptop CPU).

Outputs (written to <out_dir>):
  cost_components_per_question.csv  token counts and FLOPs of each pipeline step, per question
  compute_cost.csv                  per-system cost table (per dataset and pooled)
  equivalence_tests.csv             TOST equivalence and non-inferiority tests, paired stratified bootstrap

Requirements: torch, transformers, sentence-transformers, datasets, pandas, numpy.

usage: python analysis/cost_equiv.py [results_dir] [out_dir]
       both default to rag_scaled_results/ next to this folder
"""
import json, os, re, string, sys
from collections import Counter

import numpy as np
import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rag_scaled_results")
RES = sys.argv[1] if len(sys.argv) > 1 else _DEFAULT
OUT = sys.argv[2] if len(sys.argv) > 2 else RES
os.makedirs(OUT, exist_ok=True)
DATASETS = ["hotpotqa", "2wiki"]
SOURCES = {"hotpotqa": ("hotpotqa/hotpot_qa", "distractor"), "2wiki": ("framolfese/2WikiMultihopQA", None)}
K = 3

# ----------------------------------------------------------------------------
# Prompts: verbatim copies of the notebook's section 9.3 helpers
# ----------------------------------------------------------------------------
def answer_messages(question, docs):
    context = "\n\n".join(f"Document: {d['title']}\n{d['text']}" for d in docs)
    return [
        {"role": "system", "content": (
            "You are a precise extractive question-answering system. "
            "Answer strictly from the supplied documents. "
            "Do not substitute information from your general knowledge. "
            "Identify the exact person or entity the question refers to. "
            "Pay attention to the historical context and the exact "
            "descriptors used in the documents. "
            "When asked for a nationality, use the nationality or "
            "national descriptor explicitly stated in the evidence. "
            "If the evidence does not establish the answer, respond "
            "with 'Insufficient evidence'. "
            "Return only a short answer, without explanation.")},
        {"role": "user", "content": f"Documents:\n{context}\n\nQuestion: {question}\nAnswer:"},
    ]


DECOMPOSE_SYSTEM_PROMPT = """
You are a question decomposition assistant for multi-hop question answering.

Your task is to break a complex question into the smallest sequence
of logically necessary, independently searchable subquestions.

IMPORTANT RULES:
1. Preserve the exact meaning of the original question.
2. Identify entities and their relationships correctly.
3. Never confuse a person, character, film, organization, or location.
4. Never interpret a title as the name of a character unless explicitly stated.
5. For multi-hop questions, identify the missing intermediate entity first.
6. Subsequent questions should investigate that intermediate entity.
7. Do not answer the original question.
8. Avoid unnecessary questions that do not contribute to the final answer.
9. Return only numbered subquestions.

EXAMPLES:

Original question:
What nationality was Oliver Reed's character in the film Royal Flash?

Decomposition:
1. Which character did Oliver Reed portray in the film Royal Flash?
2. What was the nationality of that character?

Original question:
What university did the director of Jaws attend?

Decomposition:
1. Who directed the film Jaws?
2. Which university did that director attend?

Original question:
Where was the author of Harry Potter born?

Decomposition:
1. Who wrote the Harry Potter books?
2. Where was that author born?

Remember: identify the intermediate entity before investigating its attributes.
"""


def decompose_messages(question):
    return [{"role": "system", "content": DECOMPOSE_SYSTEM_PROMPT},
            {"role": "user", "content": question}]


REWRITE_SYSTEM_PROMPT = """
You are an evidence-grounded search query resolver.

Your task is to rewrite a follow-up question using information
explicitly stated in previously retrieved documents.

EXAMPLE:

First question:
Which character did Oliver Reed portray in Royal Flash?

Follow-up:
What was the nationality of that character?

Retrieved evidence:
Royal Flash (film) states that Oliver Reed appeared in
the role of Otto von Bismarck.

Correct rewritten question:
What was the nationality of Otto von Bismarck?

RULES:
1. Read the retrieved evidence carefully.
2. Identify the entity that answers the previous question.
3. Replace references such as "that character" with its exact name.
4. Preserve the meaning of the follow-up question.
5. Never answer the follow-up question.
6. Never use outside knowledge.
7. If the entity cannot be identified, return the original follow-up.
8. Return only the rewritten search query.
"""


def rewrite_messages(original_question, previous_subquestion, followup_question, previous_documents):
    evidence = "\n\n".join(f"Document: {d['title']}\n{d['text']}" for d in previous_documents[:3])
    user_prompt = f"""
Original question:
{original_question}

Previous subquestion:
{previous_subquestion}

Follow-up question:
{followup_question}

Retrieved evidence:
{evidence}

Rewritten search query:
"""
    return [{"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}]


JUDGE_SYSTEM_PROMPT = """
You are an evidence sufficiency evaluator for multi-hop question answering.

Your task is to determine whether the supplied documents contain enough
information to answer the question accurately.

Apply these rules:

1. Evaluate the actual information in the documents, not their similarity
   to the question.
2. Evidence may be distributed across multiple documents.
3. You may combine explicit facts through straightforward logical reasoning.
4. A question requiring multiple reasoning steps is SUFFICIENT only if
   the documents establish the facts needed for every step.
5. Do not assume facts that are absent from the documents.
6. Do not use outside knowledge.
7. If an essential fact or relationship is missing, choose INSUFFICIENT.
8. If the evidence is sufficient, provide the answer supported by it.

Return ONLY valid JSON with this structure:

{
  "decision": "SUFFICIENT or INSUFFICIENT",
  "reason": "Brief explanation based only on the documents",
  "established_facts": ["Fact 1", "Fact 2"],
  "missing_information": ["Missing fact, if any"],
  "answer": "Answer if sufficient, otherwise empty string"
}
"""


def judge_messages(question, docs):
    evidence = "\n\n".join(f"Document: {d['title']}\n{d['text']}" for d in docs)
    user_prompt = f"""
Question:
{question}

Retrieved documents:
{evidence}

Assess whether these documents provide sufficient evidence to answer
the question.
"""
    return [{"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}]


JUDGE_PREFIX = '{\n  "decision": "'

# ----------------------------------------------------------------------------
# Models used only for tokenising / embedding
# ----------------------------------------------------------------------------
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")      # same tokenizer as 1.5B
tok15 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
emb_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def n_prompt(t, messages, suffix=""):
    p = t.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + suffix
    return len(t(p, add_special_tokens=False)["input_ids"])


def n_out(text, cap):
    # generated tokens = decoded text + the end-of-turn token, unless the cap was hit
    n = len(tok(text, add_special_tokens=False)["input_ids"])
    return min(n + 1, cap)


# Architecture constants (Qwen2.5 configs). FLOPs per token = 2 * non-embedding params
# + attention 2 * L * d * context; the LM head (V * d) runs only where logits are needed.
ARCH = {
    "1.5B": dict(N=1.31e9, L=28, d=1536, V=151936),
    "7B": dict(N=6.53e9, L=28, d=3584, V=151936),
}
MINILM_N = 22.7e6


def gen_flops(m, P, G):
    """Prefill P tokens then decode G tokens (KV cache). LM head on last prefill + each decoded token."""
    a = ARCH[m]
    prefill = 2 * a["N"] * P + a["L"] * a["d"] * P * P            # sum_t 2*L*d*t
    decode = 2 * a["N"] * G + 2 * a["L"] * a["d"] * (P * G + G * G / 2)
    head = 2 * a["V"] * a["d"] * max(G, 1)
    return prefill + decode + head


def score_flops(m, P, k_label):
    """One teacher-forced forward pass over P + k tokens, logits on the last k + 1 positions."""
    a = ARCH[m]
    T = P + k_label
    return 2 * a["N"] * T + a["L"] * a["d"] * T * T + 2 * a["V"] * a["d"] * (k_label + 1)


SUFF = len(tok("SUFFICIENT", add_special_tokens=False)["input_ids"])
INSUFF = len(tok("INSUFFICIENT", add_special_tokens=False)["input_ids"])


def load_cache(tag):
    out = {}
    with open(f"{RES}/cache_{tag}.jsonl", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            out[r["key"]] = r["out"]
    return out


# ----------------------------------------------------------------------------
# Per-question component costs
# ----------------------------------------------------------------------------
comp_rows = []
mismatch = Counter()
for ds in DATASETS:
    comps = json.load(open(f"{RES}/{ds}_components.json", encoding="utf8"))
    path, name = SOURCES[ds]
    raw = load_dataset(path, name, split="validation")
    want = {c["uid"].split("::", 1)[1] for c in comps}
    pool = {}
    for ex in raw:
        if ex["id"] in want:
            ctx = ex["context"]
            paras = ctx["sentences"] if "sentences" in ctx else ctx["content"]
            pool[ex["id"]] = [{"doc_id": f"p{i}", "key": t, "title": t, "text": " ".join(s)}
                              for i, (t, s) in enumerate(zip(ctx["title"], paras))]
    assert len(pool) == len(comps), (ds, len(pool), len(comps))

    for c in comps:
        docs = pool[c["uid"].split("::", 1)[1]]
        E = emb_model.encode([d["text"] for d in docs], normalize_embeddings=True, convert_to_numpy=True)

        def retrieve(query):
            s = E @ emb_model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
            order = np.argsort(-s, kind="stable")[:K]
            return [dict(docs[i], score=float(s[i])) for i in order]

        def merge(*lists):
            seen, out = set(), []
            for lst in lists:
                for d in lst:
                    if d["doc_id"] not in seen:
                        seen.add(d["doc_id"]); out.append(d)
            return out

        q = c["question"]
        initial = retrieve(q)
        hops = [retrieve(hq) for hq in c["hop_queries"]]
        decomp_docs, plus_docs = merge(*hops), merge(initial, *hops)
        # reproduction checks against the stored keys
        mismatch["initial"] += [d["key"] for d in initial] != c["initial_keys"]
        mismatch["decomp"] += [d["key"] for d in decomp_docs] != c["decomp_keys"]
        mismatch["plus"] += [d["key"] for d in plus_docs] != c["plus_keys"]
        mismatch["n"] += 1

        subs = c["subquestions"]
        row = {"dataset": ds, "uid": c["uid"], "k": len(subs)}
        # 1.5B: standard answer
        P = n_prompt(tok15, answer_messages(q, initial)); G = n_out(c["standard_answer"], 80)
        row.update(std_P=P, std_G=G, std_F=gen_flops("1.5B", P, G))
        # 1.5B: decomposition
        P = n_prompt(tok15, decompose_messages(q)); G = n_out(c["decomposition"], 150)
        row.update(dec_P=P, dec_G=G, dec_F=gen_flops("1.5B", P, G))
        # 1.5B: rewrites for hops 2..k
        rP = rG = rF = 0
        for j in range(1, len(subs)):
            P = n_prompt(tok15, rewrite_messages(q, subs[j - 1], subs[j], hops[j - 1]))
            G = n_out(c["hop_queries"][j], 80)
            rP += P; rG += G; rF += gen_flops("1.5B", P, G)
        row.update(rw_P=rP, rw_G=rG, rw_F=rF)
        # 1.5B: answers on merged evidence
        P = n_prompt(tok15, answer_messages(q, plus_docs)); G = n_out(c["plus_answer"], 80)
        row.update(plus_P=P, plus_G=G, plus_F=gen_flops("1.5B", P, G))
        P = n_prompt(tok15, answer_messages(q, decomp_docs)); G = n_out(c["decomp_answer"], 80)
        row.update(dans_P=P, dans_G=G, dans_F=gen_flops("1.5B", P, G))
        # 7B: generated verdict
        P = n_prompt(tok, judge_messages(q, initial)); G = n_out(c["judge_raw"], 220)
        row.update(jg_P=P, jg_G=G, jg_F=gen_flops("7B", P, G))
        # 7B: calibrated score, as implemented (two full passes) and with a shared prefix cache
        P = n_prompt(tok, judge_messages(q, initial), JUDGE_PREFIX)
        row.update(js_P=2 * P + SUFF + INSUFF,
                   js_F=score_flops("7B", P, SUFF) + score_flops("7B", P, INSUFF),
                   js1_P=P + SUFF + INSUFF,
                   js1_F=score_flops("7B", P, max(SUFF, INSUFF)) + score_flops("7B", 0, min(SUFF, INSUFF)))
        # MiniLM query encodings: initial + one per hop
        qt = [len(emb_model.tokenizer(x)["input_ids"]) for x in [q] + c["hop_queries"]]
        row.update(ret_init_F=2 * MINILM_N * qt[0], ret_hops_F=2 * MINILM_N * sum(qt[1:]))
        comp_rows.append(row)

comp = pd.DataFrame(comp_rows)
comp.to_csv(f"{OUT}/cost_components_per_question.csv", index=False)
print("retrieval reproduction mismatches:", dict(mismatch))
print("max prompt length (truncation at 4096/2048):",
      comp[["std_P", "plus_P", "dans_P", "jg_P"]].max().to_dict(), comp[["dec_P"]].max().to_dict())

# ----------------------------------------------------------------------------
# Assemble per-system cost from gate decisions
# ----------------------------------------------------------------------------
pq = pd.concat([pd.read_csv(f"{RES}/scaled_per_question.csv"), pd.read_csv(f"{RES}/tuned_per_question.csv")])
pq = pq.merge(comp, on=["dataset", "uid"], how="left", validate="many_to_one")
assert pq["std_P"].notna().all()

dec = pq["decomposed"].astype(bool)
sysname = pq["system"]
chain = lambda part: pq[f"dec_{part}"] + pq[f"rw_{part}"]          # decomposition + rewrites
branch_P = np.where(dec, chain("P") + pq["plus_P"], pq["std_P"])
branch_G = np.where(dec, chain("G") + pq["plus_G"], pq["std_G"])
branch_F = np.where(dec, chain("F") + pq["plus_F"], pq["std_F"])
ad = sysname == "Always-decompose"                                   # no initial evidence in the answer
branch_P = np.where(ad, chain("P") + pq["dans_P"], branch_P)
branch_G = np.where(ad, chain("G") + pq["dans_G"], branch_G)
branch_F = np.where(ad, chain("F") + pq["dans_F"], branch_F)

pq["P15"], pq["G15"], pq["F15"] = branch_P, branch_G, branch_F
gen_gate, score_gate = sysname == "Qwen-adaptive", sysname == "Qwen-score-adaptive"
pq["P7"] = np.where(gen_gate, pq["jg_P"], np.where(score_gate, pq["js_P"], 0))
pq["G7"] = np.where(gen_gate, pq["jg_G"], 0)
pq["F7"] = np.where(gen_gate, pq["jg_F"], np.where(score_gate, pq["js_F"], 0))
pq["F7_shared"] = np.where(score_gate, pq["js1_F"], pq["F7"])
pq["Fret"] = np.where(ad, pq["ret_hops_F"], pq["ret_init_F"] + np.where(dec, pq["ret_hops_F"], 0))
pq["F_total"] = pq["F15"] + pq["F7"] + pq["Fret"]
pq["F_total_shared"] = pq["F15"] + pq["F7_shared"] + pq["Fret"]
# sequential model calls on the critical path (latency proxy): gate + chain
pq["seq_calls"] = pq["gen_calls"] + np.where(gen_gate | score_gate, 1, 0)

ORDER = ["Standard RAG", "Always-decompose", "Always-decompose + initial", "Similarity-adaptive",
         "Qwen-adaptive", "Qwen-score-adaptive", "Oracle-adaptive"]
rows = []
for scope in DATASETS + ["pooled"]:
    part = pq if scope == "pooled" else pq[pq.dataset == scope]
    std_F = part[part.system == "Standard RAG"]["F_total"].mean()
    alw_F = part[part.system == "Always-decompose + initial"]["F_total"].mean()
    for s in ORDER:
        g = part[part.system == s]
        rows.append({
            "Scope": scope, "System": s, "EM": g["exact_match"].mean(),
            "Retrieval calls": g["retrieval_calls"].mean(),
            "1.5B prefill tok": g["P15"].mean(), "1.5B decode tok": g["G15"].mean(),
            "7B prefill tok": g["P7"].mean(), "7B decode tok": g["G7"].mean(),
            "Sequential LLM calls": g["seq_calls"].mean(),
            "TFLOPs/question": g["F_total"].mean() / 1e12,
            "x Standard": g["F_total"].mean() / std_F,
            "x Always+initial": g["F_total"].mean() / alw_F,
            "TFLOPs (shared prefix)": g["F_total_shared"].mean() / 1e12,
            "Retrieval share of FLOPs": g["Fret"].mean() / g["F_total"].mean(),
            "7B share of FLOPs": g["F7"].mean() / g["F_total"].mean(),
        })
cost = pd.DataFrame(rows)
cost.to_csv(f"{OUT}/compute_cost.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nCOMPUTE COST\n", cost.round(3).to_string(index=False))

# Break-even: how small must the judge be for the calibrated gate to cost no more than always decomposing?
for scope in DATASETS + ["pooled"]:
    part = pq if scope == "pooled" else pq[pq.dataset == scope]
    cal = part[part.system == "Qwen-score-adaptive"]
    alw = part[part.system == "Always-decompose + initial"]
    saved = alw["F_total"].mean() - (cal["F15"].mean() + cal["Fret"].mean())
    judge_tokens = cal["js_P"].mean()
    print(f"{scope}: 1.5B+retrieval FLOPs saved by the gate = {saved / 1e12:.3f} TFLOPs; "
          f"judge tokens scored = {judge_tokens:.0f}; break-even judge size ~ "
          f"{saved / (2 * judge_tokens) / 1e9:.2f}B non-embedding params (two passes), "
          f"{saved / (2 * cal['js1_P'].mean()) / 1e9:.2f}B (shared prefix)")

# ----------------------------------------------------------------------------
# Equivalence (TOST) and non-inferiority, paired stratified bootstrap
# ----------------------------------------------------------------------------
def normalize_answer(text):
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def contains(pred, refs):
    p = normalize_answer(pred)
    for r in refs:
        r = normalize_answer(r)
        if r and (p == r or re.search(r"(?:^|\s)" + re.escape(r) + r"(?:\s|$)", p)):
            return 1.0
    return 0.0


import ast
pq["containment"] = [contains(a, ast.literal_eval(r)) for a, r in zip(pq["answer"], pq["reference_answers"])]
print("\npooled containment:", pq.groupby("system")["containment"].mean().round(3).to_dict())

B, rng = 20000, np.random.default_rng(0)


def vec(ds, s, col):
    g = pq[(pq.dataset == ds) & (pq.system == s)].sort_values("uid")
    return g[col].to_numpy(float)


def boot(diffs):
    obs = np.mean(np.concatenate(diffs))
    n_tot = sum(len(d) for d in diffs)
    stats = np.zeros(B)
    for d in diffs:           # resample within each dataset, keep its size
        idx = rng.integers(0, len(d), size=(B, len(d)))
        stats += d[idx].sum(1)
    return obs, stats / n_tot


COMPARISONS = [("Qwen-score-adaptive", "Always-decompose + initial"),
               ("Qwen-adaptive", "Always-decompose + initial"),
               ("Qwen-score-adaptive", "Oracle-adaptive"),
               ("Qwen-score-adaptive", "Qwen-adaptive")]
MARGINS = [1.0, 2.0, 3.0]
erows = []
for scope in DATASETS + ["pooled"]:
    scope_ds = DATASETS if scope == "pooled" else [scope]
    for a, b in COMPARISONS:
        for metric, col in [("EM", "exact_match"), ("F1", "token_f1"), ("Containment", "containment")]:
            obs, st = boot([vec(d, a, col) - vec(d, b, col) for d in scope_ds])
            obs, st = 100 * obs, 100 * st
            lo90, hi90 = np.percentile(st, [5, 95])
            lo95, hi95 = np.percentile(st, [2.5, 97.5])
            r = {"Scope": scope, "Comparison": f"{a} vs {b}", "Metric": metric, "Diff": obs,
                 "95% CI low": lo95, "95% CI high": hi95, "90% CI low": lo90, "90% CI high": hi90,
                 "Min equivalence margin": max(-lo90, hi90),
                 "Min non-inferiority margin": max(-lo90, 0.0)}
            for m in MARGINS:
                r[f"Equivalent at ±{m:g}"] = bool(lo90 > -m and hi90 < m)
                r[f"Non-inferior at {m:g}"] = bool(lo90 > -m)
            erows.append(r)
equiv = pd.DataFrame(erows)
equiv.to_csv(f"{OUT}/equivalence_tests.csv", index=False)
print("\nEQUIVALENCE / NON-INFERIORITY (points; TOST alpha = 0.05 via 90% CI)\n",
      equiv.round(2).to_string(index=False))
