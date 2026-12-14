"""Compute cost of each system on the confirmation questions (full 7B pipeline).

Reuses the prompts and FLOPs accounting of analysis/cost_equiv.py, applied to the stored texts in
results_gate_confirmation/{ds}_components.json. Every model call is the 7B model. Also estimates
time per question from the run's measured per-item step times (batched, so a throughput proxy).

usage: python analysis/cost_confirmation.py [confirmation_dir]
output: <confirmation_dir>/compute_cost.csv
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CONF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results_gate_confirmation")

# Load prompts, tokenizers, retriever and FLOPs helpers from cost_equiv.py without running its analysis.
src = open(os.path.join(HERE, "cost_equiv.py"), encoding="utf8").read()
src = src.split("# Per-question component costs")[0]
sys.argv = [sys.argv[0], os.path.join(ROOT, "rag_scaled_results"), os.path.join(ROOT, "rag_scaled_results")]
ns = {"__file__": os.path.join(HERE, "cost_equiv.py")}
exec(compile(src, "cost_equiv_head", "exec"), ns)
g = lambda k: ns[k]
tok, emb_model, load_dataset = g("tok"), g("emb_model"), g("load_dataset")
answer_messages, decompose_messages = g("answer_messages"), g("decompose_messages")
rewrite_messages, judge_messages = g("rewrite_messages"), g("judge_messages")
n_prompt, n_out, gen_flops, score_flops = g("n_prompt"), g("n_out"), g("gen_flops"), g("score_flops")
JUDGE_PREFIX, SUFF, INSUFF, MINILM_N, SOURCES, K = (g("JUDGE_PREFIX"), g("SUFF"), g("INSUFF"), g("MINILM_N"),
                                                   g("SOURCES"), g("K"))
PRE = json.load(open(os.path.join(CONF, "preregistration.json")))
TAU15 = PRE["thresholds"]["tau_1.5B"]

rows, mism = [], 0
for ds in ["hotpotqa", "2wiki"]:
    comps = json.load(open(os.path.join(CONF, f"{ds}_components.json"), encoding="utf8"))
    path, name = SOURCES[ds]
    want = {c["uid"].split("::", 1)[1] for c in comps}
    pool = {}
    for ex in load_dataset(path, name, split="validation"):
        if ex["id"] in want:
            ctx = ex["context"]
            paras = ctx["sentences"] if "sentences" in ctx else ctx["content"]
            pool[ex["id"]] = [{"doc_id": f"p{i}", "key": t, "title": t, "text": " ".join(s)}
                              for i, (t, s) in enumerate(zip(ctx["title"], paras))]
    assert len(pool) == len(comps)
    for c in comps:
        L = lambda v: v if isinstance(v, list) else eval(v)          # stored as str(list) in the JSON
        docs = pool[c["uid"].split("::", 1)[1]]
        E = emb_model.encode([d["text"] for d in docs], normalize_embeddings=True, convert_to_numpy=True)

        def retrieve(q):
            s = E @ emb_model.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0]
            return [docs[i] for i in np.argsort(-s, kind="stable")[:K]]

        def merge(*lists):
            seen, out = set(), []
            for lst in lists:
                for d in lst:
                    if d["doc_id"] not in seen:
                        seen.add(d["doc_id"]); out.append(d)
            return out

        q, subs, hq = c["question"], L(c["subquestions"]), L(c["hop_queries"])
        initial = retrieve(q); hops = [retrieve(h) for h in hq]; plus = merge(initial, *hops)
        mism += [d["key"] for d in initial] != L(c["initial_keys"]) or [d["key"] for d in plus] != L(c["plus_keys"])
        r = {"dataset": ds, "uid": c["uid"], "k": len(subs), "cal15": float(c["score"]) < TAU15[ds]}
        P = n_prompt(tok, answer_messages(q, initial)); r["std_F"] = gen_flops("7B", P, n_out(c["standard_answer"], 80))
        P = n_prompt(tok, decompose_messages(q)); r["dec_F"] = gen_flops("7B", P, n_out(c["decomposition"], 150))
        r["rw_F"] = sum(gen_flops("7B", n_prompt(tok, rewrite_messages(q, subs[j - 1], subs[j], hops[j - 1])),
                                  n_out(hq[j], 80)) for j in range(1, len(subs)))
        P = n_prompt(tok, answer_messages(q, plus)); r["plus_F"] = gen_flops("7B", P, n_out(c["plus_answer"], 80))
        P = n_prompt(tok, judge_messages(q, initial)); r["jg_F"] = gen_flops("7B", P, n_out(c["judge_raw"], 220))
        P = n_prompt(tok, judge_messages(q, initial), JUDGE_PREFIX)
        r["js_F"] = score_flops("7B", P, SUFF) + score_flops("7B", P, INSUFF)
        qt = [len(emb_model.tokenizer(x)["input_ids"]) for x in [q] + hq]
        r["ret_init_F"], r["ret_hops_F"] = 2 * MINILM_N * qt[0], 2 * MINILM_N * sum(qt[1:])
        rows.append(r)
comp = pd.DataFrame(rows)
print("retrieval reproduction mismatches:", mism, "of", len(comp))

# measured seconds per item (batched)
t = pd.read_csv(os.path.join(CONF, "timings_summary.csv"))
t["ds"] = t.tag.str.split("_").str[0]; t["step"] = t.tag.str.split("_", n=1).str[1]
sec = {}
for ds, gdf in t.groupby("ds"):
    s = gdf.set_index("step")
    rw = gdf[gdf.step.str.startswith("rewrite")]
    sec[ds] = dict(std=s.loc["answer_standard", "seconds per item"], dec=s.loc["decompose", "seconds per item"],
                   rw=rw.seconds.sum() / rw.n.sum(), plus=s.loc["answer_plus", "seconds per item"],
                   js=s.loc["judge_score", "seconds per item"], jg=s.loc["judge", "seconds per item"])

pq = pd.read_csv(os.path.join(CONF, "per_question.csv")).merge(comp, on=["dataset", "uid"], validate="many_to_one")
dec = pq.decomposed.astype(bool); sy = pq.system
chainF = pq.dec_F + pq.rw_F + pq.plus_F
# the standard answer is paid when the question is accepted, and by abstention gates before they decide
pays_std = np.where(sy == "Abstention", True,
                    np.where(sy == "Calibrated OR abstention", ~pq.cal15, ~dec))
judge_s = sy.isin(["Calibrated, 1.5B tau", "Calibrated, 7B-refit tau", "Calibrated OR abstention"])
judge_g = sy == "Generated verdict"
pq["F"] = (np.where(pays_std, pq.std_F, 0) + np.where(dec, chainF, 0) + np.where(judge_s, pq.js_F, 0)
           + np.where(judge_g, pq.jg_F, 0) + pq.ret_init_F + np.where(dec, pq.ret_hops_F, 0))
S = pq.dataset.map(lambda d: sec[d])
pick = lambda k: S.map(lambda s: s[k])
pq["T"] = (np.where(pays_std, pick("std"), 0) + np.where(dec, pick("dec") + (pq.k - 1) * pick("rw") + pick("plus"), 0)
           + np.where(judge_s, pick("js"), 0) + np.where(judge_g, pick("jg"), 0))

ORDER = ["Standard RAG", "Always-decompose + initial", "Generated verdict", "Calibrated, 1.5B tau",
         "Calibrated, 7B-refit tau", "Abstention", "Calibrated OR abstention", "Oracle (reference)"]
out = []
for scope in ["hotpotqa", "2wiki", "pooled"]:
    part = pq if scope == "pooled" else pq[pq.dataset == scope]
    base = part[part.system == "Always-decompose + initial"]
    for s in ORDER:
        x = part[part.system == s]
        out.append({"Scope": scope, "System": s, "EM": x.exact_match.mean(), "Retrieval calls": x.retrieval_calls.mean(),
                    "TFLOPs/question": x.F.mean() / 1e12, "x Always+initial (FLOPs)": x.F.mean() / base.F.mean(),
                    "Est. seconds/question": x["T"].mean(), "x Always+initial (time)": x["T"].mean() / base["T"].mean()})
res = pd.DataFrame(out)
res.to_csv(os.path.join(CONF, "compute_cost.csv"), index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
