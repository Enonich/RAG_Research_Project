"""Shared by cost_equiv.py and cost_confirmation.py: the prompts (verbatim copies of
RAG_Research_Project_V2.ipynb section 9.3), the tokenizers and retriever used for counting,
and the FLOPs accounting."""
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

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
