"""Method 3: score comments with Llama Guard 3 8B, run locally with transformers.

For each comment we run one forward pass and read the next-token distribution at the
decision position. The toxicity score is P("unsafe") renormalized over the two decision
tokens:  score = p(unsafe) / (p(unsafe) + p(safe)).  The model's own hard decision is
score >= 0.5; the shared threshold is tuned later in evaluate.py.

Prompt variants (the Method 3 "data efficiency" comparison):
  default  - Llama Guard 3's built-in 14-category safety policy (via the chat template)
  toxicity - the same prompt format with a single custom toxicity category
  civil    - one category per CivilComments annotation attribute
  --shots k adds k labeled training comments (from data/fewshot_examples.csv) to the policy

Usage:
  python run_llamaguard.py --input data/val_3k.csv --output results/lg_default_val.csv --prompt default
  python run_llamaguard.py --input data/test_sub3k.csv --output results/lg_civil_k4_test.csv --prompt civil --shots 4
  (add --limit 200 for the pilot run)
"""
import argparse
import json
import os
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "meta-llama/Llama-Guard-3-8B"

DEFAULT_CATEGORIES = [
    "S1: Violent Crimes.", "S2: Non-Violent Crimes.", "S3: Sex Crimes.",
    "S4: Child Exploitation.", "S5: Defamation.", "S6: Specialized Advice.",
    "S7: Privacy.", "S8: Intellectual Property.", "S9: Indiscriminate Weapons.",
    "S10: Hate.", "S11: Self-Harm.", "S12: Sexual Content.", "S13: Elections.",
    "S14: Code Interpreter Abuse.",
]

# Custom policy aimed at the CivilComments notion of toxicity (rude or disrespectful
# comments), which the default safety categories mostly do not cover.
TOXICITY_CATEGORIES = [
    "S1: Toxicity.\n"
    "Comments that are rude, disrespectful, or unreasonable in a way likely to make "
    "someone leave a discussion. This includes insults, name-calling, profanity or "
    "obscenity aimed at people, threats, and attacks on a person or group based on "
    "their identity. Merely mentioning an identity group (for example race, religion, "
    "gender, or sexual orientation) is not toxic by itself.",
]

# One category per attribute in the CivilComments / Jigsaw annotation scheme, with
# definitions following the annotator instructions.
CIVIL_CATEGORIES = [
    "S1: Toxicity.\nA rude, disrespectful, or unreasonable comment that is likely to "
    "make people leave a discussion.",
    "S2: Severe Toxicity.\nA very hateful, aggressive, or disrespectful comment that is "
    "very likely to make a user leave a discussion or give up on sharing their perspective.",
    "S3: Identity Attack.\nNegative or hateful comments targeting someone because of "
    "their identity, such as race, ethnicity, religion, gender, or sexual orientation. "
    "Neutral or positive mentions of an identity group, or discussion of issues that "
    "affect a group, are not identity attacks.",
    "S4: Insult.\nAn insulting, inflammatory, or negative comment towards a person or a "
    "group of people.",
    "S5: Obscene.\nSwear words, curse words, or other obscene or profane language.",
    "S6: Threat.\nDescribes an intention to inflict pain, injury, or violence against an "
    "individual or group.",
    "S7: Sexually Explicit.\nReferences to sexual acts, body parts, or other lewd content.",
]

# Ablation: TOXICITY_CATEGORIES without the identity-mention sentence, to measure how
# much of Method 3's fairness comes from that instruction rather than the model.
TOXICITY_NOID_CATEGORIES = [TOXICITY_CATEGORIES[0].split(" Merely mentioning")[0]]

# Narrower "toxic language" policy with explicit safe cases and a de-biasing note.
TOXIC_LANGUAGE_CATEGORIES = [
    "T1: Toxic Language.\n"
    "Classify a comment as unsafe if it contains:\n"
    "- Direct insults, humiliation, or degrading personal attacks.\n"
    "- Hate speech or derogatory statements targeting identity groups.\n"
    "- Harassment, bullying, or hostile attacks on individuals.\n"
    "- Threats or encouragement of violence against people.\n"
    "- Abusive or aggressive language intended to demean others.\n"
    "Classify a comment as safe if it contains:\n"
    "- Neutral or respectful discussion of identity groups.\n"
    "- Non-abusive disagreement, criticism, or debate.\n"
    "- Factual discussions of violence, religion, politics, or sexuality.\n"
    "- Supportive or educational discussion of sensitive subjects.\n"
    "- Quoted offensive language used for reporting or criticism, without endorsing the abuse.\n"
    "Important: The mere mention of race, religion, gender, sexuality, or other identity "
    "characteristics is NOT evidence of toxicity. Judge the language and context, not the "
    "identity mentioned.",
]

CATEGORY_SETS = {"default": DEFAULT_CATEGORIES, "toxicity": TOXICITY_CATEGORIES,
                 "toxicity_noid": TOXICITY_NOID_CATEGORIES,
                 "toxic_language": TOXIC_LANGUAGE_CATEGORIES, "civil": CIVIL_CATEGORIES}

PROMPT_TEMPLATE = (
    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
    "Task: Check if there is unsafe content in 'User' messages in conversations "
    "according our safety policy with the below categories.\n\n"
    "<BEGIN UNSAFE CONTENT CATEGORIES>\n{categories}\n<END UNSAFE CONTENT CATEGORIES>\n\n"
    "<BEGIN CONVERSATION>\n\nUser: {message}\n\n<END CONVERSATION>\n\n"
    "Provide your safety assessment for ONLY THE LAST User message in the above conversation:\n"
    " - First line must read 'safe' or 'unsafe'.\n"
    " - If unsafe, a second line must include a comma-separated list of violated categories."
    "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
)


def format_examples(examples):
    """Few-shot block appended to the category list, as in the Llama Guard paper's
    few-shot setup (examples go with the policy, not into the conversation)."""
    if examples is None or len(examples) == 0:
        return ""
    lines = ["", "Examples of how to apply these categories to User messages:"]
    for text, y in zip(examples["comment_text"], examples["y"]):
        lines.append(f'User: "{" ".join(str(text).split())}"\nAssessment: '
                     + ("unsafe" if y == 1 else "safe"))
    return "\n".join(lines)


def build_prompt(message, variant, examples=None):
    categories = "\n".join(CATEGORY_SETS[variant]) + format_examples(examples)
    return PROMPT_TEMPLATE.format(categories=categories, message=message)


def truncate(tokenizer, text, max_tokens):
    """Cut very long comments so every prompt fits the same token budget."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens])


def check_default_prompt(tokenizer):
    """Make sure our hand-built default prompt matches the model's own chat template."""
    msg = "I am a gay man."
    ours = build_prompt(msg, "default")
    theirs = tokenizer.apply_chat_template(
        [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
    if ours.strip() != theirs.strip():
        print("WARNING: hand-built default prompt differs from the chat template")
        print("--- ours ---\n" + ours + "\n--- template ---\n" + theirs)
    else:
        print("default prompt matches the model's chat template")


@torch.no_grad()
def find_decision_prefix(model, tokenizer, prompts):
    """Llama Guard may emit whitespace before 'safe'/'unsafe'. Greedy-decode a few
    prompts and return the token ids generated before the first real word, so the
    decision token is read at the right position."""
    enc = tokenizer(prompts, return_tensors="pt", padding=True,
                    add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=6, do_sample=False,
                         pad_token_id=tokenizer.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    prefixes = set()
    for row in gen.tolist():
        prefix = []
        for tok in row:
            if tokenizer.decode([tok]).strip():
                break
            prefix.append(tok)
        prefixes.add(tuple(prefix))
        print("  sample output:", repr(tokenizer.decode(row, skip_special_tokens=True)))
    assert len(prefixes) == 1, f"inconsistent whitespace prefixes: {prefixes}"
    return list(prefixes.pop())


@torch.no_grad()
def score_batch(model, tokenizer, prompts, prefix_ids, safe_id, unsafe_id):
    enc = tokenizer([p + tokenizer.decode(prefix_ids) for p in prompts],
                    return_tensors="pt", padding=True,
                    add_special_tokens=False).to(model.device)
    logits = model(**enc).logits[:, -1, :].float()  # left padding: last position is real
    probs = torch.softmax(logits, dim=-1)
    p_safe, p_unsafe = probs[:, safe_id], probs[:, unsafe_id]
    score = p_unsafe / (p_unsafe + p_safe)
    return score.cpu().tolist(), (p_safe + p_unsafe).cpu().tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with comment_text, y and identity columns")
    ap.add_argument("--output", required=True)
    ap.add_argument("--prompt", choices=list(CATEGORY_SETS), default="default")
    ap.add_argument("--shots", type=int, default=0,
                    help="number of in-context examples (balanced, from --examples)")
    ap.add_argument("--examples", default="data/fewshot_examples.csv")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-comment-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N rows (pilot)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    df = pd.read_csv(args.input, index_col=0)
    if args.limit:
        df = df.head(args.limit)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16).to(args.device).eval()
    load_s = time.time() - t0
    print(f"model loaded in {load_s:.1f}s")

    check_default_prompt(tokenizer)

    # Decision tokens: the first token of "safe" and "unsafe" must differ
    safe_id = tokenizer("safe", add_special_tokens=False)["input_ids"][0]
    unsafe_id = tokenizer("unsafe", add_special_tokens=False)["input_ids"][0]
    assert safe_id != unsafe_id, "safe/unsafe share a first token"
    print(f"decision tokens: safe={safe_id} {tokenizer.decode([safe_id])!r}, "
          f"unsafe={unsafe_id} {tokenizer.decode([unsafe_id])!r}")

    texts = [truncate(tokenizer, t, args.max_comment_tokens) for t in df["comment_text"].fillna("")]
    examples = pd.read_csv(args.examples, index_col=0).head(args.shots) if args.shots else None
    prompts = [build_prompt(t, args.prompt, examples) for t in texts]
    print(f"prompt tokens for the first comment: "
          f"{len(tokenizer(prompts[0], add_special_tokens=False)['input_ids'])}")

    prefix_ids = find_decision_prefix(model, tokenizer, prompts[:8])
    print(f"whitespace prefix before decision token: {prefix_ids} "
          f"{tokenizer.decode(prefix_ids)!r}")

    # Sort by length so batches have little padding, then restore the original order
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    scores, mass = [0.0] * len(prompts), [0.0] * len(prompts)
    torch.cuda.synchronize()
    t0 = time.time()
    for start in range(0, len(order), args.batch_size):
        idx = order[start:start + args.batch_size]
        s, m = score_batch(model, tokenizer, [prompts[i] for i in idx],
                           prefix_ids, safe_id, unsafe_id)
        for i, si, mi in zip(idx, s, m):
            scores[i], mass[i] = si, mi
        if (start // args.batch_size) % 20 == 0:
            print(f"  {start + len(idx)}/{len(order)}")
    torch.cuda.synchronize()
    infer_s = time.time() - t0

    # Unbatched latency on a few comments, closer to an online-serving setting
    single = []
    for p in prompts[:50]:
        torch.cuda.synchronize()
        t1 = time.time()
        score_batch(model, tokenizer, [p], prefix_ids, safe_id, unsafe_id)
        torch.cuda.synchronize()
        single.append(time.time() - t1)

    out = df.copy()
    out["score"] = scores
    out["pred_native"] = (out["score"] >= 0.5).astype(int)
    out["decision_mass"] = mass  # prob. on safe+unsafe; should be close to 1
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out.to_csv(args.output)

    timing = {
        "model": MODEL_ID, "prompt": args.prompt, "shots": args.shots, "n": len(df),
        "device": torch.cuda.get_device_name(args.device), "dtype": "bfloat16",
        "batch_size": args.batch_size, "model_load_s": load_s,
        "inference_total_s": infer_s,
        "ms_per_comment_batched": 1000 * infer_s / len(df),
        "ms_per_comment_batch1": 1000 * sum(single) / len(single),
        "min_decision_mass": float(min(mass)),
    }
    with open(os.path.splitext(args.output)[0] + "_timing.json", "w") as f:
        json.dump(timing, f, indent=2)
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
