"""
Stage 2, Step 2: LOOK at the data before training on it.
1) Print one example exactly as the model will see it.
2) Count which SQL skills the training data teaches.
"""
import json, random
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
rows = [json.loads(line) for line in open("data/sft/train.jsonl")]
print(f"{len(rows):,} training examples\n")

# ---------------- 1. One example, exactly as the model sees it ----------------
example = random.Random(1).choice(rows)        # fixed seed -> same example each run
print("=" * 70)
print(tokenizer.apply_chat_template(example["messages"], tokenize=False))
print("=" * 70)

# ---------------- 2. Which SQL skills does the data teach? ----------------
sqls = [r["messages"][-1]["content"].upper() for r in rows]   # the answer turn of every example
features = {
    "JOIN (combine tables)":       lambda s: "JOIN" in s,
    "GROUP BY (group rows)":       lambda s: "GROUP BY" in s,
    "ORDER BY (sort)":             lambda s: "ORDER BY" in s,
    "nested SELECT (subquery)":    lambda s: s.count("SELECT") > 1,
    "simple (none of the above)":  lambda s: not any(w in s for w in ["JOIN", "GROUP BY", "ORDER BY"])
                                             and s.count("SELECT") == 1,
}
print("\nSQL skills in the training data:")
for name, test in features.items():
    n = sum(test(s) for s in sqls)
    print(f"  {name:30s} {n:5,d}  ({n / len(sqls):.0%})")

# summary:

# 2_inspect.py — look at the data before training
# **What it does:** Prints one example exactly as the model sees it, and counts
# which SQL skills the training data contains.

# **What the example shows:**
# - <|im_start|> / <|im_end|> mark who is speaking (user vs assistant).
# - An empty <think></think> block = Qwen3's "no reasoning" mode.
# - In training, the model should only learn from the assistant part (loss masking).

# **SQL skills in the training data:**
# - JOIN: 2,211 (38%) | GROUP BY: 1,483 (25%) | ORDER BY: 1,370 (23%)
# - Nested SELECT: 840 (14%) | Simple: 1,786 (30%)

# **Key takeaways:**
# - Plenty of JOIN / GROUP BY practice for the logic errors seen in Stage 1.
# - Nested queries are rarest (14%) → likely the weakest skill after SFT; a target
#   for synthetic data in Stage 2B.
# - Human labels have noise: the sample question asks for "distinct addresses",
#   but the gold SQL uses count(address_id), not count(DISTINCT address_id).
#   Datasets aren't perfect, and models learn their mistakes too.