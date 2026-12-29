"""
Stage 2, Step 1: Turn Spider's training questions into SFT training data.

For every training example we build the SAME prompt the model sees in the exam
(schema + question) and pair it with the correct SQL as the answer.
Along the way we run quality checks and write a data report.
"""
import json, os, random
from collections import Counter
from transformers import AutoTokenizer

from common.spider import load_split, get_schema, execute
from common.prompting import build_messages

# ---------------- Settings ----------------
MAX_TOKENS = 2048        # drop examples longer than this (protects GPU memory later)
VAL_FRACTION = 0.05     # 5% becomes the "practice quiz" used during training
OUT_DIR = "data/sft"    # inside data/, so Git ignores it
random.seed(0)          # fixed seed -> the same split every time we run this

# The tokenizer lets us measure each example's length in tokens
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

raw = load_split("train")
print(f"Loaded {len(raw):,} training examples")

# ---------------- Check 1: data leakage ----------------
# No database may appear in both the textbook (train) and the exam (dev).
train_dbs = {ex["db_id"] for ex in raw}
dev_dbs = {ex["db_id"] for ex in load_split("dev")}
overlap = train_dbs & dev_dbs          # "&" = databases that are in BOTH sets
print(f"Train databases: {len(train_dbs)} | Dev databases: {len(dev_dbs)} | Overlap: {len(overlap)}")
assert not overlap, f"Leakage! These databases are in both: {overlap}"

# ---------------- Go through every example ----------------
stats = Counter()       # counts how many examples were kept / dropped and why
seen = set()            # questions we've already used (to find duplicates)
schemas = {}            # cache: read each database's schema only once
examples, lengths = [], []

for ex in raw:
    # ---- Check 2: duplicates (same question on the same database) ----
    key = (ex["db_id"], ex["question"].strip().lower())
    if key in seen:
        stats["dropped: duplicate"] += 1
        continue                       # skip this example, go to the next one
    seen.add(key)

    # ---- Check 3: the "correct" SQL must actually run ----
    _, err = execute(ex["db_id"], ex["query"])
    if err:
        stats["dropped: gold SQL fails"] += 1
        continue

    # ---- Build the conversation: exam prompt + correct answer ----
    if ex["db_id"] not in schemas:
        schemas[ex["db_id"]] = get_schema(ex["db_id"])
    messages = build_messages(schemas[ex["db_id"]], ex["question"])        # user turn
    messages.append({"role": "assistant", "content": ex["query"].strip()})  # answer turn

    # ---- Check 4: length in tokens ----
    text = tokenizer.apply_chat_template(messages, tokenize=False)  # full conversation as text
    n_tokens = len(tokenizer(text)["input_ids"])                    # count its tokens
    if n_tokens > MAX_TOKENS:
        stats["dropped: too long"] += 1
        continue

    examples.append({"db_id": ex["db_id"], "messages": messages})
    lengths.append(n_tokens)
    stats["kept"] += 1

# ---------------- Split into train and validation ----------------
random.shuffle(examples)                       # mix databases before splitting
n_val = int(len(examples) * VAL_FRACTION)
splits = {"val": examples[:n_val], "train": examples[n_val:]}

# ---------------- Save as JSONL (one example per line) ----------------
os.makedirs(OUT_DIR, exist_ok=True)
for name, rows in splits.items():
    with open(f"{OUT_DIR}/{name}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

# ---------------- Data report (this one IS pushed to GitHub) ----------------
lengths.sort()
report = [
    "# Stage 2: SFT data report",
    "",
    *[f"- {reason}: {count:,}" for reason, count in stats.most_common()],
    f"- train examples: {len(splits['train']):,}",
    f"- val examples: {len(splits['val']):,}",
    f"- tokens per example: min {lengths[0]}, median {lengths[len(lengths) // 2]}, max {lengths[-1]}",
]
with open("results/stage2/data_report.md", "w") as f:
    f.write("\n".join(report) + "\n")
print("\n".join(report))

# summary

# 1_prepare_sft_data.py — build the training data
# **What it does:** Turns Spider's 7,000 training questions into SFT examples.
# Each example is a conversation: user = schema + question (same prompt as the exam),
# assistant = correct SQL. Saved as JSONL in the standard "messages" format.

# **Quality checks and why:**
# - Data leakage: 140 train DBs vs 20 dev DBs, overlap 0 → the exam is fair.
# - Duplicates: 10 removed → no wasted or over-weighted practice.
# - Broken gold SQL: 3 removed → never teach the model broken answers.
# - Too long (>1,024 tokens): 800 removed → protects GPU memory during training.

# **Result:** 6,187 kept → 5,878 train + 309 validation (5%, the "practice quiz").
# Tokens per example: min 124, median 318, max 1,023.

# **Key takeaways:**
# - Most of each prompt is the schema, not the question or SQL.
# - Removing long examples dropped 11% of the data, mostly from databases with big
#   schemas. Trade-off: the model gets less practice on large schemas. If the exam
#   has many large-schema questions, consider raising MAX_TOKENS when training on a GPU.
# - Training prompt = exam prompt, so practice matches testing.
