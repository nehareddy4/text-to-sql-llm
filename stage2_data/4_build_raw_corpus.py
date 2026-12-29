# =====================================================================================
# Stage 2C: Raw SQL corpus for continued pretraining - unsupervised
# =====================================================================================
#
# GOAL:
#   Build a collection of raw, unlabeled SQL text (no questions, no answers) to test
#   whether "reading" SQL before training on worked examples improves the model.
#
# WHY:
#   All our other training data is supervised (question -> correct SQL).
#   This covers the unsupervised side: CONTINUED PRETRAINING, where an already-pretrained
#   model keeps training with plain next-token prediction (same as Stage 0) on text
#   from one domain. Like a student reading SQL books before doing exercise sheets.
#
# WHAT THIS SCRIPT DOES:
#   - Source: gretelai/synthetic_text_to_sql (100k rows, Apache 2.0), shuffled with a fixed seed
#   - Each document = table schema + SQL query + plain-English explanation as a comment
#   - Leaves out the question field ON PURPOSE: no question = nothing to answer = unlabeled data
#   - Keeps only SELECT queries: our task only reads data, so we don't teach
#     UPDATE/INSERT/DELETE habits
#   - Leakage check: skips any document that matches an exam (dev) answer
#
# RESULT:
#   20,000 documents, ~3.5M tokens (~174 tokens per document)
#
# KNOWN LIMITATION:
#   The SQL is general-purpose, not SQLite-specific (e.g. it uses MySQL's YEAR()),
#   so it teaches SQL fluency rather than exact SQLite syntax.
#
# USED IN:
#   Stage 3E: compares continued pretraining + SFT against SFT alone.
# =====================================================================================


"""
Stage 2C: Build a raw, UNLABELED SQL text corpus for continued pretraining.

No questions, no answers: just SQL-related text (schemas, queries, explanations),
like the raw text a model reads during pretraining. In Stage 3 we train on it with
plain next-token prediction, exactly like the tiny GPT in Stage 0.
"""
import json, os
from datasets import load_dataset
from transformers import AutoTokenizer
from common.spider import load_split

# ---------------- Settings ----------------
N_DOCS = 20_000              # number of documents to keep (about a 30-min training run on Colab)
OUT_DIR = "data/raw_corpus"  # inside data/ -> Git ignores it
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")   # to measure size in tokens

# ---------------- Load the dataset ----------------
ds = load_dataset("gretelai/synthetic_text_to_sql", split="train")
ds = ds.shuffle(seed=0)      # fixed seed -> the same documents every run (also on Colab)
print(f"Loaded {len(ds):,} rows")

# ---------------- Leakage guard ----------------
# Never include a query that is also an exam answer. Very unlikely here,
# but we check instead of assuming (same habit as Stage 2A).
def norm(sql):
    return " ".join(sql.lower().replace(";", "").split())   # ignore case, spacing, semicolons

dev_sql = {norm(ex["query"]) for ex in load_split("dev")}

# ---------------- Build the documents ----------------
docs, n_tokens, skipped, skipped_non_select = [], 0, 0, 0
for row in ds:
    # Check 1: skip anything that matches an exam answer (leakage)
    if norm(row["sql"]) in dev_sql:
        skipped += 1
        continue

    # Check 2: keep only queries that READ data (SELECT, or WITH ... SELECT).
    # UPDATE / INSERT / DELETE change data: that's not our task, and not a habit we want to teach.
    if not row["sql"].strip().upper().startswith(("SELECT", "WITH")):
        skipped_non_select += 1
        continue

    # One document = schema + query + explanation as a comment.
    # NOTE: we leave out row["sql_prompt"] (the question). No question -> nothing to answer
    # -> this text is UNLABELED. That's the whole difference from SFT data.
    text = (f"{row['sql_context'].strip()}\n\n"
            f"{row['sql'].strip()}\n"
            f"-- {row['sql_explanation'].strip()}\n")
    docs.append({"text": text})
    n_tokens += len(tokenizer(text)["input_ids"])
    if len(docs) == N_DOCS:
        break

# ---------------- Save: one {"text": ...} per line ----------------
# {"text": ...} is the standard format for raw-text training (no "messages", no roles).
os.makedirs(OUT_DIR, exist_ok=True)
with open(f"{OUT_DIR}/corpus.jsonl", "w") as f:
    for d in docs:
        f.write(json.dumps(d) + "\n")

# ---------------- Report (pushed to GitHub) ----------------
report = [
    "# Stage 2C: raw corpus report",
    "",
    f"- documents: {len(docs):,}",
    f"- total tokens: {n_tokens:,}",
    f"- average tokens per document: {n_tokens // len(docs)}",
    f"- skipped (matched an exam query): {skipped}",
    f"- skipped (not a SELECT query): {skipped_non_select:,}",
]
os.makedirs("results/stage2", exist_ok=True)
with open("results/stage2/raw_corpus_report.md", "w") as f:
    f.write("\n".join(report) + "\n")
print("\n".join(report))
print("\nExample document:\n" + "-" * 60 + "\n" + docs[0]["text"])