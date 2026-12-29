# settings from the command line
import random
import argparse, json, os, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common.spider import load_split, get_schema, is_correct
from common.prompting import build_messages, extract_sql

# argparse lets you change settings when you run the script, like --limit 50, without editing code. 
# Later we'll pass --model pointing at your fine-tuned model and the same script will evaluate it.
p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B")
p.add_argument("--limit", type=int, default=200)       # how many dev questions to use
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--tag", default="baseline_qwen3_0.6b")
args = p.parse_args()

# load the model and data
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to(device).eval()
data = load_split("dev")
# The shuffle mixes all 20 databases into any subset.
random.Random(0).shuffle(data)
data = data[: args.limit]
schemas = {}

# generating answers in batches

# Batching means asking 8 questions at once. The GPU works on all 8 in parallel, much faster than one at a time. 
# Prompts have different lengths, so shorter ones get filler tokens (padding) to match. We pad on the left so every prompt ends in the same place, right where the model starts writing.

# The baseline uses greedy decoding (do_sample=False) and no thinking: deterministic and fast, the fairest fixed setting for comparing stages. 
# We may see a warning that temperature is set but sampling is off; that's harmless.
@torch.no_grad()
def generate_batch(examples):
    prompts = []
    for ex in examples:
        if ex["db_id"] not in schemas:
            schemas[ex["db_id"]] = get_schema(ex["db_id"])
        msgs = build_messages(schemas[ex["db_id"]], ex["question"])
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False,
                       add_generation_prompt=True, enable_thinking=False))
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    return tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=False)


# score and save every prediction

# We save every prediction to a .jsonl file (one JSON record per line) along with the correct answer and any error. 
# A single accuracy number tells you how well the model did; the saved predictions tell you why. We'll use them for error analysis next.
os.makedirs("results/stage1", exist_ok=True)
correct, start = 0, time.time()
pred_file = open(f"results/stage1/{args.tag}_predictions.jsonl", "w")
for i in range(0, len(data), args.batch_size):
    batch = data[i : i + args.batch_size]
    for ex, reply in zip(batch, generate_batch(batch)):
        sql = extract_sql(reply)
        ok, err = is_correct(ex["db_id"], sql, ex["query"])
        correct += ok
        pred_file.write(json.dumps({"db_id": ex["db_id"], "question": ex["question"], "gold": ex["query"],
                                    "pred": sql, "correct": ok, "error": err}) + "\n")
    print(f"{i + len(batch)}/{len(data)} | accuracy so far {correct / (i + len(batch)):.1%}")
pred_file.close()

# the project results table
# Every evaluation adds one row to results/results_table.md. By the end of the project, this table is the story of the project: baseline, then each technique and its score.
acc = correct / len(data)
table = "results/results_table.md"
if not os.path.exists(table):
    with open(table, "w") as f:
        f.write("| Experiment | Model | Questions | Execution accuracy | Time |\n|---|---|---|---|---|\n")
with open(table, "a") as f:
    f.write(f"| {args.tag} | {args.model} | {len(data)} | {acc:.1%} | {time.time() - start:.0f}s |\n")
print(f"\nFinal execution accuracy: {acc:.1%} on {len(data)} questions")