# Error analysis

# This sorts every answer into a category. 
# "No such column" or "no such table" means the model invented something that doesn't exist in the schema: measurable hallucination.
# "Runs but wrong answer" means valid SQL with wrong logic, a different kind of mistake. 
# Knowing which type dominates tells us what training needs to fix.

import json, sys
from collections import Counter

rows = [json.loads(line) for line in open(sys.argv[1])]
kinds = Counter()
for r in rows:
    if r["correct"]: kinds["correct"] += 1
    elif r["error"] and r["error"].startswith("GOLD_ERROR"): kinds["gold query failed"] += 1
    elif r["error"] and "no such column" in r["error"]: kinds["hallucinated column"] += 1
    elif r["error"] and "no such table" in r["error"]: kinds["hallucinated table"] += 1
    elif r["error"]: kinds["other SQL error"] += 1
    else: kinds["runs but wrong answer"] += 1
for k, v in kinds.most_common():
    print(f"{k:25s} {v:4d}  ({v / len(rows):.0%})")


## Stage 1 Summary: Evaluation & Baseline

# Goal: Build a fixed exam to measure the model before and after every training stage.

# - Dataset: Spider dev set (1,034 questions, 20 databases unseen in training, tests generalization)
# - Test subset: 200 questions, shuffled with fixed seed 0 (mixes all 20 DBs, same questions every run)
# - Metric: Execution accuracy. Run predicted and gold SQL on the real database and compare results, not text.
# - Setup: Qwen3-0.6B, zero-shot, greedy decoding, fixed prompt, batch size 8
# - Safety: Read-only DB connections + step limit to block destructive or runaway queries

# Baseline: 38.0% (200 questions)
# Full dev baseline: __% (fill in after full run)

# | Category | Share |
# |---|---|
# | Correct | 38% |
# | Runs but wrong answer (logic errors) | 35% |
# | Hallucinated column | 16% |
# | Other SQL error | 10% |

# Next: SFT should reduce hallucinated columns; DPO/GRPO should target logic errors.