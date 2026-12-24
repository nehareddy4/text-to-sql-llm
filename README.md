# Text-to-SQL LLM

Building an LLM that turns plain English questions into SQL, step by step:
from a tiny GPT trained from scratch to a fine-tuned, preference-optimized,
and compressed model. Every stage is measured against the same test set,
so the results show exactly what each technique adds.

## Progress
- [ ] Stage 0: Foundations (tiny GPT from scratch, tokenization, sampling)
- [ ] Stage 1: Evaluation harness (test set + execution-based scoring)
- [ ] Stage 2: Dataset preparation and synthetic data
- [ ] Stage 3: Fine-tuning (continued pretraining, SFT, full FT, LoRA, QLoRA)
- [ ] Stage 4: Preference training (DPO, GRPO, RLHF)
- [ ] Stage 5: Distillation and quantization

## Project structure
```
stage0_foundations/   tiny GPT from scratch, sampling experiments
stage1_eval/          test set and scoring script
stage2_data/          dataset preparation and synthetic data
stage3_sft/           fine-tuning experiments
stage4_preference/    DPO, GRPO, RLHF
stage5_compression/   distillation and quantization
common/               shared helper code
results/              result tables and plots
```

## Results
Coming soon

## Setup
```bash
git clone https://github.com/nehareddy4/text-to-sql-llm.git
cd text-to-sql-llm
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```