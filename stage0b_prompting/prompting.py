# load the model
import os, re, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from toy_db import SCHEMA, QUESTIONS, make_db, is_correct

MODEL = "Qwen/Qwen3-0.6B"
device = "mps" if torch.backends.mps.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to(device)
model.eval()
conn = make_db()
print("Vocab size:", len(tokenizer))
print("Tokens:", tokenizer.tokenize("SELECT name FROM students"))


# building prompts (zero-shot and few-shot)
# Zero-shot gives only the schema and question. Few-shot adds worked examples first. The model's parameters don't change at all; it just learns the pattern from the examples inside the prompt. That's in-context learning.

FEW_SHOT = """Example 1
Question: How many courses are there?
SQL: SELECT COUNT(*) FROM courses

Example 2
Question: List each student's name with the titles of their courses.
SQL: SELECT s.name, c.title FROM students s JOIN enrollments e ON s.id = e.student_id JOIN courses c ON e.course_id = c.id
"""

def build_prompt(question, few_shot=False):
    text = f"Database schema:\n{SCHEMA}\n"
    if few_shot:
        text += FEW_SHOT + "\n"
    text += f"Question: {question}\nWrite one SQLite query that answers the question. Reply with only the SQL."
    return [{"role": "user", "content": text}]

# asking the model
# The chat template. apply_chat_template wraps your message in special markers that tell the model "this is the user speaking, now it's your turn." Qwen3 was instruction-tuned on conversations in exactly this format, so it expects them. This is the visible trace of the SFT and instruction tuning you learned about.
# "Thinking" is when the model writes out its reasoning before giving the final answer, like a student doing rough work on scrap paper before writing the answer in the box.
@torch.no_grad()
def ask(messages, thinking=False, temperature=0.0):
    text = tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=thinking)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    if temperature > 0:
        sampling = dict(do_sample=True, temperature=temperature, top_p=0.8, top_k=20)
    else:
        sampling = dict(do_sample=False)              # greedy
    out = model.generate(**inputs, max_new_tokens=1024 if thinking else 200, **sampling)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)


# pulling the SQL out of the reply
# Even when told "reply with only the SQL," models often add code fences, explanations, or reasoning. This function cleans that up.

def extract_sql(reply):
    reply = reply.split("</think>")[-1]                    # keep only the final answer
    reply = re.sub(r"<\|.*?\|>", "", reply)                # remove markers like <|im_end|>
    match = re.search(r"```(?:sql)?\s*(.*?)```", reply, flags=re.DOTALL)
    sql = match.group(1) if match else reply
    return sql.strip().rstrip(";").strip()

# run the experiments
EXPERIMENTS = [
    ("zero-shot",           dict(few_shot=False, thinking=False, temperature=0.0)),
    ("few-shot",            dict(few_shot=True,  thinking=False, temperature=0.0)),
    ("zero-shot, temp 1.0", dict(few_shot=False, thinking=False, temperature=1.0)),
    ("zero-shot, thinking", dict(few_shot=False, thinking=True,  temperature=0.6)),
]

torch.manual_seed(0)
with open("results/stage0b/prompting_results.md", "w") as f:
    for name, s in EXPERIMENTS:
        start, correct = time.time(), 0
        f.write(f"## {name}\n\n")
        for q, gold in QUESTIONS:
            sql = extract_sql(ask(build_prompt(q, s["few_shot"]), s["thinking"], s["temperature"]))
            ok = is_correct(conn, sql, gold)
            correct += ok
            f.write(f"- {'correct' if ok else 'wrong'} {q}\n  `{sql.replace(chr(10), ' ')}`\n")
        summary = f"{name}: {correct}/{len(QUESTIONS)} correct ({time.time() - start:.0f}s)"
        print(summary)
        f.write(f"\n**{summary}**\n\n")



# summary
# In this stage I tested Qwen3-0.6B, a pretrained and instruction-tuned model, on 5 text-to-SQL questions over a small student/course database, without any training. 
# I ran the model's SQL and compared the results with correct answers (execution accuracy). Zero-shot prompting scored 4/5, few-shot scored 3/5, temperature 1.0 scored 4/5, and thinking mode scored 4/5 but took about 8x longer (39s vs 5s). 
# The model already writes mostly correct SQL thanks to pretraining, but few-shot examples didn't help here, possibly because the model copied the example patterns too closely, and thinking added cost without improving accuracy. With only 5 questions these differences aren't reliable, so the next stage builds a larger evaluation on the Spider benchmark.