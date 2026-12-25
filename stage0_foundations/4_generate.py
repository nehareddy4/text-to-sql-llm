# load the trained model

#This is token generation, exactly how ChatGPT and Claude produce text, token by token. 
# The interesting question is step 3: how do you pick? That's what temperature, top-k, and top-p control.
import torch
import torch.nn.functional as F
from model import GPT, Config

# This rebuilds the same model structure, then fills it with the learned parameters you saved.

device = "cpu"   # tiny model, CPU is fast enough for generating
ckpt = torch.load("models/stage0/tiny_gpt.pt", weights_only=True)
chars = ckpt["chars"]
stoi = {ch: i for i, ch in enumerate(chars)}
cfg = Config(); cfg.vocab_size = len(chars)
model = GPT(cfg).to(device)
model.load_state_dict(ckpt["model"]); model.eval()

# top-k and top-p filtering
# Top-k keeps only the k most likely characters. With k=5, only the top 5 can be picked; all others get probability zero.
# Top-p keeps the smallest group of characters whose probabilities add up to p. With p=0.9: if the model is very sure (one character at 92%), only that one is kept. If it's unsure, many are kept. So top-p adapts to the model's confidence, while top-k always keeps a fixed number.
def filter_probs(probs, top_k=None, top_p=None):
    if top_k is not None:
        kth = torch.topk(probs, top_k).values[:, -1, None]
        probs = torch.where(probs < kth, torch.zeros_like(probs), probs)
    if top_p is not None:
        sorted_p, sorted_i = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        sorted_p[cum - sorted_p > top_p] = 0
        probs = torch.zeros_like(probs).scatter(-1, sorted_i, sorted_p)
    return probs / probs.sum(dim=-1, keepdim=True)


# the generation loop
# Low temperature (0.5) makes the top choices even more dominant → safe, predictable, but repetitive.
# Temperature 1.0 uses the model's probabilities as they are.
# High temperature (1.5) flattens the probabilities so unlikely characters get picked more → creative, then chaotic.
# Temperature 0 we treat as greedy: always pick the single most likely character, with no randomness at all.

# Sampling: torch.multinomial picks randomly, weighted by the probabilities.
# A character with 60% probability gets picked about 60% of the time. That randomness is why asking ChatGPT the same question twice gives different answers.
@torch.no_grad()
def generate(prompt, max_new=300, temperature=1.0, top_k=None, top_p=None):
    idx = torch.tensor([[stoi[c] for c in prompt]], device=device)
    for _ in range(max_new):
        logits, _ = model(idx[:, -cfg.block_size:])   # only the last 128 tokens fit
        logits = logits[:, -1, :]                      # scores for the NEXT character
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)   # greedy: always the top pick
        else:
            probs = filter_probs(F.softmax(logits / temperature, dim=-1), top_k, top_p)
            next_id = torch.multinomial(probs, num_samples=1)   # random pick by probability
        idx = torch.cat([idx, next_id], dim=1)
    return "".join(chars[i] for i in idx[0].tolist())

# run experiments and save them
torch.manual_seed(0)
prompt = "ROMEO:\n"
experiments = [
    ("greedy (temperature 0)", dict(temperature=0)),
    ("temperature 0.5",        dict(temperature=0.5)),
    ("temperature 1.0",        dict(temperature=1.0)),
    ("temperature 1.5",        dict(temperature=1.5)),
    ("temp 1.0 + top-k 5",     dict(temperature=1.0, top_k=5)),
    ("temp 1.0 + top-p 0.9",   dict(temperature=1.0, top_p=0.9)),
]
with open("results/stage0/samples.txt", "w") as f:
    for name, settings in experiments:
        text = generate(prompt, max_new=200, **settings)
        block = f"===== {name} =====\n{text}\n\n"
        print(block); f.write(block)



# summary

# I used the trained model to generate text, one character at a time. Starting from a prompt ("ROMEO:\n"),
# the model outputs a score for every possible next character, using only the last 128 characters (its
# context window). The scores are turned into probabilities, one character is picked, added to the text,
# and the loop repeats, so the model's own output becomes its next input (autoregressive generation):
#     "ROMEO:\n" -> picks "T" -> "ROMEO:\nT" -> picks "h" -> "ROMEO:\nTh" -> ...
# I compared different ways of picking the next character:
#   - Greedy (temperature 0): always picks the most likely character -> real words, but gets stuck in loops
#   - Temperature: low (0.5) = safe and repetitive, high (1.5) = creative, then gibberish
#   - Top-k: keeps only the k most likely characters before picking
#   - Top-p: keeps the smallest set of characters whose probabilities add up to p (adapts to confidence)
# Top-k and top-p gave cleaner text than plain temperature 1.0 by removing unlikely choices.
# The model learned the form of Shakespeare (speaker names, line structure, old-fashioned words) but not
# meaning, and confidently invented fake words and names, a simple example of hallucination.