
# our model has 826,433 numbers inside it (the parameters). 
# At the start, they're random, so the model's predictions are random. 
# Training means adjusting those numbers, little by little, until the model's predictions get good. That's all it is. 
# Everything in 3_train.py exists to answer three questions: what do we practice on, how do we measure mistakes, and how do we fix them?

# Training is a loop that repeats thousands of times:

# Grab a random chunk of text from the training data
# Let the model predict the next character at every position
# Measure how wrong it was (the loss)
# Nudge every parameter slightly in the direction that would have made it less wrong
# Repeat

# setup
import os, time
import torch
import matplotlib.pyplot as plt
import importlib
GPT, Config = importlib.import_module("2_model").GPT, importlib.import_module("2_model").Config

# picks the fastest available hardware
torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
data = torch.load("data/stage0/dataset.pt")
train_data, val_data = data["train"], data["val"]
cfg = Config()
cfg.vocab_size = len(data["chars"])

# making batches
batch_size, max_steps, eval_every, lr = 32, 3000, 250, 1e-3

# This picks 32 random starting points in the text and cuts out 128 characters from each. That group of 32 chunks is a batch. Training on a batch at once is faster and gives a steadier signal than one chunk at a time.
def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - cfg.block_size - 1, (batch_size,))
    x = torch.stack([d[i : i + cfg.block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + cfg.block_size + 1] for i in ix])
    return x.to(device), y.to(device)

# measuring progress
# This averages the loss over 50 batches from each split, which gives a more reliable number than a single batch. @torch.no_grad() tells PyTorch "we're only checking, not learning," which saves memory and time. model.eval() switches dropout off while checking, and model.train() switches it back on.
@torch.no_grad()
def estimate_loss(model, iters=50):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = [model(*get_batch(split))[1].item() for _ in range(iters)]
        out[split] = sum(losses) / len(losses)
    model.train()
    return out

# model and optimizer
# The optimizer is the thing that actually updates the parameters. AdamW is the standard choice for training LLMs, including the fine-tuning we'll do later. The learning rate (lr = 0.001) controls how big each nudge is. Too big and training becomes unstable; too small and it takes forever. You'll see learning rates again in every fine-tuning stage.
model = GPT(cfg).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
history = {"step": [], "train": [], "val": []}
print(f"Training on {device} | {sum(p.numel() for p in model.parameters()):,} parameters")

# the training loop
start = time.time()
for step in range(max_steps + 1):
    if step % eval_every == 0:
        losses = estimate_loss(model)
        history["step"].append(step)
        history["train"].append(losses["train"])
        history["val"].append(losses["val"])
        print(f"step {step:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} | {time.time()-start:.0f}s")
    if step == max_steps:
        break
    x, y = get_batch("train")
    _, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# save the model and plot the learning curve
# The trained model goes into models/ (ignored by Git, because model files are large). The loss chart goes into results/, which you do push. It's the first result for your README
os.makedirs("models/stage0", exist_ok=True)
torch.save({"model": model.state_dict(), "chars": data["chars"]}, "models/stage0/tiny_gpt.pt")
os.makedirs("results/stage0", exist_ok=True)
plt.plot(history["step"], history["train"], label="train")
plt.plot(history["step"], history["val"], label="val")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.title("Tiny GPT training")
plt.savefig("results/stage0/loss_curve.png", dpi=120)
print("Saved model and loss curve")



# summary

# I trained a small GPT model (826K parameters) from scratch to predict the next character in Shakespeare's text.
# In each step, the model saw 32 random chunks of 128 characters. For each chunk, the target is the same text
# shifted one character to the right, so every position becomes a "guess the next character" question:
#     input:  "Before w"
#     target: "efore we"
#     after "B" -> predict "e", after "Be" -> predict "f", after "Bef" -> predict "o", and so on.
# A causal mask stops the model from seeing future characters, so it can't copy the answer.
# The model predicted the next character at every position, and its parameters were adjusted to reduce the
# error (cross-entropy loss) using backpropagation and the AdamW optimizer.
# After 3,000 steps (about 4 minutes on a MacBook), validation loss dropped from 4.29 (random guessing) to 1.61,
# showing the model learned real patterns of the text, such as spelling, word shapes and play formatting, rather than memorizing it.