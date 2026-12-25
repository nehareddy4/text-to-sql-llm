import os, urllib.request
import torch

# Stage 0 has 4 steps:
# Data and tokenizer: turn text into numbers 
# The model: build the GPT architecture
# Training: teach it to predict the next character
# Generation: make it write text and play with temperature, top-k, top-p

# we download the text
DATA_DIR = "data/stage0"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
# downloads the text there (only the first time) and reads it into a variable called text
os.makedirs(DATA_DIR, exist_ok=True)
path = os.path.join(DATA_DIR, "input.txt")
if not os.path.exists(path):
    urllib.request.urlretrieve(URL, path)
text = open(path, encoding="utf-8").read()
print(f"Characters in dataset: {len(text):,}")


# build the tokenizer
chars = sorted(set(text))                        # every unique character
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}     # character -> number
itos = {i: ch for ch, i in stoi.items()}         # number -> character
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
print("Vocab size:", vocab_size)
print(encode("hello"), "->", decode(encode("hello")))

#split and save

# Encodes the entire text into one long list of numbers 
# Puts the first 90% into train and the last 10% into val (validation: the model never trains on this, we only use it to check progress).
# Saves everything, including chars, so later we can turn the model's numbers back into text.
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
torch.save({"train": data[:n], "val": data[n:], "chars": chars},
           os.path.join(DATA_DIR, "dataset.pt"))
print(f"Train tokens: {n:,} | Val tokens: {len(data) - n:,}")