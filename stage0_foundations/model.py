# Build the model
# look at some tokens and predict the next one. Given "hell", predict "o".

# The model has 5 parts and data flows through them in this order:

# Embeddings: turn each token number into a list of numbers (a vector) that can hold meaning
# Position embeddings: tell the model where each token is in the sequence
# Self-attention: let each token look at the tokens before it and gather useful information
# Feed-forward network (MLP): let each token "think" about what it gathered
# Output head: turn the result into a score for each of the 65 possible next characters

#settings
import torch
import torch.nn as nn
import torch.nn.functional as F

class Config:
    vocab_size = 65     # number of unique tokens (from Step 1)
    block_size = 128    # context window: max tokens the model sees at once
    n_embd = 128        # size of each token's vector
    n_head = 4          # number of attention heads
    n_layer = 4         # number of transformer blocks
    dropout = 0.1       # randomly switch off 10% of values while training

# self-attention (setup)

# Each token creates three vectors:

# Query (Q): "what am I looking for?"
# Key (K): "what do I contain?"
# Value (V): "what information do I share if someone picks me?"
class SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # makes Q, K, V
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

# self-attention (the calculation)
# Make Q, K, V for every token and split them across 4 heads. Each head can learn to look for different things: one might track vowels, another spaces or line breaks.
# q @ k compares every query with every key, giving a score for how relevant each earlier token is.
# The mask sets scores for future tokens to minus infinity, so they get zero attention.
# Softmax turns scores into percentages that add up to 100%.
# Each token takes a weighted mix of the values, using those percentages.
    def forward(self, x):
        B, T, C = x.shape          # batch size, sequence length, vector size
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = [t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
                   for t in (q, k, v)]
        att = (q @ k.transpose(-2, -1)) / (k.size(-1) ** 0.5)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.drop(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(out))
    
# the transformer block
# attention (tokens talk to each other), then MLP (each token thinks on its own). Two helpers keep training stable:

# LayerNorm keeps numbers in a sensible range so they don't explode or vanish.
# The x = x + ... pattern is a residual connection: each layer adds improvements instead of replacing what was there. This is what lets very deep models train at all.
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = SelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd), nn.Dropout(cfg.dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # tokens share information
        x = x + self.mlp(self.ln2(x))    # each token processes it alone
        return x
    
# the full GPT (setup)
# The token embedding is a lookup table: token 46 gets its own 128-number vector, which the model learns during training. The position embedding exists because attention by itself doesn't know order. Without it, "dog bites man" and "man bites dog" would look the same.
class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # token -> vector
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)   # position -> vector
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size)        # vector -> 65 scores

# the full GPT (forward pass and loss)

# for every position, 65 scores, one per possible next character. Higher score means the model thinks that character is more likely next.

# The loss measures how wrong the model is. Cross-entropy asks: "how much probability did you give the correct next character?" Lots of probability means low loss; little probability means high loss. Training (Step 3) is just adjusting the model's numbers to push this loss down.
    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)    # what + where
        x = self.ln_f(self.blocks(x))
        logits = self.head(x)                        # (B, T, 65) scores
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
    
# a quick test
# This feeds random tokens through the untrained model just to check that everything connects. (Using x as both input and target makes no sense for real training; it's only a plumbing test.)
if __name__ == "__main__":
    cfg = Config()
    model = GPT(cfg)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    x = torch.randint(0, cfg.vocab_size, (2, 16))   # 2 random sequences, 16 tokens each
    logits, loss = model(x, x)
    print("Logits shape:", logits.shape)
    print("Loss:", round(loss.item(), 3))



# SUMMARY
# In this, we built the brain of the model: a tiny GPT that takes some characters and predicts the next one.

# Each character starts as a number and the token embedding turns it into a vector of 128 numbers that can carry meaning. The position embedding adds information about where the character sits, since order matters. The vectors then pass through 4 transformer blocks. In each block, self-attention lets every character look back at the earlier characters and pull in useful information, and the mask stops it from peeking at future characters (that's what makes it autoregressive). The MLP then lets each character process what it gathered. LayerNorm and residual connections keep this stable. Finally, the output head produces 65 scores (logits), one for each possible next character and the cross-entropy loss measures how wrong those guesses are.

# The test run confirmed it all connects: the model has about 826,000 learnable numbers (parameters), gives a prediction at every position and starts with a loss around 4.17, which is exactly what we'd expect from a model guessing randomly among 65 characters.

# In one line: numbers in → embeddings → attention + MLP (×4) → scores for the next character → loss tells us how wrong it is.

# Right now the model knows nothing. In Step 3 we train it: show it real Shakespeare over and over, measure the loss, and nudge its 826,000 numbers to make better guesses each time.