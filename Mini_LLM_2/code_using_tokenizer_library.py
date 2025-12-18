import torch
import torch.nn as nn
import torch.nn.functional as F
import random

from transformer_blocks import Block

# Import the sentencepiece tokenizer
import sentencepiece as spm

# Read the dataset File
with open("dataset.txt", "r", encoding="utf-8") as f:
    text = f.read()
    

spm.SentencePieceTrainer.Train(
    input="dataset.txt",
    model_prefix="tokenizer",
    vocab_size=40,     
    model_type="bpe"
)

sp = spm.SentencePieceProcessor()
sp.load("tokenizer.model")
    
# Getting the unique ids for each tokens
ids = sp.encode(text, out_type=int) 

data = torch.tensor(ids, dtype=torch.long) 
print(data)

vocab_size = sp.get_piece_size() 
print(vocab_size)


# Adding parameters
# where 
# 1. block_size is context window/size it simply means how many previous token LLM see to generate the next token. 
# Here block_size = 6 means our LLM see previous 6 token to generate the next token..........

block_size = 6 
embedding_dim = 32
n_heads = 2  
n_layers = 2 
lr = 1e-3 
epochs = 1500 


def get_batch(batch_size=16):
    ix = torch.randint(len(data) - block_size, (batch_size,))  
    x = torch.stack([data[i:i+block_size] for i in ix])  
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) 
    return x, y

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim) 

        self.position_embedding = nn.Embedding(block_size, embedding_dim) 
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)]) 

        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size) 

    def forward(self, idx, targets=None):
        B, T = idx.shape 
        tok_emb = self.token_embedding(idx) 
        
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb  
        x = self.blocks(x) 
        x = self.ln_f(x)
        logits = self.head(x) 
        loss = None
        if targets is not None:
            B, T, C = logits.shape 
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T)) 
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

### ---------------------------------
#          Train The Model
### ---------------------------------

model = TinyGPT()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

for step in range(epochs):
    xb, yb = get_batch() 
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 300 == 0:
        print(f"Step {step}, loss={loss.item():.4f}")
        

### ---------------------------------
#          Test Our Model
### ---------------------------------

import sentencepiece as spm
sp = spm.SentencePieceProcessor()
sp.load("tokenizer.model")

context = torch.tensor([sp.encode("diwali")], dtype=torch.long)

out = model.generate(context, max_new_tokens=20)

generated_ids = out[0].tolist()
print(sp.decode(generated_ids))