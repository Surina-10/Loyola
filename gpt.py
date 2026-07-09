
import torch
import torch.nn as nn
from torch.nn import functional as F

# Configuration hyperparameters shared by train/inference",
batch_size = 16
block_size = 32
device = 'cuda' if torch.cuda.is_available() else 'cpu'
n_embd = 64
n_head = 4
n_layer = 4
dropout = 0.0

# Load dataset to establish vocabulary
with open('input.txt', 'r', encoding='utf-8') as f:
	text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Data preparation
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
	current_data = train_data if split == 'train' else val_data
	ix = torch.randint(len(current_data) - block_size, (batch_size,))
	x = torch.stack([current_data[i:i+block_size] for i in ix])
	y = torch.stack([current_data[i+1:i+block_size+1] for i in ix])
	return x.to(device), y.to(device)

class BigramLanguageModel(nn.Module):
	def __init__(self, vocab_size):
		super().__init__()
		self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

	def forward(self, idx, targets=None):
		logits = self.token_embedding_table(idx)

		if targets is None:
                	loss = None
		else:
               		B, T, C = logits.shape
               		logits = logits.view(B*T, C)
               		targets = targets.view(B*T)
               		loss = F.cross_entropy(logits, targets)

		return logits, loss

	def generate(self, idx, max_new_tokens):
		for _ in range(max_new_tokens):
               		idx_cond = idx[:, -block_size:]
               		logits, loss = self(idx_cond)
               		logits = logits[:, -1, :]
               		probs = F.softmax(logits, dim=-1)
               		idx_next = torch.multinomial(probs, num_samples=1)
               		idx = torch.cat((idx, idx_next), dim=1)
		return idx
