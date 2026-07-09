import torch
import os
import time
from torch.optim.lr_scheduler import ExponentialLR
# Import everything we need from gpt.py
import gpt
from gpt import BigramLanguageModel, get_batch, device, vocab_size

# Training Configurations
initial_lr = 1e-3
lr_decay_gamma = 0.99995 # Decays slightly every step for a smooth exponential curve
checkpoint_path = 'infinite_model.pt'
eval_interval = 200
eval_iters = 100

@torch.no_grad()
def estimate_loss(model):
	out = {}
	model.eval()
	for split in ['train', 'val']:
		losses = torch.zeros(eval_iters)
		for k in range(eval_iters):
			X, Y = get_batch(split)
			logits, loss = model(X, Y)
			losses[k] = loss.item()
		out[split] = losses.mean()
	model.train()
	return out

# Initialize Model & Optimizer
model = BigramLanguageModel(vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr)
scheduler = ExponentialLR(optimizer, gamma=lr_decay_gamma)

# Load existing checkpoint if it exists to resume seamlessly
start_iter = 0
if os.path.exists(checkpoint_path):
	print(f"Resuming from existing checkpoint: {checkpoint_path}")
	checkpoint = torch.load(checkpoint_path, map_location=device)
	model.load_state_dict(checkpoint['model_state_dict'])
	optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
	scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
	start_iter = checkpoint['iter_num']
else:
	print("Starting a completely fresh training session.")

# Tracking time for 90-second intervals
last_save_time = time.time()
iter_num = start_iter

print("Starting infinite training loop... Hit Ctrl+C to stop at any time.")

try:
	while True: # Infinite Loop
# Optional validation logging
		if iter_num % eval_interval == 0:
			losses = estimate_loss(model)
			current_lr = optimizer.param_groups[0]['lr']
			print(f"Step {iter_num} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | LR: {current_lr:.6f}")

# Standard training step
		xb, yb = get_batch('train')
		logits, loss = model(xb, yb)

		optimizer.zero_grad(set_to_none=True)
		loss.backward()
		optimizer.step()

# Step the exponential learning rate decay
		scheduler.step()

# Check if 90 seconds have passed to save a checkpoint automatically
		current_time = time.time()
		if current_time - last_save_time >= 90:
			print(f"\n[90s Timer Triggered] Saving checkpoint at step {iter_num}...")
			checkpoint = {
				'model_state_dict': model.state_dict(),
				'optimizer_state_dict': optimizer.state_dict(),
				'scheduler_state_dict': scheduler.state_dict(),
				'iter_num': iter_num,
			}
			torch.save(checkpoint, checkpoint_path)
			last_save_time = current_time # Reset timer
			print("Checkpoint saved successfully!\n")

		iter_num += 1

except KeyboardInterrupt:
	print(f"\nTraining manually interrupted at step {iter_num}. Performing emergency save...")
	checkpoint = {
		'model_state_dict': model.state_dict(),
		'optimizer_state_dict': optimizer.state_dict(),
		'scheduler_state_dict': scheduler.state_dict(),
		'iter_num': iter_num,
	}
	torch.save(checkpoint, checkpoint_path)
	print("Progress safely saved! You can run 'python inf.py' to generate text now.")


#import gpt
#from gpt import BigramLanguageModel, get_batch, device, vocab_size, text
#import torch
#import torch.nn as nn
#from torch.nn import functional as F
#import os
#import time
#from torch.optim.lr_scheduler import ExponentialLR


# hyperparameters
#batch_size = 16 # how many independent sequences will we process in parallel?
#block_size = 32 # what is the maximum context length for predictions?
#max_iters = 10000
#eval_interval = 100
#learning_rate = 1e-3
#device = 'cuda' if torch.cuda.is_available() else 'cpu'
#eval_iters = 200
#n_embd = 64
#n_head = 4
#n_layer = 4
#dropout = 0.0
#checkpoint_path = 'model_checkpoint.pt'

# here are all the unique characters that occur in this text
#chars = sorted(list(set(text)))
#vocab_size = len(chars)
# create a mapping from characters to integers
#stoi = { ch:i for i,ch in enumerate(chars) }
#itos = { i:ch for i,ch in enumerate(chars) }
#encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
#decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Train and test splits
#data = torch.tensor(encode(text), dtype=torch.long)
#n = int(0.9*len(data)) # first 90% will be train, rest val
#train_data = data[:n]
#val_data = data[n:]

# data loading
#def get_batch(split):
    # generate a small batch of data of inputs x and targets y
#    data = train_data if split == 'train' else val_data
#    ix = torch.randint(len(data) - block_size, (batch_size,))
#    x = torch.stack([data[i:i+block_size] for i in ix])
#    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
#    x, y = x.to(device), y.to(device)
#    return x, y

#model = BigramLanguageModel(vocab_size)
#m = model.to(device)
# print the number of parameters in the model
#print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

# create a PyTorch optimizer
#optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

#for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
#    if iter % eval_interval == 0 or iter == max_iters - 1:
#        losses = estimate_loss()
#        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
#    xb, yb = get_batch('train')

    # evaluate the loss
#    logits, loss = model(xb, yb)
#    optimizer.zero_grad(set_to_none=True)
#    loss.backward()
#    optimizer.step()
#
