import torch
import os
# Import your model settings and decode tools from gpt.py
import gpt
from gpt import BigramLanguageModel, device, vocab_size, decode

checkpoint_path = 'infinite_model.pt'

if not os.path.exists(checkpoint_path):
	print(f"Error: Could not find checkpoint file '{checkpoint_path}'. Run train.py first to generate data.")
	exit()

# Rebuild the model structure
model = BigramLanguageModel(vocab_size).to(device)

print(f"Loading weights from the most recent checkpoint: {checkpoint_path}")
checkpoint = torch.load(checkpoint_path, map_location=device)

# Load the weights directly into the model
model.load_state_dict(checkpoint['model_state_dict'])
model.eval() # Put the model in evaluation mode
print(f"Successfully loaded model trained up to step {checkpoint['iter_num']}.\n")

print("--- GENERATED OUTPUT ---")
# Kick off text generation using an empty context [0]
context = torch.zeros((1, 1), dtype=torch.long, device=device)
generated_tokens = model.generate(context, max_new_tokens=1000)[0].tolist()

# Print out your text
print(decode(generated_tokens))
print("\n--- END OF OUTPUT ---")


#import torch
#import torch.nn as nn
#from torch.nn import functional as F
#import os
#import gpt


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


# generate from the model
#context = torch.zeros((1, 1), dtype=torch.long, device=device)
#print(decode(m.generate(context, max_new_tokens=2000)[0].tolist()))
