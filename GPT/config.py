import torch

#hyper parameters
batch_size=64 #how many independent sequences will process in parallel?
block_size=256 #max lenght of sequence
max_iter=10000
eval_intervel=500
learning_rate=3e-4
device="cuda" if torch.cuda.is_available() else "cpu"
eval_iter=200
n_embd=384
num_heads=6
n_layers=6
