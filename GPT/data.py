from pathlib import Path
from urllib.request import urlretrieve

import torch

from config import batch_size, block_size, device


#loading dataset and preparing character level tokens
def load_data():
    global chars, vocab_size, itos, stoi, encode, decode, tokenize
    global data, train_data, val_data

    with open("input.txt",'r',encoding='utf-8') as f:
       text=f.read()

    chars=sorted(list(set(text)))
    vocab_size=len(chars)

    itos={i:s for i,s in enumerate(chars)}#index:token
    stoi={s:i for i,s in enumerate(chars)}#token:index

    encode=lambda t:[stoi[ch] for ch in t]#encoding token to ids
    decode=lambda l:"".join([itos[ch] for ch in l])
    tokenize=lambda s:[itos[ch] for ch in encode(s)]

    data=torch.tensor(encode(text))
    n=int(len(data)*0.90)
    train_data=data[:n]
    val_data=data[n:]
    return vocab_size


def get_batch(split):
  split=train_data if split=="train" else val_data
  ix=torch.randint(len(split)-block_size,(batch_size,))
  x=torch.stack([split[i:i+block_size] for i in ix])
  y=torch.stack([split[i+1:i+block_size+1] for i in ix])
  x,y=x.to(device),y.to(device)
  return x,y


#download the dataset before training
if __name__ == "__main__":
    if not Path("input.txt").exists():
        urlretrieve("https://www.gutenberg.org/files/11/11-0.txt", "input.txt")
        print("Dataset downloaded: input.txt")
    else:
        print("input.txt already exists")
