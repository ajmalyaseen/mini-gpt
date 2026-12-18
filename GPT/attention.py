import torch
import torch.nn as nn
import math

class Head(nn.Module):
  def __init__(self,head_size,n_embd,block_size) -> None:
    super().__init__()
    self.query=nn.Linear(n_embd,head_size,bias=False)
    self.key=nn.Linear(n_embd,head_size,bias=False)
    self.value=nn.Linear(n_embd,head_size,bias=False)
    self.register_buffer("tril",torch.tril(torch.ones(block_size,block_size)))
    self.head_size = head_size
    self.dropout=nn.Dropout(0.2)


  def forward(self,x):
    B,T,C=x.shape
    #creating query vectors
    query=self.query(x)#shape B,T,C

    key=self.key(x)
    value=self.value(x)

    #raw attention scores
    wei=query@key.transpose(-2,-1)#(B,T,C)@(B,C,T)=B,T,T

    #scaled attension score
    wei=wei/ math.sqrt(key.size(-1))

    wei=wei.masked_fill(self.tril[:T,:T]==0,float("-inf"))
    wei=torch.softmax(wei,dim=-1)
    wei=self.dropout(wei)
    out=wei@value #shape B,T,T @ B,T,C= B,T,C
    return out


class MultiHeadAttention(nn.Module):

  def __init__(self,head_size,n_embd,num_heads,block_size):
    super().__init__()
    self.heads=nn.ModuleList([Head(n_embd=n_embd,head_size=head_size,block_size=block_size) for _ in range(num_heads)])
    self.proj=nn.Linear(num_heads*head_size,n_embd)
    self.dropout=nn.Dropout(0.2)

  def forward(self,x):
    out=torch.cat([h(x) for h in self.heads],dim=-1)
    out=self.dropout(self.proj(out))
    return out
