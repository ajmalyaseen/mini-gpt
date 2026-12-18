import torch
import torch.nn as nn
from torch.nn import functional as F

from config import device
from transformer_block import Block


#super simple bigram model
class GPTLanguageModel(nn.Module):
  def __init__(self,n_embd,num_heads,vocab_size,block_size,n_layers) -> None:
    super().__init__()
    self.vocab_size=vocab_size
    self.block_size=block_size
    self.token_embedding_leyer=nn.Embedding(vocab_size,n_embd)
    self.postion_embedding_leyer=nn.Embedding(block_size,n_embd)

    #decoder blocks
    self.blocks = nn.Sequential(
        *[Block(n_embd, num_heads, block_size)
          for _ in range(n_layers)],

    )
    self.ln_f=nn.LayerNorm(n_embd)#final leyer norm

    #logits head
    self.lm_head=nn.Linear(n_embd,vocab_size)

  def forward(self,inputs,targets=None):
    B,T=inputs.shape
    #inputs (B,T) (32,8)
    tokens_emb=self.token_embedding_leyer(inputs)#(B,T,C) (32,8,32)
    position_emb=self.postion_embedding_leyer(torch.arange(T,device=device))
    x=tokens_emb+position_emb
    x=self.blocks(x)
    x=self.ln_f(x)
    logits=self.lm_head(x)#(B,T,vocab_size)

    if targets is None:
      loss=None
    else:
      logits=logits.view(B*T,self.vocab_size)
      targets=targets.view(B*T)
      loss=F.cross_entropy(logits,targets)
    return logits,loss


  @torch.no_grad()
  def generate(self, inputs, max_token,temperature=0.8):

      prompt_length = inputs.shape[1]

      for _ in range(max_token):

          # Restrict context length
          inputs_cond = inputs[:, -self.block_size:]

          # Forward pass
          logits, loss = self(inputs_cond)

          # Get last token logits
          logits = logits[:, -1, :]

          # Convert to probabilities
          probs = F.softmax(logits/temperature, dim=-1)

          # Predict next token
          next_token = torch.multinomial(probs, num_samples=1)

          # Append predicted token
          inputs = torch.cat((inputs, next_token), dim=1)

      # Return only generated tokens
      return inputs[:, prompt_length:]
