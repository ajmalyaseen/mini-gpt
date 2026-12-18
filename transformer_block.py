import torch.nn as nn
from attention import MultiHeadAttention


class FeedForward(nn.Module):


    def __init__(self, n_embd):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(0.2)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):

  """
    A Transformer decoder block with multi-head self-attention,
    feed-forward network, residual connections, and layer normalization.

    Args:
        n_embd (int): Number of embedding dimensions per token.
        num_heads (int): Number of attention heads.
        block_size (int): Maximum number of tokens the model
                          can process at once (context length).
  """
  def __init__(self,n_embd,num_heads,block_size) -> None:
     super().__init__()
     head_size=n_embd//num_heads #head_size of one attention head
     self.sa_heads=MultiHeadAttention(head_size,n_embd,num_heads,block_size)
     self.norm1=nn.LayerNorm(n_embd)
     self.ffn=FeedForward(n_embd)
     self.norm2=nn.LayerNorm(n_embd)

  def forward(self,x):
    x=self.norm1(x)
    x=x+self.sa_heads(x)
    x=self.norm2(x)
    x=x+self.ffn(x)
    return x
