import torch

from config import n_embd, num_heads, block_size, n_layers, device, eval_iter, eval_intervel
from data import load_data, get_batch
from model import BigramLanguageModel


#fucntion for estimating loss after eval_intervel return train and validation loss after each eval interval
@torch.no_grad()
def estimate_loss(model):
  model.eval()
  out={}
  for split in ["train","validation"]:
    losses=torch.zeros(eval_iter)
    for i in range(eval_iter):
      x,y=get_batch(split)
      logits,loss=model(x,y)
      losses[i]=loss
    out[split]=losses.mean()
  model.train()
  return out


def main():
    torch.manual_seed(1337)
    vocab_size = load_data()

    #defining model and optimizer
    model=BigramLanguageModel(n_embd,num_heads,vocab_size,block_size,n_layers).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    model.train()
    best_val_loss = float("inf")
    patience = 5
    counter = 0

    for steps in range(100000):

        xb, yb = get_batch("train")

        logits, loss = model(xb, yb)

        if steps % eval_intervel == 0:

            losses = estimate_loss(model)
            val_loss = round(losses["validation"].item(), 2)

            print(f"Step:{steps} Train Loss: {losses['train']}, Val Loss: {val_loss}")

            # Check improvement
            if val_loss < best_val_loss:

                best_val_loss = val_loss
                counter = 0

                # Save best model
                torch.save(model.state_dict(), "best_model.pth")

            else:
                counter += 1

                if counter >= patience:
                    print("Early stopping triggered!")
                    break

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Restore best model
    model.load_state_dict(torch.load("best_model.pth"))


if __name__ == "__main__":
    main()
