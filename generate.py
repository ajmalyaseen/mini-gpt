import torch

import data
from config import n_embd, num_heads, block_size, n_layers, device
from model import GPTLanguageModel


def main():
    vocab_size = data.load_data()

    #loading trained model for generating new tokens
    model = GPTLanguageModel(n_embd,num_heads,vocab_size,block_size,n_layers).to(device)
    model.load_state_dict(torch.load("best_model.pth", map_location=device))

    prompt = input("Enter prompt: ")

    tokens = data.encode(prompt)

    inputs = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)

    inputs = inputs.to(device)

    model.eval()

    output = model.generate(inputs, max_token=100)

    response = data.decode(output[0].tolist())

    print(response)


if __name__ == "__main__":
    main()
