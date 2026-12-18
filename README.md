# Mini GPT from Scratch

A small character-level GPT-style language model built using Python and PyTorch. I made this project for study purposes to understand how a decoder-only Transformer works internally, rather than just using an existing LLM through an API.

The model is trained on *Alice's Adventures in Wonderland* by Lewis Carroll. It learns to predict the next character and generates text based on a given prompt.

## What I implemented

- Character-level tokenization and a 90/10 train-validation split
- Token and positional embeddings
- Masked multi-head self-attention
- Transformer blocks with residual connections and layer normalization
- Feed-forward network with GELU activation
- Dropout and cross-entropy loss
- Training with AdamW, validation loss and early stopping
- Autoregressive text generation with temperature and multinomial sampling

## Project structure

```text
mini-gpt/
├── GPT/
│   ├── config.py              # hyperparameters and device
│   ├── data.py                # dataset, tokenizer and batch creation
│   ├── attention.py           # attention head and multi-head attention
│   ├── transformer_block.py   # FFN and Transformer block
│   ├── model.py               # language model and generation method
│   ├── train.py               # training, validation and early stopping
│   ├── generate.py            # load trained model and generate text
│   ├── requirements.txt
│   └── .gitignore
└── README.md
```

## Model architecture

```text
Input token IDs
    ↓
Token embedding + positional embedding
    ↓
Transformer blocks × 6
    ↓
Final layer normalization
    ↓
Linear layer (vocabulary logits)
    ↓
Temperature + softmax + multinomial sampling (generation)
```

## Training configuration

| Parameter | Value |
| --- | ---: |
| Batch size | 64 sequences |
| Block size | 256 characters |
| Embedding dimensions | 384 |
| Attention heads | 6 |
| Head size | 64 |
| Transformer blocks | 6 |
| Dropout | 0.2 |
| Optimizer | AdamW |
| Learning rate actually used | 1e-3 |
| Maximum training steps actually used | 100,000 |
| Evaluation interval | 500 steps |
| Early stopping patience | 5 evaluations |



## How to run


Navigate to the GPT directory.

```bash
cd GPT
```

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Download the dataset**

```bash
python data.py
```

This downloads the book as `input.txt` if it is not already present.

**3. Train the model**

```bash
python train.py
```

The training script saves the best validation checkpoint as `best_model.pth`. A CUDA GPU is recommended for the default configuration.

**4. Generate text**

```bash
python generate.py
```

Example prompt:

```text
Enter prompt: Alice was beginning to
```

The script generates 100 new characters and prints only the generated part of the text. Keep the same `input.txt` and model configuration used during training to reproduce the character vocabulary and load the checkpoint correctly.

## Current limitations

This is a learning project, not a production LLM or a question-answering chatbot. Since it is trained on a single book with character-level tokenization, the generated text may contain spelling mistakes, repetition or incomplete sentences.



## References

- Andrej Karpathy (2023) — [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- Vaswani et al. (2017) — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Lewis Carroll — [Alice's Adventures in Wonderland (Project Gutenberg)](https://www.gutenberg.org/ebooks/11)

These resources helped me understand the Transformer architecture and how language models are trained from scratch.
