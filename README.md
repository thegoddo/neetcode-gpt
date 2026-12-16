---
language: en
library_name: pytorch
pipeline_tag: text-generation
tags:
  - gpt
  - character-level
  - shakespeare
  - from-scratch
  - educational
datasets:
  - karpathy/tiny_shakespeare
model-index:
  - name: shakespeare-gpt
    results:
      - task:
          type: text-generation
        dataset:
          name: Tiny Shakespeare
          type: karpathy/tiny_shakespeare
          split: validation
        metrics:
          - type: loss
            name: Cross-entropy loss (nats/char)
            value: 1.657
---

# My GPT — Built from Scratch

> Assembled from the NeetCode ML course on [NeetCode.io](https://neetcode.io)
> Built by **Biswajit Shaw** on December 13, 2026

The files in `foundations/`, `data/` and `model/`, plus `train.py` and `generate.py`, are my
solutions to the NeetCode ML course.
The problems progressively build from gradient descent fundamentals all the way to a working GPT.
`main.py` and `sample.py` were added afterward to train the model end to end and generate text,
and `model/gpt.py` was adapted for real training: rounding and fixed seeding (needed for the
course's grader) were removed, and the attention heads were vectorized.

## Model Card

A small character-level, decoder-only transformer trained on Tiny Shakespeare. It writes
text that looks like Shakespeare but doesn't mean anything. It's a learning project, not a
useful language model.

| | |
|---|---|
| Architecture | GPT (pre-LayerNorm transformer blocks, learned positional embeddings) |
| Parameters | 816K |
| Layers / heads / width | 4 blocks, 4 heads, 128-dim, 512-dim ReLU MLP (dropout 0.2) |
| Context length | 64 characters |
| Vocabulary | 65 characters, built from the training text |
| Training data | [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) (~1.1M characters), first 90% |
| Optimizer | AdamW, lr 1e-3, batch size 32 |
| Loss (cross-entropy, nats/char) | train 1.446, validation 1.657 |

The losses are averaged over 200 random batches from each split of `checkpoints/gpt.pt`.
The validation split is the last 10% of the text.

### Files

- `checkpoints/gpt.pt`: a dict holding `model` (state dict), `config` (constructor args for
  `model.gpt.GPT`), `stoi` and `itos` (the character vocabulary).
- `model/gpt.py`: the model definition the checkpoint loads into.

### Usage

The checkpoint is a plain PyTorch file, not a `transformers` model, so you need this repo's
code to load it:

```bash
hf download thegoddo/shakespeare-gpt --local-dir shakespeare-gpt
cd shakespeare-gpt
pip install -r requirements.txt
python sample.py --prompt "ROMEO:" --chars 500
```

### Limitations

- It knows only the 65 characters in Tiny Shakespeare. A prompt with any other character is
  rejected.
- It sees only the last 64 characters, so it can't stay coherent beyond a line or two.
- It's trained on one small corpus, so the output is pastiche Early Modern English with no
  factual content.

## Project Structure

```
model/          Attention, Transformer, GPT architecture
  attention.py             Self-attention head
  multi_head_attention.py  Multi-headed attention
  transformer.py           Transformer block
  gpt.py                   GPT model
  normalization.py         Layer normalization
  batch_normalization.py   Batch normalization
  rms_normalization.py     RMS normalization
  embeddings.py            Word embeddings
  positional_encoding.py   Positional encoding
  kv_cache.py              KV-Cache for fast inference
  grouped_query_attention.py  Grouped query attention

data/           Data pipeline
  tokenizer.py                BPE tokenizer
  vocab.py                    Character-level vocabulary
  loader.py                   Batched training data loader
  dataset.py                  GPT dataset preparation
  nlp_preprocessing.py        NLP preprocessing
  tokenizer_utils.py          Tokenization edge cases

train.py        GPT training loop
generate.py     Text generation

foundations/    Neural network primitives built from scratch
  neuron.py, backprop.py, mlp.py, activations.py, loss.py,
  training_loop.py, dead_relu_detector.py, ...
```

## Quick Start

```bash
uv venv
uv pip install -r requirements.txt
uv run python main.py              # trains on Tiny Shakespeare, then samples text
uv run python main.py --steps 300  # quick run (~3 min on CPU)
uv run python sample.py --prompt "ROMEO:"  # generate from the saved model
```

`main.py` downloads Tiny Shakespeare on first run, builds a character vocabulary with
`data/vocab.py`, trains `model/gpt.py` with AdamW, saves the weights to `checkpoints/gpt.pt`
and prints a 500-character sample. `sample.py` loads that checkpoint to generate more text.
`train.py` and `generate.py` are the original course solutions, kept as reference.

## Course

This project was built by completing the [NeetCode ML Course](https://neetcode.io/practice?tab=coreSkills&topic=Machine+Learning):
- Math Foundations (gradient descent, activations, loss functions)
- Neural Networks from scratch (neuron, backprop, MLP)
- PyTorch fundamentals
- NLP pipeline (embeddings, tokenization, attention)
- Transformer architecture
- GPT model + text generation
