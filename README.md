# Colab Shakespeare Trainer

This folder contains a Google Colab-ready starter version of the TinyShakespeare Transformer project.

## Goal

The goal is to build, train, and analyze a decoder-only Transformer language model that learns to generate text in the style of Shakespeare. The model uses the TinyShakespeare dataset and a local LLaMA 2 tokenizer.

The assignment focuses on implementing the core pieces of a Transformer:

- Token embedding
- Rotary positional embedding, also called RoPE
- Layer normalization
- Masked causal self-attention
- Feed-forward network
- Decoder Transformer blocks
- Autoregressive generation
- Parameter counting and rough FLOP estimates

## Files

- `TinyShakespeare_Trainer_Colab.ipynb`: Colab notebook with setup code, data loading utilities, and skeleton functions/classes to complete.
- `input.txt`: TinyShakespeare text dataset.
- `llama2-tokenizer/`: Local tokenizer files used by `AutoTokenizer.from_pretrained`.

## How to Use in Google Colab

1. Upload the whole `colab_shakespeare_trainer` folder to Google Drive.
2. Open `TinyShakespeare_Trainer_Colab.ipynb` in Google Colab.
3. In Colab, use `Runtime > Change runtime type > T4 GPU` or another available GPU.
4. Run the setup cells.
5. Implement each `TODO` section in the notebook.
6. Run the training cell.
7. Generate sample text from prompts near the end of the notebook.

## Suggested Starting Hyperparameters

These settings are small enough for experimentation:

```python
max_seq_len = 128
batch_size = 32
d_model = 256
n_heads = 4
n_layers = 6
dropout = 0.1
learning_rate = 3e-4
max_iters = 500
```

Keep this rule:

```python
d_model % n_heads == 0
```

## Expected Workflow

1. Confirm the tokenizer and dataset load.
2. Implement `LayerNorm`.
3. Implement RoPE helper logic.
4. Implement masked self-attention.
5. Implement the feed-forward network and decoder block.
6. Implement the full `Shakespeare` model forward pass.
7. Train for a short run and inspect loss.
8. Generate several short samples.

Short runs will produce rough text. Better samples require longer training, a larger model, or both.
