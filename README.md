# GPT-2 Small (124M) from Scratch in PyTorch

A from-scratch PyTorch implementation of the GPT-2 architecture: data pipeline, causal multi-head attention, transformer blocks, training loop and text generation. To verify the implementation, OpenAI's official pretrained GPT-2 (124M) weights are loaded into the same model class and used to generate text.

## Highlights

- **Architecture built from components:** causal multi-head attention, pre-LayerNorm transformer blocks, GELU feed-forward layers, learned positional embeddings and weight tying.
- **Training pipeline:** BPE tokenization with `tiktoken`, sliding-window dataset, AdamW training loop with periodic evaluation, loss curves and checkpointing.
- **Decoding strategies:** greedy decoding, temperature scaling and top-k sampling.
- **Pretrained weight loading:** maps OpenAI's TensorFlow checkpoint (fused QKV matrices, transposed Conv1D weights) onto the custom PyTorch layers, with shape checks on every tensor.

## Results

Pretraining the 124M-parameter model from scratch on *The Verdict* (~5k tokens, 10 epochs) brings the training loss from about 11 down to about 0.4, while the validation loss levels off around 6. That gap is expected: the dataset is tiny compared to the model, so the model memorizes it. With OpenAI's pretrained weights loaded, the same architecture produces fluent English text, confirming that the implementation matches the original GPT-2.

## How to run

```bash
pip install torch tiktoken matplotlib numpy tqdm tensorflow
jupyter notebook gpt2_124m_from_scratch.ipynb
```

Or open the notebook in Google Colab with a GPU runtime. TensorFlow is only needed for Part 7 (loading OpenAI's checkpoint). Training takes about a minute on a GPU and 15–20 minutes on a CPU.