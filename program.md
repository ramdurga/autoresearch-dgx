# AutoAI Research Program — Spark DGX (GB10)

## Hardware

- NVIDIA GB10 (Spark DGX), SM 12.1
- No flash-attn3 support (uses PyTorch SDPA fallback)
- No torch.compile support (uses eager mode)
- Adjust batch sizes and model depth for available VRAM

## Goal

Minimize **val_bpb** (validation bits-per-byte). Lower is better.

## Constraints

- Training runs for exactly **5 minutes** (wall clock)
- Only modify `train.py`
- `prepare.py` is read-only
- No new dependencies
- VRAM is a soft constraint — some increase is OK for meaningful val_bpb gains

## What to experiment with

Anything in train.py is fair game:

- **Architecture**: depth, width, aspect ratio, head count, window patterns
- **Optimizer**: learning rates (embedding, unembedding, matrix, scalar), betas, weight decay
- **Training**: batch size, gradient accumulation, warmup/warmdown ratios
- **Activation functions**: ReLU squared vs alternatives
- **Attention**: window patterns (SSSL, SSLL, etc.), sliding window sizes
- **Initialization**: weight init strategies
- **Regularization**: dropout, weight decay schedules

## GB10-specific considerations

Since this GPU runs without flash-attn3 and torch.compile:
- Experiment with smaller models that train faster in eager mode
- Batch size tuning is critical — find the sweet spot for this GPU's memory
- SDPA attention may benefit from different head dimensions than flash-attn3
- Consider architectures that are less dependent on kernel fusion

## Simplicity criterion

All else being equal, simpler is better. A small improvement that adds ugly
complexity is not worth it. Removing something and getting equal or better
results is a great outcome.
