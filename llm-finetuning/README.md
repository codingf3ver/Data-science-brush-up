# LLM Fine-Tuning: LoRA vs QLoRA

Practical guide to parameter-efficient fine-tuning. Train 7B model on single GPU.

## What Problem Solve

**Full fine-tuning**: Update all 7B parameters = need 100GB+ VRAM = $$$

**LoRA**: Freeze base model, train small adapter matrices = 0.1% parameters = 16GB VRAM

**QLoRA**: LoRA + 4-bit quantization = 6GB VRAM = run on consumer GPU

## Architecture

```
Original Layer:           W (frozen 4096×4096)
                          ↓
LoRA adds:               W + (B·A)
                              ↑
                         B(4096×8) · A(8×4096)
                         Only train B,A (rank=8)

Memory:
- Original: 4096² × 2 bytes = 32MB
- LoRA: (4096×8 + 8×4096) × 2 = 128KB (250x smaller)
- QLoRA: Original in 4-bit, adapters in 16-bit
```

## Tech Stack

- **transformers** - HuggingFace model loading
- **peft** - LoRA implementation
- **bitsandbytes** - 4-bit quantization
- **accelerate** - Multi-GPU support
- **datasets** - Data loading
- **trl** - Training utilities

## Comparison

| Method | Memory | Speed | Quality |
|--------|--------|-------|---------|
| Full FT | 100GB | 1x | 100% |
| LoRA | 16GB | 1.2x | 95-98% |
| QLoRA | 6GB | 0.8x | 93-97% |

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Run comparison
python scripts/compare_methods.py

# Jupyter notebook
jupyter notebook notebooks/lora_qlora_demo.ipynb
```

## Files

- `notebooks/lora_qlora_demo.ipynb` - Interactive demo
- `scripts/train_lora.py` - LoRA training
- `scripts/train_qlora.py` - QLoRA training
- `scripts/compare_methods.py` - Side-by-side comparison
- `data/sample_dataset.json` - Example data
