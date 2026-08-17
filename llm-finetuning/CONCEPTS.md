# LoRA & QLoRA: Deep Dive

## Problem Statement

**Challenge**: Fine-tune 7B parameter LLM  
**Traditional approach**: Update all 7B parameters  
**Resource requirement**: 100GB+ VRAM, A100 GPU, $$$  
**Solution**: Parameter-efficient fine-tuning

## LoRA (Low-Rank Adaptation)

### Core Idea

Instead of updating full weight matrix W (d×d):
```
Forward pass: h = W·x
Update: W_new = W + ΔW
Problem: ΔW has d² parameters
```

LoRA decomposes update into low-rank matrices:
```
Forward pass: h = (W + BA)·x
where:
  W: frozen original weights (d×d)
  B: trainable adapter (d×r)
  A: trainable adapter (r×d)
  r: rank (typically 8-64)
```

### Math Behind LoRA

**Hypothesis**: Weight updates during fine-tuning have low "intrinsic rank"

**Proof**: Research shows fine-tuning weight changes live in low-dimensional subspace

**Implementation**:
```python
# Original layer
output = W @ x  # (d,d) @ (d,1) = (d,1)

# With LoRA
output = W @ x + (B @ A) @ x
       = (W + BA) @ x

# During training:
# - W stays frozen (no gradient)
# - Only B, A get gradients
# - Effective parameters: 2*d*r instead of d²
```

### Parameter Count

For transformer layer with d=4096, r=8:

**Original**: 4096² = 16,777,216 params  
**LoRA**: 2 × 4096 × 8 = 65,536 params  
**Reduction**: 256x fewer parameters

For full 7B model with LoRA on all attention layers:
- Original trainable: ~7B
- LoRA trainable: ~4-8M (0.1%)

### Memory Breakdown

**Full Fine-Tuning (7B model)**:
- Model weights (FP16): 14 GB
- Gradients (FP16): 14 GB
- Optimizer states (Adam): 28 GB
- Activations: 4-8 GB
- **Total: ~60-64 GB**

**LoRA (7B model, rank=8)**:
- Model weights (FP16, frozen): 14 GB
- Adapter weights (FP16): 16 MB
- Adapter gradients (FP16): 16 MB
- Optimizer states (adapters only): 32 MB
- Activations: 4-8 GB
- **Total: ~18-22 GB**

### Training Efficiency

**Forward Pass**:
```
Standard: O(d²)
LoRA: O(d² + 2dr) ≈ O(d²) for small r
Overhead: minimal
```

**Backward Pass**:
```
Gradient computation: Only through B, A
Memory for gradients: 2dr instead of d²
Speed: 1.2x faster (fewer gradients)
```

## QLoRA (Quantized LoRA)

### Innovation Stack

QLoRA adds three innovations to LoRA:

#### 1. 4-bit NormalFloat (NF4) Quantization

**Problem**: Standard 4-bit quantization loses too much precision

**Insight**: Neural network weights follow approximate normal distribution

**NF4 Solution**: Custom quantization optimized for normal distribution
```
Standard 4-bit: uniform bins [-8, -7, ..., 7, 8]
NF4: non-uniform bins with more precision near zero

Bins optimized for N(0,1):
[-1.0, -0.6961928009986877, -0.5250730514526367, ...]
```

**Code**:
```python
def quantize_nf4(tensor):
    # Normalize to N(0,1)
    absmax = tensor.abs().max()
    normalized = tensor / (absmax + 1e-8)
    
    # Quantize using NF4 lookup table
    quantized = map_to_nf4_bins(normalized)
    
    # Store: quantized values + absmax scalar
    return quantized, absmax

# Memory: 0.25 bytes per weight + 1 scalar per tensor
```

#### 2. Double Quantization

**Problem**: Each tensor needs FP32 absmax scalar (overhead)

**Solution**: Quantize the quantization constants

```python
# Single quantization
weights_4bit = quantize(weights_fp16)  # 4 bits/weight
absmax_fp32 = compute_absmax(weights_fp16)  # 32 bits

# Double quantization
weights_4bit = quantize(weights_fp16)  # 4 bits/weight
absmax_8bit = quantize(absmax_fp32)  # 8 bits instead of 32
absmax_of_absmax_fp32 = ...  # Single FP32 for entire layer

# Savings: 24 bits per quantization block
```

#### 3. Paged Optimizers

**Problem**: GPU memory spikes during gradient updates

**Solution**: Use unified memory (CPU+GPU) with paging
```python
# When GPU memory runs out:
1. Page optimizer states to CPU
2. Load only needed states for current batch
3. Update
4. Page back

# Enables training in limited memory
```

### QLoRA Memory Calculation

**7B Model with QLoRA (rank=64)**:

Base model (4-bit):
```
7B params × 0.5 bytes/param = 3.5 GB
```

LoRA adapters (FP16):
```
Adapters: 2 × d × r × num_layers × 2 bytes
       = 2 × 4096 × 64 × 32 × 2
       ≈ 32 MB
```

Optimizer (8-bit paged):
```
Adam states for adapters: 2 × adapter_size × 1 byte
                        ≈ 64 MB
```

Activations (mixed precision):
```
Batch size dependent: ~1-2 GB
```

**Total: ~5-6 GB**

## Comparison Matrix

| Aspect | Full FT | LoRA | QLoRA |
|--------|---------|------|-------|
| **Memory** |
| 7B model | 60 GB | 18 GB | 6 GB |
| Required GPU | A100 80GB | A100 40GB | RTX 3090 |
| **Parameters** |
| Trainable | 7B (100%) | 8M (0.1%) | 16M (0.2%) |
| Storage | 14 GB | 14 GB + 16 MB | 3.5 GB + 32 MB |
| **Speed** |
| Training | 1.0x | 1.2x | 0.8x |
| Inference | 1.0x | 1.0x | 0.9x |
| **Quality** |
| Accuracy | 100% | 95-98% | 93-97% |
| Convergence | Fast | Fast | Medium |
| **Practical** |
| Cost/hour | $3-5 | $1-2 | $0.5-1 |
| Setup | Complex | Medium | Medium |
| Flexibility | High | High | Medium |

## Hyperparameter Guide

### LoRA Rank Selection

```
Task Complexity → Recommended Rank

Simple classification:     r = 4-8
Language understanding:    r = 8-16
Generation tasks:          r = 16-32
Complex reasoning:         r = 32-64
Domain transfer:           r = 64-128
```

**Memory per rank** (7B model):
```
r=8:   4 MB adapters
r=16:  8 MB adapters
r=32:  16 MB adapters
r=64:  32 MB adapters
```

### Alpha (Scaling Factor)

```python
# Alpha controls adapter contribution
output = W @ x + (alpha/r) * B @ A @ x

# Guidelines:
alpha = r:     standard scaling
alpha = 2*r:   stronger adapter influence
alpha = r/2:   weaker adapter influence

# Common: alpha = 2*r for rank < 32
```

### Target Modules

**Llama/Mistral**:
```python
target_modules = [
    "q_proj",    # Query projection
    "k_proj",    # Key projection
    "v_proj",    # Value projection
    "o_proj",    # Output projection
    "gate_proj", # FFN gate
    "up_proj",   # FFN up
    "down_proj", # FFN down
]
```

**Memory vs Coverage**:
```
Attention only (q,k,v,o):     ~50% coverage, low memory
+ FFN (gate,up,down):         ~80% coverage, medium memory
+ All linear layers:          ~95% coverage, high memory
```

## Practical Tips

### When LoRA Fails

1. **Task very different from pretrain**:
   - Solution: Increase rank or use full fine-tuning
   
2. **Need to change vocabulary**:
   - Solution: LoRA can't add tokens, full FT needed
   
3. **Catastrophic forgetting important**:
   - Solution: LoRA naturally preserves base knowledge

### QLoRA Gotchas

1. **First forward pass slow**:
   - Dequantization overhead
   - Normal after warmup

2. **Slight quality drop**:
   - 2-3% accuracy loss typical
   - Test if acceptable for use case

3. **Inference deployment**:
   - Merge adapters for production
   - Deploy 4-bit or FP16 merged model

## Code Patterns

### Load for Training

```python
# LoRA
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b",
    torch_dtype=torch.float16,
    device_map="auto"
)

# QLoRA
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b",
    quantization_config=bnb_config,
    device_map="auto"
)
```

### Merge for Deployment

```python
# Load trained adapter
from peft import AutoPeftModelForCausalLM

model = AutoPeftModelForCausalLM.from_pretrained(
    "./checkpoint",
    device_map="auto"
)

# Merge
merged = model.merge_and_unload()

# Save as standard model
merged.save_pretrained("./merged_model")
```

### Multi-GPU Training

```python
from accelerate import Accelerator

accelerator = Accelerator()
model, optimizer, dataloader = accelerator.prepare(
    model, optimizer, dataloader
)

# LoRA/QLoRA work with FSDP, DeepSpeed automatically
```

## Research Papers

**LoRA**: [Hu et al., 2021](https://arxiv.org/abs/2106.09685)  
**QLoRA**: [Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)  
**Quantization**: [Dettmers et al., 2022](https://arxiv.org/abs/2208.07339)

## Cost Analysis

Training Llama-2-7B for 3 epochs on Alpaca dataset:

| Method | GPU | Time | Cost | Quality |
|--------|-----|------|------|---------|
| Full FT | A100 80GB | 24h | $72 | 100% |
| LoRA | A100 40GB | 20h | $30 | 97% |
| QLoRA | RTX 3090 | 27h | $15 | 95% |

**ROI Sweet Spot**: LoRA for production, QLoRA for research/prototyping
