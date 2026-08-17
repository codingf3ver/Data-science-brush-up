# LoRA, QLoRA, PEFT & Rank Parameters Explained

## LoRA (Low-Rank Adaptation)

Standard fine-tuning updates ALL weights. LoRA freezes original weights, adds small trainable matrices.

### Matrix Math

**Original attention layer:**
```
Q = X · W_q    (X: input, W_q: query weights)
W_q size: [4096 × 4096] = 16M parameters
```

**LoRA splits update:**
```
Q = X · (W_q_frozen + B·A)

B: [4096 × 8]  = 32K params
A: [8 × 4096]  = 32K params
Total: 64K params (250x smaller!)
```

**Rank = 8** means bottleneck dimension. Info squeezed through 8 neurons instead of 4096.

---

## PEFT (Parameter-Efficient Fine-Tuning)

PEFT = umbrella term. Includes:
- **LoRA**: low-rank matrices (most popular)
- **Prefix tuning**: add learned prompts
- **Adapter layers**: small MLPs
- **Prompt tuning**: optimize embeddings

### Why LoRA Popular?

- No inference latency (merge adapters into weights)
- Clean separation (swap adapters for different tasks)
- Works well in practice

---

## QLoRA = LoRA + Quantization

### Quantization Basics

**Normal weights (fp16):**
```
Weight value: 0.3457291  (16 bits per number)
```

**NF4 quantized:**
```
Weight value: ≈0.35  (4 bits per number)
Memory: 4x smaller
```

### Key Innovations

1. **4-bit NormalFloat (NF4)**: Custom quantization for normal-distributed weights
2. **Double Quantization**: Even quantization constants get quantized
3. **Paged Optimizers**: Handle memory spikes

**Result:** 7B model needs 6GB instead of 28GB.

---

## Rank Parameter Deep Dive

Rank controls **capacity/memory trade-off**.

### Example with d=4096 (Llama dimension)

| Rank | Params per Layer | Total for 32 layers | Memory |
|------|------------------|---------------------|--------|
| 8    | 65K              | 2M                  | Low    |
| 16   | 131K             | 4M                  | Medium |
| 64   | 524K             | 17M                 | High   |

### Intuition

**Rank 8** = force all updates through 8-dimensional bottleneck
- Like compressing update to 8 key patterns
- Works for simple tasks (style, tone, basic facts)

**Rank 64** = 64-dimensional bottleneck
- More expressive update
- Needed for complex reasoning, domain knowledge

### Rule of Thumb

| Task Type | Rank | Example |
|-----------|------|---------|
| Simple | 8 | Chatbot personality |
| Medium | 16-32 | Instruction following |
| Complex | 64-128 | Domain expert, new language |

---

## LoRA Alpha (Scaling)

`lora_alpha` controls how much LoRA affects output.

```python
output = frozen_weights + (lora_alpha / rank) * B·A
```

**Typical:** `alpha = 2 * rank`

### Examples

```python
r=16, alpha=32  →  scaling = 32/16 = 2x
r=64, alpha=16  →  scaling = 16/64 = 0.25x
```

Higher alpha = stronger adaptation, but risk overfitting.

---

## Concrete Training Example

### Standard LoRA
```
Total params: 1.1B
Trainable: 4.5M (0.4%)
r=16, targets q/k/v/o projection layers
Memory: ~15GB for 7B model
```

### QLoRA
```
Total params: 1.1B (quantized to 4-bit)
Trainable: 18M (2.8%)
r=64 (can afford higher rank due to quantization savings)
Memory: ~6GB for 7B model
```

**Key insight:** More trainable params in QLoRA because base model compressed 4x, freeing memory for larger adapters.

---

## Target Modules

```python
target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
```

Attention has 4 weight matrices per layer:
- `q_proj`: query projection
- `k_proj`: key projection  
- `v_proj`: value projection
- `o_proj`: output projection

LoRA adds B·A to each. Could also target:
- `gate_proj`, `up_proj`, `down_proj` (FFN layers)
- **Trade-off:** more targets = more params but better quality

---

## Memory Comparison (7B Model)

| Method | Memory | Trainable % | Speed | Quality | Use Case |
|--------|--------|-------------|-------|---------|----------|
| Full FT | 28 GB | 100% | 1.0x | 100% | Max quality, unlimited budget |
| LoRA | 15 GB | 0.1% | 1.2x | 95-98% | Production use, good GPUs |
| QLoRA | 6 GB | 0.2% | 0.8x | 93-97% | Consumer GPUs, research |

---

## When to Use What

### LoRA (r=8-16)
- **Hardware:** 12-24GB GPU
- **Speed:** Fast training
- **Use case:** Instruction tuning, style adaptation

### QLoRA (r=32-64)
- **Hardware:** 6-12GB GPU (RTX 3060, 4060)
- **Speed:** Slightly slower
- **Use case:** Consumer hardware, limited budget

### Full Fine-tune
- **Hardware:** Cluster, 100GB+ VRAM
- **Use case:** Absolute max quality, small models (<1B params)

---

## Configuration Examples

### Task: Chatbot Personality (Simple)
```python
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
)
```

### Task: Instruction Following (Medium)
```python
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
```

### Task: Domain Expert (Complex)
```python
lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                    "gate_proj", "up_proj", "down_proj"],
)
```

---

## Key Takeaways

1. **LoRA trains <0.1% of parameters** with minimal quality loss
2. **QLoRA enables 7B models on 6GB GPUs**
3. **Higher rank = more capacity but more memory**
4. **Rank 8 for simple tasks, 64+ for complex**
5. **Alpha typically 2x rank for balanced scaling**
6. **Target more modules for better quality at cost of memory**
7. **Adapters can be merged for deployment**

---

*Generated from LoRA/QLoRA demonstration notebook*
