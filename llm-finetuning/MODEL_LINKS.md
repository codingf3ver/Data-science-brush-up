# Model Download Links

## Small Models (Testing/Demo)

### TinyLlama 1.1B
```bash
# Auto-download via transformers
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Manual download
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0
```
**Size**: 2.2 GB  
**Memory**: 3-4 GB VRAM  
**Link**: https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0

### Phi-2 (2.7B)
```bash
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("microsoft/phi-2")
```
**Size**: 5.4 GB  
**Memory**: 6-8 GB VRAM  
**Link**: https://huggingface.co/microsoft/phi-2

### Gemma 2B
```bash
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("google/gemma-2b")
```
**Size**: 4.5 GB  
**Memory**: 5-7 GB VRAM  
**Link**: https://huggingface.co/google/gemma-2b

## 7B Models (Production)

### Llama 2 7B
```bash
# Requires HuggingFace token + Meta approval
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
```
**Size**: 13.5 GB  
**Memory**: Full FT: 60GB, LoRA: 18GB, QLoRA: 6GB  
**Link**: https://huggingface.co/meta-llama/Llama-2-7b-hf  
**Note**: Need approval at https://ai.meta.com/resources/models-and-libraries/llama-downloads/

### Llama 2 7B Chat
```bash
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-chat-hf")
```
**Size**: 13.5 GB  
**Link**: https://huggingface.co/meta-llama/Llama-2-7b-chat-hf

### Mistral 7B v0.1
```bash
model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.1")
```
**Size**: 14.5 GB  
**Memory**: Same as Llama  
**Link**: https://huggingface.co/mistralai/Mistral-7B-v0.1  
**Note**: Apache 2.0 license, no approval needed

### Mistral 7B Instruct
```bash
model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
```
**Link**: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2

## 13B Models

### Llama 2 13B
```bash
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-13b-hf")
```
**Size**: 26 GB  
**Memory**: QLoRA: 10GB, LoRA: 30GB  
**Link**: https://huggingface.co/meta-llama/Llama-2-13b-hf

## Setup HuggingFace CLI

```bash
# Install
pip install huggingface_hub

# Login (for gated models)
huggingface-cli login
# Paste token from https://huggingface.co/settings/tokens

# Download model
huggingface-cli download meta-llama/Llama-2-7b-hf

# Check cache location
ls ~/.cache/huggingface/hub/
```

## Download Script

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def download_model(model_name, cache_dir="./models"):
    """Download model and tokenizer"""
    print(f"Downloading {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )
    
    print(f"✓ Downloaded to {cache_dir}")
    return model, tokenizer

# Usage
download_model("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
```

## Quantized Models (Pre-quantized)

### TheBloke Quantized Models
Pre-quantized GGUF/GPTQ versions:

**Llama 2 7B GPTQ**:
```bash
model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Llama-2-7B-GPTQ",
    device_map="auto"
)
```
**Link**: https://huggingface.co/TheBloke/Llama-2-7B-GPTQ

**Mistral 7B GPTQ**:
**Link**: https://huggingface.co/TheBloke/Mistral-7B-v0.1-GPTQ

## Model Sizes Reference

| Model | Params | FP16 Size | 4-bit Size | Min VRAM (Inference) |
|-------|--------|-----------|------------|---------------------|
| TinyLlama | 1.1B | 2.2 GB | 0.6 GB | 3 GB |
| Phi-2 | 2.7B | 5.4 GB | 1.4 GB | 4 GB |
| Llama 2 | 7B | 13.5 GB | 3.5 GB | 6 GB |
| Llama 2 | 13B | 26 GB | 6.5 GB | 10 GB |
| Llama 2 | 70B | 140 GB | 35 GB | 48 GB |

## License Check

- **Llama 2**: Custom license, needs approval, commercial OK
- **Mistral**: Apache 2.0, fully open
- **Phi**: MIT, fully open  
- **Gemma**: Gemma license, commercial OK
- **TinyLlama**: Apache 2.0, fully open

## Recommended for Tutorial

**Start with**: TinyLlama (fast download, low memory)  
**Production**: Mistral 7B (no gating, Apache 2.0)  
**Best quality**: Llama 2 7B (after approval)

## Offline Download

```bash
# Download to specific location
export HF_HOME=/path/to/models
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0

# Or using Python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    cache_dir="./models"
)
```

## Direct Links (Manual Download)

**TinyLlama**: https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/main  
**Mistral 7B**: https://huggingface.co/mistralai/Mistral-7B-v0.1/tree/main  
**Llama 2 7B**: https://huggingface.co/meta-llama/Llama-2-7b-hf/tree/main

Click "Files and versions" tab, download all files to same directory.
