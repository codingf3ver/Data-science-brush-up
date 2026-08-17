"""
Compare Fine-Tuning Methods

Side-by-side comparison of Full FT, LoRA, and QLoRA
Measures memory, speed, and quality
"""

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig
import pandas as pd


def measure_memory():
    """Get current GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        return allocated, reserved
    return 0, 0


def benchmark_full_finetune(model_name):
    """Full fine-tuning baseline"""
    print("\n📊 Full Fine-Tuning")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start = time.time()

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
        )

        # Count trainable params
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())

        load_time = time.time() - start
        mem_alloc, mem_reserved = measure_memory()
        peak_mem = torch.cuda.max_memory_allocated() / 1e9

        return {
            "Method": "Full Fine-Tune",
            "Trainable Params": f"{trainable:,}",
            "Total Params": f"{total:,}",
            "Trainable %": f"{100 * trainable / total:.2f}%",
            "Memory (GB)": f"{mem_alloc:.2f}",
            "Peak Memory (GB)": f"{peak_mem:.2f}",
            "Load Time (s)": f"{load_time:.2f}",
            "Success": "✅"
        }

    except Exception as e:
        return {
            "Method": "Full Fine-Tune",
            "Trainable Params": "N/A",
            "Total Params": "N/A",
            "Trainable %": "N/A",
            "Memory (GB)": "OOM",
            "Peak Memory (GB)": "OOM",
            "Load Time (s)": "N/A",
            "Success": f"❌ {str(e)[:50]}"
        }


def benchmark_lora(model_name, rank=8):
    """LoRA fine-tuning"""
    print("\n📊 LoRA Fine-Tuning")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start = time.time()

    try:
        # Load base model
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
        )

        # Apply LoRA
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

        # Count params
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())

        load_time = time.time() - start
        mem_alloc, mem_reserved = measure_memory()
        peak_mem = torch.cuda.max_memory_allocated() / 1e9

        return {
            "Method": f"LoRA (rank={rank})",
            "Trainable Params": f"{trainable:,}",
            "Total Params": f"{total:,}",
            "Trainable %": f"{100 * trainable / total:.4f}%",
            "Memory (GB)": f"{mem_alloc:.2f}",
            "Peak Memory (GB)": f"{peak_mem:.2f}",
            "Load Time (s)": f"{load_time:.2f}",
            "Success": "✅"
        }

    except Exception as e:
        return {
            "Method": f"LoRA (rank={rank})",
            "Trainable Params": "N/A",
            "Total Params": "N/A",
            "Trainable %": "N/A",
            "Memory (GB)": "Error",
            "Peak Memory (GB)": "Error",
            "Load Time (s)": "N/A",
            "Success": f"❌ {str(e)[:50]}"
        }


def benchmark_qlora(model_name, rank=64):
    """QLoRA fine-tuning"""
    print("\n📊 QLoRA Fine-Tuning")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start = time.time()

    try:
        # 4-bit config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        # Load quantized model
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
        )

        # Prepare for training
        model = prepare_model_for_kbit_training(model)

        # Apply LoRA
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

        # Count params
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())

        load_time = time.time() - start
        mem_alloc, mem_reserved = measure_memory()
        peak_mem = torch.cuda.max_memory_allocated() / 1e9

        return {
            "Method": f"QLoRA (rank={rank})",
            "Trainable Params": f"{trainable:,}",
            "Total Params": f"{total:,}",
            "Trainable %": f"{100 * trainable / total:.4f}%",
            "Memory (GB)": f"{mem_alloc:.2f}",
            "Peak Memory (GB)": f"{peak_mem:.2f}",
            "Load Time (s)": f"{load_time:.2f}",
            "Success": "✅"
        }

    except Exception as e:
        return {
            "Method": f"QLoRA (rank={rank})",
            "Trainable Params": "N/A",
            "Total Params": "N/A",
            "Trainable %": "N/A",
            "Memory (GB)": "Error",
            "Peak Memory (GB)": "Error",
            "Load Time (s)": "N/A",
            "Success": f"❌ {str(e)[:50]}"
        }


def run_comparison(model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
    """
    Run full comparison

    Using TinyLlama for demo - change to Llama-2-7b for real test
    """
    print(f"\n{'='*60}")
    print(f"Fine-Tuning Methods Comparison")
    print(f"Model: {model_name}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"{'='*60}")

    results = []

    # Full fine-tuning
    results.append(benchmark_full_finetune(model_name))

    # LoRA variants
    for rank in [8, 16, 32]:
        results.append(benchmark_lora(model_name, rank=rank))

    # QLoRA variants
    for rank in [16, 32, 64]:
        results.append(benchmark_qlora(model_name, rank=rank))

    # Display results
    df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(df.to_string(index=False))
    print("\n")

    # Save to CSV
    df.to_csv("benchmark_results.csv", index=False)
    print("✅ Results saved to benchmark_results.csv")

    return df


def compare_inference_speed(model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
    """Compare inference speed"""
    from peft import AutoPeftModelForCausalLM

    print("\n📊 Inference Speed Comparison")

    prompt = "What is machine learning?"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    results = []

    # Test each method (assuming models are trained and saved)
    methods = [
        ("LoRA", "./models/lora_model"),
        ("QLoRA", "./models/qlora_model"),
    ]

    for method, path in methods:
        try:
            torch.cuda.synchronize()
            start = time.time()

            model = AutoPeftModelForCausalLM.from_pretrained(
                path,
                device_map="auto",
            )

            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=50)

            torch.cuda.synchronize()
            elapsed = time.time() - start

            tokens_per_sec = 50 / elapsed

            results.append({
                "Method": method,
                "Time (s)": f"{elapsed:.3f}",
                "Tokens/sec": f"{tokens_per_sec:.1f}"
            })

        except Exception as e:
            print(f"❌ {method}: {e}")

    if results:
        df = pd.DataFrame(results)
        print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("❌ CUDA not available. Benchmark requires GPU.")
        exit(1)

    # Run comparison
    # Use TinyLlama for quick demo, or Llama-2-7b for real comparison
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    # model_name = "meta-llama/Llama-2-7b-hf"  # Uncomment for 7B model

    df = run_comparison(model_name)

    # Inference speed (requires trained models)
    # compare_inference_speed(model_name)
