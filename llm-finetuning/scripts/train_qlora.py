"""
QLoRA Fine-Tuning Script

Quantized LoRA: 4-bit base model + 16-bit adapters
Fits 7B model in 6GB VRAM.
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from trl import SFTTrainer


def print_trainable_parameters(model):
    """Show parameter efficiency"""
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    print(f"Trainable params: {trainable_params:,} || All params: {all_param:,} || "
          f"Trainable%: {100 * trainable_params / all_param:.4f}%")


def load_quantized_model(model_name):
    """
    Load model in 4-bit quantization

    NF4: 4-bit NormalFloat - optimal for weights with normal distribution
    """
    print(f"Loading quantized model: {model_name}")

    # 4-bit config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,  # Enable 4-bit loading
        bnb_4bit_quant_type="nf4",  # NormalFloat4 quantization
        bnb_4bit_compute_dtype=torch.bfloat16,  # Compute in bfloat16
        bnb_4bit_use_double_quant=True,  # Nested quantization for extra memory savings
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def setup_qlora(model, rank=64, alpha=16):
    """
    Setup QLoRA

    Higher rank than regular LoRA - cheap because base model quantized
    """
    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=rank,  # Rank - can be higher with QLoRA
        lora_alpha=alpha,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    print_trainable_parameters(model)

    return model


def format_instruction(example):
    """Format example for instruction tuning"""
    instruction = example["instruction"]
    input_text = example["input"]
    output = example["output"]

    if input_text:
        text = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
    else:
        text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"

    return text


def train_qlora(
    model_name="meta-llama/Llama-2-7b-hf",
    output_dir="./models/qlora_model",
    rank=64,
    epochs=3,
    batch_size=4,
    learning_rate=2e-4,
    max_length=512,
):
    """Main QLoRA training"""

    # Load quantized model
    model, tokenizer = load_quantized_model(model_name)

    # Setup QLoRA
    model = setup_qlora(model, rank=rank)

    # Load dataset
    dataset = load_dataset("tatsu-lab/alpaca", split="train[:1000]")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,  # Save memory
        learning_rate=learning_rate,
        logging_steps=10,
        save_strategy="epoch",
        optim="paged_adamw_8bit",  # 8-bit optimizer
        warmup_steps=100,
        bf16=True,  # bfloat16 training
        report_to=["tensorboard"],
    )

    # SFT Trainer (Supervised Fine-Tuning)
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        formatting_func=format_instruction,
        max_seq_length=max_length,
        packing=False,
    )

    # Train
    print("\n🚀 Starting QLoRA training...")
    print(f"Memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    trainer.train()

    # Save
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\n✅ Training complete! Model saved to {output_dir}")
    print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


def merge_and_save(adapter_path, output_path):
    """
    Merge LoRA weights back into base model

    Optional: For deployment, merge adapters into full model
    """
    from peft import AutoPeftModelForCausalLM

    print("\n🔄 Merging LoRA weights...")

    model = AutoPeftModelForCausalLM.from_pretrained(
        adapter_path,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # Merge
    merged_model = model.merge_and_unload()

    # Save
    merged_model.save_pretrained(output_path)
    print(f"✅ Merged model saved to {output_path}")


def test_inference(model_path):
    """Test QLoRA model"""
    from peft import AutoPeftModelForCausalLM

    model = AutoPeftModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    prompt = "### Instruction:\nExplain quantum computing in simple terms.\n\n### Response:\n"

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.7,
        do_sample=True,
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\n{response}")


if __name__ == "__main__":
    # Check GPU
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires CUDA GPU")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Train
    train_qlora(
        model_name="meta-llama/Llama-2-7b-hf",
        rank=64,  # Higher rank OK with quantization
        epochs=1,  # Quick demo
    )

    # Test
    # test_inference("./models/qlora_model")

    # Optional: merge adapters for deployment
    # merge_and_save("./models/qlora_model", "./models/qlora_merged")
