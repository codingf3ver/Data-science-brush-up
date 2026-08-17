"""
LoRA Fine-Tuning Script

Memory efficient fine-tuning using Low-Rank Adaptation.
Freezes base model, trains small adapter matrices.
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset
import os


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


def load_model_and_tokenizer(model_name):
    """Load base model in FP16"""
    print(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    return model, tokenizer


def setup_lora(model, rank=8, alpha=16, dropout=0.05):
    """
    Setup LoRA adapters

    Args:
        rank: LoRA rank (lower = fewer params, faster but less expressive)
        alpha: Scaling factor (typically 2*rank)
        dropout: Dropout for regularization
    """
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,  # Rank of update matrices
        lora_alpha=alpha,  # Scaling factor
        lora_dropout=dropout,
        target_modules=[  # Which layers to apply LoRA
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    print_trainable_parameters(model)

    return model


def prepare_dataset(tokenizer, max_length=512):
    """Load and tokenize dataset"""
    # Using Alpaca dataset as example
    dataset = load_dataset("tatsu-lab/alpaca", split="train[:1000]")  # Small subset for demo

    def tokenize_function(examples):
        # Format: instruction + input -> output
        prompts = []
        for instruction, input_text, output in zip(
            examples["instruction"],
            examples["input"],
            examples["output"]
        ):
            if input_text:
                prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
            else:
                prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
            prompts.append(prompt)

        return tokenizer(
            prompts,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )

    return tokenized_dataset


def train_lora(
    model_name="meta-llama/Llama-2-7b-hf",
    output_dir="./models/lora_model",
    rank=8,
    epochs=3,
    batch_size=4,
    learning_rate=2e-4,
):
    """Main training function"""

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(model_name)

    # Setup LoRA
    model = setup_lora(model, rank=rank)

    # Prepare data
    train_dataset = prepare_dataset(tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        fp16=True,  # Mixed precision training
        logging_steps=10,
        save_strategy="epoch",
        optim="adamw_torch",
        warmup_steps=100,
        report_to=["tensorboard"],
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )

    # Train
    print("\n🚀 Starting LoRA training...")
    print(f"Memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    trainer.train()

    # Save
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\n✅ Training complete! Model saved to {output_dir}")
    print(f"Final memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


def test_inference(model_path, prompt="What is machine learning?"):
    """Test fine-tuned model"""
    from peft import AutoPeftModelForCausalLM

    print("\n🔮 Testing inference...")

    model = AutoPeftModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=100)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(f"Prompt: {prompt}")
    print(f"Response: {response}")


if __name__ == "__main__":
    # Check CUDA
    if not torch.cuda.is_available():
        print("⚠️  CUDA not available. CPU training will be very slow.")

    # Train
    train_lora(
        model_name="meta-llama/Llama-2-7b-hf",  # Change to your model
        rank=8,  # Lower rank = less memory
        epochs=1,  # Quick demo
    )

    # Test
    # test_inference("./models/lora_model")
