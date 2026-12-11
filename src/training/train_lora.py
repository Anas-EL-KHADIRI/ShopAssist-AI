import time
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_DIR = "/workspace/processed"
OUTPUT_DIR = "/workspace/qwen-lora-checkpoints"
FINAL_DIR = "/workspace/qwen-lora-final"
PLOT_PATH = "/workspace/lora_loss_curve.png"

SYSTEM_PROMPT = (
    "You are ShopAssist AI, a helpful and polite e-commerce customer support assistant. "
    "Help customers clearly with orders, payments, refunds, deliveries, and account issues."
)


def generate_reply(model, tokenizer, user_msg, max_new_tokens=150):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    print("PyTorch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0))

    dataset = load_dataset(
        "json",
        data_files={
            "train": f"{DATA_DIR}/train.jsonl",
            "validation": f"{DATA_DIR}/val.jsonl",
        },
    )
    print(dataset)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== ÉTAPE 2: MODEL INSPECTION ===")
    print(f"Total parameters:     {total_params:,} ({total_params / 1e9:.2f}B)")
    print(f"Architecture:         {model.config.architectures}")
    print(f"Hidden layers:        {model.config.num_hidden_layers}")
    print(f"Hidden size:          {model.config.hidden_size}")
    print(f"Attention heads (Q):  {model.config.num_attention_heads}")
    print(f"KV heads (GQA):       {model.config.num_key_value_heads}")
    print(f"Vocab size:           {model.config.vocab_size}")

    test_prompt = "I want to cancel my order {{Order Number}}"
    print("\n=== BASE MODEL RESPONSE ===")
    print(generate_reply(model, tokenizer, test_prompt))

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        dataset_text_field="text",
        max_length=512,
        num_train_epochs=10,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=lora_config,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.model.print_trainable_parameters()

    print("\n=== STARTING LoRA TRAINING ===")
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    trainer.train()

    elapsed_min = (time.time() - start_time) / 60
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"\nTraining finished in {elapsed_min:.2f} min | Peak VRAM: {peak_vram_gb:.2f} GB")

    trainer.save_model(FINAL_DIR)
    tokenizer.save_pretrained(FINAL_DIR)
    print("Saved LoRA adapters to:", FINAL_DIR)

    logs = pd.DataFrame(trainer.state.log_history)
    train_logs = logs.dropna(subset=["loss"])
    eval_logs = logs.dropna(subset=["eval_loss"])

    plt.figure(figsize=(8, 4))
    plt.plot(train_logs["epoch"], train_logs["loss"], label="Training Loss")
    plt.plot(eval_logs["epoch"], eval_logs["eval_loss"], marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("LoRA Fine-Tuning: Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    print("Saved loss curve to:", PLOT_PATH)

    trainer.model.eval()
    print("\n=== LoRA MODEL RESPONSE ===")
    print(generate_reply(trainer.model, tokenizer, test_prompt))


if __name__ == "__main__":
    main()
