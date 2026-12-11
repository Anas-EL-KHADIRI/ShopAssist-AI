import time
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_DIR = "/workspace/processed"
OUTPUT_DIR = "/workspace/qwen-qlora-checkpoints"
FINAL_DIR = "/workspace/qwen-qlora-final"
PLOT_PATH = "/workspace/qlora_loss_curve.png"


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
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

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
        optim="paged_adamw_8bit",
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

    print("\n=== STARTING QLoRA TRAINING ===")
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    trainer.train()

    elapsed_min = (time.time() - start_time) / 60
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"\nQLoRA finished in {elapsed_min:.2f} min | Peak VRAM: {peak_vram_gb:.2f} GB")

    trainer.save_model(FINAL_DIR)
    tokenizer.save_pretrained(FINAL_DIR)
    print("Saved QLoRA adapters to:", FINAL_DIR)

    logs = pd.DataFrame(trainer.state.log_history)
    train_logs = logs.dropna(subset=["loss"])
    eval_logs = logs.dropna(subset=["eval_loss"])

    plt.figure(figsize=(8, 4))
    plt.plot(train_logs["epoch"], train_logs["loss"], label="Training Loss")
    plt.plot(eval_logs["epoch"], eval_logs["eval_loss"], marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("QLoRA Fine-Tuning: Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    print("Saved loss curve to:", PLOT_PATH)


if __name__ == "__main__":
    main()
