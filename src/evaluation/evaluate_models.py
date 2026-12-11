import gc
import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import evaluate

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_DIR = "/workspace/processed"
LORA_DIR = "/workspace/qwen-lora-final"
QLORA_DIR = "/workspace/qwen-qlora-final"
METRICS_CSV = "/workspace/comparison_metrics.csv"
HUMAN_CSV = "/workspace/human_evaluation_samples.csv"
EVAL_SAMPLES = 100

SYSTEM_PROMPT = (
    "You are ShopAssist AI, a helpful and polite e-commerce customer support assistant. "
    "Help customers clearly with orders, payments, refunds, deliveries, and account issues."
)


def generate_predictions(model, tokenizer, prompts, max_new_tokens=150):
    model.eval()
    preds = []
    for i, msg in enumerate(prompts, 1):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": msg},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        preds.append(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
        if i % 25 == 0 or i == len(prompts):
            print(f"  Generated {i}/{len(prompts)}")
    return preds


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    test_ds = load_dataset("json", data_files={"test": f"{DATA_DIR}/test.jsonl"})["test"]
    test_subset = test_ds.shuffle(seed=42).select(range(EVAL_SAMPLES))
    instructions = list(test_subset["instruction"])
    references = list(test_subset["response"])

    results_preds = {}

    print("\n=== 1/3 Evaluating BASE model ===")
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
    results_preds["Base"] = generate_predictions(base_model, tokenizer, instructions)

    print("\n=== 2/3 Evaluating LoRA model ===")
    lora_model = PeftModel.from_pretrained(base_model, LORA_DIR)
    results_preds["LoRA"] = generate_predictions(lora_model, tokenizer, instructions)
    del lora_model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== 3/3 Evaluating QLoRA model ===")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    qlora_base = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="auto")
    qlora_model = PeftModel.from_pretrained(qlora_base, QLORA_DIR)
    results_preds["QLoRA"] = generate_predictions(qlora_model, tokenizer, instructions)
    del qlora_model, qlora_base
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Computing BLEU, ROUGE, BERTScore ===")
    bleu = evaluate.load("sacrebleu")
    rouge = evaluate.load("rouge")
    bertscore = evaluate.load("bertscore")

    rows = []
    for name, preds in results_preds.items():
        b = bleu.compute(predictions=preds, references=[[r] for r in references])["score"]
        r = rouge.compute(predictions=preds, references=references)
        bs = bertscore.compute(predictions=preds, references=references, lang="en")
        rows.append({
            "Model": name,
            "BLEU": round(b, 2),
            "ROUGE-1": round(r["rouge1"] * 100, 2),
            "ROUGE-2": round(r["rouge2"] * 100, 2),
            "ROUGE-L": round(r["rougeL"] * 100, 2),
            "BERTScore-F1": round(sum(bs["f1"]) / len(bs["f1"]) * 100, 2),
        })

    metrics_df = pd.DataFrame(rows)
    print("\n=== COMPARATIVE EVALUATION RESULTS ===")
    print(metrics_df.to_string(index=False))
    metrics_df.to_csv(METRICS_CSV, index=False)

    human_df = pd.DataFrame({
        "instruction": instructions,
        "reference": references,
        "base_response": results_preds["Base"],
        "lora_response": results_preds["LoRA"],
        "qlora_response": results_preds["QLoRA"],
    })
    human_df.to_csv(HUMAN_CSV, index=False)
    print(f"\nSaved metrics to {METRICS_CSV} and human review samples to {HUMAN_CSV}")


if __name__ == "__main__":
    main()
