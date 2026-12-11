import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_DIR = "models/lora/qwen-lora-final"
SYSTEM_PROMPT = (
    "You are ShopAssist AI, a helpful and polite e-commerce customer support assistant. "
    "Help customers clearly with orders, payments, refunds, deliveries, and account issues."
)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Loading ShopAssist AI on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, LORA_DIR).to(device)
    model.eval()
    print("Ready! Type 'exit' to quit.\n")

    while True:
        user_msg = input("You: ").strip()
        if not user_msg:
            continue
        if user_msg.lower() in {"exit", "quit"}:
            break

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=200, do_sample=False)

        reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\nShopAssist AI: {reply}\n")


if __name__ == "__main__":
    main()
