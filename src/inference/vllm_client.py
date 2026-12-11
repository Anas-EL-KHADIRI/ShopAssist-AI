from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

MODEL_NAME = "/workspace/qwen-shopassist-merged"
SYSTEM_PROMPT = (
    "You are ShopAssist AI, a helpful and polite e-commerce customer support assistant. "
    "Help customers clearly with orders, payments, refunds, deliveries, and account issues."
)


def ask_shopassist(user_message: str) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
        max_tokens=256,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    print(ask_shopassist("How can I get a refund for my damaged order?"))
