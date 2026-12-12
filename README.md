

https://github.com/user-attachments/assets/5ba80394-db27-4018-9cac-82d50b5f18c8

# ShopAssist-AI — E-Commerce Customer Support LLM Chatbot

Fine-tuning **Qwen2.5-1.5B-Instruct** with **LoRA** and **QLoRA (4-bit NF4)** on the **Bitext Customer Support** dataset, comparing model performance with automatic & human evaluation, and deploying the winning model with **vLLM**.

---

## 1. Live Demo
- [Watch Live Demo (`live_demo.mp4`)](live_demo.mp4) — Live local inference of the fine-tuned **LoRA** model handling account creation, refund requests, and order cancellations.

https://github.com/user-attachments/assets/8f1cc77a-8675-4988-adbb-b215c45c5cf7

---

## 2. Project Overview
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters, 28 layers, 1,536 hidden size, 12 Q-heads / 2 KV-heads GQA, 151,936 vocab)
- **Dataset**: `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (26,872 conversations, 11 categories, 27 balanced intents)
- **Hardware**: NVIDIA GeForce RTX 4090 (24 GB VRAM)

---

## 2. Data Exploration & Preprocessing (`notebooks/eda.ipynb`)
- Verified **0 missing values** and **0 duplicate `(instruction, response)` pairs**.
- Cleaned invisible control characters and normalized whitespace while preserving punctuation and casing.
- Formatted all conversations into `System` / `User` / `Assistant` using Qwen's official ChatML template (`tokenizer.apply_chat_template()`).
- Analyzed token length distribution: **mean 183**, **95th percentile 315**, **99th percentile 418**, **max 538** → selected `max_length = 512`.
- Created stratified **80 / 10 / 10** splits (`21,497` train / `2,687` validation / `2,688` test) by `intent`.

---

## 3. Fine-Tuning Configuration (LoRA vs. QLoRA)
Both models were trained with `trl.SFTTrainer` using identical LoRA hyperparameters for a fair comparison:

| Parameter | LoRA (`src/training/train_lora.py`) | QLoRA (`src/training/train_qlora.py`) |
| :--- | :--- | :--- |
| **Precision / Quantization** | `bfloat16` | **4-bit NF4** + Double Quantization (`compute_dtype=bfloat16`) |
| **LoRA Rank / Alpha / Dropout** | `r=16`, `lora_alpha=32`, `lora_dropout=0.05` | `r=16`, `lora_alpha=32`, `lora_dropout=0.05` |
| **Target Modules** | `q_proj`, `k_proj`, `v_proj`, `o_proj` | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| **Epochs & Early Stopping** | Max `10` epochs, `patience=2` on `eval_loss` | Max `10` epochs, `patience=2` on `eval_loss` |
| **Effective Batch Size / LR** | `16` (`8 × 2`) / `2e-4` (`cosine`, `warmup_steps=50`) | `16` (`8 × 2`) / `2e-4` (`cosine`, `warmup_steps=50`) |
| **Optimizer** | `adamw_torch` | `paged_adamw_8bit` |
| **Early Stopping Result** | Best **Epoch 6** (`eval_loss ~0.49`), stopped **Epoch 8** | Best **Epoch 6** (`eval_loss ~0.49`), stopped **Epoch 8** |

### Loss Curves
![LoRA Loss Curve](results/plots/lora_loss_curve.png)
![QLoRA Loss Curve](results/plots/qlora_loss_curve.png)

---

## 4. Comparative Evaluation (`src/evaluation/evaluate_models.py`)

Evaluated on `test.jsonl` (`results/metrics/comparison_metrics.csv`):

| Model | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore-F1 | Train Time | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base** | 7.36 | 38.40 | 11.31 | 21.59 | 86.80 | — | — |
| **LoRA (BF16)** | **28.11** | **55.56** | **29.63** | **40.08** | **91.54** | **97.07 min** | 3.84 GB |
| **QLoRA (4-bit NF4)** | 27.60 | 54.72 | 28.47 | 38.98 | 91.26 | 135.53 min | **3.20 GB** |

### Human Evaluation & Hallucination Analysis (`results/metrics/human_evaluation_samples.csv`)
- **Domain & Placeholder Handling**: On account-creation prompts with placeholders (e.g., `{{Account Type}}`), the Base model refused (*"I'm sorry, but I can't assist with that"*), whereas both LoRA and QLoRA provided accurate, step-by-step guidance.
- **Intent Recognition**: On escalation requests (*"i want help speaking to someone"*), LoRA and QLoRA immediately recognized `contact_human_agent` and offered to transfer to a live representative, while the Base model asked generic questions.
- **Typo Robustness & Tone**: Both fine-tuned models handled typos smoothly (e.g., *"I habe got to file a complaint"*) and matched the empathetic customer-support style without inventing fake policies.

### Final Model Choice: **LoRA (BF16)**
- Nearly **4× higher BLEU** (`7.36 → 28.11`) and **2× higher ROUGE-L** (`21.59 → 40.08`) than the Base model.
- Outperformed QLoRA on **every automatic metric** while training **~40% faster** (`97.07 min` vs. `135.53 min`), with a modest VRAM footprint (`3.84 GB`).

---

## 5. Inference Optimization with vLLM (`src/inference/`)

1. **Merge the winning LoRA adapter**:
   ```bash
   python src/inference/merge_lora.py
   ```
2. **Serve with vLLM** (OpenAI-compatible API, FlashAttention 2, PagedAttention, Continuous Batching):
   ```bash
   vllm serve /workspace/qwen-shopassist-merged --host 0.0.0.0 --port 8000 --max-model-len 2048
   ```
3. **Query the API**:
   ```bash
   python src/inference/vllm_client.py
   ```
4. **Local CPU Demo (Windows/Mac/Linux)**:
   ```bash
   python src/inference/chat_local.py
   ```

---

## 6. Project Structure
```text
ShopAssist-AI/
├── models/
│   ├── lora/qwen-lora-final/       # Winning LoRA adapter (17.5 MB)
│   └── qlora/qwen-qlora-final/     # QLoRA adapter (17.5 MB)
├── notebooks/
│   ├── eda.ipynb
│   ├── 02_03_lora_finetuning_kaggle.ipynb
│   └── 04_qlora_and_evaluation.ipynb
├── results/
│   ├── metrics/
│   │   ├── comparison_metrics.csv
│   │   └── human_evaluation_samples.csv
│   └── plots/
│       ├── lora_loss_curve.png
│       └── qlora_loss_curve.png
└── src/
    ├── training/
    │   ├── train_lora.py
    │   └── train_qlora.py
    ├── evaluation/
    │   └── evaluate_models.py
    └── inference/
        ├── merge_lora.py
        ├── vllm_client.py
        └── chat_local.py
```
