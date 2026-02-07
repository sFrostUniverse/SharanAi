# 🧠 TinyGPT / Sharan — Dataset & Usage Guide

This repository contains a **from‑scratch GPT‑style Transformer language model** with a **custom tokenizer** and a **chat fine‑tuning pipeline**.

This README is intentionally practical. It explains **how to use datasets correctly**, **what each file represents**, and **what you must not change** when training or fine‑tuning.

---

## 1️⃣ What this project is (and is not)

✅ This project:
- Trains a GPT‑like model from scratch
- Uses SentencePiece (BPE) tokenizer
- Supports **base training** and **chat fine‑tuning**
- Uses label masking for supervised chat

❌ This project is **not**:
- ChatGPT‑level (no RLHF)
- A plug‑and‑play production model
- Trained on massive proprietary datasets

---

## 2️⃣ Tokenizer (VERY IMPORTANT)

The tokenizer is **shared across ALL stages**.

### Key rules:
- **Train tokenizer once**
- **Never change tokenizer after base training**
- The SAME tokenizer is used for:
  - Base training
  - Chat fine‑tuning
  - Inference

### Tokenizer provides:
- `PAD_ID` → padding token
- `EOS_ID` → end‑of‑sequence token
- `VOCAB_SIZE`
- `MAX_LEN`
- `encode(text) -> List[int]`
- `decode(List[int]) -> text`

If tokenizer changes ❌ → model breaks ❌

---

## 3️⃣ Dataset Types

### A) Base Dataset (Language Modeling)

Used to teach the model **language itself**.

**Format**
```json
[12, 532, 87, 998, 1023, ...]
```

- A **flat list of token IDs**
- No labels
- Loss is computed on **every token**
- Examples:
  - Wikipedia text
  - Books
  - Articles

File example:
```
data/processed/wiki_sample_ids.json
```

---

### B) Chat Dataset (Supervised Fine‑Tuning)

Used to teach the model **how to respond**.

**Format**
```json
{
  "input_ids": [...],
  "labels": [...]
}
```

### Label masking rule:
- Tokens the model should NOT learn from → `-100`
- Assistant replies → real token IDs

Example (conceptual):

```
User: hello
Assistant: hi there!
```

```
input_ids:  [U, s, e, r, :, h, e, l, l, o, A, s, s, i, s, t, a, n, t, :, h, i]
labels:     [-100, -100, ... -100, h, i]
```

Only assistant tokens produce loss.

File example:
```
data/processed/human_chat_with_labels.json
```

---

## 4️⃣ Training Modes

### Base Training
```json
"train_mode": "base"
```

- Learns grammar, facts, structure
- Requires LARGE datasets
- Output will look like random text at first

### Chat Fine‑Tuning
```json
"train_mode": "chat"
```

- Starts from base checkpoint
- Learns response behavior
- Small datasets are OK

⚠️ Chat‑only training without base = weak model

---

## 5️⃣ Training Flow (Correct Order)

1. Prepare raw text
2. Tokenize using tokenizer
3. Train **base model**
4. Convert chats → `input_ids + labels`
5. Fine‑tune in **chat mode**
6. Run inference

---

## 6️⃣ Inference Prompts

Your prompts must **match training format**.

Example:
```
User: hello
Assistant:
```

If dataset used `<system>`, `<user>`, `<assistant>` — prompts must match that.

Mismatch = garbage output

---

## 7️⃣ Common Mistakes (READ THIS)

❌ Changing tokenizer mid‑training  
❌ Training chat before base  
❌ Using labels in base training  
❌ Expecting small datasets to behave like ChatGPT  
❌ Mixing prompt formats  

---

## 8️⃣ Why output may look bad

Normal reasons:
- Dataset too small
- Too few epochs
- No base training
- High temperature
- Model still undertrained

This is expected in small‑scale experiments.

---

## 9️⃣ Requirements

- Python **3.10+**
- PyTorch (CUDA recommended)
- sentencepiece
- tqdm

---

## 🔚 Final Note

This project is **95% of a real LLM pipeline**.
The remaining 5% is **data scale and compute**.

If you understand this code — you understand how GPT‑style models work.

