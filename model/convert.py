import json
import re

# =================================================
# CONFIG
# =================================================
# Choose ONE per run
DATASET_TYPE = "sharegpt"   # "alpaca" or "sharegpt"

# Input files
ALPACA_FILE = "alpaca_data.json"
SHAREGPT_FILE = "chat.json"

# Output
OUTPUT_FILE = "sharegpt_chat.txt"

# =================================================
# TEXT CLEANING
# =================================================
def clean(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()   # OK for now

# =================================================
# LOAD DATA
# =================================================
if DATASET_TYPE == "alpaca":
    input_file = ALPACA_FILE
elif DATASET_TYPE == "sharegpt":
    input_file = SHAREGPT_FILE
else:
    raise ValueError("Invalid DATASET_TYPE")

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

pairs = []

# =================================================
# ALPACA FORMAT
# =================================================
if DATASET_TYPE == "alpaca":
    for item in data:
        instruction = clean(item.get("instruction", ""))
        inp = clean(item.get("input", ""))
        output = clean(item.get("output", ""))

        user = instruction
        if inp:
            user = f"{instruction} {inp}"

        if user and output:
            pairs.append(
                f"<user> {user}\n"
                f"<assistant> {output}\n"
                f"<eos>\n"
            )

# =================================================
# SHAREGPT FORMAT
# =================================================
elif DATASET_TYPE == "sharegpt":
    for item in data:
        conv = item.get("conversations", [])
        if len(conv) < 2:
            continue

        for i in range(0, len(conv) - 1):
            if conv[i]["from"] == "human" and conv[i + 1]["from"] == "gpt":
                user = clean(conv[i]["value"])
                assistant = clean(conv[i + 1]["value"])

                if user and assistant:
                    pairs.append(
                        f"<user> {user}\n"
                        f"<assistant> {assistant}\n"
                        f"<eos>\n"
                    )

# =================================================
# SAVE DATASET
# =================================================
print("Total samples:", len(pairs))

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("".join(pairs))

print("Saved:", OUTPUT_FILE)