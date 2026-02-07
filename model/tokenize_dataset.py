import sentencepiece as spm
from pathlib import Path
import json
import os

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
TOKENIZER_PATH = Path("tokenizer/sharan_bpe.model")

INPUT_FILES = [
    Path("data/raw/wiki_sample.txt")
]

OUTPUT_PATH = Path("data/processed/wiki_sample_ids.json")

# -------------------------------------------------
# SAFETY CHECKS
# -------------------------------------------------
assert TOKENIZER_PATH.exists(), f"Tokenizer not found: {TOKENIZER_PATH}"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# Load tokenizer
# -------------------------------------------------
sp = spm.SentencePieceProcessor()
sp.load(str(TOKENIZER_PATH))

print("Tokenizing datasets (line-by-line)...")

all_ids = []
total_chars = 0
total_lines = 0

# -------------------------------------------------
# Encode each dataset safely
# -------------------------------------------------
for path in INPUT_FILES:
    if not path.exists():
        print(f"[SKIP] Missing file: {path}")
        continue

    print(f"[READ] {path}")

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            ids = sp.encode(line, out_type=int)
            all_ids.extend(ids)

            total_chars += len(line)
            total_lines += 1

            if i > 0 and i % 10_000 == 0:
                print(f"  processed lines: {i}")

print("\nEncoding finished.")

# -------------------------------------------------
# Save output
# -------------------------------------------------
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(all_ids, f)

print("DONE ✅")
print("Saved to:", OUTPUT_PATH)
print("Total lines:", total_lines)
print("Total characters:", total_chars)
print("Total tokens:", len(all_ids))
