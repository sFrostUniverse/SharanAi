import sentencepiece as spm
import torch
from pathlib import Path
import json


with open("config.json", "r", encoding="utf-8") as f:
    config = json.load(f)
# -------------------------------------------------
# CONFIG
# -------------------------------------------------
TOKENIZER_PATH = Path("tokenizer/sharan_bpe.model")
MAX_LEN = config["tokenizer"]["max_len"]
assert TOKENIZER_PATH.exists(), "❌ sharan_bpe.model not found"



# -------------------------------------------------
# Load SentencePiece BPE
# -------------------------------------------------
sp = spm.SentencePieceProcessor()
sp.load(str(TOKENIZER_PATH))

VOCAB_SIZE = sp.get_piece_size()

# -------------------------------------------------
# Special chat tokens
# -------------------------------------------------
SYSTEM_TOKEN = "<system>"
USER_TOKEN = "<user>"
ASSISTANT_TOKEN = "<assistant>"

SYSTEM_ID = sp.piece_to_id(SYSTEM_TOKEN)
USER_ID = sp.piece_to_id(USER_TOKEN)
ASSISTANT_ID = sp.piece_to_id(ASSISTANT_TOKEN)

# Safety check
assert SYSTEM_ID != -1, "SYSTEM_ID not found in tokenizer"
assert USER_ID != -1, "USER_ID not found in tokenizer"
assert ASSISTANT_ID != -1, "ASSISTANT_ID not found in tokenizer"


# Special token IDs (must match spm_train flags)
UNK_ID = sp.unk_id()          # usually 0
PAD_ID = sp.pad_id()          # usually 1
EOS_ID = sp.eos_id()          # usually 2

# -------------------------------------------------
# Encode / Decode
# -------------------------------------------------
def encode(text: str):
    """
    Encode text → list[int]
    """
    return sp.encode(text, out_type=int)

def decode(ids):
    """
    Decode list[int] → text
    """
    return sp.decode(ids)

# -------------------------------------------------
# Dataset → GPT blocks
# -------------------------------------------------
def build_gpt_blocks(text: str, max_tokens=500_000):
    """
    Converts raw text into (X, y) tensors for GPT training
    """
    ids = encode(text)

    # Truncate for safety
    ids = ids[:max_tokens]

    X, y = [], []

    for i in range(len(ids) - MAX_LEN):
        X.append(ids[i : i + MAX_LEN])
        y.append(ids[i + 1 : i + MAX_LEN + 1])

    X = torch.tensor(X, dtype=torch.long)
    y = torch.tensor(y, dtype=torch.long)

    return X, y

# -------------------------------------------------
# Debug info
# -------------------------------------------------
if __name__ == "__main__":
    print("✅ BPE tokenizer loaded")
    print("Vocab size:", VOCAB_SIZE)
    print("PAD_ID:", PAD_ID, "UNK_ID:", UNK_ID, "EOS_ID:", EOS_ID)

    test = "User: hello sharan\nAssistant: hi!"
    ids = encode(test)
    print("Encoded:", ids[:20])
    print("Decoded:", decode(ids))