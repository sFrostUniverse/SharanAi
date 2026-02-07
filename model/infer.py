import torch
import torch.nn.functional as F

from model.tokenizer import encode, decode, EOS_ID, MAX_LEN
from model.model import TinyGPTModel

# -----------------------------
# Config
# -----------------------------
CHECKPOINT_PATH = "checkpoints/sharan_chat_v1.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEMPERATURE = 0.7
TOP_P = 0.9
REP_PENALTY = 1.15
REP_WINDOW = 32
MAX_NEW_TOKENS = 200

# -----------------------------
# Load model
# -----------------------------
print("Loading model...")

model = TinyGPTModel(
    vocab_size=16000,
    embed_dim=256,
    pad_id=1,
    num_layers=12
).to(DEVICE)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model"], strict=True)
model.eval()

print("Model loaded ✅")

# -----------------------------
# Sampling helpers
# -----------------------------
def top_p_filtering(logits, top_p=0.9):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(probs, dim=-1)

    cutoff = cumulative_probs > top_p
    cutoff[1:] = cutoff[:-1].clone()
    cutoff[0] = False

    sorted_logits[cutoff] = -float("inf")
    filtered = torch.full_like(logits, -float("inf"))
    filtered[sorted_indices] = sorted_logits
    return filtered


def generate(ids):
    for _ in range(MAX_NEW_TOKENS):

        x = ids[-MAX_LEN:].unsqueeze(0)

        with torch.no_grad():
            logits = model(x)[0, -1]

        # repetition penalty
        for t in ids[-REP_WINDOW:]:
            logits[t] /= REP_PENALTY

        logits = logits / TEMPERATURE
        logits = top_p_filtering(logits, TOP_P)

        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, 1)

        if next_id.item() == EOS_ID:
            break

        ids = torch.cat([ids, next_id])

    return ids


# -----------------------------
# Chat loop
# -----------------------------
print("\nSharan is ready 🧠")
print("Type 'exit' to quit.\n")

system_prompt = "<system> Persona: casual and friendly\n"
history = system_prompt

while True:
    user_input = input("You: ").strip()
    if user_input.lower() in {"exit", "quit"}:
        break

    history += f"<user> {user_input}\n<assistant>"

    ids = torch.tensor(encode(history), dtype=torch.long).to(DEVICE)
    ids = generate(ids)

    text = decode(ids.tolist())

    # extract last assistant reply
    reply = text.split("<assistant>")[-1].strip()
    print(f"\nSharan: {reply}\n")

    history += reply + "\n"