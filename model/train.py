import torch
import torch.nn as nn
import torch.optim as optim
import json
import csv
import os

from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset

from model.tokenizer import PAD_ID, EOS_ID, VOCAB_SIZE, MAX_LEN
from model.tokenizer import encode, decode
from model.model import TinyGPTModel

with open("config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

MAX_TOKENS = config["training"]["max_tokens"] 
TRAIN_MODE = config["mode"]["train_mode"]  # "base" or "chat"

# -------------------------------------------------
# Device
# -------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -------------------------------------------------
# Load dataset
# -------------------------------------------------
if TRAIN_MODE == "base":
    data_path = config["paths"]["base_dataset"]
else:
    data_path = config["paths"]["chat_dataset"]

with open(data_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# -------------------------------------------------
# Prepare tensors
# -------------------------------------------------
if TRAIN_MODE == "base":
    # Flat list of token ids
    input_ids = torch.tensor(data, dtype=torch.long)

    # Limit tokens
    input_ids = input_ids[:MAX_TOKENS]

    # Build causal blocks (shifted)
    usable_len = (len(input_ids) - 1) // MAX_LEN * MAX_LEN

    X_input = input_ids[:usable_len].view(-1, MAX_LEN)
    y_target = input_ids[1:usable_len + 1].view(-1, MAX_LEN)

else:
    # Chat-supervised dataset
    input_ids = torch.tensor(data["input_ids"], dtype=torch.long)
    labels = torch.tensor(data["labels"], dtype=torch.long)

    # Limit tokens
    input_ids = input_ids[:MAX_TOKENS]
    labels = labels[:MAX_TOKENS]

    num_blocks = len(input_ids) // MAX_LEN
    input_ids = input_ids[: num_blocks * MAX_LEN]
    labels = labels[: num_blocks * MAX_LEN]

    X_input = input_ids.view(num_blocks, MAX_LEN)
    y_target = labels.view(num_blocks, MAX_LEN)



EPOCHS = config["training"]["epochs"]
BASE_LR = config["optimizer"]["base_lr"]
ACCUM_STEPS =  config["training"]["gradient_accumulation"]
optimizer_step = config["training"].get("optimizer_step", 0)

# -------------------------------------------------
# Train / Validation Split
# -------------------------------------------------
val_ratio = config["training"]["val_ratio"]
num_samples = len(X_input)
val_size = max(1, int(num_samples * val_ratio))
train_Size = num_samples - val_size

train_dataset, val_dataset = torch.utils.data.random_split(
    TensorDataset(X_input, y_target),
    [train_Size, val_size],

)
BATCH_SIZE = config["training"]["batch_size"]

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Train Size:{train_Size}", "Validation Size:{val_size}")

total_steps = EPOCHS * len(train_loader) // ACCUM_STEPS
warmup_steps = max(1, int(0.05 * total_steps))
print("Dataset size:", len(train_dataset))
print("Vocab size:", VOCAB_SIZE)
print("-" * 50)



# -------------------------------------------------
# Model
# -------------------------------------------------
EMBED_DIM = config["model"]["embed_dim"]
NUM_LAYERS = config["model"]["num_layers"]

model = TinyGPTModel(
    vocab_size=VOCAB_SIZE,
    embed_dim=EMBED_DIM,
    pad_id=PAD_ID,
    num_layers=NUM_LAYERS
).to(device)

print(model)
print("-" * 50)

# -------------------------------------------------
# Loss & Optimizer
# -------------------------------------------------
if TRAIN_MODE == "base":
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID)
else:
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

optimizer = optim.AdamW(
    model.parameters(),
    lr=BASE_LR,
    betas=tuple(config["optimizer"]["betas"]),
    weight_decay=config["optimizer"]["weight_decay"]
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=total_steps,
)


# -------------------------------------------------
# Training
# -------------------------------------------------

start_epoch = 0
current_step = 0

if TRAIN_MODE == "base":
    if os.path.exists(config["paths"]["base_checkpoint"]):
        print("Resuming base training...")

        checkpoint = torch.load(
            config["paths"]["base_checkpoint"],
            map_location=device
        )




        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])

        start_epoch = checkpoint["epoch"] + 1
        current_step = checkpoint["current_step"]
        optimizer_step = checkpoint.get("optimizer_step", warmup_steps + 1)

    else:
        print("Starting base training from scratch...")
        start_epoch = 0
        current_step = 0
        optimizer_step = 0

elif TRAIN_MODE == "chat":
    if not os.path.exists(config["paths"]["base_checkpoint"]):
        print("ERROR: Base checkpoint not found. Train base first.")
        exit(1)

    print("Loading base model for chat fine-tuning...")

    checkpoint = torch.load(
        config["paths"]["base_checkpoint"],
        map_location=device
    )

    model.load_state_dict(checkpoint["model"], strict=True)

    start_epoch = 0
    current_step = 0
    optimizer_step = 0


loss_history = []

def apply_repetition_penalty(logits, recent_tokens, penalty=1.2):
    for token_id in recent_tokens:
        logits[token_id] /= penalty
    return logits

def top_p_filtering(logits, top_p=0.9):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)

    cumulative_probs = torch.cumsum(probs, dim=-1)

    cutoff = cumulative_probs > top_p
    cutoff[1:] = cutoff[:-1].clone()
    cutoff[0] = False

    sorted_logits[cutoff] = -float("inf")

    filtered_logits = torch.full_like(logits, -float("inf"))
    filtered_logits[sorted_indices] = sorted_logits

    return filtered_logits

def generate(
    prompt,
    steps=config["sampling"]["steps"],
    temperature=config["sampling"]["temperature"],
    top_p=config["sampling"]["top_p"],
    rep_penalty=config["sampling"]["repetition_penalty"],
    rep_window=config["sampling"]["repetition_window"],
):
    ids = torch.tensor(encode(prompt), 
    dtype=torch.long).to(device)

    for _ in range(steps):

        if ids.size(0) > MAX_LEN:
            x = ids[-MAX_LEN:].unsqueeze(0)
        else:
            x = ids.unsqueeze(0)

        with torch.no_grad():
            # pos_offset = max(0, ids.size(0) - x.size(1))
            # logits = model(x, pos_offset=pos_offset)
            logits = model(x)


        logits = logits[0, -1]

        # Repetition penalty
        recent = ids[-rep_window:].tolist()
        for t in recent:
            logits[t] /= rep_penalty

        # Temperature
        logits = logits / temperature

        # Top-p (nucleus)
        logits = top_p_filtering(logits, top_p=top_p)

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, 1)

        if next_id.item() == EOS_ID:
            break


        ids = torch.cat([ids, next_id])

    return decode(ids.tolist())

for epoch in range(start_epoch, EPOCHS):
    model.train()
    total_loss = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    optimizer.zero_grad()

    for X_batch, y_batch in pbar:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)

        raw_loss = loss_fn(
            logits.view(-1, logits.size(-1)),
            y_batch.view(-1)
        )
        loss = raw_loss / ACCUM_STEPS
        loss.backward()

        if (current_step + 1) % ACCUM_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad()
            optimizer_step += 1

            if optimizer_step > warmup_steps:
                scheduler.step()

        current_step += 1

        if warmup_steps > 0 and optimizer_step <= warmup_steps and start_epoch == 0 and epoch == 0:
            lr = BASE_LR * optimizer_step / warmup_steps
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        total_loss += raw_loss.item()
        pbar.set_postfix(   
            loss=f"{raw_loss.item():.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.6f}" 
        )

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    avg_loss = total_loss / len(train_loader)
    loss_history.append(avg_loss)

    # ----------------------------
    # Validation
    # ----------------------------
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)

            loss = loss_fn(
                logits.view(-1, logits.size(-1)),
                y_batch.view(-1)
            )

            val_loss += loss.item()

    val_loss /= len(val_loader)
    val_ppl = torch.exp(torch.tensor(val_loss, device=device))

    print(
        f"Epoch {epoch+1} | "
        f"Train Loss: {avg_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val PPL: {val_ppl:.2f}"
    )

    # ----------------------------
    # Sample generation (debug)
    # ----------------------------
    if TRAIN_MODE == "chat":
        model.eval()
        with torch.no_grad():
            sample_prompt = "User: hello\nAssistant:"
            sample_out = generate(
                sample_prompt,
                steps=80,
                temperature=0.7,
                top_p=0.9
            )
        print("\n[SAMPLE OUTPUT]")
        print(sample_out)
        print("-" * 50)

    # ----------------------------
    # Save checkpoint
    # ----------------------------
    save_path = (
        config["paths"]["base_checkpoint"]
        if TRAIN_MODE == "base"
        else config["paths"]["chat_checkpoint"]
    )


    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "current_step": current_step,
        "optimizer_step": optimizer_step
    }, save_path)

    print(f"\nEpoch {epoch+1} finished | Avg Loss: {avg_loss:.4f}")

print("\nTraining complete.")

# -------------------------------------------------
# Save loss history
# -------------------------------------------------
with open("loss_history.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "loss"])
    for i, l in enumerate(loss_history):
        writer.writerow([i, l])

# -------------------------------------------------
# Text Generation
# -------------------------------------------------
model.eval()


# -------------------------------------------------
# Demo generations
# -------------------------------------------------
if TRAIN_MODE == "base":
    prompt = "hello"
else:
    prompt = (
        "<system> You are a helpful AI assistant.\n"
        "<user> hello\n"
        "<assistant>"
    )

print(generate(prompt))
