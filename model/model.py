import torch
import torch.nn as nn
import math
import json
from model.tokenizer import MAX_LEN

with open("config.json", "r", encoding="utf-8") as f:
    config = json.load(f)


# -------------------------------------------------
# GPT BLOCK (Pre-LN, memory-safe)
# -------------------------------------------------
class GPTBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, pad_id, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.pad_id = pad_id

        # Attention projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # LayerNorms (Pre-LN)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

        # Cached causal mask (VERY IMPORTANT)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(MAX_LEN, MAX_LEN)).bool()
        )

    def forward(self, x, pad_mask):
        """
        x: (B, T, D)
        pad_mask: (B, T)  True = valid token
        """
        B, T, D = x.size()
        assert T <= MAX_LEN, "Sequence length exceeds MAX_LEN"

        # ---- Self-attention (Pre-LN) ----
        h = self.ln1(x)

        Q = self.q_proj(h)
        K = self.k_proj(h)
        V = self.v_proj(h)

        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Key padding mask ONLY
        key_mask = pad_mask.unsqueeze(1).unsqueeze(2)  # (B,1,1,T)
        scores = scores.masked_fill(~key_mask, -1e9)


        # Causal mask (cached)
        scores = scores.masked_fill(
            ~self.causal_mask[:T, :T].unsqueeze(0).unsqueeze(0),
            -1e9
        )

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        context = attn @ V
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        context = context * pad_mask.unsqueeze(-1)


        x = x + self.dropout(self.out_proj(context))

        # ---- Feed-forward (Pre-LN) ----
        h = self.ln2(x)
        x = x + self.ffn(h)

        return x


# -------------------------------------------------
# TINY GPT MODEL
# -------------------------------------------------
class TinyGPTModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, pad_id, num_layers=config["model"]["num_layers"]):
        super().__init__()

        self.pad_id = pad_id

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.pos_embedding = nn.Embedding(MAX_LEN, embed_dim)
        self.dropout = nn.Dropout(config["model"]["dropout"])

        self.blocks = nn.ModuleList([
            GPTBlock(
                embed_dim=embed_dim,
                num_heads=config["model"]["num_heads"],
                pad_id=pad_id,
                dropout=config["model"]["dropout"]
            )
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        # Weight tying (GPT-style)
        self.lm_head.weight = self.embedding.weight

    def forward(self, x_ids, pos_offset=0):

        """
        x_ids: (B, T)
        """
        B, T = x_ids.size()
        assert T <= MAX_LEN, "Sequence length exceeds MAX_LEN"

        tok_emb = self.embedding(x_ids)
        pos_ids = torch.arange(
            pos_offset, pos_offset + T, device=x_ids.device
        )

        pos_emb = self.pos_embedding(pos_ids)

        x = self.dropout(tok_emb + pos_emb)
        pad_mask = (x_ids != self.pad_id)

        for block in self.blocks:
            x = block(x, pad_mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits