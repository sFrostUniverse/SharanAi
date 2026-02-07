import sentencepiece as spm

spm.SentencePieceTrainer.Train(
    input="data/processed/sharegpt_chat.txt",
    model_prefix="sharan_bpe",
    vocab_size=16000,
    model_type="bpe",
    character_coverage=1.0,

    # special tokens
    unk_id=0,
    pad_id=1,
    eos_id=2,
    bos_id=-1,

    # 🔥 CHAT ROLE TOKENS (CRITICAL)
    user_defined_symbols=["<system>", "<user>", "<assistant>"]
)
