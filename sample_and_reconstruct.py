import math
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.models.token_gpt import TokenGPT

ROOT = Path(__file__).parent

def load_model(ckpt_path, block_size=1024, device="cuda"):
    model = TokenGPT(
        vocab_size=8192,
        block_size=block_size,
        n_layer=6,
        n_head=8,
        n_embd=512
    ).to(device)

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model

@torch.no_grad()
def sample_tokens(model, prefix, total_len, block_size=1024,
                  temperature=1.0, top_k=50, device="cuda"):
    seq = prefix.astype(np.int64).tolist()

    while len(seq) < total_len:
        ctx = seq[-block_size:] if len(seq) > block_size else seq
        x = torch.tensor(ctx, dtype=torch.long, device=device)[None, :]

        logits = model(x)[:, -1, :]  # (1, V)
        logits = logits / temperature

        if top_k is not None and top_k > 0:
            v, ix = torch.topk(logits, top_k, dim=-1)
            mask = torch.full_like(logits, float("-inf"))
            mask.scatter_(1, ix, v)
            logits = mask

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1).item()
        seq.append(int(next_token))

        if len(seq) % 1024 == 0:
            print(f"Generated {len(seq)} / {total_len} tokens")

    return np.array(seq, dtype=np.int64)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    block_size = 1024
    total_len = 128 * 128  # 16384 tokens

    # 1) pick a real sequence as prefix source
    seq_dir = ROOT / "sequences" / "val"
    example_seq_path = sorted(seq_dir.glob("*_seq.npy"))[0]
    print(f"Using prefix from: {example_seq_path}")

    full_seq = np.load(example_seq_path)
    prefix_len = 4096  # keep first 4096 tokens
    prefix = full_seq[:prefix_len]
    print(f"Prefix length: {prefix_len}, target total length: {total_len}")

    # 2) load model
    ckpt_path = ROOT / "checkpoints" / "token_gpt_final.pt"
    model = load_model(str(ckpt_path), block_size=block_size, device=device)

    # 3) generate remaining tokens
    gen_seq = sample_tokens(
        model,
        prefix,
        total_len=total_len,
        block_size=block_size,
        temperature=1.0,
        top_k=50,
        device=device
    )

    # 4) save generated sequence
    out_seq_path = ROOT / "out" / "gen_seq.npy"
    out_seq_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_seq_path, gen_seq)
    print(f"Saved generated sequence: {out_seq_path}")

    # 5) reshape into (128, 128) codes
    codes = gen_seq.reshape(128, 128).astype(np.int16)
    out_codes_npz = ROOT / "out" / "gen_codes.npz"
    np.savez_compressed(out_codes_npz, codes=codes)
    print(f"Saved generated codes NPZ: {out_codes_npz}")

    # 6) decode to image using your existing script
    out_img = ROOT / "out" / "recon_gen.png"
    decode_script = ROOT / "infer_decode_codes.py"
    ckpt = ROOT / "checkpoints" / "vqvae_s16k8.pt"

    cmd = [
        "python",
        str(decode_script),
        "--codes", str(out_codes_npz),
        "--checkpoint", str(ckpt),
        "--out", str(out_img),
        "--weights_only",
    ]
    print("Running decoder:", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)
    print(f"Generated reconstruction: {out_img}")

if __name__ == "__main__":
    main()
