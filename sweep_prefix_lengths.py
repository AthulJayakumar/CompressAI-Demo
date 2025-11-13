import csv
from pathlib import Path
import subprocess
import numpy as np
import torch
import torch.nn.functional as F

from skimage.io import imread
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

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
        logits = model(x)[:, -1, :]
        logits = logits / temperature
        if top_k is not None and top_k > 0:
            v, ix = torch.topk(logits, top_k, dim=-1)
            mask = torch.full_like(logits, float("-inf"))
            mask.scatter_(1, ix, v)
            logits = mask
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1).item()
        seq.append(int(next_token))
    return np.array(seq, dtype=np.int64)

def compute_psnr_ssim(ref_path, test_path):
    ref = imread(ref_path)
    test = imread(test_path)
    if ref.shape != test.shape:
        raise ValueError(f"Shape mismatch: ref={ref.shape}, test={test.shape}")
    ref_f = ref.astype(np.float32) / 255.0
    test_f = test.astype(np.float32) / 255.0
    psnr = peak_signal_noise_ratio(ref_f, test_f, data_range=1.0)
    if ref_f.ndim == 3 and ref_f.shape[2] == 3:
        w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        ref_y = (ref_f * w[None, None, :]).sum(axis=2)
        test_y = (test_f * w[None, None, :]).sum(axis=2)
    else:
        ref_y = ref_f
        test_y = test_f
    ssim = structural_similarity(ref_y, test_y, data_range=1.0)
    return psnr, ssim

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    block_size = 1024
    total_len = 128 * 128

    # choose one sequence & its full-token baseline recon
    seq_dir = ROOT / "sequences" / "val"
    example_seq_path = sorted(seq_dir.glob("*_seq.npy"))[0]
    full_seq = np.load(example_seq_path)

    # produce baseline reconstruction using all real tokens
    baseline_codes_npz = ROOT / "out" / "baseline_codes.npz"
    baseline_img = ROOT / "out" / "baseline_recon.png"
    np.savez_compressed(baseline_codes_npz,
                        codes=full_seq.reshape(128, 128).astype(np.int16))
    decode_script = ROOT / "infer_decode_codes.py"
    ckpt = ROOT / "checkpoints" / "vqvae_s16k8.pt"
    subprocess.run([
        "python", str(decode_script),
        "--codes", str(baseline_codes_npz),
        "--checkpoint", str(ckpt),
        "--out", str(baseline_img),
        "--weights_only"
    ], check=True)

    # load model
    ckpt_gpt = ROOT / "checkpoints" / "token_gpt_final.pt"
    model = load_model(str(ckpt_gpt), block_size=block_size, device=device)

    prefix_lengths = [2048, 4096, 8192, 12288, 16384]
    rows = []

    for pref in prefix_lengths:
        print(f"\n=== Prefix length: {pref} ===")
        prefix = full_seq[:pref]
        gen_seq = sample_tokens(
            model,
            prefix,
            total_len=total_len,
            block_size=block_size,
            temperature=1.0,
            top_k=50,
            device=device
        )
        codes = gen_seq.reshape(128, 128).astype(np.int16)
        out_codes_npz = ROOT / "out" / f"gen_codes_pref{pref}.npz"
        out_img = ROOT / "out" / f"recon_gen_pref{pref}.png"
        np.savez_compressed(out_codes_npz, codes=codes)

        subprocess.run([
            "python", str(decode_script),
            "--codes", str(out_codes_npz),
            "--checkpoint", str(ckpt),
            "--out", str(out_img),
            "--weights_only"
        ], check=True)

        psnr, ssim = compute_psnr_ssim(baseline_img, out_img)
        frac_kept = pref / total_len

        print(f"Prefix {pref}/{total_len} ({frac_kept:.2%}) -> PSNR={psnr:.2f} dB, SSIM={ssim:.4f}")

        rows.append({
            "prefix_tokens": pref,
            "total_tokens": total_len,
            "fraction_kept": frac_kept,
            "psnr_db": psnr,
            "ssim_y": ssim
        })

    # save CSV
    csv_path = ROOT / "out" / "prefix_sweep_results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved sweep results to: {csv_path}")

if __name__ == "__main__":
    main()
