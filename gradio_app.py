import os
import sys
import gzip
import base64
import subprocess
from io import BytesIO
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
CHECKPOINT = ROOT / "checkpoints" / "vqvae_s16k8.pt"
TMP_DIR = ROOT / "web_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)


def _run(cmd):
    """Run a subprocess and raise if it fails."""
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(str(c) for c in cmd)}")


def encode_image_to_tokens(image: Image.Image):
    """
    Take a PIL image, run infer_encode.py, and return:
    - token string
    - compression stats (original size, text size, gzip size, ratios)
    """
    # Save the uploaded image to a temp file
    tmp_id = os.getpid()
    img_path = TMP_DIR / f"upload_{tmp_id}.png"
    image.save(img_path)

    # Paths for encoder outputs
    codes_npz = TMP_DIR / f"upload_{tmp_id}.npz"
    codes_txt = TMP_DIR / f"upload_{tmp_id}.txt"

    # Run your existing encoder
    cmd = [
        sys.executable,
        str(ROOT / "infer_encode.py"),
        "--image", str(img_path),
        "--checkpoint", str(CHECKPOINT),
        "--npz", str(codes_npz),
        "--txt", str(codes_txt),
        "--method", "rms",
        "--scale", "2.0",
    ]
    _run(cmd)

    # Read token text
    tokens_str = codes_txt.read_text().strip()

    # Load codes to know number of tokens (and confirm shape)
    data = np.load(codes_npz)
    codes = data["codes"]  # shape (H, W) = (128, 128)
    num_tokens = codes.size

    # Compute sizes
    # Original size = size of uploaded image in bytes
    with open(img_path, "rb") as f:
        orig_bytes = f.read()
    original_size = len(orig_bytes)

    # Token text size in bytes
    token_bytes = tokens_str.encode("utf-8")
    token_text_size = len(token_bytes)

    # GZIP compressed token text
    token_gz = gzip.compress(token_bytes)
    token_gz_size = len(token_gz)

    # Ratios
    ratio_text = token_text_size / original_size if original_size > 0 else 0.0
    ratio_gz = token_gz_size / original_size if original_size > 0 else 0.0

    # Bits per token (from gzip size)
    bits_per_token = (token_gz_size * 8) / num_tokens

    # Build a human-readable summary
    summary = f"""
Original image size: {original_size} bytes
Token text size:     {token_text_size} bytes
GZIP token size:     {token_gz_size} bytes

Text / original ratio: {ratio_text:.3f}×
GZIP / original ratio: {ratio_gz:.3f}×

Tokens per image:      {num_tokens}
Bits per token (gzip): {bits_per_token:.3f} bits/token
""".strip()

    return tokens_str, summary


def decode_tokens_to_image(tokens_str: str):
    """
    Take a token string, convert to NPZ codes, and run infer_decode_codes.py
    to reconstruct the image.
    """
    tokens_str = tokens_str.strip()
    if not tokens_str:
        raise gr.Error("Token string is empty.")

    # Parse tokens into array
    try:
        tokens = np.fromstring(tokens_str, sep=" ", dtype=np.int16)
    except Exception as e:
        raise gr.Error(f"Failed to parse tokens: {e}")

    if tokens.size == 0:
        raise gr.Error("No tokens parsed from string.")

    # Infer grid size (assume square)
    L = tokens.size
    side = int(round(L**0.5))
    if side * side != L:
        raise gr.Error(f"Token count {L} is not a perfect square; expected 128*128=16384.")

    codes = tokens.reshape(side, side)

    tmp_id = os.getpid()
    codes_npz = TMP_DIR / f"decode_{tmp_id}.npz"
    out_img = TMP_DIR / f"decode_{tmp_id}.png"

    # Save codes as NPZ
    np.savez_compressed(codes_npz, codes=codes.astype(np.int16))

    # Run decoder
    cmd = [
        sys.executable,
        str(ROOT / "infer_decode_codes.py"),
        "--codes", str(codes_npz),
        "--checkpoint", str(CHECKPOINT),
        "--out", str(out_img),
        "--weights_only",
    ]
    _run(cmd)

    # Load image back into PIL
    img = Image.open(out_img).convert("RGB")
    return img


# ---------- Gradio UI ----------

def encode_interface(image):
    tokens, summary = encode_image_to_tokens(image)
    return tokens, summary

def decode_interface(tokens_str):
    img = decode_tokens_to_image(tokens_str)
    return img


with gr.Blocks() as demo:
    gr.Markdown("# Image → Text Tokens → Image\nA demo VQ-VAE image tokenizer with text-based compression and reconstruction.")

    with gr.Tab("Encode (Image → Tokens)"):
        with gr.Row():
            in_img = gr.Image(type="pil", label="Input image")
            with gr.Column():
                tokens_out = gr.Textbox(
                    label="Token text (copy/store this)",
                    lines=10
                )
                stats_out = gr.Textbox(
                    label="Compression stats",
                    lines=10
                )

        encode_btn = gr.Button("Encode to tokens")
        encode_btn.click(
            fn=encode_interface,
            inputs=in_img,
            outputs=[tokens_out, stats_out]
        )

    with gr.Tab("Decode (Tokens → Image)"):
        tokens_in = gr.Textbox(
            label="Paste token text here",
            lines=10
        )
        out_img = gr.Image(label="Reconstructed image")

        decode_btn = gr.Button("Decode tokens")
        decode_btn.click(
            fn=decode_interface,
            inputs=tokens_in,
            outputs=out_img
        )

if __name__ == "__main__":
    demo.launch()
