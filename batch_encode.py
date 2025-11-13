import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent

# Input images
img_dir = ROOT / "data" / "photos" / "val"
out_dir = ROOT / "codes" / "val"
out_dir.mkdir(parents=True, exist_ok=True)

# Your checkpoint path
checkpoint = ROOT / "checkpoints" / "vqvae_s16k8.pt"

# Encoder script
infer_script = ROOT / "infer_encode.py"

# Collect images
images = []
for ext in ("*.jpg", "*.jpeg", "*.png"):
    images.extend(img_dir.rglob(ext))

print(f"Found {len(images)} images")

# Loop
for img_path in images:
    img_path = img_path.resolve()
    stem = img_path.stem

    npz_out = out_dir / f"{stem}.npz"
    txt_out = out_dir / f"{stem}.txt"

    if npz_out.exists() and txt_out.exists():
        print(f"Skipping {img_path} (already encoded)")
        continue

    print(f"Encoding {img_path} -> {npz_out}")

    cmd = [
        "python",
        str(infer_script),
        "--image", str(img_path),
        "--checkpoint", str(checkpoint),
        "--npz", str(npz_out),
        "--txt", str(txt_out),
        "--method", "rms",
        "--scale", "2"
    ]

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"ERROR on {img_path}, return code {result.returncode}")
        continue
