import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent

codes_dir = ROOT / "codes" / "val"        # change "val" to "train" when needed
out_dir = ROOT / "sequences" / "val"
out_dir.mkdir(parents=True, exist_ok=True)

npz_files = sorted(list(codes_dir.glob("*.npz")))
print(f"Found {len(npz_files)} NPZ code files")

for npz_path in npz_files:
    try:
        data = np.load(npz_path)
        codes = data["codes"]       # shape: (128,128)
    except Exception as e:
        print(f"Error loading {npz_path}: {e}")
        continue

    seq = codes.flatten().astype(np.int32)   # shape: (16384,)
    out_path = out_dir / (npz_path.stem + "_seq.npy")
    np.save(out_path, seq)

    print(f"Saved: {out_path}  len={len(seq)}")
