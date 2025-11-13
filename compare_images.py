import argparse
from pathlib import Path

import numpy as np
from skimage.io import imread
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", type=str, required=True, help="Reference image (baseline recon)")
    parser.add_argument("--test", type=str, required=True, help="Test image (generated recon)")
    args = parser.parse_args()

    ref_path = Path(args.ref)
    test_path = Path(args.test)

    ref = imread(ref_path)
    test = imread(test_path)

    if ref.shape != test.shape:
        raise ValueError(f"Shape mismatch: ref={ref.shape}, test={test.shape}")

    # convert to float in [0,1]
    ref_f = ref.astype(np.float32) / 255.0
    test_f = test.astype(np.float32) / 255.0

    # PSNR (on RGB)
    psnr = peak_signal_noise_ratio(ref_f, test_f, data_range=1.0)

    # SSIM (on luminance: convert to Y using simple weights)
    if ref_f.ndim == 3 and ref_f.shape[2] == 3:
        w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)  # Rec. 709
        ref_y = (ref_f * w[None, None, :]).sum(axis=2)
        test_y = (test_f * w[None, None, :]).sum(axis=2)
    else:
        ref_y = ref_f
        test_y = test_f

    ssim = structural_similarity(ref_y, test_y, data_range=1.0)

    print(f"Reference: {ref_path}")
    print(f"Test:      {test_path}")
    print(f"PSNR: {psnr:.2f} dB")
    print(f"SSIM (Y): {ssim:.4f}")

if __name__ == "__main__":
    main()
