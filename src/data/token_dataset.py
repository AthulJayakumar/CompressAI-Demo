import numpy as np
from pathlib import Path
from torch.utils.data import Dataset

class TokenSequenceDataset(Dataset):
    def __init__(self, seq_dir, block_size=1024):
        self.seq_dir = Path(seq_dir)
        self.block_size = block_size

        # Load all .npy paths
        self.files = sorted(list(self.seq_dir.glob("*.npy")))
        if len(self.files) == 0:
            raise ValueError(f"No sequences found in {seq_dir}")

        # Precompute chunk metadata
        self.index = []  # list of (file_index, start_position)
        
        for fi, file in enumerate(self.files):
            seq = np.load(file, mmap_mode="r")
            L = len(seq)

            # How many chunks?
            num_chunks = (L - block_size)
            if num_chunks <= 0:
                continue

            for start in range(num_chunks):  
                self.index.append((fi, start))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        fi, start = self.index[idx]
        path = self.files[fi]

        seq = np.load(path, mmap_mode="r")

        x = seq[start : start + self.block_size]
        y = seq[start + 1 : start + 1 + self.block_size]

        return {
            "input_ids": x.astype(np.int64),
            "labels": y.astype(np.int64)
        }
