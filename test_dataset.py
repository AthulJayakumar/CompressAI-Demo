import torch
from torch.utils.data import DataLoader
from src.data.token_dataset import TokenSequenceDataset

ds = TokenSequenceDataset("sequences/val", block_size=1024)
loader = DataLoader(ds, batch_size=4, shuffle=True)

batch = next(iter(loader))
print("input_ids:", batch["input_ids"].shape)
print("labels:", batch["labels"].shape)

