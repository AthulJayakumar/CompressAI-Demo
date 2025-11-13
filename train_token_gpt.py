import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from pathlib import Path
import os

from src.data.token_dataset import TokenSequenceDataset
from src.models.token_gpt import TokenGPT


def train():
    # --------------------------------------------------------
    # Config
    # --------------------------------------------------------
    seq_dir = "sequences/val"       # change to "sequences/train" later
    block_size = 1024
    batch_size = 4
    learning_rate = 3e-4
    max_steps = 2000                # increase later (20k–200k)
    eval_interval = 100
    save_interval = 500

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------
    ds = TokenSequenceDataset(seq_dir, block_size)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------
    model = TokenGPT(
        vocab_size=8192,
        block_size=block_size,
        n_layer=6,
        n_head=8,
        n_embd=512
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------
    step = 0
    model.train()

    while step < max_steps:
        for batch in dl:
            step += 1

            # batch
            x = batch["input_ids"].to(device)    # (B, T)
            y = batch["labels"].to(device)        # (B, T)

            logits = model(x)                     # (B, T, V)

            # reshape for CE loss
            B, T, V = logits.shape
            loss = criterion(logits.view(B*T, V), y.view(B*T))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # logging
            if step % eval_interval == 0:
                print(f"Step {step} | Loss: {loss.item():.4f}")

            if step % save_interval == 0:
                ckpt_path = f"checkpoints/token_gpt_step{step}.pt"
                torch.save(model.state_dict(), ckpt_path)
                print(f"Saved checkpoint: {ckpt_path}")

            if step >= max_steps:
                break

    # final save
    torch.save(model.state_dict(), "checkpoints/token_gpt_final.pt")
    print("Training complete. Final checkpoint saved.")


if __name__ == "__main__":
    train()
