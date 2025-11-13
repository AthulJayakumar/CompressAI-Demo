import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.token_dataset import TokenSequenceDataset
from src.models.token_gpt import TokenGPT


def evaluate(
    ckpt_path="checkpoints/token_gpt_final.pt",
    seq_dir="sequences/val",
    block_size=1024,
    batch_size=4,
    max_batches=100
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    ds = TokenSequenceDataset(seq_dir, block_size)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = TokenGPT(
        vocab_size=8192,
        block_size=block_size,
        n_layer=6,
        n_head=8,
        n_embd=512
    ).to(device)

    print(f"Loading checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0.0
    total_tokens = 0
    batch_count = 0

    with torch.no_grad():
        for batch in dl:
            batch_count += 1

            x = batch["input_ids"].to(device)   # (B,T)
            y = batch["labels"].to(device)      # (B,T)

            logits = model(x)                   # (B,T,V)
            B, T, V = logits.shape

            loss = criterion(
                logits.view(B * T, V),
                y.view(B * T)
            )

            total_loss += loss.item()
            total_tokens += B * T

            if batch_count % 10 == 0:
                print(f"Processed {batch_count} batches...")

            if batch_count >= max_batches:
                break

    if total_tokens == 0:
        print("No tokens processed.")
        return

    nll = total_loss / total_tokens
    bpt = nll / math.log(2)
    ppl = math.exp(nll)

    print(f"Total tokens: {total_tokens}")
    print(f"Average NLL (nat): {nll:.4f}")
    print(f"Bits per token: {bpt:.4f}")
    print(f"Perplexity: {ppl:.4f}")


if __name__ == "__main__":
    evaluate()
