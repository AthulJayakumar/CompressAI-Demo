import torch
from src.models.token_gpt import TokenGPT

model = TokenGPT(
    vocab_size=8192,
    block_size=1024,
    n_layer=6,
    n_head=8,
    n_embd=512
)

x = torch.randint(0, 8192, (2, 1024))
logits = model(x)

print("logits shape:", logits.shape)
