import torch
from src.models.vqvae import VQVAE
m = VQVAE().eval()
x = torch.randn(2,3,256,256)
with torch.no_grad():
    xhat, idx, commit = m(x)
print("ok", xhat.shape, idx.shape, float(commit))
