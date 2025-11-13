import torch
from src.models.vqvae import VQVAE

def test_encode_decode_shapes():
    m = VQVAE()
    x = torch.randn(2,3,256,256)
    idx = m.encode(x)
    xhat = m.decode(idx)
    assert xhat.shape == x.shape
