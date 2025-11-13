from lpips import LPIPS
import torch

_lpips = None
def lpips_init():
    global _lpips
    if _lpips is None:
        _lpips = LPIPS(net="alex")
    return _lpips

@torch.no_grad()
def lpips_val(x, xhat):
    net = lpips_init().to(x.device)
    return net(x, xhat).mean().item()

def l1_loss(x, xhat):
    return (x - xhat).abs().mean()
