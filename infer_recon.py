import sys, torch
from PIL import Image
import torchvision.transforms as T
from src.models.vqvae import VQVAE
import torchvision.utils as vutils

ckpt = "checkpoints/vqvae_s16k8.pt"
inp  = sys.argv[1]
outp = sys.argv[2]

# load model + map arg names
d = torch.load(ckpt, map_location="cpu")
args = d.get("args", {})
cfg = {
    "codebook_size": args.get("codes", 8192),
    "code_dim":      args.get("dim", 256),
    "stride":        args.get("stride", 16),
}
m = VQVAE(**cfg).eval()
m.load_state_dict(d["model"])

# prep image to multiple of stride
img = Image.open(inp).convert("RGB")
s = cfg["stride"]
W,H = img.size
W2,H2 = (W//s)*s, (H//s)*s
if W2 == 0 or H2 == 0:
    raise ValueError("Image too small")
if (W2,H2) != (W,H):
    img = img.resize((W2,H2), Image.LANCZOS)

to_t = T.Compose([T.ToTensor(), T.Normalize(0.5,0.5)])
x = to_t(img).unsqueeze(0)

with torch.no_grad():
    xhat, _, _ = m(x)
    orig = (x*0.5+0.5).clamp(0,1)[0]
    rec  = (xhat*0.5+0.5).clamp(0,1)[0]
    grid = torch.stack([orig, rec], 0)
vutils.save_image(grid, outp, nrow=2)
print("wrote", outp, "cfg=", cfg)
