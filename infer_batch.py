import sys, glob, torch, torchvision.utils as vutils
from PIL import Image
import torchvision.transforms as T
from src.models.vqvae import VQVAE

ckpt = "checkpoints/vqvae_s16k8.pt"
d = torch.load(ckpt, map_location="cpu")
cfg = {"codebook_size": d["args"].get("codes",8192),
       "code_dim": d["args"].get("dim",256),
       "stride": d["args"].get("stride",16)}
m = VQVAE(**cfg).eval(); m.load_state_dict(d["model"])

to_t = T.Compose([T.ToTensor(), T.Normalize(0.5,0.5)])
pairs=[]
for p in glob.glob(sys.argv[1]+"/*.jpg")[:8]:
    x = to_t(Image.open(p).convert("RGB")).unsqueeze(0)
    with torch.no_grad(): xhat,_,_ = m(x)
    pairs += [(x*0.5+0.5).clamp(0,1)[0], (xhat*0.5+0.5).clamp(0,1)[0]]
vutils.save_image(torch.stack(pairs), sys.argv[2], nrow=2)
print("wrote", sys.argv[2])
