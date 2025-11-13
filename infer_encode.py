import argparse, os, numpy as np, torch, torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from src.models.vqvae import VQVAE

p = argparse.ArgumentParser()
p.add_argument("--image", required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--npz", required=True)
p.add_argument("--txt", required=True)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--norm", default="half", choices=["half","imagenet","none"])
p.add_argument("--method", default="rms", choices=["rms","layernorm"])   # quant scale method
p.add_argument("--scale", type=float, default=0.0, help="extra multiplier on top of auto scale; 0=auto only")
args = p.parse_args()

ckpt = torch.load(args.checkpoint, map_location="cpu")
cfg = {"codebook_size": ckpt["args"].get("codes",8192),
       "code_dim": ckpt["args"].get("dim",256),
       "stride": ckpt["args"].get("stride",16)}
m = VQVAE(**cfg).to(args.device).eval()
m.load_state_dict(ckpt["model"])

if args.norm == "half":
    to_t = T.Compose([T.ToTensor(), T.Normalize((0.5,)*3, (0.5,)*3)])
elif args.norm == "imagenet":
    to_t = T.Compose([T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
else:
    to_t = T.Compose([T.ToTensor()])

img = Image.open(args.image).convert("RGB")
x = to_t(img).unsqueeze(0).to(args.device)

# --- helpers ---
def find_quantizer(model):
    for n in ("quantize","quantizer","vq","codebook","vector_quantizer"):
        if hasattr(model,n): return getattr(model,n)
    return None

def find_weights(q):
    for a,b in [("embedding","weight"),("codebook","weight"),("embeddings",None),("weight",None)]:
        obj = getattr(q,a,None)
        W = getattr(obj,b,None) if obj is not None and b else (obj if torch.is_tensor(obj) else None)
        if torch.is_tensor(W): return W
    if hasattr(q,"codebook") and hasattr(q.codebook,"embedding") and hasattr(q.codebook.embedding,"weight"):
        return q.codebook.embedding.weight
    return None

with torch.no_grad():
    # 1) encoder activations
    z = m.encoder(x) if hasattr(m,"encoder") else m.enc(x)   # [B,C,H,W]

    # 2) codebook weights
    q = find_quantizer(m)
    if q is None: raise RuntimeError("No quantizer found")
    W = find_weights(q)
    if W is None: raise RuntimeError("No codebook weights found")

    # 3) scale z before nearest-neighbor
    if args.method == "layernorm":
        z = F.layer_norm(z, z.shape[1:])     # per-sample normalize over C,H,W
        s = W.std()
    else:  # rms
        def rms(t): return t.pow(2).mean().sqrt()
        s = (rms(W) / (rms(z)+1e-12))
    if args.scale:
        s = s * args.scale
    z = z * s

    # 4) nearest neighbor to W
    B,C,H,Wsp = z.shape
    zf = z.permute(0,2,3,1).reshape(-1, C)   # [N,D]
    w2 = (W**2).sum(dim=1, keepdim=True)     # [K,1]
    z2 = (zf**2).sum(dim=1, keepdim=True)    # [N,1]
    d2 = z2 + w2.t() - 2.0 * (zf @ W.t())    # [N,K]
    idx = d2.argmin(dim=1).reshape(B, H, Wsp)

codes = idx.squeeze(0).cpu().to(torch.int64).numpy()  # [H,W]

os.makedirs(os.path.dirname(args.npz), exist_ok=True)
os.makedirs(os.path.dirname(args.txt), exist_ok=True)
np.savez_compressed(args.npz, codes=codes)
with open(args.txt, "w", encoding="utf-8") as f:
    for row in codes:
        f.write(" ".join(str(int(v)) for v in row.tolist()) + "\n")
print(f"tokens shape={codes.shape} total={codes.size}")
print(f"saved: {args.npz}")
print(f"saved: {args.txt}")
