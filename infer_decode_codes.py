import argparse, os, numpy as np, torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

p = argparse.ArgumentParser()
p.add_argument("--codes", required=True)                 # NPZ with key 'codes' [H,W]
p.add_argument("--checkpoint", required=True)
p.add_argument("--out", required=True)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--weights_only", action="store_true")    # optional future-safe load
args = p.parse_args()

from src.models.vqvae import VQVAE

# --- load model ---
ckpt = torch.load(args.checkpoint, map_location="cpu") if not args.weights_only else torch.load(
    args.checkpoint, map_location="cpu", weights_only=True
)
cfg = {
    "codebook_size": ckpt["args"].get("codes", 8192),
    "code_dim":      ckpt["args"].get("dim", 256),
    "stride":        ckpt["args"].get("stride", 16),
}
m = VQVAE(**cfg).to(args.device).eval()
m.load_state_dict(ckpt["model"])

# --- load codes ---
codes = np.load(args.codes)["codes"]       # [H,W]
codes_t = torch.from_numpy(codes).long()[None].to(args.device)  # [1,H,W]

# --- helpers to locate quantizer/codebook ---
def first_attr(o, names):
    for n in names:
        if hasattr(o, n):
            return getattr(o, n)
    return None

def find_quantizer(model):
    return first_attr(model, ["quantize", "quantizer", "vq", "codebook", "vector_quantizer"])

def try_decode_direct(model, codes):
    for name in ("decode_codes", "decode_indices", "decode_from_indices"):
        if hasattr(model, name):
            return getattr(model, name)(codes)
    return None

def try_quant_method(q, codes):
    for name in ("embed_code", "get_codebook_entry", "indices_to_embeddings", "lookup"):
        if hasattr(q, name):
            z = getattr(q, name)(codes)
            return z
    return None

def find_weight(q):
    # Try common places for the embedding matrix [K, D]
    cand = [
        ("embedding", "weight"),
        ("codebook", "weight"),
        ("embeddings", None),          # sometimes a bare tensor
        ("weight", None),              # sometimes the module itself holds weights
    ]
    # also nested like q.codebook.embedding.weight
    nested = [
        ("codebook", "embedding", "weight"),
    ]
    for a,b in cand:
        obj = getattr(q, a, None)
        if obj is None: 
            continue
        w = getattr(obj, b, None) if b else obj
        if torch.is_tensor(w):
            return w
    # nested
    obj = getattr(q, "codebook", None)
    if obj is not None:
        emb = getattr(obj, "embedding", None)
        w = getattr(emb, "weight", None) if emb is not None else None
        if torch.is_tensor(w):
            return w
    return None

# --- decode path ---
with torch.no_grad():
    # 1) model-provided direct decode from indices
    xhat = try_decode_direct(m, codes_t)
    if xhat is None:
        # 2) quantizer-provided method or weights
        q = find_quantizer(m)
        if q is None:
            raise RuntimeError("No quantizer/codebook module found.")

        z = try_quant_method(q, codes_t)
        if z is None:
            W = find_weight(q)
            if W is None:
                raise RuntimeError("Could not find codebook embeddings (weight) or method.")
            # W: [K,D] expected. If [D,K], transpose.
            if W.dim() != 2:
                raise RuntimeError(f"Unexpected codebook weight shape: {tuple(W.shape)}")
            K, D = W.shape
            # sanity: D should match cfg["code_dim"]
            if D != cfg["code_dim"] and K == cfg["code_dim"]:
                W = W.t()  # make [K,D]
                K, D = W.shape
            if D != cfg["code_dim"]:
                raise RuntimeError(f"Code dim mismatch. expected {cfg['code_dim']} got {D}")
            # embed: [1,H,W,D] -> [1,D,H,W]
            z = F.embedding(codes_t, W)              # [1,H,W,D]
            z = z.permute(0, 3, 1, 2).contiguous()   # [1,D,H,W]

        # 3) pass through decoder
        if hasattr(m, "decoder"):
            xhat = m.decoder(z)
        elif hasattr(m, "decode"):
            xhat = m.decode(z)
        else:
            raise RuntimeError("Model has no decoder (expected m.decoder or m.decode).")

    # de-normalize from [-1,1] to [0,1]
    xhat = (xhat.clamp(-1, 1) * 0.5 + 0.5).clamp(0, 1).cpu()[0]  # [C,H,W]

# --- save PNG ---
os.makedirs(os.path.dirname(args.out), exist_ok=True)
Image.fromarray((xhat.numpy().transpose(1,2,0)*255 + 0.5).astype("uint8")).save(args.out)
print("wrote", args.out)
