from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pathlib import Path
import subprocess
import tempfile
import uuid
import gzip
import base64

ROOT = Path(__file__).parent
CHECKPOINT = ROOT / "checkpoints" / "vqvae_s16k8.pt"

app = FastAPI()

def encode_image_to_tokens_bytes(img_path: Path) -> bytes:
    out_npz = img_path.with_suffix(".npz")
    out_txt = img_path.with_suffix(".txt")

    cmd = [
        "python",
        str(ROOT / "infer_encode.py"),
        "--image", str(img_path),
        "--checkpoint", str(CHECKPOINT),
        "--npz", str(out_npz),
        "--txt", str(out_txt),
        "--method", "rms",
        "--scale", "2",
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError("Encoding failed")

    tokens_str = out_txt.read_text().strip()
    # compress & base64 for safe transport
    compressed = gzip.compress(tokens_str.encode("utf-8"))
    return compressed

def decode_tokens_bytes_to_image(tokens_bytes: bytes, out_img: Path) -> Path:
    tokens_str = gzip.decompress(tokens_bytes).decode("utf-8")

    tmp_dir = out_img.parent
    codes_txt = tmp_dir / f"{out_img.stem}_codes.txt"
    codes_npz = tmp_dir / f"{out_img.stem}_codes.npz"

    codes_txt.write_text(tokens_str)

    # you can either:
    # 1) convert txt->npz with a small helper, or
    # 2) change infer_decode_codes.py to accept txt directly
    # For now assume you have a helper txt_to_npz:

    # python txt_to_npz.py --txt codes_txt --npz codes_npz

    cmd_npz = [
        "python",
        str(ROOT / "txt_to_npz.py"),
        "--txt", str(codes_txt),
        "--npz", str(codes_npz),
    ]
    r = subprocess.run(cmd_npz)
    if r.returncode != 0:
        raise RuntimeError("txt->npz conversion failed")

    cmd_dec = [
        "python",
        str(ROOT / "infer_decode_codes.py"),
        "--codes", str(codes_npz),
        "--checkpoint", str(CHECKPOINT),
        "--out", str(out_img),
        "--weights_only",
    ]
    r2 = subprocess.run(cmd_dec)
    if r2.returncode != 0:
        raise RuntimeError("Decoding failed")

    return out_img

@app.post("/encode")
async def encode_endpoint(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix
    tmpdir = Path(tempfile.mkdtemp())
    img_path = tmpdir / f"{uuid.uuid4()}{suffix}"

    with img_path.open("wb") as f:
        f.write(await file.read())

    try:
        tokens_bytes = encode_image_to_tokens_bytes(img_path)
        tokens_b64 = base64.b64encode(tokens_bytes).decode("ascii")
        return JSONResponse({"tokens_b64": tokens_b64})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/decode")
async def decode_endpoint(tokens_b64: str):
    tmpdir = Path(tempfile.mkdtemp())
    out_img = tmpdir / "recon.png"
    tokens_bytes = base64.b64decode(tokens_b64.encode("ascii"))

    try:
        img_path = decode_tokens_bytes_to_image(tokens_bytes, out_img)
        return FileResponse(str(img_path), media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
