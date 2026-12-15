"""Convert a Hugging Face model folder to GGUF (f16) and quantize it with llama.cpp.

    python scripts/export_gguf.py --model-dir <hf folder> --name qwen3-1.7b-tle-v2 \
        --llama-cpp <llama.cpp checkout with build/bin/llama-quantize> --out <dir> \
        --quant Q4_K_M --quant Q8_0

Writes <out>/<name>-<QUANT>.gguf and <out>/<name>.manifest.json (sizes, sha256, llama.cpp commit,
source folder). The f16 intermediate is written to --tmp and deleted afterwards.
Used by the Kaggle CPU job in build/kaggle/tle-gguf (see DECISIONS.md 35). Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sh(cmd: list[str], cwd: Path | None = None) -> str:
    print("$", " ".join(cmd), flush=True)
    out = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    sys.stdout.write(out.stdout[-2000:])
    sys.stderr.write(out.stderr[-2000:])
    return out.stdout


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--llama-cpp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tmp", type=Path, default=Path("/tmp/gguf-tmp"))
    ap.add_argument("--quant", action="append", required=True, help="llama-quantize type, e.g. Q4_K_M; repeatable")
    ap.add_argument("--python", default=sys.executable, help="interpreter with llama.cpp's convert requirements")
    ap.add_argument("--source-note", default="", help="free text recorded in the manifest (e.g. HF id@revision)")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    a.tmp.mkdir(parents=True, exist_ok=True)
    f16 = a.tmp / f"{a.name}-f16.gguf"
    sh([a.python, str(a.llama_cpp / "convert_hf_to_gguf.py"), str(a.model_dir),
        "--outtype", "f16", "--outfile", str(f16)])
    quantize = a.llama_cpp / "build" / "bin" / "llama-quantize"
    files = {}
    for q in a.quant:
        dst = a.out / f"{a.name}-{q}.gguf"
        sh([str(quantize), str(f16), str(dst), q])
        files[dst.name] = {"quant": q, "bytes": dst.stat().st_size, "sha256": sha256(dst)}
    f16.unlink()

    commit = subprocess.run(["git", "-C", str(a.llama_cpp), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    manifest = {"name": a.name, "source_dir": str(a.model_dir), "source_note": a.source_note,
                "llama_cpp_commit": commit, "files": files}
    (a.out / f"{a.name}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
