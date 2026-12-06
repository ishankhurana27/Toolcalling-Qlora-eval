"""Check that merged weights differ from `base` only by the LoRA delta.

Unsloth's `save_pretrained_merged` took its 16-bit base weights from its mirror
`unsloth/Qwen3-1.7B` (the merge log shows the download), not from `Qwen/Qwen3-1.7B` at the
revision pinned in configs/models.yaml. This script:

1. compares every tensor of the mirror's revision with the pinned `Qwen/Qwen3-1.7B` revision;
2. compares the merged config.json with the base config.json;
3. counts merged tensors that equal the base exactly (all non-LoRA tensors should).

Writes runs/<train_run_id>/merge_check.json. Run where both checkpoints can be downloaded:

    python scripts/check_merged.py --merged artifacts/merged/<id> --train-run-id <id> \
        --mirror unsloth/Qwen3-1.7B --mirror-revision <sha>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_tensors(folder: Path) -> dict:
    from safetensors.torch import load_file

    out = {}
    for f in sorted(folder.glob("*.safetensors")):
        out.update(load_file(str(f)))
    return out


def snapshot(repo: str, revision: str | None) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=revision, allow_patterns=["*.safetensors", "config.json"]))


def compare(a: dict, b: dict) -> dict:
    import torch

    keys_a, keys_b = set(a), set(b)
    common = sorted(keys_a & keys_b)
    # Exact equality in float32, so a bf16 tensor saved as fp16 counts as equal only if no value changed.
    equal = [k for k in common if a[k].shape == b[k].shape and torch.equal(a[k].float(), b[k].float())]
    diff = [k for k in common if k not in set(equal)]
    return {"only_in_first": sorted(keys_a - keys_b), "only_in_second": sorted(keys_b - keys_a),
            "common": len(common), "equal": len(equal), "different": len(diff), "different_keys": diff}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", type=Path, required=True)
    ap.add_argument("--train-run-id", required=True)
    ap.add_argument("--mirror", default="unsloth/Qwen3-1.7B")
    ap.add_argument("--mirror-revision", required=True)
    a = ap.parse_args()

    import yaml

    base = yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf-8"))["base"]
    base_dir = snapshot(base["hf_id"], base.get("hf_revision"))
    mirror_dir = snapshot(a.mirror, a.mirror_revision)
    base_t, mirror_t, merged_t = load_tensors(base_dir), load_tensors(mirror_dir), load_tensors(a.merged)

    mirror_vs_base = compare(mirror_t, base_t)
    merged_vs_base = compare(merged_t, base_t)
    # Tied embeddings: some checkpoints store lm_head.weight, others do not.
    lora_targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    unexpected = [k for k in merged_vs_base["different_keys"] if not any(t in k for t in lora_targets)]

    base_cfg = json.loads((base_dir / "config.json").read_text())
    merged_cfg = json.loads((a.merged / "config.json").read_text())
    cfg_diff = {k: {"base": base_cfg.get(k), "merged": merged_cfg.get(k)}
                for k in sorted(set(base_cfg) | set(merged_cfg)) if base_cfg.get(k) != merged_cfg.get(k)}

    result = {
        "base": {"hf_id": base["hf_id"], "revision": base.get("hf_revision")},
        "mirror": {"hf_id": a.mirror, "revision": a.mirror_revision},
        "mirror_weights_identical_to_base": (mirror_vs_base["different"] == 0
                                             and not mirror_vs_base["only_in_first"]
                                             and not mirror_vs_base["only_in_second"]),
        "mirror_vs_base": {k: v for k, v in mirror_vs_base.items() if k != "different_keys"}
        | {"different_keys": mirror_vs_base["different_keys"][:20]},
        "merged_vs_base": {k: v for k, v in merged_vs_base.items() if k != "different_keys"},
        "merged_non_lora_tensors_changed": unexpected,
        "config_json_differences": cfg_diff,
    }
    out = Path("runs") / a.train_run_id / "merge_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("mirror_weights_identical_to_base", "merged_vs_base",
                                             "merged_non_lora_tensors_changed", "config_json_differences")},
                     indent=2))


if __name__ == "__main__":
    main()
