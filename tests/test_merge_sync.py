"""copy_base_files: merged folders must carry the base's config.json (DECISIONS.md 29)."""

from __future__ import annotations

import json

import huggingface_hub

from tle.train import merge_adapter


def test_config_json_is_copied_from_base():
    assert "config.json" in merge_adapter.COPY_FROM_BASE


def test_copy_base_files_replaces_links_and_drops_extras(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"rope_theta": 1000000}))
    (base / "tokenizer_config.json").write_text("{}")
    (base / "generation_config.json").write_text('{"top_k": 20}')
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(base))

    weights = tmp_path / "kaggle_input"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"w")
    (weights / "config.json").write_text(json.dumps({"rope_parameters": {"rope_theta": 1000000}}))
    (weights / "tokenizer_config.json").write_text("{}")
    (weights / "chat_template.jinja").write_text("x")

    out = tmp_path / "merged"
    out.mkdir()
    for f in weights.iterdir():
        (out / f.name).symlink_to(f)

    copied, same, removed = merge_adapter.copy_base_files(out)
    assert json.loads((out / "config.json").read_text()) == {"rope_theta": 1000000}
    assert not (out / "config.json").is_symlink()
    assert "config.json" in copied and "generation_config.json" in copied
    assert "tokenizer_config.json" in copied  # was a symlink, now a real copy
    assert removed == ["chat_template.jinja"] and not (out / "chat_template.jinja").exists()
    assert (out / "model.safetensors").is_symlink()  # weights untouched
    # the read-only source is unchanged
    assert "rope_parameters" in json.loads((weights / "config.json").read_text())
    assert same == []
