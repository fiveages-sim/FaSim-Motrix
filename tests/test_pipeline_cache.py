"""Tests for prepared USD cache invalidation across local layer dependencies."""

from __future__ import annotations

from pathlib import Path

from fasim_motrix.pipeline import (
    _capture_msd_warnings,
    _prepared_cache_key,
    _prepared_cache_lookup,
    _prepared_cache_store,
    prepare_usd,
)
from fasim_motrix.spec import PrepareOptions, RobotSpec


def test_prepared_cache_key_invalidates_on_sublayer_or_reference_edit(tmp_path: Path) -> None:
    sublayer = tmp_path / "env.usda"
    sublayer.write_text('#usda 1.0\ndef Xform "World" {}\n', encoding="utf-8")

    ref_file = tmp_path / "prop.usda"
    ref_file.write_text('#usda 1.0\ndef Xform "Prop" {}\n', encoding="utf-8")

    root = tmp_path / "scene.usda"
    root.write_text(
        "#usda 1.0\n"
        "(\n"
        "    subLayers = [\n"
        "        @./env.usda@\n"
        "    ]\n"
        ")\n"
        'def Xform "Table" (\n'
        "    prepend references = @./prop.usda@\n"
        ")\n"
        "{\n}\n",
        encoding="utf-8",
    )

    spec = RobotSpec()
    key0 = _prepared_cache_key(root, variants={}, env_mode=True, direct=False, spec=spec)

    sublayer.write_text('#usda 1.0\ndef Xform "World" { custom int x = 1 }\n', encoding="utf-8")
    key1 = _prepared_cache_key(root, variants={}, env_mode=True, direct=False, spec=spec)
    assert key1 != key0

    ref_file.write_text('#usda 1.0\ndef Xform "Prop" { custom int y = 2 }\n', encoding="utf-8")
    key2 = _prepared_cache_key(root, variants={}, env_mode=True, direct=False, spec=spec)
    assert key2 != key1


def test_prepare_usd_exports_usdc_and_cache_cleans_legacy_usda(
    tmp_path: Path, monkeypatch
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("FASIM_MOTRIX_PREPARED_CACHE", str(cache_dir))

    overlay = tmp_path / "scene_overlay.usda"
    overlay.write_text('#usda 1.0\ndef Xform "World" {}\n', encoding="utf-8")
    opts = PrepareOptions(
        mount_cloud_assets=False,
        remount_non_rigid_joints=False,
        convert_gltf_materials=False,
        bake_material_inputs=False,
        normalize_omnipbr_ids=False,
        fix_mesh_collisions=False,
        suppress_fixed_collisions=False,
        fix_isaac_grid=False,
    )
    out = prepare_usd(overlay, options=opts)
    assert out.suffix == ".usdc"
    assert out.is_file()
    assert out.read_bytes().startswith(b"PXR-USDC")

    src = tmp_path / "demo.usda"
    src.write_text('#usda 1.0\ndef Xform "World" {}\n', encoding="utf-8")
    legacy = cache_dir / "demo_oldkey_prepared.usda"
    cache_dir.mkdir(parents=True, exist_ok=True)
    legacy.write_text('#usda 1.0\ndef Xform "Legacy" {}\n', encoding="utf-8")

    stored = _prepared_cache_store(src, "newkey123", out)
    assert stored is not None
    assert stored.suffix == ".usdc"
    assert not legacy.exists()
    assert _prepared_cache_lookup(src, "newkey123") == stored


def test_capture_msd_warnings_summarizes_by_default_and_shows_full_in_debug(
    monkeypatch, capsys
) -> None:
    import logging

    monkeypatch.delenv("FASIM_MOTRIX_DEBUG", raising=False)
    with _capture_msd_warnings():
        logging.warning("ignoring non-rigid USD Link transform at /World/A")
        logging.warning("ignoring non-rigid USD Link transform at /World/B")
        logging.warning("physxMaterial:frictionCombineMode is authored but ignored in /World/B")
        logging.warning("unsupported USD features ignored: total=12\n  - detail line")
        logging.warning("unexpected custom warning")

    out = capsys.readouterr().out
    assert "usd-import" in out
    assert "12 unsupported features" in out
    assert "2 non-rigid transforms" in out
    assert "1 combine modes" in out
    assert "unexpected custom warning" in out
    assert "/World/A" not in out

    monkeypatch.setenv("FASIM_MOTRIX_DEBUG", "1")
    with _capture_msd_warnings():
        logging.warning("ignoring non-rigid USD Link transform at /World/A")
    debug_out = capsys.readouterr().out
    assert "usd-warn" in debug_out
    assert "/World/A" in debug_out
