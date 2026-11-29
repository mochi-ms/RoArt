"""Tests for LibraryStore CRUD, exact-ratio auto-capture bbox, custom app photo/icon, and UI launch."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

from roart.app_icon import AppSettingsStore
from roart.library import LibraryStore, compute_capture_bbox
from roart.models import NormalizedRect, RenderConfig, StyleConfig
from roart.profiles import default_podiums_profile


def test_library_store_full_crud_and_export(tmp_path: Path) -> None:
    store = LibraryStore(tmp_path / "library")
    export_dir = tmp_path / "exports"

    # 1. Create sample artwork image and add to library
    src_img = tmp_path / "kaoruko.png"
    arr = np.full((120, 100, 3), (220, 120, 150), dtype=np.uint8)
    Image.fromarray(arr).save(src_img)

    item = store.add_artwork(
        src_img,
        title="카오루코",
        tags=["캐릭터", "애니"],
        notes="추천 고퀄 테스트",
        style_mode="anime",
        engine_mode="vector_anime",
        quality_preset="high",
    )
    assert item.kind == "artwork"
    assert item.width == 100 and item.height == 120
    assert store.resolve_path(item).is_file()

    # 2. Search, favorite toggle, and update (including image replacement)
    assert len(store.list_items(kind="artwork", query="애니")) == 1
    assert len(store.list_items(kind="artwork", favorites_only=True)) == 0

    rep_img = tmp_path / "replacement.png"
    Image.fromarray(np.full((80, 160, 3), (40, 80, 200), dtype=np.uint8)).save(rep_img)
    updated = store.update_item(
        item.id,
        title="카오루코_수정",
        tags=["인물"],
        notes="이미지 교체됨",
        favorite=True,
        replace_image_path=rep_img,
    )
    assert updated is not None
    assert updated.title == "카오루코_수정"
    assert updated.favorite is True
    assert updated.width == 160 and updated.height == 80
    assert len(store.list_items(kind="artwork", favorites_only=True)) == 1

    # 3. Add auto-capture screenshot + extra export folder
    cap_arr = np.full((300, 240, 3), (245, 210, 225), dtype=np.uint8)
    cap = store.add_capture(
        cap_arr,
        title="카오루코_완성",
        stroke_count=1650,
        elapsed_s=172.5,
        extra_export_dir=export_dir,
    )
    assert cap.kind == "capture"
    assert cap.width == 240 and cap.height == 300
    assert store.resolve_path(cap).is_file()
    assert len(list(export_dir.glob("*.png"))) == 1

    # 4. Reload persistence + explicit export + delete cleanup
    store2 = LibraryStore(tmp_path / "library")
    assert len(store2.list_items()) == 2
    out_png = store2.export_item(cap.id, tmp_path / "manual_export.png")
    assert out_png is not None and out_png.is_file()

    saved_file = store2.resolve_path(item)
    assert store2.delete_item(item.id) is True
    assert not saved_file.exists()
    assert len(store2.list_items(kind="artwork")) == 0


def test_compute_capture_bbox_preserves_artwork_aspect_ratio() -> None:
    prof = default_podiums_profile()
    scr_rect = (0, 0, 2560, 1440)
    rcfg = RenderConfig.from_preset("balanced", engine_mode="precision_rle")
    rcfg.safe_inset_frame = True

    # Vertical portrait (500x600 -> aspect 0.833)
    x0, y0, x1, y1 = compute_capture_bbox(
        prof, scr_rect, rcfg, StyleConfig(fit_mode="contain"), source_shape=(600, 500)
    )
    aspect_port = (x1 - x0) / float(y1 - y0)
    assert 0.78 <= aspect_port <= 0.90, f"Expected portrait aspect ~0.83, got {aspect_port:.3f}"

    # Horizontal landscape (1600x900 -> aspect 1.778)
    lx0, ly0, lx1, ly1 = compute_capture_bbox(
        prof, scr_rect, rcfg, StyleConfig(fit_mode="contain"), source_shape=(900, 1600)
    )
    aspect_land = (lx1 - lx0) / float(ly1 - ly0)
    assert 1.55 <= aspect_land <= 1.85, f"Expected landscape aspect ~1.72, got {aspect_land:.3f}"

    # Custom draw_rect overrides inset exactly
    prof.draw_rect = NormalizedRect(0.28, 0.30, 0.48, 0.60)
    dx0, dy0, dx1, dy1 = compute_capture_bbox(prof, scr_rect, rcfg, StyleConfig(), source_shape=(600, 500))
    assert dx1 - dx0 > 100 and dy1 - dy0 > 100
    assert dx0 >= int(round(prof.canvas_rect.x0 * 2560))


def test_custom_app_icon_install_and_reset(tmp_path: Path) -> None:
    store = AppSettingsStore(tmp_path / "cfg")
    src = tmp_path / "my_photo.jpg"
    arr = np.full((300, 400, 3), (80, 150, 240), dtype=np.uint8)
    Image.fromarray(arr).save(src)

    png_p, ico_p = store.install_custom_icon(src)
    assert png_p.is_file() and ico_p.is_file()
    with Image.open(png_p) as im:
        assert im.size == (256, 256)
        assert im.mode == "RGBA"
    assert store.active_custom_icon_png() == png_p
    assert store.active_custom_icon_ico() == ico_p

    store.reset_custom_icon()
    assert store.active_custom_icon_png() is None
    assert not png_p.exists() and not ico_p.exists()


def test_mainwindow_headless_with_library_and_icon_controls() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from roart.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    assert win._tab_bar._labels == ["간편 모드", "라이브러리", "전문가 설정"]
    assert win._stack.count() == 3
    win._library_panel.set_active_kind("video")
    assert win._library_panel._active_kind == "video"
    win._mini_hud.set_recording(True)
    assert win._mini_hud._recording is True
    win._mini_hud.set_recording(False)
    win.close()
    app.processEvents()


def test_auto_video_recorder_and_library_video_management(tmp_path: Path) -> None:
    import time
    import cv2
    from roart.recorder import (
        WhiteboardVideoRecorder,
        compute_recording_bbox,
        extract_video_thumbnail_rgb,
    )

    prof = default_podiums_profile()
    bbox = compute_recording_bbox(prof, (0, 0, 1920, 1080))
    bx0, by0, bx1, by1 = bbox
    # Recording bbox must span BOTH whiteboard left edge AND right color-picker panel
    assert bx0 <= int(prof.canvas_rect.x0 * 1920)
    assert bx1 >= int(prof.value_bar.x1 * 1920)
    assert by0 <= int(prof.canvas_rect.y0 * 1080)
    assert by1 >= int(prof.hex_input.y * 1080)

    store = LibraryStore(tmp_path / "library")
    extra_dir = tmp_path / "extra_vids"
    frame_idx = {"n": 0}

    def fake_capture(_bbox: tuple[int, int, int, int]) -> np.ndarray:
        frame_idx["n"] += 1
        val = (frame_idx["n"] * 25) % 255
        img = np.full((240, 360, 3), (val, 120, 200), dtype=np.uint8)
        return img

    rec = WhiteboardVideoRecorder(frame_capturer=fake_capture)
    rec.update_status(12, 100, "Brush 3", "#FF3344", "running")
    rec.start(
        bbox=(0, 0, 360, 240),
        output_dir=store.videos_dir,
        title_stem="hikakin_test",
        fps=15.0,
        max_width=640,
        extra_export_dir=extra_dir,
    )
    time.sleep(0.45)
    res = rec.stop(timeout_s=3.0)

    assert res is not None, f"Recording failed: {rec.last_error}"
    assert res.file_path.is_file()
    assert res.frame_count >= 4
    assert res.file_size_bytes > 500
    assert res.height == 240 + WhiteboardVideoRecorder.FOOTER_HEIGHT
    assert len(list(extra_dir.glob(f"*{res.file_path.suffix}"))) == 1

    # Verify OpenCV can read back the video + thumbnail extractor works
    cap = cv2.VideoCapture(str(res.file_path))
    assert cap.isOpened()
    ok, fr = cap.read()
    cap.release()
    assert ok and fr is not None and fr.shape[1] == 360

    thumb = extract_video_thumbnail_rgb(res.file_path, max_dim=80)
    assert thumb is not None and thumb.ndim == 3 and max(thumb.shape[:2]) <= 80

    # Verify LibraryStore video listing, export, and delete
    vids = store.list_videos(query="hikakin")
    assert len(vids) == 1
    exp = store.export_video(vids[0], tmp_path / "exported_vid.mp4")
    assert exp is not None and exp.is_file()
    assert store.delete_video(vids[0]) is True
    assert len(store.list_videos()) == 0
