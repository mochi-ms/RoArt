"""Persistent artwork & completed-screenshot library store and exact-ratio capture bbox helper."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
from typing import Any, Literal
import uuid

import numpy as np
from PIL import Image

from roart.models import RenderConfig, StyleConfig, WhiteboardProfile


def _safe_filename(name: str, fallback: str = "roart") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    return cleaned[:48] if cleaned else fallback


@dataclass
class LibraryItem:
    """Single saved reference artwork or completed whiteboard capture entry."""

    id: str
    kind: Literal["artwork", "capture"]
    title: str
    file_path: str  # relative to library root when managed, or absolute
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    favorite: bool = False
    created_at: str = ""
    width: int = 0
    height: int = 0
    style_mode: str = "original"
    engine_mode: str = "precision_rle"
    quality_preset: str = "balanced"
    stroke_count: int = 0
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LibraryItem:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "tags" in valid and isinstance(valid["tags"], list):
            valid["tags"] = [str(t).strip() for t in valid["tags"] if str(t).strip()]
        return cls(**valid)


class LibraryStore:
    """JSON-backed studio library managing reference artworks and auto-saved captures."""

    def __init__(self, library_dir: Path | None = None) -> None:
        if library_dir is None:
            library_dir = Path.home() / ".roart" / "library"
        self.library_dir = Path(library_dir)
        self.artworks_dir = self.library_dir / "artworks"
        self.captures_dir = self.library_dir / "captures"
        self.videos_dir = self.library_dir / "videos"
        self.index_path = self.library_dir / "library.json"
        self._items: list[LibraryItem] = []
        self._ensure_dirs()
        self.reload()

    def _ensure_dirs(self) -> None:
        self.artworks_dir.mkdir(parents=True, exist_ok=True)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.videos_dir.mkdir(parents=True, exist_ok=True)

    def resolve_path(self, item: LibraryItem) -> Path:
        p = Path(item.file_path)
        if p.is_absolute():
            return p
        return self.library_dir / p

    def reload(self) -> list[LibraryItem]:
        if not self.index_path.exists():
            self._items = []
            return []
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            loaded: list[LibraryItem] = []
            for entry in raw.get("items", []):
                try:
                    loaded.append(LibraryItem.from_dict(entry))
                except Exception:
                    continue
            self._items = loaded
        except Exception:
            self._items = []
        return list(self._items)

    def _save(self) -> None:
        self._ensure_dirs()
        payload = {
            "schema_version": 1,
            "items": [it.to_dict() for it in self._items],
        }
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.index_path)

    def get_item(self, item_id: str) -> LibraryItem | None:
        for it in self._items:
            if it.id == item_id:
                return it
        return None

    def list_items(
        self,
        kind: Literal["artwork", "capture"] | None = None,
        query: str = "",
        favorites_only: bool = False,
        sort_by: Literal["newest", "name", "favorites"] = "newest",
    ) -> list[LibraryItem]:
        q = query.strip().lower()
        out: list[LibraryItem] = []
        for it in self._items:
            if kind is not None and it.kind != kind:
                continue
            if favorites_only and not it.favorite:
                continue
            if q:
                haystack = " ".join([it.title, it.notes, *it.tags]).lower()
                if q not in haystack:
                    continue
            out.append(it)

        if sort_by == "name":
            out.sort(key=lambda x: (x.title.lower(), x.created_at))
        elif sort_by == "favorites":
            out.sort(key=lambda x: (not x.favorite, x.created_at), reverse=False)
            out.sort(key=lambda x: (1 if x.favorite else 0, x.created_at), reverse=True)
        else:
            out.sort(key=lambda x: x.created_at, reverse=True)
        return out

    def add_artwork(
        self,
        source: str | Path | np.ndarray,
        title: str | None = None,
        tags: list[str] | None = None,
        notes: str = "",
        style_mode: str = "original",
        engine_mode: str = "precision_rle",
        quality_preset: str = "balanced",
    ) -> LibraryItem:
        self._ensure_dirs()
        item_id = uuid.uuid4().hex[:12]
        now_iso = datetime.now().isoformat(timespec="seconds")

        if isinstance(source, np.ndarray):
            arr = np.ascontiguousarray(source, dtype=np.uint8)
            img = Image.fromarray(arr)
            default_title = f"도안_{datetime.now().strftime('%m%d_%H%M')}"
        else:
            src_path = Path(source)
            default_title = src_path.stem
            with Image.open(src_path) as raw_im:
                if raw_im.mode == "RGBA":
                    bg = Image.new("RGBA", raw_im.size, (255, 255, 255, 255))
                    img = Image.alpha_composite(bg, raw_im).convert("RGB")
                else:
                    img = raw_im.convert("RGB")

        final_title = (title or "").strip() or default_title
        safe = _safe_filename(final_title, fallback="artwork")
        rel_path = Path("artworks") / f"{safe}_{item_id}.png"
        abs_path = self.library_dir / rel_path
        img.save(abs_path, format="PNG")
        w, h = img.size

        item = LibraryItem(
            id=item_id,
            kind="artwork",
            title=final_title,
            file_path=rel_path.as_posix(),
            tags=[t.strip() for t in (tags or []) if t.strip()],
            notes=notes.strip(),
            favorite=False,
            created_at=now_iso,
            width=int(w),
            height=int(h),
            style_mode=style_mode,
            engine_mode=engine_mode,
            quality_preset=quality_preset,
        )
        self._items.append(item)
        self._save()
        return item

    def add_capture(
        self,
        capture_rgb: np.ndarray,
        title: str | None = None,
        notes: str = "",
        tags: list[str] | None = None,
        stroke_count: int = 0,
        elapsed_s: float = 0.0,
        style_mode: str = "original",
        engine_mode: str = "precision_rle",
        quality_preset: str = "balanced",
        extra_export_dir: str | Path | None = None,
    ) -> LibraryItem:
        self._ensure_dirs()
        item_id = uuid.uuid4().hex[:12]
        now = datetime.now()
        now_iso = now.isoformat(timespec="seconds")
        stamp = now.strftime("%Y%m%d_%H%M%S")

        arr = np.ascontiguousarray(capture_rgb, dtype=np.uint8)
        img = Image.fromarray(arr)
        w, h = img.size

        final_title = (title or "").strip() or f"완성작_{now.strftime('%m%d_%H%M%S')}"
        safe = _safe_filename(final_title, fallback="capture")
        filename = f"{stamp}_{safe}_{item_id[:6]}.png"
        rel_path = Path("captures") / filename
        abs_path = self.library_dir / rel_path
        img.save(abs_path, format="PNG")

        if extra_export_dir:
            try:
                ext_dir = Path(extra_export_dir)
                ext_dir.mkdir(parents=True, exist_ok=True)
                img.save(ext_dir / filename, format="PNG")
            except Exception:
                pass

        item = LibraryItem(
            id=item_id,
            kind="capture",
            title=final_title,
            file_path=rel_path.as_posix(),
            tags=[t.strip() for t in (tags or ["완성작"]) if t.strip()],
            notes=notes.strip(),
            favorite=False,
            created_at=now_iso,
            width=int(w),
            height=int(h),
            style_mode=style_mode,
            engine_mode=engine_mode,
            quality_preset=quality_preset,
            stroke_count=int(stroke_count),
            elapsed_s=float(elapsed_s),
        )
        self._items.append(item)
        self._save()
        return item

    def update_item(
        self,
        item_id: str,
        *,
        title: str | None = None,
        tags: list[str] | None = None,
        notes: str | None = None,
        favorite: bool | None = None,
        style_mode: str | None = None,
        engine_mode: str | None = None,
        quality_preset: str | None = None,
        replace_image_path: str | Path | None = None,
    ) -> LibraryItem | None:
        item = self.get_item(item_id)
        if item is None:
            return None

        if title is not None and title.strip():
            item.title = title.strip()
        if tags is not None:
            item.tags = [t.strip() for t in tags if t.strip()]
        if notes is not None:
            item.notes = notes.strip()
        if favorite is not None:
            item.favorite = bool(favorite)
        if style_mode is not None:
            item.style_mode = style_mode
        if engine_mode is not None:
            item.engine_mode = engine_mode
        if quality_preset is not None:
            item.quality_preset = quality_preset

        if replace_image_path is not None:
            src_path = Path(replace_image_path)
            with Image.open(src_path) as raw_im:
                if raw_im.mode == "RGBA":
                    bg = Image.new("RGBA", raw_im.size, (255, 255, 255, 255))
                    img = Image.alpha_composite(bg, raw_im).convert("RGB")
                else:
                    img = raw_im.convert("RGB")
            dest = self.resolve_path(item)
            dest.parent.mkdir(parents=True, exist_ok=True)
            img.save(dest, format="PNG")
            item.width, item.height = img.size

        self._save()
        return item

    def delete_item(self, item_id: str) -> bool:
        idx = next((i for i, it in enumerate(self._items) if it.id == item_id), -1)
        if idx < 0:
            return False
        item = self._items.pop(idx)
        abs_path = self.resolve_path(item)
        try:
            # Only delete files managed inside our library directory
            if abs_path.exists() and self.library_dir.resolve() in abs_path.resolve().parents:
                abs_path.unlink()
        except Exception:
            pass
        self._save()
        return True

    def export_item(self, item_id: str, dest_path: str | Path) -> Path | None:
        item = self.get_item(item_id)
        if item is None:
            return None
        src = self.resolve_path(item)
        if not src.exists():
            return None
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return dest

    def list_videos(self, query: str = "") -> list[Path]:
        """List auto-recorded MP4/AVI files in videos_dir sorted newest-first."""
        self._ensure_dirs()
        q = query.strip().lower()
        vids = [
            p
            for p in self.videos_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mkv")
        ]
        if q:
            vids = [p for p in vids if q in p.stem.lower()]
        vids.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return vids

    def delete_video(self, video_path: str | Path) -> bool:
        p = Path(video_path)
        try:
            if p.exists() and self.videos_dir.resolve() in p.resolve().parents:
                p.unlink()
                return True
        except Exception:
            return False
        return False

    def export_video(self, video_path: str | Path, dest_path: str | Path) -> Path | None:
        src = Path(video_path)
        if not src.is_file():
            return None
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return dest


def compute_capture_bbox(
    profile: WhiteboardProfile,
    scr_rect: tuple[int, int, int, int],
    render_cfg: RenderConfig | None = None,
    style_cfg: StyleConfig | None = None,
    source_shape: tuple[int, int] | None = None,
    margin_frac: float = 0.012,
) -> tuple[int, int, int, int]:
    """Compute exact screen-pixel bbox matching the drawn artwork's aspect ratio (excluding UI buttons).

    Priority:
      1. User custom `profile.draw_rect` if defined.
      2. Exact artwork content rect inside `safe_inset_frame` (preserves portrait/landscape ratio!).
      3. Full `profile.canvas_rect` fallback.
    """
    scr_x, scr_y, scr_w, scr_h = scr_rect
    cx0, cy0, cx1, cy1 = profile.canvas_rect.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)
    cw = max(1, cx1 - cx0)
    ch = max(1, cy1 - cy0)

    if profile.draw_rect is not None and profile.draw_rect.width > 0.02 and profile.draw_rect.height > 0.02:
        dx0, dy0, dx1, dy1 = profile.draw_rect.to_pixel_rect(scr_w, scr_h, scr_x, scr_y)
        pad_x = int(round((dx1 - dx0) * margin_frac))
        pad_y = int(round((dy1 - dy0) * margin_frac))
        x0 = max(cx0, dx0 - pad_x)
        y0 = max(cy0, dy0 - pad_y)
        x1 = min(cx1, dx1 + pad_x)
        y1 = min(cy1, dy1 + pad_y)
        return (x0, y0, max(x0 + 8, x1), max(y0 + 8, y1))

    use_inset = bool(
        profile.use_safe_zones
        and (render_cfg is None or render_cfg.safe_inset_frame)
    )
    if use_inset:
        from roart.engine.renderer import (
            _INSET_BOX_X0,
            _INSET_BOX_X1,
            _INSET_BOX_Y0,
            _INSET_BOX_Y1,
            _compute_safe_inset_square,
        )

        src_h, src_w = source_shape if source_shape is not None else (1, 1)
        fit_mode = style_cfg.fit_mode if style_cfg is not None else "contain"
        ix0, iy0, inset_side, content_wf, content_hf = _compute_safe_inset_square(
            src_w=src_w, src_h=src_h, fit_mode=fit_mode
        )
        # Compute exact aspect-ratio bounds of the drawn artwork (contain handles both portrait & landscape!)
        if fit_mode == "contain" and src_w > 0 and src_h > 0:
            if src_w > src_h:
                content_wf = 1.0
                content_hf = max(0.20, min(1.0, float(src_h) / float(src_w)))
            elif src_h > src_w:
                content_wf = max(0.20, min(1.0, float(src_w) / float(src_h)))
                content_hf = 1.0

        u0 = 0.5 * (1.0 - content_wf)
        u1 = 1.0 - u0
        v0 = 0.5 * (1.0 - content_hf)
        v1 = 1.0 - v0

        nx0 = max(_INSET_BOX_X0 - 0.004, ix0 + u0 * inset_side - margin_frac)
        ny0 = max(_INSET_BOX_Y0 - 0.004, iy0 + v0 * inset_side - margin_frac)
        nx1 = min(_INSET_BOX_X1 + 0.004, ix0 + u1 * inset_side + margin_frac)
        ny1 = min(_INSET_BOX_Y1 + 0.004, iy0 + v1 * inset_side + margin_frac)

        x0 = max(scr_x, int(round(cx0 + nx0 * cw)))
        y0 = max(scr_y, int(round(cy0 + ny0 * ch)))
        x1 = min(scr_x + scr_w, int(round(cx0 + nx1 * cw)))
        y1 = min(scr_y + scr_h, int(round(cy0 + ny1 * ch)))
        return (x0, y0, max(x0 + 8, x1), max(y0 + 8, y1))

    return (cx0, cy0, max(cx0 + 8, cx1), max(cy0 + 8, cy1))
