"""Studio Library panel for managing saved artworks and auto-captured finished screenshots."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from roart.library import LibraryItem, LibraryStore
from roart.ui.icons import svg_icon
from roart.ui.theme import COLORS, make_mono_font, make_ui_font
from roart.ui.widgets.controls import SectionHeader, SegmentedControl


def _open_folder_in_explorer(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform == "win32":
            os.startfile(str(folder))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])
    except Exception:
        pass


class LibraryEditDialog(QDialog):
    """Flat obsidian studio dialog to edit title, tags, notes, preset, or replace image."""

    def __init__(self, item: LibraryItem, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._item = item
        self._replace_path: str | None = None
        self.setWindowTitle("라이브러리 항목 수정")
        self.setMinimumWidth(380)
        self.setStyleSheet(
            f"""
            QDialog {{
                background-color: {COLORS['bg_panel']};
                color: {COLORS['text_primary']};
            }}
            QLineEdit, QPlainTextEdit {{
                background-color: {COLORS['bg_recessed']};
                color: {COLORS['text_primary']};
                border: 1px solid {COLORS['border']};
                border-radius: 5px;
                padding: 5px 8px;
            }}
            QLineEdit:focus, QPlainTextEdit:focus {{
                border-color: {COLORS['accent']};
            }}
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self._title_edit = QLineEdit(item.title, self)
        self._title_edit.setFont(make_ui_font(12))
        form.addRow("제목", self._title_edit)

        self._tags_edit = QLineEdit(", ".join(item.tags), self)
        self._tags_edit.setPlaceholderText("예: 캐릭터, 애니, 배경 (쉼표 구분)")
        self._tags_edit.setFont(make_ui_font(11))
        form.addRow("태그", self._tags_edit)

        self._notes_edit = QPlainTextEdit(item.notes, self)
        self._notes_edit.setMaximumHeight(68)
        self._notes_edit.setPlaceholderText("메모 또는 설정 기록")
        self._notes_edit.setFont(make_ui_font(11))
        form.addRow("메모", self._notes_edit)

        if item.kind == "artwork":
            self._seg_style = SegmentedControl(
                [("original", "원본"), ("anime", "애니"), ("oil", "유화"), ("sketch", "스케치")],
                parent=self,
                height=26,
            )
            self._seg_style.set_value(item.style_mode)
            form.addRow("스타일", self._seg_style)

            self._seg_engine = SegmentedControl(
                [
                    ("precision_rle", "정밀"),
                    ("painterly", "회화"),
                    ("vector_anime", "애니선화"),
                    ("fast_sketch", "스케치"),
                ],
                parent=self,
                height=26,
            )
            self._seg_engine.set_value(item.engine_mode)
            form.addRow("엔진", self._seg_engine)

            self._seg_quality = SegmentedControl(
                [("fast", "빠름"), ("balanced", "추천"), ("ultra", "초고퀄")],
                parent=self,
                height=26,
            )
            self._seg_quality.set_value(item.quality_preset)
            form.addRow("화질", self._seg_quality)
        else:
            self._seg_style = None
            self._seg_engine = None
            self._seg_quality = None

        root.addLayout(form)

        # Optional image replacement row
        rep_row = QHBoxLayout()
        rep_row.setSpacing(6)
        self._btn_replace = QPushButton("이미지 파일 교체...", self)
        self._btn_replace.setProperty("variant", "subtle")
        self._btn_replace.setIcon(svg_icon("upload", "#C9CFD9", 13))
        self._btn_replace.setIconSize(QSize(13, 13))
        self._btn_replace.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_replace.clicked.connect(self._pick_replacement)
        rep_row.addWidget(self._btn_replace)

        self._rep_lbl = QLabel("변경 없음", self)
        self._rep_lbl.setFont(make_mono_font(10))
        self._rep_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
        rep_row.addWidget(self._rep_lbl, 1)
        root.addLayout(rep_row)

        # Action footer
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("취소", self)
        btn_cancel.setProperty("variant", "ghost")
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)

        btn_ok = QPushButton("저장", self)
        btn_ok.setProperty("variant", "primary")
        btn_ok.clicked.connect(self._validate_and_accept)
        btn_row.addWidget(btn_ok)
        root.addLayout(btn_row)

    def _pick_replacement(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "교체할 이미지 선택",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if path:
            self._replace_path = path
            self._rep_lbl.setText(Path(path).name)
            self._rep_lbl.setStyleSheet(f"color: {COLORS['text_primary']};")

    def _validate_and_accept(self) -> None:
        if not self._title_edit.text().strip():
            QMessageBox.warning(self, "입력 필요", "제목을 입력해 주세요.")
            return
        self.accept()

    def result_payload(self) -> dict[str, object]:
        tags = [t.strip() for t in self._tags_edit.text().split(",") if t.strip()]
        payload: dict[str, object] = {
            "title": self._title_edit.text().strip(),
            "tags": tags,
            "notes": self._notes_edit.toPlainText().strip(),
            "replace_image_path": self._replace_path,
        }
        if self._seg_style is not None:
            payload["style_mode"] = self._seg_style.value()
        if self._seg_engine is not None:
            payload["engine_mode"] = self._seg_engine.value()
        if self._seg_quality is not None:
            payload["quality_preset"] = self._seg_quality.value()
        return payload


class _LibraryCard(QFrame):
    """Compact studio library item card with crisp thumbnail, metadata, and CRUD buttons."""

    load_requested = Signal(str)
    edit_requested = Signal(str)
    delete_requested = Signal(str)
    export_requested = Signal(str)
    favorite_toggled = Signal(str, bool)

    def __init__(self, item: LibraryItem, img_path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._item = item
        self.setObjectName("InfoBox")
        self.setStyleSheet(
            f"""
            QFrame#InfoBox {{
                background-color: {COLORS['bg_recessed']};
                border: 1px solid {COLORS['border']};
                border-radius: 6px;
            }}
            QFrame#InfoBox:hover {{
                border-color: {COLORS['border_hover']};
                background-color: #161920;
            }}
            """
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(7, 7, 7, 6)
        outer.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(8)

        # Square 48x48 thumbnail
        thumb = QLabel(self)
        thumb.setFixedSize(48, 48)
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setStyleSheet(
            f"background-color: #0D0E11; border: 1px solid {COLORS['border_subtle']}; border-radius: 4px;"
        )
        if img_path.is_file():
            pm = QPixmap(str(img_path))
            if not pm.isNull():
                thumb.setPixmap(
                    pm.scaled(
                        46,
                        46,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
        thumb.setCursor(Qt.CursorShape.PointingHandCursor)
        thumb.mousePressEvent = lambda _e: self.load_requested.emit(item.id)  # type: ignore[method-assign]
        top.addWidget(thumb)

        meta_col = QVBoxLayout()
        meta_col.setContentsMargins(0, 0, 0, 0)
        meta_col.setSpacing(2)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(4)

        title_lbl = QLabel(item.title, self)
        title_lbl.setFont(make_ui_font(11, QFont.Weight.DemiBold))
        title_lbl.setStyleSheet(f"color: {COLORS['text_primary']};")
        title_lbl.setMinimumWidth(0)
        title_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        title_lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        title_lbl.mousePressEvent = lambda _e: self.load_requested.emit(item.id)  # type: ignore[method-assign]
        title_row.addWidget(title_lbl, 1)

        fav_btn = QPushButton(self)
        fav_btn.setProperty("variant", "icon")
        fav_btn.setFixedSize(20, 20)
        fav_btn.setIcon(svg_icon("star_filled" if item.favorite else "star", "#8E96A4", 12))
        fav_btn.setIconSize(QSize(12, 12))
        fav_btn.setToolTip("즐겨찾기")
        fav_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        fav_btn.clicked.connect(lambda: self.favorite_toggled.emit(item.id, not item.favorite))
        title_row.addWidget(fav_btn)
        meta_col.addLayout(title_row)

        if item.kind == "capture":
            date_str = item.created_at.replace("T", " ")[5:16] if len(item.created_at) >= 16 else item.created_at
            sub_txt = f"{item.width}x{item.height} · {date_str}"
            if item.stroke_count > 0:
                sub_txt += f" · {item.stroke_count:,}획"
        else:
            eng_map = {
                "precision_rle": "정밀",
                "painterly": "회화",
                "vector_anime": "애니선화",
                "fast_sketch": "스케치",
            }
            sub_txt = f"{item.width}x{item.height} · {eng_map.get(item.engine_mode, item.engine_mode)}"
        sub_lbl = QLabel(sub_txt, self)
        sub_lbl.setFont(make_mono_font(9))
        sub_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
        sub_lbl.setMinimumWidth(0)
        sub_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        meta_col.addWidget(sub_lbl)

        if item.tags:
            tag_txt = "  ".join(f"#{t}" for t in item.tags[:4])
            tag_lbl = QLabel(tag_txt, self)
            tag_lbl.setFont(make_ui_font(9))
            tag_lbl.setStyleSheet("color: #7FA7E8;")
            tag_lbl.setMinimumWidth(0)
            tag_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            meta_col.addWidget(tag_lbl)

        top.addLayout(meta_col, 1)
        outer.addLayout(top)

        # Compact CRUD action row
        act_row = QHBoxLayout()
        act_row.setContentsMargins(0, 0, 0, 0)
        act_row.setSpacing(4)

        btn_load = QPushButton("불러오기" if item.kind == "artwork" else "도안으로 열기", self)
        btn_load.setProperty("variant", "subtle")
        btn_load.setFixedHeight(23)
        btn_load.setFont(make_ui_font(10, QFont.Weight.Medium))
        btn_load.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_load.clicked.connect(lambda: self.load_requested.emit(item.id))
        act_row.addWidget(btn_load, 1)

        btn_edit = QPushButton(self)
        btn_edit.setProperty("variant", "subtle")
        btn_edit.setFixedSize(25, 23)
        btn_edit.setIcon(svg_icon("edit", "#C9CFD9", 12))
        btn_edit.setIconSize(QSize(12, 12))
        btn_edit.setToolTip("제목·태그·메모·이미지 수정")
        btn_edit.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_edit.clicked.connect(lambda: self.edit_requested.emit(item.id))
        act_row.addWidget(btn_edit)

        btn_exp = QPushButton(self)
        btn_exp.setProperty("variant", "subtle")
        btn_exp.setFixedSize(25, 23)
        btn_exp.setIcon(svg_icon("download", "#C9CFD9", 12))
        btn_exp.setIconSize(QSize(12, 12))
        btn_exp.setToolTip("PNG 파일로 내보내기")
        btn_exp.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_exp.clicked.connect(lambda: self.export_requested.emit(item.id))
        act_row.addWidget(btn_exp)

        btn_del = QPushButton(self)
        btn_del.setProperty("variant", "subtle")
        btn_del.setFixedSize(25, 23)
        btn_del.setIcon(svg_icon("trash", "#E07070", 12))
        btn_del.setIconSize(QSize(12, 12))
        btn_del.setToolTip("항목 삭제")
        btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_del.clicked.connect(lambda: self.delete_requested.emit(item.id))
        act_row.addWidget(btn_del)

        outer.addLayout(act_row)


class LibraryPanel(QWidget):
    """Full library management panel (도안 보관함 + 완성 스샷) with Add/Edit/Delete/Export."""

    item_load_requested = Signal(object)  # LibraryItem
    save_current_requested = Signal()
    manual_capture_requested = Signal()
    status_message = Signal(str)

    def __init__(self, store: LibraryStore, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._store = store
        self._active_kind: str = "artwork"
        self._fav_only: bool = False
        self._sort_mode: str = "newest"

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 4, 14, 14)
        lay.setSpacing(7)

        lay.addWidget(SectionHeader("라이브러리 · 스샷 관리", self))

        self._seg_kind = SegmentedControl(
            [("artwork", "도안 보관함"), ("capture", "완성 스샷")],
            parent=self,
        )
        self._seg_kind.changed.connect(self._on_kind_changed)
        lay.addWidget(self._seg_kind)

        # Primary action buttons
        act_top = QHBoxLayout()
        act_top.setSpacing(5)

        self._btn_add_files = QPushButton("파일 추가", self)
        self._btn_add_files.setProperty("variant", "subtle")
        self._btn_add_files.setIcon(svg_icon("plus", "#D4D8E1", 13))
        self._btn_add_files.setIconSize(QSize(13, 13))
        self._btn_add_files.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_add_files.clicked.connect(self._add_artwork_files)
        act_top.addWidget(self._btn_add_files, 1)

        self._btn_save_cur = QPushButton("현재 도안 저장", self)
        self._btn_save_cur.setProperty("variant", "subtle")
        self._btn_save_cur.setIcon(svg_icon("save", "#D4D8E1", 13))
        self._btn_save_cur.setIconSize(QSize(13, 13))
        self._btn_save_cur.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_save_cur.clicked.connect(self.save_current_requested.emit)
        act_top.addWidget(self._btn_save_cur, 1)

        self._btn_snap_now = QPushButton("지금 스샷 찍기", self)
        self._btn_snap_now.setProperty("variant", "subtle")
        self._btn_snap_now.setIcon(svg_icon("camera", "#D4D8E1", 13))
        self._btn_snap_now.setIconSize(QSize(13, 13))
        self._btn_snap_now.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_snap_now.clicked.connect(self.manual_capture_requested.emit)
        self._btn_snap_now.setVisible(False)
        act_top.addWidget(self._btn_snap_now, 1)

        btn_folder = QPushButton(self)
        btn_folder.setProperty("variant", "subtle")
        btn_folder.setFixedWidth(30)
        btn_folder.setIcon(svg_icon("folder", "#C9CFD9", 13))
        btn_folder.setIconSize(QSize(13, 13))
        btn_folder.setToolTip("저장 폴더 열기")
        btn_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_folder.clicked.connect(self._open_active_folder)
        act_top.addWidget(btn_folder)
        lay.addLayout(act_top)

        # Search + Favorite filter row
        search_row = QHBoxLayout()
        search_row.setSpacing(5)

        self._search_edit = QLineEdit(self)
        self._search_edit.setPlaceholderText("제목 · 태그 검색...")
        self._search_edit.setFont(make_ui_font(11))
        self._search_edit.setFixedHeight(27)
        self._search_edit.setStyleSheet(
            f"""
            QLineEdit {{
                background-color: {COLORS['bg_recessed']};
                color: {COLORS['text_primary']};
                border: 1px solid {COLORS['border']};
                border-radius: 5px;
                padding: 2px 8px;
            }}
            QLineEdit:focus {{ border-color: {COLORS['accent']}; }}
            """
        )
        self._search_edit.textChanged.connect(lambda _t: self.refresh())
        search_row.addWidget(self._search_edit, 1)

        self._btn_fav_filter = QPushButton(self)
        self._btn_fav_filter.setProperty("variant", "subtle")
        self._btn_fav_filter.setFixedSize(28, 27)
        self._btn_fav_filter.setIcon(svg_icon("star", "#8E96A4", 13))
        self._btn_fav_filter.setIconSize(QSize(13, 13))
        self._btn_fav_filter.setToolTip("즐겨찾기만 보기")
        self._btn_fav_filter.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_fav_filter.clicked.connect(self._toggle_fav_filter)
        search_row.addWidget(self._btn_fav_filter)
        lay.addLayout(search_row)

        # Sort + count strip
        meta_row = QHBoxLayout()
        meta_row.setSpacing(6)
        self._count_lbl = QLabel("0개 항목", self)
        self._count_lbl.setFont(make_mono_font(10))
        self._count_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
        meta_row.addWidget(self._count_lbl)
        meta_row.addStretch(1)

        self._seg_sort = SegmentedControl(
            [("newest", "최신"), ("name", "이름"), ("favorites", "별표")],
            parent=self,
            height=22,
        )
        self._seg_sort.setFixedWidth(138)
        self._seg_sort.changed.connect(self._on_sort_changed)
        meta_row.addWidget(self._seg_sort)
        lay.addLayout(meta_row)

        # Cards container
        self._cards_host = QWidget(self)
        self._cards_lay = QVBoxLayout(self._cards_host)
        self._cards_lay.setContentsMargins(0, 2, 0, 0)
        self._cards_lay.setSpacing(6)
        lay.addWidget(self._cards_host)

        lay.addStretch(1)
        self.refresh()

    def set_active_kind(self, kind: str) -> None:
        if kind in ("artwork", "capture"):
            self._seg_kind.set_value(kind, emit=True)

    def _on_kind_changed(self, kind: str) -> None:
        self._active_kind = kind
        is_art = kind == "artwork"
        self._btn_add_files.setVisible(is_art)
        self._btn_save_cur.setVisible(is_art)
        self._btn_snap_now.setVisible(not is_art)
        self.refresh()

    def _on_sort_changed(self, mode: str) -> None:
        self._sort_mode = mode
        self.refresh()

    def _toggle_fav_filter(self) -> None:
        self._fav_only = not self._fav_only
        self._btn_fav_filter.setIcon(
            svg_icon("star_filled" if self._fav_only else "star", "#8E96A4", 13)
        )
        self.refresh()

    def _open_active_folder(self) -> None:
        folder = (
            self._store.artworks_dir
            if self._active_kind == "artwork"
            else self._store.captures_dir
        )
        _open_folder_in_explorer(folder)

    def _add_artwork_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "라이브러리에 도안 이미지 추가",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if not paths:
            return
        added = 0
        for p in paths:
            try:
                self._store.add_artwork(p)
                added += 1
            except Exception:
                continue
        self.refresh()
        if added > 0:
            self.status_message.emit(f"라이브러리에 도안 {added}개 추가됨")

    def _on_card_load(self, item_id: str) -> None:
        item = self._store.get_item(item_id)
        if item is not None:
            self.item_load_requested.emit(item)

    def _on_card_edit(self, item_id: str) -> None:
        item = self._store.get_item(item_id)
        if item is None:
            return
        dlg = LibraryEditDialog(item, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            data = dlg.result_payload()
            self._store.update_item(
                item_id,
                title=str(data["title"]),
                tags=list(data["tags"]),  # type: ignore[arg-type]
                notes=str(data["notes"]),
                style_mode=str(data["style_mode"]) if "style_mode" in data else None,
                engine_mode=str(data["engine_mode"]) if "engine_mode" in data else None,
                quality_preset=str(data["quality_preset"]) if "quality_preset" in data else None,
                replace_image_path=data.get("replace_image_path"),  # type: ignore[arg-type]
            )
            self.refresh()
            self.status_message.emit(f"'{data['title']}' 항목이 수정되었습니다")

    def _on_card_delete(self, item_id: str) -> None:
        item = self._store.get_item(item_id)
        if item is None:
            return
        reply = QMessageBox.question(
            self,
            "항목 삭제",
            f"'{item.title}' 항목과 저장된 이미지 파일을 삭제할까요?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._store.delete_item(item_id)
            self.refresh()
            self.status_message.emit(f"'{item.title}' 삭제됨")

    def _on_card_export(self, item_id: str) -> None:
        item = self._store.get_item(item_id)
        if item is None:
            return
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "PNG 파일로 내보내기",
            f"{item.title}.png",
            "PNG Image (*.png)",
        )
        if dest:
            out = self._store.export_item(item_id, dest)
            if out is not None:
                self.status_message.emit(f"내보내기 완료: {out.name}")

    def _on_card_fav(self, item_id: str, fav: bool) -> None:
        self._store.update_item(item_id, favorite=fav)
        self.refresh()

    def refresh(self) -> None:
        while self._cards_lay.count():
            child = self._cards_lay.takeAt(0)
            w = child.widget()
            if w is not None:
                w.deleteLater()

        items = self._store.list_items(
            kind=self._active_kind,  # type: ignore[arg-type]
            query=self._search_edit.text(),
            favorites_only=self._fav_only,
            sort_by=self._sort_mode,  # type: ignore[arg-type]
        )
        self._count_lbl.setText(f"{len(items)}개 항목")

        if not items:
            empty_msg = (
                "저장된 도안이 없습니다.\n'파일 추가' 또는 '현재 도안 저장'으로 추가해 보세요."
                if self._active_kind == "artwork"
                else "저장된 완성 스샷이 없습니다.\n그림이 완료되면 비율에 맞춰 자동 저장됩니다."
            )
            empty_lbl = QLabel(empty_msg, self._cards_host)
            empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_lbl.setWordWrap(True)
            empty_lbl.setFont(make_ui_font(10))
            empty_lbl.setStyleSheet(
                f"color: {COLORS['text_muted']}; background-color: {COLORS['bg_recessed']}; "
                f"border: 1px dashed {COLORS['border']}; border-radius: 6px; padding: 18px 10px;"
            )
            self._cards_lay.addWidget(empty_lbl)
            return

        for item in items:
            card = _LibraryCard(item, self._store.resolve_path(item), self._cards_host)
            card.load_requested.connect(self._on_card_load)
            card.edit_requested.connect(self._on_card_edit)
            card.delete_requested.connect(self._on_card_delete)
            card.export_requested.connect(self._on_card_export)
            card.favorite_toggled.connect(self._on_card_fav)
            self._cards_lay.addWidget(card)
