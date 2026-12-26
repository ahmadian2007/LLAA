"""Minimal integrated LLAA 3.0 desktop shell."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QGraphicsPixmapItem, QGraphicsScene,
    QGraphicsView, QMainWindow, QMessageBox, QSplitter, QTextEdit,
    QVBoxLayout, QWidget, QLabel,
)

from llaa.dicom_io import load_image
from llaa.domain import SourceImage
from llaa.stitching import stitch_sequence


class ImageView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

    def show_array(self, pixels: np.ndarray):
        x = pixels.astype(np.float32)
        lo, hi = np.percentile(x, (0.5, 99.5))
        if hi <= lo:
            hi = lo + 1
        display = np.clip((x - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        h, w = display.shape
        qimg = QImage(display.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        self.scene.clear()
        self.scene.addItem(QGraphicsPixmapItem(QPixmap.fromImage(qimg)))
        self.fitInView(self.scene.itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LLAA 3.0 — Lower Limb Alignment Analyzer")
        self.resize(1400, 900)
        self.images: list[SourceImage] = []
        self.mosaic: np.ndarray | None = None
        self.stitch_result = None
        self.image_view = ImageView()
        self.status = QTextEdit()
        self.status.setReadOnly(True)
        self.status.setMaximumHeight(180)
        splitter = QSplitter()
        splitter.addWidget(self.image_view)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(QLabel("Study workflow"))
        layout.addWidget(self.status)
        splitter.addWidget(panel)
        splitter.setSizes([1000, 400])
        self.setCentralWidget(splitter)
        self._build_menu()
        self._log("LLAA 3.0 rewrite initialized. Patient data remain local.")
        self._log("Load two or more exposures in acquisition order to test sequential constrained stitching.")

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("&File")
        open_action = QAction("Open radiographs…", self)
        open_action.triggered.connect(self.open_images)
        file_menu.addAction(open_action)
        save_action = QAction("Export mosaic…", self)
        save_action.triggered.connect(self.save_mosaic)
        file_menu.addAction(save_action)
        process_menu = self.menuBar().addMenu("&Process")
        stitch_action = QAction("Stitch loaded exposures", self)
        stitch_action.triggered.connect(self.run_stitch)
        process_menu.addAction(stitch_action)
        view_menu = self.menuBar().addMenu("&View")
        fit_action = QAction("Fit image", self)
        fit_action.triggered.connect(lambda: self.image_view.fitInView(
            self.image_view.scene.itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio))
        view_menu.addAction(fit_action)

    def _log(self, message: str):
        self.status.append(message)

    def open_images(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open radiographs", "", "Radiographs (*.dcm *.dicom *.png *.jpg *.jpeg *.tif *.tiff);;All files (*)"
        )
        if not paths:
            return
        loaded = []
        for path in paths:
            try:
                image = load_image(path)
                loaded.append(image)
                self._log(f"Loaded {Path(path).name}: {image.geometry.rows} × {image.geometry.columns}; calibration={image.geometry.calibration.status.value}")
            except Exception as exc:
                self._log(f"FAILED {Path(path).name}: {exc}")
        self.images = loaded
        self.mosaic = None
        self.stitch_result = None
        if loaded:
            self.image_view.show_array(loaded[0].pixels)

    def run_stitch(self):
        if len(self.images) != 2:
            QMessageBox.information(self, "Stitching", "Load at least two exposures in acquisition order.")
            return
        try:
            result = stitch_sequence(self.images)
            self.mosaic = result.pixels
            self.stitch_result = result
            self.image_view.show_array(result.pixels)
            self._log(f"Stitch accepted={result.accepted}; source_count={len(self.images)}; diagnostics={result.diagnostics}")
            for transform in result.transforms:
                self._log(f"{transform.source_id}: {transform.method}; matrix={transform.matrix_source_to_mosaic}")
            if not result.accepted:
                QMessageBox.warning(self, "Review required", "Registration did not meet acceptance thresholds. The mosaic is displayed for inspection only; do not measure from it.")
        except Exception as exc:
            QMessageBox.critical(self, "Stitching failed", str(exc))
            self._log(f"STITCH FAILED: {exc}")

    def save_mosaic(self):
        if self.mosaic is None:
            QMessageBox.information(self, "Export", "No mosaic is available.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export mosaic", "llaa_mosaic.tif", "TIFF (*.tif)")
        if not path:
            return
        x = self.mosaic
        lo, hi = np.percentile(x, (0.1, 99.9))
        out = np.clip((x - lo) * (65535.0 / max(hi - lo, 1)), 0, 65535).astype(np.uint16)
        Image.fromarray(out).save(path)
        if self.stitch_result is not None:
            provenance = {
                "application": "LLAA 3.0.0a1",
                "export_type": "display_mosaic_not_original_source_pixels",
                "accepted_for_measurement": bool(self.stitch_result.accepted),
                "source_images": [
                    {
                        "source_id": image.source_id,
                        "filename": image.path.name,
                        "calibration_status": image.geometry.calibration.status.value,
                        "calibration_source": image.geometry.calibration.source,
                        "pixel_spacing": image.geometry.pixel_spacing,
                        "frame_of_reference_uid": image.geometry.frame_of_reference_uid,
                    } for image in self.images
                ],
                "transforms": [asdict(t) for t in self.stitch_result.transforms],
                "diagnostics": self.stitch_result.diagnostics,
                "warning": "Display mosaic is not a substitute for source images. Do not measure unless stitch and calibration are independently validated.",
            }
            sidecar = str(Path(path).with_suffix(".llaa.json"))
            Path(sidecar).write_text(json.dumps(provenance, indent=2), encoding="utf-8")
            self._log(f"Saved transform/calibration provenance sidecar: {sidecar}")
        self._log(f"Exported display mosaic to {path}. Original exposures remain unchanged.")

def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()
