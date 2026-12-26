import sys
import math
import os
import cv2
import numpy as np

from PySide6.QtWidgets import *
from PySide6.QtCore import Qt

from .canvas import ImageCanvas
from .landmarks import LANDMARKS, LINE_ENDPOINTS, LINE_LABELS
from .image_io import load_image
from .geometry import calculate_all
from .reporting import export_docx
from .stitching import stitch_exposures, StitchError


class StitchReviewDialog(QDialog):
    """Visual source/panorama review with explicit radiologist acceptance."""
    def __init__(self, images, panorama, metadata, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Stitch review — radiologist approval required")
        self.resize(1250, 850)
        layout = QVBoxLayout(self)
        notice = QLabel(
            "Inspect each exposure and the proposed panorama, especially overlap regions "
            "and bone contours. Acceptance is a workflow gate, not proof of geometric accuracy."
        )
        notice.setWordWrap(True)
        notice.setStyleSheet("font-weight: 700; padding: 6px;")
        layout.addWidget(notice)
        grid = QGridLayout()
        for index, image in enumerate(images):
            grid.addWidget(self._preview("Exposure {}".format(index + 1), image), 0, index)
        grid.addWidget(self._preview("Proposed panorama", panorama), 1, 0, 1, len(images))
        layout.addLayout(grid, 1)
        details = []
        for r in metadata.get("pairwise", []):
            details.append(
                "Exposure {}: confidence {:.0%}; inliers {}; rotation {:.2f}°; "
                "scale {:.4f}; overlap {:.0%}; translation {}".format(
                    r["exposure"], r["confidence"], r["inliers"], r["rotation_deg"],
                    r["scale"], r["overlap_fraction"], r["translation_px"]
                )
            )
        details.append(metadata.get("calibration_warning") or
                       "Input PixelSpacing values agree; independent physical verification remains required.")
        metrics = QLabel("\\n".join(details))
        metrics.setWordWrap(True)
        metrics.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(metrics)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        reject = QPushButton("Reject panorama")
        accept = QPushButton("Accept for landmark analysis")
        accept.setDefault(True)
        reject.clicked.connect(self.reject)
        accept.clicked.connect(self.accept)
        buttons.addWidget(reject)
        buttons.addWidget(accept)
        layout.addLayout(buttons)

    @staticmethod
    def _preview(title, array):
        panel = QWidget()
        box = QVBoxLayout(panel)
        heading = QLabel(title)
        heading.setAlignment(Qt.AlignCenter)
        heading.setStyleSheet("font-weight: 700;")
        view = QLabel()
        view.setAlignment(Qt.AlignCenter)
        view.setMinimumSize(320, 260)
        view.setStyleSheet("background: #202020; border: 1px solid #777;")
        a = np.asarray(array)
        if a.ndim == 2:
            q = QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QImage.Format_Grayscale8).copy()
        else:
            rgb = a if a.shape[2] == 3 else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
            q = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format_RGB888).copy()
        view.setPixmap(QPixmap.fromImage(q).scaled(
            560, 500, Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))
        box.addWidget(heading)
        box.addWidget(view, 1)
        return panel


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lower Limb Alignment Analyzer v2.1 — Core + Lower Limb")
        self.resize(1600, 1000)
        self.rgb = None
        self.scale = None
        self.points = {"Right": {}, "Left": {}}
        self.hip_circles = {}
        self.side = "Right"
        self.results = None
        self.active = None
        self.active_kind = "point"
        self.editing = False

        root = QWidget()
        layout = QHBoxLayout(root)
        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)

        bar = QHBoxLayout()
        open_btn = QPushButton("Open radiograph")
        open_btn.clicked.connect(self.open_image)
        bar.addWidget(open_btn)
        stitch_btn = QPushButton('Stitch 2–3 exposures')
        stitch_btn.clicked.connect(self.stitch_images)
        bar.addWidget(stitch_btn)
        for label, callback in (
            ("Zoom +", self.zoom_in),
            ("Zoom −", self.zoom_out),
            ("Fit / Reset", self.fit_image),
        ):
            btn = QPushButton(label)
            btn.clicked.connect(callback)
            bar.addWidget(btn)
        self.mode_label = QLabel("MODE: LOCKED")
        self.mode_label.setStyleSheet(
            "font-size: 11pt; font-weight: 700; color: #b03030; padding: 5px;"
        )
        bar.addWidget(self.mode_label)
        ll.addLayout(bar)

        self.canvas = ImageCanvas()
        self.canvas.point_clicked.connect(self.place_point)
        self.canvas.point_moved.connect(self.move_point)
        self.canvas.line_drawn.connect(self.place_line)
        self.canvas.circle_changed.connect(self.update_hip_circle)
        self.canvas.set_editing(False)
        ll.addWidget(self.canvas, 1)

        nav_help = QLabel(
            "Mouse wheel: zoom toward pointer • Middle-button drag: pan • "
            "Landmark changes require Edit mode."
        )
        nav_help.setWordWrap(True)
        nav_help.setStyleSheet("font-size: 10pt; color: #555;")
        ll.addWidget(nav_help)

        right = QWidget()
        rl = QVBoxLayout(right)
        title = QLabel("Landmark placement and measurements")
        title.setStyleSheet("font-size: 17pt; font-weight: 700;")
        rl.addWidget(title)
        rl.addWidget(QLabel("Patient side (verify radiographic laterality):"))
        self.sidebox = QComboBox()
        self.sidebox.addItems(["Right", "Left"])
        self.sidebox.currentTextChanged.connect(self.change_side)
        rl.addWidget(self.sidebox)

        instruction = QLabel(
            "Select a point and click to place it. Select a line and drag once to draw it. "
            "Draw shaft axes proximal-to-distal and joint lines medial-to-lateral. "
            "In Edit mode, drag a marker dot to refine it."
        )
        instruction.setWordWrap(True)
        instruction.setStyleSheet("font-size: 11pt;")
        rl.addWidget(instruction)
        self.circle_help = QLabel(
            "Femoral head: click the estimated centre, then drag outward to define the "
            "circle. Adjust its green handle. The centre is used as the hip landmark."
        )
        self.circle_help.setWordWrap(True)
        self.circle_help.setStyleSheet("font-size: 10.5pt;")
        rl.addWidget(self.circle_help)

        mode_row = QHBoxLayout()
        self.edit_btn = QPushButton("Edit landmarks")
        self.edit_btn.setMinimumHeight(42)
        self.edit_btn.setStyleSheet("font-size: 11pt; font-weight: 700;")
        self.edit_btn.clicked.connect(self.enter_edit_mode)
        mode_row.addWidget(self.edit_btn)
        self.finish_btn = QPushButton("Finish / Lock")
        self.finish_btn.setMinimumHeight(42)
        self.finish_btn.setStyleSheet("font-size: 11pt; font-weight: 700;")
        self.finish_btn.clicked.connect(self.finish_editing)
        mode_row.addWidget(self.finish_btn)
        rl.addLayout(mode_row)

        self.list = QListWidget()
        self.list.setStyleSheet(
            "QListWidget { font-size: 11pt; } QListWidget::item { padding: 7px; }"
        )
        self.list.currentRowChanged.connect(self.select_landmark)
        rl.addWidget(self.list, 1)

        self.scale_label = QLabel("Physical calibration unavailable — MAD will not be reported.")
        self.scale_label.setWordWrap(True)
        self.scale_label.setStyleSheet("font-size: 10.5pt;")
        rl.addWidget(self.scale_label)

        for label, callback in (
            ("Set known scale (mm/pixel)", self.calibrate),
            ("Calculate measurements", self.calculate),
            ("Export annotated PNG + measurements", self.export_png),
            ("Export clean image", self.export_clean_png),
            ("Export editable DOCX report", self.export_docx),
        ):
            btn = QPushButton(label)
            btn.setMinimumHeight(38)
            btn.setStyleSheet("font-size: 10.5pt; font-weight: 600;")
            btn.clicked.connect(callback)
            rl.addWidget(btn)

        self.status = QLabel("Open a bilateral standing long-leg AP image. Landmark editing is locked until Edit is selected.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("font-size: 10pt;")
        rl.addWidget(self.status)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([1160, 440])
        layout.addWidget(split)
        self.setCentralWidget(root)
        self.populate()
        self._update_mode_controls()

    def _update_mode_controls(self):
        self.canvas.set_editing(self.editing)
        self.edit_btn.setEnabled(not self.editing)
        self.finish_btn.setEnabled(self.editing)
        if self.editing:
            self.mode_label.setText("MODE: EDITING")
            self.mode_label.setStyleSheet(
                "font-size: 11pt; font-weight: 700; color: #176b2c; padding: 5px;"
            )
        else:
            self.mode_label.setText("MODE: LOCKED")
            self.mode_label.setStyleSheet(
                "font-size: 11pt; font-weight: 700; color: #b03030; padding: 5px;"
            )

    def enter_edit_mode(self):
        if self.rgb is None:
            QMessageBox.information(self, "No image", "Open a radiograph before editing landmarks.")
            return
        self.editing = True
        self._update_mode_controls()
        self.status.setText("Editing enabled. Place or adjust landmarks; select Finish / Lock when complete.")

    def finish_editing(self):
        if not self.editing:
            return
        answer = QMessageBox.question(
            self, "Finish landmark editing",
            "Lock the current landmarks and prevent accidental changes?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
        )
        if answer != QMessageBox.Yes:
            return
        self.editing = False
        self._update_mode_controls()
        self.status.setText("Landmarks locked. Select Edit landmarks to make further corrections.")

    def zoom_in(self):
        self.canvas.zoom_in()

    def zoom_out(self):
        self.canvas.zoom_out()

    def fit_image(self):
        self.canvas.fit_image()

    def populate(self):
        self.list.blockSignals(True)
        self.list.clear()
        for _key, label, _kind in LANDMARKS[self.side]:
            self.list.addItem(label)
        self.list.blockSignals(False)
        self.list.setCurrentRow(0)
        self.select_landmark(0)

    def change_side(self, side):
        self.side = side
        self.populate()
        self.refresh()

    def select_landmark(self, row):
        if 0 <= row < len(LANDMARKS[self.side]):
            self.active, _label, self.active_kind = LANDMARKS[self.side][row]
            self.canvas.set_active(f"{self.side}.{self.active}", self.active_kind)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open radiograph", "",
            "DICOM / Images (*.dcm *.dicom *.png *.jpg *.jpeg *.tif *.tiff *.bmp)"
        )
        if not path:
            return
        try:
            self.rgb, self.scale = load_image(path)
            self.points = {"Right": {}, "Left": {}}
            self.hip_circles = {}
            self.editing = False
            self.canvas.set_image(self.rgb)
            self.canvas.set_scale(self.scale)
            self._update_mode_controls()
            self.refresh()
            if isinstance(self.scale, (tuple, list)):
                self.scale_label.setText(
                    f"DICOM PixelSpacing: row {self.scale[0]:.5f}, column {self.scale[1]:.5f} mm/px"
                )
            elif self.scale:
                self.scale_label.setText(f"Manual calibration: {self.scale:.5f} mm/px")
            else:
                self.scale_label.setText("Physical calibration unavailable — MAD and segment lengths withheld.")
            self.status.setText(os.path.basename(path) + " — select Edit landmarks to begin.")
        except Exception as exc:
            QMessageBox.critical(self, "Load error", str(exc))

    def stitch_images(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select 2–3 overlapping exposures in proximal-to-distal order", "",
            "DICOM / Images (*.dcm *.dicom *.png *.jpg *.jpeg *.tif *.tiff *.bmp)"
        )
        if not paths:
            return
        if len(paths) not in (2, 3):
            QMessageBox.warning(self, "Stitching", "Select exactly 2 or 3 exposures.")
            return
        try:
            loaded = [load_image(path) for path in paths]
            images = [item[0] for item in loaded]
            spacings = [item[1] for item in loaded]
            panorama, meta = stitch_exposures(images, spacings)
            # Keep source exposures and proposal visible until explicit radiologist acceptance.
            review = StitchReviewDialog(images, panorama, meta, self)
            if review.exec() != QDialog.Accepted:
                self.status.setText("Stitch rejected. Proposed panorama discarded.")
                return
            self.rgb = panorama
            self.scale = meta.get("pixel_spacing") if meta.get("pixel_spacing_preserved") else None
            self.points = {"Right": {}, "Left": {}}
            self.hip_circles = {}
            self.editing = False
            self.canvas.set_image(self.rgb)
            self.canvas.set_scale(self.scale)
            self._update_mode_controls()
            self.refresh()
            if self.scale is not None:
                self.scale_label.setText("Consistent DICOM PixelSpacing: {}; independent verification required.".format(self.scale))
            else:
                self.scale_label.setText("Stitch calibration not asserted. Verify physical scale before reporting MAD.")
            self.status.setText("Radiologist accepted stitched image. Verify geometry and calibration before landmark placement.")
        except Exception as exc:
            QMessageBox.warning(self, "Stitching refused", str(exc) +
                "\nNo stitched image was produced. Check exposure order, overlap and acquisition consistency.")

    def place_point(self, x, y):
        if self.rgb is None or self.active is None or self.active_kind != "point" or not self.editing:
            return
        self.points[self.side][self.active] = (x, y)
        self.refresh()
        self.status.setText(f"Placed {self.side} {self.active}")

    def place_line(self, group_key, x1, y1, x2, y2):
        if not self.editing or self.rgb is None or group_key not in LINE_ENDPOINTS:
            return
        first, second = LINE_ENDPOINTS[group_key]
        self.points[self.side][first] = (x1, y1)
        self.points[self.side][second] = (x2, y2)
        self.refresh()
        self.status.setText(
            f"Drawn {self.side} {LINE_LABELS[group_key]}; endpoints can be refined separately."
        )

    def move_point(self, key, x, y):
        if not self.editing:
            return
        side, landmark = key.split(".", 1)
        if landmark in self.points.get(side, {}):
            self.points[side][landmark] = (x, y)
            self.refresh()
            self.status.setText(f"Adjusted {side} {landmark}; dependent geometry updated.")

    def update_hip_circle(self, key, radius):
        if not self.editing:
            return
        self.hip_circles[key] = radius
        self.refresh()
        self.status.setText(f"Femoral head circle refined: {key.split('.')[0]}.")

    def refresh(self):
        pts = {f"{side}.{key}": value
               for side, data in self.points.items() for key, value in data.items()}
        self.canvas.set_points(pts, self.hip_circles)
        if self.rgb is not None:
            self.results = calculate_all(self.points, self.scale)

    def calibrate(self):
        value, ok = QInputDialog.getDouble(
            self, "Scale calibration", "Known mm per pixel:", 0.1, 0.00001, 100, 5
        )
        if ok:
            self.scale = value
            self.canvas.set_scale(self.scale)
            self.scale_label.setText(f"Manual calibration: {value:.5f} mm/px (verify)")
            self.refresh()

    def calculate(self):
        if self.rgb is None:
            return
        self.results = calculate_all(self.points, self.scale)
        reference = {
            "HKA_included_angle_deg": "Near 180°",
            "aTFA_lateral_deg": "173–175°",
            "aMFA_deg": "6 ± 1°",
            "mLDFA_deg": "87 ± 3°",
            "mMPTA_deg": "87 ± 3°",
            "aLDFA_deg": "81 ± 2°",
            "aMPTA_deg": "87 ± 3°",
            "JLCA_signed_deg": "0–1° medial convergence; positive medial / negative lateral",
            "MAD_signed_mm": "4 ± 2 mm medial to knee centre",
            "Mechanical_TFA_deviation_deg": "Near 0°; positive varus / negative valgus",
        }
        lines = []
        for side, data in self.results.items():
            lines.append(side + ":")
            if data.get("missing_landmarks"):
                lines.append(" Missing: " + ", ".join(data["missing_landmarks"]))
            for key, value in data.items():
                if key in ("missing_landmarks", "MAD_note"):
                    continue
                if isinstance(value, (int, float)):
                    ref = f" | reference: {reference[key]}" if key in reference else ""
                    lines.append(f" {key}: {value:.2f}{ref}")
                elif isinstance(value, str):
                    lines.append(f" {key}: {value}")
                else:
                    lines.append(f" {key}: unavailable")
            lines.append(" " + data.get("MAD_note", ""))
        QMessageBox.information(self, "Results", "\n".join(lines))
        self.status.setText("Review all landmarks, laterality, calibration and measurements.")

    def annotated(self, include_measurements=True):
        """Render collision-aware, anatomically anchored overlays and a separate results footer."""
        from .annotation_geometry import angle_annotation_specs, place_label
        image = self.rgb.copy()
        self.results = calculate_all(self.points, self.scale)
        h, w = image.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        occupied = []
        # Reserve both limbs' marker neighborhoods before placing any labels.
        for limb_points in self.points.values():
            for x, y in limb_points.values():
                occupied.append((x-22, y-22, x+22, y+22))

        for side, data in self.points.items():
            color = (30, 190, 255) if side == "Right" else (255, 175, 35)
            hip_key = f"{side}.hip"
            if "hip" in data and self.hip_circles.get(hip_key, 0) > 0:
                hx, hy = data["hip"]
                cv2.circle(image, (int(round(hx)), int(round(hy))),
                           int(round(self.hip_circles[hip_key])), (80, 255, 130), 5, cv2.LINE_AA)
            pairs = (("femur_shaft_prox", "femur_shaft_dist"),
                     ("tibia_shaft_prox", "tibia_shaft_dist"),
                     ("df_med", "df_lat"), ("tp_med", "tp_lat"), ("hip", "ankle"))
            for first, second in pairs:
                if first in data and second in data:
                    p1 = tuple(int(round(v)) for v in data[first])
                    p2 = tuple(int(round(v)) for v in data[second])
                    cv2.line(image, p1, p2, color, 7 if first != "hip" else 5, cv2.LINE_AA)


            # Draw all markers before labels, then place labels in free nearby space.
            for key, (x, y) in data.items():
                xi, yi = int(round(x)), int(round(y))
                cv2.circle(image, (xi, yi), 15, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.circle(image, (xi, yi), 9, color, -1, cv2.LINE_AA)

            for key, (x, y) in data.items():
                label = f"{side[0]}: {key}"
                (tw, th), baseline = cv2.getTextSize(label, font, 0.62, 2)
                rect = place_label((x, y), tw + 8, th + baseline + 8,
                                   occupied, bounds=(0, 0, w, h),
                                   preferred_angle=-math.pi/4)
                lx, ly = int(round(rect[0] + 4)), int(round(rect[1] + th + 2))
                cv2.putText(image, label, (lx, ly), font, 0.62,
                            (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(image, label, (lx, ly), font, 0.62,
                            color, 2, cv2.LINE_AA)
                occupied.append((rect[0], rect[1], rect[2], rect[3]))

            # Use the same angle definitions, vertices and rays as the editable canvas.
            vals = self.results.get(side, {})
            for spec in angle_annotation_specs(data, vals, side):
                vertex = spec["vertex"]
                ray1, ray2 = spec["ray1"], spec["ray2"]
                a0 = math.atan2(ray1[1]-vertex[1], ray1[0]-vertex[0])
                b0 = math.atan2(ray2[1]-vertex[1], ray2[0]-vertex[0])
                delta = (b0-a0+math.pi) % (2*math.pi)-math.pi
                mid = a0 + delta/2.0
                radius = float(spec["radius"])
                arc_pts = [
                    [int(round(vertex[0] + radius*math.cos(t))),
                     int(round(vertex[1] + radius*math.sin(t)))]
                    for t in np.linspace(a0, a0+delta, max(20, int(abs(delta)*24)))
                ]
                if len(arc_pts) >= 2:
                    cv2.polylines(image, [np.asarray(arc_pts, np.int32)], False,
                                  (255, 255, 255), 8, cv2.LINE_AA)
                    cv2.polylines(image, [np.asarray(arc_pts, np.int32)], False,
                                  color, 4, cv2.LINE_AA)

                label = spec["label"]
                (tw, th), baseline = cv2.getTextSize(label, font, 0.78, 2)
                rect = place_label(vertex, tw + 12, th + baseline + 10,
                                   occupied, bounds=(0, 0, w, h),
                                   preferred_angle=mid)
                lx, ly = int(round(rect[0] + 6)), int(round(rect[1] + th + 2))
                cv2.putText(image, label, (lx, ly), font, 0.78,
                            (0, 0, 0), 6, cv2.LINE_AA)
                cv2.putText(image, label, (lx, ly), font, 0.78,
                            (255, 255, 255), 2, cv2.LINE_AA)
                occupied.append((rect[0], rect[1], rect[2], rect[3]))

                # A fine leader links the non-overlapping label to its actual arc.
                target = (int(round(vertex[0] + (radius-3)*math.cos(mid))),
                          int(round(vertex[1] + (radius-3)*math.sin(mid))))
                center = (int(round((rect[0]+rect[2])/2)),
                          int(round((rect[1]+rect[3])/2)))
                cv2.line(image, center, target, color, 2, cv2.LINE_AA)

        if not include_measurements:
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Measurements occupy a dedicated footer and never cover radiographic anatomy.
        rows = []
        abbreviations = ("HKA_included_angle_deg", "Mechanical_TFA_deviation_deg",
                         "MAD_signed_mm", "mLDFA_deg", "mMPTA_deg",
                         "aLDFA_deg", "aMPTA_deg", "JLCA_signed_deg",
                         "aTFA_lateral_deg", "aMFA_deg")
        labels = {"HKA_included_angle_deg": "HKA included",
                  "Mechanical_TFA_deviation_deg": "HKA deviation",
                  "MAD_signed_mm": "MAD (mm)", "mLDFA_deg": "mLDFA",
                  "mMPTA_deg": "mMPTA", "aLDFA_deg": "aLDFA",
                  "aMPTA_deg": "aMPTA", "JLCA_signed_deg": "JLCA",
                  "aTFA_lateral_deg": "aTFA", "aMFA_deg": "aMFA"}
        for side in ("Right", "Left"):
            vals = self.results.get(side, {})
            pieces = []
            for key in abbreviations:
                value = vals.get(key)
                if value is not None:
                    if key == "MAD_signed_mm":
                        pieces.append(f"{labels[key]} {value:+.1f}")
                    elif key == "Mechanical_TFA_deviation_deg":
                        pieces.append(f"{labels[key]} {value:+.1f}°")
                    elif key == "JLCA_signed_deg":
                        pieces.append(f"{labels[key]} {value:+.1f}°")
                    elif key == "HKA_included_angle_deg":
                        pieces.append(f"{labels[key]} {value:.1f}°")
                    else:
                        pieces.append(f"{labels[key]} {value:.1f}°")
            rows.append(f"{side}: " + (" | ".join(pieces) if pieces else
                         "Measurements unavailable / landmarks incomplete"))
        footer_h = 94
        footer = np.full((footer_h, w, 3), 245, dtype=np.uint8)
        cv2.line(footer, (0, 0), (w, 0), (70, 70, 70), 2)
        for i, line in enumerate(rows):
            cv2.putText(footer, line, (12, 27 + i*29), font, 0.58,
                        (25, 25, 25), 1, cv2.LINE_AA)
        note = ("MAD: perpendicular offset from hip-to-ankle axis to tibial joint-line center; " 
                "+ medial / - lateral (mm); HKA deviation: + varus / - valgus; "
                "JLCA: + medial / - lateral convergence.")
        cv2.putText(footer, note, (12, 86), font, 0.43,
                    (75, 75, 75), 1, cv2.LINE_AA)
        return cv2.cvtColor(np.vstack([image, footer]), cv2.COLOR_RGB2BGR)

    def export_png(self):
        if self.rgb is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save annotated image with measurements", "LLAA_annotated_with_measurements.png", "PNG (*.png)"
        )
        if path:
            cv2.imwrite(path, self.annotated(include_measurements=True))
            self.status.setText("Saved annotated radiograph and measurement summary: " + path)

    def export_clean_png(self):
        if self.rgb is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save clean radiograph", "LLAA_clean.png", "PNG (*.png)"
        )
        if path:
            cv2.imwrite(path, cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR))
            self.status.setText("Saved clean radiograph: " + path)

    def export_docx(self):
        if self.rgb is None:
            return
        if self.results is None:
            self.results = calculate_all(self.points, self.scale)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save editable report", "LLAA_report.docx", "Word (*.docx)"
        )
        if not path:
            return
        image_path = os.path.splitext(path)[0] + "_annotated.png"
        cv2.imwrite(image_path, self.annotated(include_measurements=True))
        try:
            export_docx(path, self.results, image_path)
            QMessageBox.information(self, "Export complete", f"Report: {path}\nImage: {image_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export error", str(exc))


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
