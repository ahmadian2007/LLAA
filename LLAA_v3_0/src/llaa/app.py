"""Minimal integrated LLAA 3.0 desktop shell."""

from __future__ import annotations

import json
import sys
import math
from dataclasses import asdict
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, Signal, QRectF
from PySide6.QtGui import QAction, QImage, QPixmap, QPen, QBrush, QPainter, QPainterPath, QPainterPathStroker, QFont, QColor
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QGraphicsPixmapItem, QGraphicsScene, QGraphicsItem,
    QGraphicsView, QMainWindow, QMessageBox, QSplitter, QTextEdit, QTableWidget, QTableWidgetItem, QDialog, QGridLayout, QInputDialog,
    QVBoxLayout, QHBoxLayout, QWidget, QLabel, QCheckBox, QComboBox, QPushButton,
    QGraphicsEllipseItem, QGraphicsRectItem, QGraphicsSimpleTextItem, QGraphicsLineItem, QGraphicsPathItem, QListWidget, QListWidgetItem, QScrollArea,
)

from llaa.dicom_io import load_image
from llaa.display import dicom_display_uint8, raster_display_uint8
from llaa.domain import CoordinateFrame, Landmark, ReviewStatus, SourceImage
from llaa.geometry import pixel_to_calibrated_mm
from llaa.measurements import calculate_hka, calculate_mad, calculate_side
from llaa.stitching import stitch_sequence


class ImageView(QGraphicsView):
    pointClicked = Signal(float, float)
    pointDragged = Signal(str, float, float)
    dragFinished = Signal(str)
    pairDrawn = Signal(float, float, float, float)
    hipCircleDrawn = Signal(float, float, float)
    hipCircleRadiusChanged = Signal(float)

    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.TextAntialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        # Left mouse is reserved for landmark placement/editing. Panning is
        # deliberately handled only by the middle mouse button below.
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._press_position = None
        self._drag_key = None
        self._pan_last_position = None
        self.pair_placement_enabled = False
        self._pair_start = None
        self._pair_dragging = False
        self._pair_preview = None
        self.hip_circle_placement_enabled = False
        self._hip_circle_start = None
        self._hip_circle_preview = None

    def _zoom(self, factor: float):
        current = abs(self.transform().m11())
        target = max(0.05, min(12.0, current * factor))
        if current > 0:
            factor = target / current
        self.scale(factor, factor)

    def zoom_in(self):
        self._zoom(1.25)

    def zoom_out(self):
        self._zoom(1.0 / 1.25)

    def actual_size(self):
        if not self.scene.items():
            return
        self.resetTransform()
        self.centerOn(self.scene.itemsBoundingRect().center())

    def fit_image(self):
        bounds = self.scene.itemsBoundingRect()
        if not bounds.isNull():
            self.fitInView(bounds, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self._zoom(factor)
        event.accept()

    def mousePressEvent(self, event):
        position = event.position().toPoint()
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_last_position = position
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            item = self.itemAt(position)
            key = item.data(0) if item is not None else None
            if isinstance(key, str) and key:
                self._drag_key = key
                event.accept()
                return
            if self.hip_circle_placement_enabled:
                # One click-drag gesture defines both the femoral-head centre
                # (mouse-down) and circle radius (mouse-up). Do not commit the
                # landmark until release, so the operation is atomic.
                self._hip_circle_start = self.mapToScene(position)
                self._hip_circle_preview = QGraphicsEllipseItem()
                preview_pen = QPen(Qt.GlobalColor.white, 3, Qt.PenStyle.DashLine)
                preview_pen.setCosmetic(True)
                self._hip_circle_preview.setPen(preview_pen)
                self._hip_circle_preview.setBrush(QBrush(Qt.BrushStyle.NoBrush))
                self._hip_circle_preview.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self._hip_circle_preview.setZValue(200)
                self.scene.addItem(self._hip_circle_preview)
                self._hip_circle_preview.setRect(
                    self._hip_circle_start.x() - 1.0,
                    self._hip_circle_start.y() - 1.0, 2.0, 2.0
                )
                event.accept()
                return
            if self.pair_placement_enabled:
                self._pair_start = self.mapToScene(position)
                self._pair_dragging = True
                # Show a live rubber-band line while the user is drawing.
                self._pair_preview = QGraphicsLineItem(
                    self._pair_start.x(), self._pair_start.y(),
                    self._pair_start.x(), self._pair_start.y()
                )
                preview_pen = QPen(Qt.GlobalColor.white, 3, Qt.PenStyle.DashLine)
                preview_pen.setCosmetic(True)
                self._pair_preview.setPen(preview_pen)
                self._pair_preview.setZValue(200)
                self.scene.addItem(self._pair_preview)
                event.accept()
                return
            self._press_position = position
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        position = event.position().toPoint()
        if self._pan_last_position is not None:
            delta = position - self._pan_last_position
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            self._pan_last_position = position
            event.accept()
            return
        if self._hip_circle_start is not None:
            point = self.mapToScene(position)
            radius = max(1.0, math.hypot(
                point.x() - self._hip_circle_start.x(),
                point.y() - self._hip_circle_start.y()
            ))
            if self._hip_circle_preview is not None:
                self._hip_circle_preview.setRect(
                    self._hip_circle_start.x() - radius,
                    self._hip_circle_start.y() - radius,
                    2.0 * radius, 2.0 * radius
                )
            event.accept()
            return
        if self._pair_dragging:
            point = self.mapToScene(position)
            if self._pair_preview is not None and self._pair_start is not None:
                self._pair_preview.setLine(
                    self._pair_start.x(), self._pair_start.y(), point.x(), point.y()
                )
            event.accept()
            return
        if self._drag_key is not None:
            point = self.mapToScene(position)
            self.pointDragged.emit(self._drag_key, float(point.x()), float(point.y()))
            event.accept()
            return
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton and self._pan_last_position is not None:
            self._pan_last_position = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._hip_circle_start is not None:
            end = self.mapToScene(event.position().toPoint())
            start = self._hip_circle_start
            radius = math.hypot(end.x() - start.x(), end.y() - start.y())
            self._hip_circle_start = None
            if self._hip_circle_preview is not None:
                self.scene.removeItem(self._hip_circle_preview)
                self._hip_circle_preview = None
            self.hipCircleDrawn.emit(float(start.x()), float(start.y()), float(max(radius, 1.0)))
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._pair_dragging:
            end = self.mapToScene(event.position().toPoint())
            start = self._pair_start
            self._pair_start = None
            self._pair_dragging = False
            if self._pair_preview is not None:
                self.scene.removeItem(self._pair_preview)
                self._pair_preview = None
            if start is not None and (event.position().toPoint() - self.mapFromScene(start)).manhattanLength() > 5:
                self.pairDrawn.emit(float(start.x()), float(start.y()), float(end.x()), float(end.y()))
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._drag_key is not None:
            key = self._drag_key
            self._drag_key = None
            self.dragFinished.emit(key)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._press_position is not None:
            position = event.position().toPoint()
            if (position - self._press_position).manhattanLength() <= 4:
                scene_position = self.mapToScene(position)
                self.pointClicked.emit(float(scene_position.x()), float(scene_position.y()))
        self._press_position = None
        event.accept()

    def show_array(self, pixels: np.ndarray, metadata=None, landmarks=None, rois=None, roi_candidates=None, hip_radii=None, angle_values=None, segmentation_labels=None, show_annotations=True, preserve_view=True):
        metadata = metadata or {}
        hip_radii = hip_radii or {}
        angle_values = angle_values or {}
        had_image = bool(self.scene.items()) and preserve_view
        old_transform = self.transform()
        old_center = self.mapToScene(self.viewport().rect().center()) if had_image else None
        if metadata.get("modality") == "RASTER":
            display = raster_display_uint8(pixels)
        else:
            display = dicom_display_uint8(pixels, metadata)
        h, w = display.shape
        qimg = QImage(display.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        self.scene.clear()
        self.scene.addItem(QGraphicsPixmapItem(QPixmap.fromImage(qimg)))
        if segmentation_labels is not None and np.shape(segmentation_labels) == display.shape:
            overlay = np.zeros((h, w, 4), dtype=np.uint8)
            labels = np.asarray(segmentation_labels)
            overlay[labels == 1] = (0, 235, 110, 105)   # femur
            overlay[labels == 2] = (255, 155, 0, 105)   # tibia
            overlay_image = QImage(
                overlay.data, w, h, 4 * w, QImage.Format.Format_RGBA8888
            ).copy()
            mask_item = QGraphicsPixmapItem(QPixmap.fromImage(overlay_image))
            mask_item.setZValue(10)
            mask_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.scene.addItem(mask_item)
        if roi_candidates:
            for candidate_group, candidates in roi_candidates.items():
                for candidate in candidates:
                    x1, y1, x2, y2 = candidate["xyxy_source_pixels"]
                    score = candidate["score"]
                    rect = QGraphicsRectItem(x1, y1, x2 - x1, y2 - y1)
                    rect.setPen(QPen(QColor(255, 170, 35), 1, Qt.PenStyle.DashLine))
                    rect.setZValue(12)
                    self.scene.addItem(rect)
                    tag = QGraphicsSimpleTextItem(f"{candidate_group} {score:.2f}")
                    tag.setBrush(QBrush(QColor(255, 190, 70)))
                    tag.setFont(QFont("Arial", 10, QFont.Weight.Bold))
                    tag.setPos(x1 + 2, y1 + 2)
                    tag.setZValue(13)
                    self.scene.addItem(tag)
        if rois:
            for joints in rois.values():
                for box in joints.values():
                    x1, y1, x2, y2 = box
                    rect = QGraphicsRectItem(x1, y1, x2 - x1, y2 - y1)
                    rect.setPen(QPen(Qt.GlobalColor.cyan, 2))
                    rect.setZValue(14)
                    self.scene.addItem(rect)
        if landmarks:
            label_rects = []

            angle_strokes = []

            preferred_side_dx = 1

            def add_readable_label(text_item, anchor_x, anchor_y, offsets, color, font_size=12):
                text_item.setBrush(QBrush(color))
                font = QFont()
                font.setBold(True)
                font.setPointSize(font_size)
                text_item.setFont(font)
                text_item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                text_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                # First move each side's labels outward, away from the image-centre
                # marker/axis. Then try the anatomical local offsets and wider positions.
                outward = [
                    (preferred_side_dx * dx, dy)
                    for dx, dy in ((28, -24), (52, 12), (78, -58), (105, 42),
                                   (135, -92), (165, 78), (205, -130), (235, 118))
                ]
                candidates = outward + list(offsets) + [
                    (18, -42), (18, 30), (-180, -42), (-180, 30),
                    (38, -8), (-205, -8), (-90, -65), (-90, 55),
                    (70, -75), (70, 55), (-240, -75), (-240, 55),
                    (0, -95), (0, 80), (-260, 0), (90, 0),
                ]
                local_rect = text_item.boundingRect()
                step = max(24, int(max(local_rect.width(), local_rect.height()) + 12))
                # Dedicated side gutters are the first fallback when local
                # annotation positions are crowded around the joint.
                rail_x = (-local_rect.width() - 22 if preferred_side_dx < 0 else w + 22)
                rail_slots = [(rail_x, gy) for gy in range(
                    8, max(9, h - int(local_rect.height()) - 4),
                    max(30, int(local_rect.height()) + 12))]
                grid = rail_slots + [
                    (gx, gy)
                    for gy in range(4, max(5, h - int(local_rect.height()) - 3), step)
                    for gx in (range(4, max(5, w - int(local_rect.width()) - 3), step)
                               if preferred_side_dx > 0 else
                               range(max(4, w - int(local_rect.width()) - 4), 3, -step))
                ]
                chosen = None
                for dx, dy in candidates:
                    text_item.setPos(anchor_x + dx, anchor_y + dy)
                    rect = text_item.sceneBoundingRect().adjusted(-5, -4, 5, 4)
                    rect_path = QPainterPath()
                    rect_path.addRect(rect)
                    inside_image = (
                        rect.left() >= 1 and rect.top() >= 1
                        and rect.right() <= w - 1 and rect.bottom() <= h - 1
                    )
                    hits_arc = any(stroke.intersects(rect_path) for stroke in angle_strokes)
                    hits_marker = any(rect.intersects(obstacle) for obstacle in marker_obstacles)
                    if (inside_image and not hits_arc and not hits_marker
                            and not any(rect.intersects(old) for old in label_rects)):
                        chosen = rect
                        break
                if chosen is None:
                    for gx, gy in grid:
                        text_item.setPos(gx, gy)
                        rect = text_item.sceneBoundingRect().adjusted(-5, -4, 5, 4)
                        rect_path = QPainterPath()
                        rect_path.addRect(rect)
                        if (not any(rect.intersects(old) for old in label_rects)
                                and not any(rect.intersects(obstacle) for obstacle in marker_obstacles)
                                and not any(stroke.intersects(rect_path) for stroke in angle_strokes)):
                            chosen = rect
                            break
                if chosen is None:
                    # Never knowingly place an overlapping label. Keep the text item
                    # out of the scene if this unusually crowded view has no free slot.
                    return None
                label_rects.append(chosen)
                text_item.setZValue(80)
                # The checkbox controls text labels only. Anatomical lines,
                # angle arcs, markers and the hip circle remain visible.
                if show_annotations:
                    self.scene.addItem(text_item)
                return chosen

            marker_obstacles = []
            for landmark in landmarks:
                px, py = landmark.pixel_coordinates or (landmark.x, landmark.y)
                marker_obstacles.append(QRectF(px - 13, py - 13, 26, 26))

            by_side = {}
            for landmark in landmarks:
                name = landmark.key.split(".", 1)[-1]
                side = landmark.key.split(".", 1)[0] if "." in landmark.key else "default"
                by_side.setdefault(side, {})[name] = landmark
            # Connected mechanical/anatomical axes and joint-line pairs.
            for side_name, side_points in by_side.items():
                side_mean_x = sum((p.pixel_coordinates or (p.x, p.y))[0] for p in side_points.values()) / len(side_points)
                preferred_side_dx = -1 if side_mean_x < w / 2 else 1

                def xy(name):
                    item = side_points[name]
                    return item.pixel_coordinates or (item.x, item.y)

                def add_angle_arc(center, ray_a, ray_b, label, color, value=None, extra_caption=None):
                    ax, ay = ray_a[0] - center[0], ray_a[1] - center[1]
                    bx, by = ray_b[0] - center[0], ray_b[1] - center[1]
                    if math.hypot(ax, ay) < 1 or math.hypot(bx, by) < 1:
                        return
                    start_angle = math.atan2(ay, ax)
                    delta = math.atan2(ax * by - ay * bx, ax * bx + ay * by)
                    base_radius = max(48.0, min(76.0, min(w, h) * 0.025))
                    chosen_path = None
                    chosen_stroke = None
                    chosen_radius = base_radius
                    for radius_factor in (1.0, 1.28, 1.58, 1.92, 2.3, 2.8, 3.4, 4.1):
                        radius = base_radius * radius_factor
                        candidate = QPainterPath()
                        for index in range(49):
                            angle = start_angle + delta * index / 48.0
                            point = (center[0] + radius * math.cos(angle),
                                     center[1] + radius * math.sin(angle))
                            if index == 0:
                                candidate.moveTo(*point)
                            else:
                                candidate.lineTo(*point)
                        stroker = QPainterPathStroker()
                        stroker.setWidth(9.0)
                        stroke = stroker.createStroke(candidate)
                        bounds = stroke.boundingRect()
                        inside_image = (
                            bounds.left() >= 1 and bounds.top() >= 1
                            and bounds.right() <= w - 1 and bounds.bottom() <= h - 1
                        )
                        hits_label = False
                        for occupied in label_rects:
                            occupied_path = QPainterPath()
                            occupied_path.addRect(occupied)
                            if stroke.intersects(occupied_path):
                                hits_label = True
                                break
                        if (inside_image and not hits_label
                                and not any(stroke.intersects(old) for old in angle_strokes)):
                            chosen_path, chosen_stroke, chosen_radius = candidate, stroke, radius
                            break
                    if chosen_path is None:
                        # Do not draw an arc in a position that collides with an
                        # existing label/arc or leaves the image bounds.
                        return
                    arc = QGraphicsPathItem(chosen_path)
                    arc_pen = QPen(Qt.GlobalColor.white, 5)
                    arc_pen.setCosmetic(True)
                    arc.setPen(arc_pen)
                    arc.setZValue(30)
                    self.scene.addItem(arc)
                    angle_strokes.append(chosen_stroke)

                    mid = start_angle + delta / 2.0
                    label_x = center[0] + (chosen_radius + 30) * math.cos(mid)
                    label_y = center[1] + (chosen_radius + 30) * math.sin(mid)
                    caption_lines = []
                    if value is not None:
                        caption_lines.append(f"{label} {value:.1f}°")
                    else:
                        caption_lines.append(label)
                    if extra_caption:
                        caption_lines.append(extra_caption)
                    text = QGraphicsSimpleTextItem("\n".join(caption_lines))
                    add_readable_label(
                        text, label_x, label_y,
                        [(18, -24), (18, 12), (-210, -24), (-210, 12)],
                        Qt.GlobalColor.white, font_size=18
                    )

                values = angle_values.get(side_name, {})

                # HKA and mechanical TFA are two descriptions of the same pair
                # of mechanical axes: one arc, with both clinically useful values.
                if all(k in side_points for k in ("hip", "femoral_knee", "tibial_knee", "ankle")):
                    fk, tk = xy("femoral_knee"), xy("tibial_knee")
                    center = ((fk[0] + tk[0]) / 2.0, (fk[1] + tk[1]) / 2.0)
                    # Draw the femoral mechanical axis as its presumed
                    # distal extension below the knee, so both rays point
                    # distally and the arc shows the true small HKA angle.
                    femoral_ray = (center[0] + fk[0] - xy("hip")[0],
                                   center[1] + fk[1] - xy("hip")[1])
                    tibial_ray = (center[0] + xy("ankle")[0] - tk[0],
                                  center[1] + xy("ankle")[1] - tk[1])
                    mtfa = values.get("Mechanical_TFA_deviation_deg")
                    direction = ("varus" if mtfa is not None and mtfa > 0.05 else
                                 "valgus" if mtfa is not None and mtfa < -0.05 else
                                 "neutral" if mtfa is not None else None)
                    extra = (f"Mechanical TFA {mtfa:+.1f}° {direction}"
                             if mtfa is not None else None)
                    add_angle_arc(center, femoral_ray, tibial_ray, "HKA",
                                  Qt.GlobalColor.white,
                                  values.get("HKA_included_angle_deg"), extra)

                # Mechanical lateral distal femoral angle: femoral mechanical axis
                # against the distal femoral joint line.
                if all(k in side_points for k in ("hip", "femoral_knee", "df_med", "df_lat")):
                    med, lat = xy("df_med"), xy("df_lat")
                    center = ((med[0] + lat[0]) / 2.0, (med[1] + lat[1]) / 2.0)
                    fem_ray = (center[0] + xy("hip")[0] - xy("femoral_knee")[0],
                               center[1] + xy("hip")[1] - xy("femoral_knee")[1])
                    joint_ray = (center[0] + lat[0] - med[0], center[1] + lat[1] - med[1])
                    add_angle_arc(center, fem_ray, joint_ray, "mLDFA",
                                  Qt.GlobalColor.white, values.get("mLDFA_deg"))

                # Anatomical lateral distal femoral angle: femoral shaft axis
                # against the distal femoral joint line.
                if all(k in side_points for k in ("femur_shaft_prox", "femur_shaft_dist", "df_med", "df_lat")):
                    med, lat = xy("df_med"), xy("df_lat")
                    center = ((med[0] + lat[0]) / 2.0, (med[1] + lat[1]) / 2.0)
                    anatomical_ray = (
                        center[0] + xy("femur_shaft_prox")[0] - xy("femur_shaft_dist")[0],
                        center[1] + xy("femur_shaft_prox")[1] - xy("femur_shaft_dist")[1],
                    )
                    joint_ray = (center[0] + lat[0] - med[0], center[1] + lat[1] - med[1])
                    add_angle_arc(center, anatomical_ray, joint_ray, "aLDFA",
                                  Qt.GlobalColor.white, values.get("aLDFA_deg"))

                # Mechanical medial proximal tibial angle: tibial mechanical axis
                # against the proximal tibial joint line.
                if all(k in side_points for k in ("ankle", "tibial_knee", "tp_med", "tp_lat")):
                    med, lat = xy("tp_med"), xy("tp_lat")
                    center = ((med[0] + lat[0]) / 2.0, (med[1] + lat[1]) / 2.0)
                    tib_ray = (center[0] + xy("ankle")[0] - xy("tibial_knee")[0],
                               center[1] + xy("ankle")[1] - xy("tibial_knee")[1])
                    joint_ray = (center[0] + med[0] - lat[0], center[1] + med[1] - lat[1])
                    add_angle_arc(center, tib_ray, joint_ray, "mMPTA",
                                  Qt.GlobalColor.white, values.get("mMPTA_deg"))

                # Anatomical medial proximal tibial angle: tibial shaft axis
                # against the proximal tibial joint line.
                if all(k in side_points for k in ("tibia_shaft_prox", "tibia_shaft_dist", "tp_med", "tp_lat")):
                    med, lat = xy("tp_med"), xy("tp_lat")
                    center = ((med[0] + lat[0]) / 2.0, (med[1] + lat[1]) / 2.0)
                    anatomical_ray = (
                        center[0] + xy("tibia_shaft_dist")[0] - xy("tibia_shaft_prox")[0],
                        center[1] + xy("tibia_shaft_dist")[1] - xy("tibia_shaft_prox")[1],
                    )
                    joint_ray = (center[0] + med[0] - lat[0], center[1] + med[1] - lat[1])
                    add_angle_arc(center, anatomical_ray, joint_ray, "aMPTA",
                                  Qt.GlobalColor.white, values.get("aMPTA_deg"))

                # Anatomical tibiofemoral angle: femoral and tibial shaft axes.
                if all(k in side_points for k in ("femur_shaft_prox", "femur_shaft_dist",
                                                   "tibia_shaft_prox", "tibia_shaft_dist",
                                                   "femoral_knee", "tibial_knee")):
                    fk, tk = xy("femoral_knee"), xy("tibial_knee")
                    center = ((fk[0] + tk[0]) / 2.0, (fk[1] + tk[1]) / 2.0)
                    fem_anat = (center[0] + xy("femur_shaft_prox")[0] - xy("femur_shaft_dist")[0],
                                center[1] + xy("femur_shaft_prox")[1] - xy("femur_shaft_dist")[1])
                    tib_anat = (center[0] + xy("tibia_shaft_dist")[0] - xy("tibia_shaft_prox")[0],
                                center[1] + xy("tibia_shaft_dist")[1] - xy("tibia_shaft_prox")[1])
                    add_angle_arc(center, fem_anat, tib_anat, "aTFA",
                                  Qt.GlobalColor.white, values.get("aTFA_lateral_deg"))

                # Anatomical-mechanical femoral angle: femoral mechanical and
                # anatomical axes at the femoral knee centre.
                if all(k in side_points for k in ("hip", "femoral_knee",
                                                   "femur_shaft_prox", "femur_shaft_dist")):
                    center = xy("femoral_knee")
                    mechanical_ray = xy("hip")
                    anatomical_ray = (
                        center[0] + xy("femur_shaft_prox")[0] - xy("femur_shaft_dist")[0],
                        center[1] + xy("femur_shaft_prox")[1] - xy("femur_shaft_dist")[1],
                    )
                    add_angle_arc(center, mechanical_ray, anatomical_ray, "aMFA",
                                  Qt.GlobalColor.white, values.get("aMFA_deg"))

                # JLCA is intentionally shown without an arc; its signed value
                # sits adjacent to the medial femoral/tibial joint-line markers.
                if all(k in side_points for k in ("df_med", "tp_med")):
                    df_med, tp_med = xy("df_med"), xy("tp_med")
                    medial_anchor = ((df_med[0] + tp_med[0]) / 2.0,
                                     (df_med[1] + tp_med[1]) / 2.0)
                    jlca = values.get("JLCA_signed_deg")
                    jlca_text = (f"JLCA {jlca:+.1f}°" if jlca is not None else "JLCA")
                    jlca_label = QGraphicsSimpleTextItem(jlca_text)
                    add_readable_label(
                        jlca_label, medial_anchor[0] - 18, medial_anchor[1],
                        [(-150, -12), (-150, 18), (18, -12), (18, 18),
                         (-210, -45), (24, 45)],
                        Qt.GlobalColor.white, font_size=18
                    )

                # Mechanical lateral distal tibial angle: tibial mechanical axis
                # against the distal tibial plafond line; optional landmarks.
                if all(k in side_points for k in ("tibial_knee", "talar_dome_center", "dt_med", "dt_lat")):
                    med, lat = xy("dt_med"), xy("dt_lat")
                    center = ((med[0] + lat[0]) / 2.0, (med[1] + lat[1]) / 2.0)
                    tib_ray = (center[0] + xy("tibial_knee")[0] - xy("talar_dome_center")[0],
                               center[1] + xy("tibial_knee")[1] - xy("talar_dome_center")[1])
                    joint_ray = (center[0] + lat[0] - med[0], center[1] + lat[1] - med[1])
                    add_angle_arc(center, tib_ray, joint_ray, "mLDTA",
                                  Qt.GlobalColor.white, values.get("mLDTA_deg"))
                pairs = (
                    ("hip", "femoral_knee"), ("tibial_knee", "ankle"),
                    ("femur_shaft_prox", "femur_shaft_dist"),
                    ("tibia_shaft_prox", "tibia_shaft_dist"),
                    ("df_med", "df_lat"), ("tp_med", "tp_lat"), ("dt_med", "dt_lat"),
                )
                for first, second in pairs:
                    if first in side_points and second in side_points:
                        p1 = side_points[first].pixel_coordinates or (side_points[first].x, side_points[first].y)
                        p2 = side_points[second].pixel_coordinates or (side_points[second].x, side_points[second].y)
                        line = QGraphicsLineItem(p1[0], p1[1], p2[0], p2[1])
                        line_pen = QPen(Qt.GlobalColor.white, 4)
                        line_pen.setCosmetic(True)
                        line_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                        line_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                        line_pen.setCosmetic(True)
                        line.setPen(line_pen)
                        line.setData(0, f"__anatomical_line__.{side_name}.{first}.{second}")
                        line.setZValue(25)
                        self.scene.addItem(line)
                if "hip" in side_points:
                    hx, hy = xy("hip")
                    radius = float(hip_radii.get(side, 30.0))
                    circle = QGraphicsEllipseItem(hx - radius, hy - radius, 2 * radius, 2 * radius)
                    circle_pen = QPen(Qt.GlobalColor.white, 3, Qt.PenStyle.DashLine)
                    circle_pen.setCosmetic(True)
                    circle_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                    circle_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    circle.setPen(circle_pen)
                    circle.setBrush(QBrush(Qt.BrushStyle.NoBrush))
                    # The outline is visual only: it must not intercept clicks intended
                    # for the centre marker or the dedicated radius handle.
                    circle.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                    circle.setData(0, f"__hip_circle__.{side}")
                    self.scene.addItem(circle)
                    radius_handle = QGraphicsEllipseItem(-9, -9, 18, 18)
                    radius_handle.setPos(hx + radius, hy)
                    radius_handle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                    radius_pen = QPen(Qt.GlobalColor.white, 2)
                    radius_pen.setCosmetic(True)
                    radius_handle.setPen(radius_pen)
                    radius_handle.setBrush(QBrush(Qt.GlobalColor.white))
                    radius_handle.setData(0, f"__hip_radius__.{side}")
                    radius_handle.setZValue(120)
                    self.scene.addItem(radius_handle)
            for landmark in landmarks:
                px, py = landmark.pixel_coordinates or (landmark.x, landmark.y)
                marker = QGraphicsEllipseItem(-8, -8, 16, 16)
                marker.setPos(px, py)
                marker.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                marker_color = Qt.GlobalColor.white
                marker_pen = QPen(marker_color, 3)
                marker_pen.setCosmetic(True)
                marker_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                marker_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                marker.setPen(marker_pen)
                marker.setBrush(QBrush(Qt.BrushStyle.NoBrush))
                marker.setData(0, landmark.key)
                marker.setZValue(100)
                self.scene.addItem(marker)
                short_labels = {
                    "femoral_knee": "Fem knee", "tibial_knee": "Tib knee",
                    "femur_shaft_prox": "Fem shaft P", "femur_shaft_dist": "Fem shaft D",
                    "tibia_shaft_prox": "Tib shaft P", "tibia_shaft_dist": "Tib shaft D",
                    "df_med": "DF medial", "df_lat": "DF lateral",
                    "tp_med": "TP medial", "tp_lat": "TP lateral",
                    "dt_med": "DT medial", "dt_lat": "DT lateral",
                    "talar_dome_center": "Talar centre",
                }
                name = landmark.key.split(".", 1)[-1]
                label = QGraphicsSimpleTextItem(short_labels.get(name, name.replace("_", " ")))
                label.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                label.setBrush(QBrush(marker_color))
                offsets = {
                    "hip": (13, -25), "femoral_knee": (14, -25), "tibial_knee": (14, 12),
                    "ankle": (13, 12), "femur_shaft_prox": (-92, -15),
                    "femur_shaft_dist": (-92, 12), "tibia_shaft_prox": (-92, -15),
                    "tibia_shaft_dist": (-92, 12), "df_med": (-78, -27),
                    "df_lat": (14, -27), "tp_med": (-78, 14), "tp_lat": (14, 14),
                    "dt_med": (-78, -27), "dt_lat": (14, -27), "talar_dome_center": (14, 13),
                }
                dx, dy = offsets.get(name, (13, 10))
                add_readable_label(label, px, py,
                                   [(dx, dy), (dx, -dy), (-dx - 65, dy), (-dx - 65, -dy)],
                                   marker_color)
        if had_image and old_center is not None:
            self.setTransform(old_transform)
            self.centerOn(old_center)
        else:
            self.fitInView(self.scene.itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LLAA 3.0 — Lower Limb Alignment Analyzer")
        self.resize(1400, 900)
        self.images: list[SourceImage] = []
        self.mosaic: np.ndarray | None = None
        self.stitch_result = None
        self.etro_pipeline = None
        self.sgr_pipeline = None
        self.cpak_pipeline = None
        self.bone_segmentation_pipeline = None
        self.bone_segmentation_by_view: dict[str, np.ndarray] = {}
        self.bone_segmentation_metadata_by_view: dict[str, dict] = {}
        self.ai_suggestions = []
        self.manual_landmarks: dict[str, dict[str, Landmark]] = {}
        self.current_view_id: str | None = None
        self.current_view_source: SourceImage | None = None
        self.current_view_pixels: np.ndarray | None = None
        self.current_view_metadata: dict = {}
        self.current_rois = None
        self.current_roi_candidates = {}
        self.image_view = ImageView()
        self.image_view.pointClicked.connect(self._on_canvas_click)
        self.image_view.pointDragged.connect(self._on_handle_dragged)
        self.image_view.dragFinished.connect(self._on_handle_drag_finished)
        self.image_view.pairDrawn.connect(self._on_pair_drawn)
        self.image_view.hipCircleDrawn.connect(self._on_hip_circle_drawn)
        self.image_view.hipCircleRadiusChanged.connect(self._on_hip_circle_radius_changed)
        self.hip_radii: dict[str, float] = {}
        self.locked_views: set[str] = set()
        self.annotation_history = []
        self._pair_undo_boundaries: set[int] = set()
        self._drag_original = None
        self.status = QTextEdit()
        self.status.setReadOnly(True)
        self.status.setMaximumHeight(180)
        splitter = QSplitter()
        splitter.addWidget(self.image_view)
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(QLabel("Study workflow"))
        layout.addWidget(QLabel("Imported exposures — select one to inspect"))
        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self._select_source_image)
        layout.addWidget(self.image_list)
        layout.addWidget(QLabel("Multi-image viewer"))
        multi_view_controls = QHBoxLayout()
        self.multi_view_buttons = []
        for count in (1, 2, 3, 4):
            button = QPushButton(str(count))
            button.setFixedSize(42, 42)
            button.setToolTip(f"Open {count}-image comparison layout")
            button.clicked.connect(lambda checked=False, n=count: self._show_multi_image_view(n))
            multi_view_controls.addWidget(button)
            self.multi_view_buttons.append(button)
        stitch_review_button = QPushButton("Review stitch pairs")
        stitch_review_button.setToolTip(
            "Inspect each adjacent proximal-to-distal exposure pair and the edge bands used by the stitcher."
        )
        stitch_review_button.clicked.connect(self._show_stitch_pair_review)
        multi_view_controls.addWidget(stitch_review_button)
        layout.addLayout(multi_view_controls)
        view_controls = QHBoxLayout()
        zoom_in_button = QPushButton("Zoom +")
        zoom_in_button.setToolTip("Zoom in (mouse wheel also works)")
        zoom_in_button.clicked.connect(self.image_view.zoom_in)
        zoom_out_button = QPushButton("Zoom −")
        zoom_out_button.setToolTip("Zoom out")
        zoom_out_button.clicked.connect(self.image_view.zoom_out)
        fit_button = QPushButton("Fit")
        fit_button.setToolTip("Fit the full image in the viewer")
        fit_button.clicked.connect(self.image_view.fit_image)
        actual_size_button = QPushButton("1:1")
        actual_size_button.setToolTip("Show image at native pixel scale")
        actual_size_button.clicked.connect(self.image_view.actual_size)
        for button in (zoom_in_button, zoom_out_button, fit_button, actual_size_button):
            view_controls.addWidget(button)
        layout.addLayout(view_controls)
        layout.addWidget(QLabel("Pan: middle-button drag. Zoom: mouse wheel or Zoom buttons."))
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Image side"))
        self.side_selector = QComboBox()
        self.side_selector.addItem("Image-left", "image_left")
        self.side_selector.addItem("Image-right", "image_right")
        controls.addWidget(self.side_selector)
        layout.addLayout(controls)
        layout.addWidget(QLabel("Select point or anatomical line to place"))
        self.landmark_selector = QListWidget()
        self.annotation_items = [
            ("point", "hip", "Femoral head centre"),
            ("point", "femoral_knee", "Femoral knee centre"),
            ("point", "tibial_knee", "Tibial knee centre"),
            ("point", "ankle", "Ankle / talar centre"),
            ("point", "talar_dome_center", "Talar dome centre"),
            ("pair", ("femur_shaft_prox", "femur_shaft_dist"),
             "Femoral shaft axis (proximal to distal)"),
            ("pair", ("tibia_shaft_prox", "tibia_shaft_dist"),
             "Tibial shaft axis (proximal to distal)"),
            ("pair", ("df_med", "df_lat"),
             "Distal femoral joint line (medial to lateral)"),
            ("pair", ("tp_med", "tp_lat"),
             "Proximal tibial joint line (medial to lateral)"),
            ("pair", ("dt_med", "dt_lat"),
             "Distal tibial plafond line (medial to lateral)"),
        ]
        for kind, value, label in self.annotation_items:
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, (kind, value))
            self.landmark_selector.addItem(item)
        self.landmark_selector.setCurrentRow(0)
        self.landmark_selector.setMinimumHeight(190)
        self.landmark_selector.setMaximumHeight(270)
        self.landmark_selector.setToolTip(
            "Select a point and click once, or select an anatomical line and drag "
            "from the first endpoint named in parentheses to the second."
        )
        self.landmark_selector.currentItemChanged.connect(
            self._on_annotation_selection_changed
        )
        layout.addWidget(self.landmark_selector)
        self.dependency_hint = QLabel(
            "Suggested order: femoral head centre → femoral/tibial knee centres → "
            "shaft axes → joint-line pairs → ankle/talar references. The hip circle follows the hip centre."
        )
        self.dependency_hint.setWordWrap(True)
        layout.addWidget(self.dependency_hint)
        self.show_annotations_checkbox = QCheckBox("Show landmark and angle labels")
        self.show_annotations_checkbox.setToolTip(
            "Hide or show text labels only. Anatomical lines, angle arcs, landmark markers, "
            "and the femoral-head circle remain visible."
        )
        self.show_annotations_checkbox.setChecked(True)
        self.show_annotations_checkbox.toggled.connect(self._show_current_view)
        layout.addWidget(self.show_annotations_checkbox)
        self.show_bone_segmentation_checkbox = QCheckBox("Show AI femur / tibia segmentation overlay")
        self.show_bone_segmentation_checkbox.setToolTip(
            "Display unreviewed research masks only. Green = femur; orange = tibia. "
            "These masks do not approve landmarks or measurements."
        )
        self.show_bone_segmentation_checkbox.setChecked(False)
        self.show_bone_segmentation_checkbox.toggled.connect(self._show_current_view)
        layout.addWidget(self.show_bone_segmentation_checkbox)
        self.annotation_mode = QCheckBox("Manual landmark placement (click image)")
        layout.addWidget(self.annotation_mode)
        self.auto_landmark_button = QPushButton("Auto-place landmarks (AI suggestions)")
        self.auto_landmark_button.setToolTip(
            "Run the local bilateral lower-limb landmark research pipeline. AI points remain "
            "unreviewed and editable; they are not automatically used for measurements."
        )
        self.auto_landmark_button.clicked.connect(self.run_automatic_landmark_placement)
        layout.addWidget(self.auto_landmark_button)
        edit_controls = QHBoxLayout()
        self.edit_annotations_button = QPushButton("Edit annotations")
        self.edit_annotations_button.clicked.connect(self._enable_annotation_editing)
        self.finish_annotations_button = QPushButton("Finish / Lock")
        self.finish_annotations_button.clicked.connect(self._finish_annotation_editing)
        self.undo_annotation_button = QPushButton("Undo")
        self.undo_annotation_button.clicked.connect(self._undo_annotation)
        edit_controls.addWidget(self.edit_annotations_button)
        edit_controls.addWidget(self.finish_annotations_button)
        edit_controls.addWidget(self.undo_annotation_button)
        layout.addLayout(edit_controls)
        self.export_annotations_button = QPushButton("Export annotations…")
        self.export_annotations_button.clicked.connect(self.export_annotations)
        layout.addWidget(self.export_annotations_button)
        self.measure_button = QPushButton("Calculate full alignment measurements")
        self.measure_button.clicked.connect(self.calculate_measurement_preview)
        layout.addWidget(self.measure_button)
        self.measurement_summary = QLabel("Place the required landmarks to calculate alignment angles.")
        self.measurement_summary.setWordWrap(True)
        self.measurement_summary.setMinimumHeight(110)
        self.measurement_summary.setMaximumHeight(190)
        self.measurement_summary.setStyleSheet("QLabel { background: #202832; color: #f2f5f8; border: 1px solid #526170; border-radius: 5px; padding: 8px; font-size: 11pt; }")
        layout.addWidget(self.measurement_summary)

        # Live, per-side angle tables refreshed whenever manual landmarks change.
        self.angle_table_rows = [
            ("HKA_included_angle_deg", "HKA", "Angle between the distal extension of the femoral mechanical axis and the tibial mechanical axis; a straight limb is 0°."),
            ("Mechanical_TFA_deviation_deg", "Mechanical TFA", "Signed mechanical tibiofemoral deviation; positive varus, negative valgus."),
            ("mLDFA_deg", "mLDFA", "Mechanical lateral distal femoral angle."),
            ("aLDFA_deg", "aLDFA", "Anatomical lateral distal femoral angle."),
            ("mMPTA_deg", "mMPTA", "Mechanical medial proximal tibial angle."),
            ("aMPTA_deg", "aMPTA", "Anatomical medial proximal tibial angle."),
            ("JLCA_signed_deg", "JLCA", "Signed joint-line convergence angle; positive medial convergence."),
            ("aTFA_lateral_deg", "aTFA", "Anatomical tibiofemoral angle."),
            ("aMFA_deg", "aMFA", "Angle between femoral mechanical and anatomical axes."),
            ("mLDTA_deg", "mLDTA", "Mechanical lateral distal tibial angle; requires distal plafond endpoints and talar dome centre."),
        ]
        self.angle_tables = {}
        for side_key, side_title in (("image_left", "Image-left angles"),
                                     ("image_right", "Image-right angles")):
            layout.addWidget(QLabel(side_title))
            table = QTableWidget(len(self.angle_table_rows), 3)
            table.setHorizontalHeaderLabels(["Angle", "Value", "Status"])
            table.verticalHeader().setVisible(False)
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
            table.setAlternatingRowColors(True)
            table.setMinimumHeight(245)
            table.setMaximumHeight(300)
            table.setColumnWidth(0, 112)
            table.setColumnWidth(1, 82)
            table.horizontalHeader().setStretchLastSection(True)
            for row, (key, label, definition) in enumerate(self.angle_table_rows):
                name_item = QTableWidgetItem(label)
                name_item.setToolTip(definition)
                table.setItem(row, 0, name_item)
                table.setItem(row, 1, QTableWidgetItem("—"))
                table.setItem(row, 2, QTableWidgetItem("Awaiting landmarks"))
            self.angle_tables[side_key] = table
            layout.addWidget(table)
        layout.addWidget(self.status)
        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setWidget(panel)
        splitter.addWidget(side_scroll)
        splitter.setSizes([1000, 400])
        self.setCentralWidget(splitter)
        self._build_menu()
        self._log("LLAA 3.0 rewrite initialized. Patient data remain local.")
        self._log("Load exposures in any order. Confirm their anatomical top-to-bottom order when prompted; AI ordering is not yet available without a validated local segmentation model.")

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
        ai_menu = self.menuBar().addMenu("&AI research")
        library_action = QAction("Pretrained model library & availability…", self)
        library_action.triggered.connect(self.show_ai_model_library)
        ai_menu.addAction(library_action)
        ai_menu.addSeparator()
        bone_action = QAction("Run YouOnlyLiftOnce bone segmentation (research only)…", self)
        bone_action.triggered.connect(self.run_bone_segmentation_research)
        ai_menu.addAction(bone_action)
        export_bone_action = QAction("Export current bone mask (PNG + JSON)…", self)
        export_bone_action.triggered.connect(self.export_bone_segmentation_research)
        ai_menu.addAction(export_bone_action)
        auto_landmark_action = QAction("Auto-place landmarks (research only)…", self)
        auto_landmark_action.triggered.connect(self.run_automatic_landmark_placement)
        ai_menu.addAction(auto_landmark_action)
        view_menu = self.menuBar().addMenu("&View")
        fit_action = QAction("Fit image", self)
        fit_action.triggered.connect(self.image_view.fit_image)
        view_menu.addAction(fit_action)
        actual_size_action = QAction("Actual size (1:1)", self)
        actual_size_action.triggered.connect(self.image_view.actual_size)
        view_menu.addAction(actual_size_action)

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
        # SeriesNumber and file-dialog order are not reliable anatomical ordering.
        # A cancelled prompt must never silently authorize a stitch in arbitrary order.
        self.image_order_confirmed = len(loaded) <= 1
        if len(loaded) > 1:
            remaining = list(loaded)
            ordered = []
            for rank in range(len(loaded)):
                if rank == 0:
                    label = "TOP / PROXIMAL"
                elif rank == len(loaded) - 1:
                    label = "BOTTOM / DISTAL"
                else:
                    label = "MIDDLE / KNEE" if len(loaded) == 3 else f"INTERMEDIATE {rank}"
                choices = [
                    f"{index + 1}. {image.path.name}  [{image.geometry.columns} × {image.geometry.rows}]"
                    for index, image in enumerate(remaining)
                ]
                choice, accepted = QInputDialog.getItem(
                    self, "Confirm anatomical station order",
                    f"Select the {label} exposure (order {rank + 1} of {len(loaded)}), from top to bottom:",
                    choices, 0, False,
                )
                if not accepted:
                    ordered = []
                    self._log("Anatomical ordering cancelled; import order retained and stitching will require review.")
                    break
                selected_index = int(choice.split(".", 1)[0]) - 1
                ordered.append(remaining.pop(selected_index))
            if ordered:
                loaded = ordered
                self.image_order_confirmed = True
                self._log("Operator-confirmed anatomical order (top → bottom): " +
                          " → ".join(image.path.name for image in loaded))
        self.images = loaded
        self.image_list.blockSignals(True)
        self.image_list.clear()
        for index, image in enumerate(loaded, start=1):
            item = QListWidgetItem(f"{index}. {image.path.name}  ({image.geometry.columns} × {image.geometry.rows})")
            item.setData(Qt.ItemDataRole.UserRole, image.source_id)
            self.image_list.addItem(item)
        self.image_list.blockSignals(False)
        self.mosaic = None
        self.stitch_result = None
        self.manual_landmarks.clear()
        self.hip_radii.clear()
        self.locked_views.clear()
        self.annotation_history.clear()
        self._pair_undo_boundaries.clear()
        self.ai_suggestions = []
        self.bone_segmentation_by_view.clear()
        self.bone_segmentation_metadata_by_view.clear()
        self.show_bone_segmentation_checkbox.setChecked(False)
        self.current_rois = None
        if loaded:
            self.image_list.setCurrentRow(0)
            self.current_view_id = loaded[0].source_id
            self.current_view_source = loaded[0]
            self.current_view_pixels = loaded[0].pixels
            self.current_view_metadata = loaded[0].metadata
            self._show_current_view(preserve_view=False)
            self._refresh_live_measurements()

    def _select_source_image(self, row: int):
        if row < 0 or row >= len(self.images):
            return
        image = self.images[row]
        self.current_view_id = image.source_id
        self.current_view_source = image
        self.current_view_pixels = image.pixels
        self.current_view_metadata = image.metadata
        self.current_rois = None
        self.current_roi_candidates = {}
        self.ai_suggestions = []
        self._show_current_view(preserve_view=False)
        self._refresh_live_measurements()
        self._log(f"Viewing exposure {row + 1}/{len(self.images)}: {image.path.name}")

    def _show_multi_image_view(self, count: int):
        """Open a compact 1–4 source comparison grid without modifying source data."""
        if not self.images:
            QMessageBox.information(self, "Multi-image view", "Load radiographs first.")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(f"LLAA — {count}-image view")
        dialog.resize(1100, 850)
        grid = QGridLayout(dialog)
        columns = 1 if count == 1 else 2
        rows = (count + columns - 1) // columns
        for index, image in enumerate(self.images[:count]):
            display = (raster_display_uint8(image.pixels) if image.metadata.get("modality") == "RASTER"
                       else dicom_display_uint8(image.pixels, image.metadata))
            h, w = display.shape
            qimg = QImage(display.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
            label = QLabel()
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(320, 360)
            label.setPixmap(QPixmap.fromImage(qimg).scaled(
                500, 650, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
            label.setToolTip(image.path.name)
            label.setStyleSheet("QLabel { color: #e8edf2; background: #171d24; border: 1px solid #536170; }")
            label.setText(image.path.name)
            grid.addWidget(label, index // columns, index % columns)
        if len(self.images) > count:
            note = QLabel(f"Showing {count} of {len(self.images)} exposures in the confirmed top-to-bottom order.")
            grid.addWidget(note, rows, 0, 1, columns)
        dialog.exec()

    def _show_stitch_pair_review(self):
        """Review consecutive exposures and the edge regions used for registration."""
        if len(self.images) < 2:
            QMessageBox.information(self, "Stitch pair review", "Load at least two exposures first.")
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("LLAA — adjacent stitch-pair review")
        dialog.resize(1180, 900)
        layout = QVBoxLayout(dialog)
        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Adjacent pair"))
        selector = QComboBox()
        for index in range(len(self.images) - 1):
            upper, lower = self.images[index], self.images[index + 1]
            selector.addItem(
                f"{index + 1}: {upper.path.name}  →  {lower.path.name}", index
            )
        selector_row.addWidget(selector, 1)
        layout.addLayout(selector_row)

        full_row = QGridLayout()
        upper_title, lower_title = QLabel(), QLabel()
        upper_view, lower_view = QLabel(), QLabel()
        for label in (upper_title, lower_title):
            label.setWordWrap(True)
        for label in (upper_view, lower_view):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(500, 360)
            label.setStyleSheet("QLabel { background: #171d24; border: 1px solid #536170; }")
        full_row.addWidget(upper_title, 0, 0)
        full_row.addWidget(lower_title, 0, 1)
        full_row.addWidget(upper_view, 1, 0)
        full_row.addWidget(lower_view, 1, 1)
        layout.addLayout(full_row, 1)

        edge_title = QLabel(
            "Expected registration bands: bottom of proximal exposure ↔ top of distal exposure"
        )
        edge_title.setWordWrap(True)
        layout.addWidget(edge_title)
        edge_row = QGridLayout()
        upper_edge_view, lower_edge_view = QLabel(), QLabel()
        for label in (upper_edge_view, lower_edge_view):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(500, 180)
            label.setStyleSheet("QLabel { background: #171d24; border: 1px solid #536170; }")
        edge_row.addWidget(QLabel("Proximal exposure — bottom 40%"), 0, 0)
        edge_row.addWidget(QLabel("Distal exposure — top 40%"), 0, 1)
        edge_row.addWidget(upper_edge_view, 1, 0)
        edge_row.addWidget(lower_edge_view, 1, 1)
        layout.addLayout(edge_row)

        def display(image, target, crop=None, max_size=(540, 560)):
            array = image.pixels
            if crop == "bottom":
                array = array[int(array.shape[0] * 0.60):, :]
            elif crop == "top":
                array = array[:int(array.shape[0] * 0.40), :]
            display_array = (
                raster_display_uint8(array) if image.metadata.get("modality") == "RASTER"
                else dicom_display_uint8(array, image.metadata)
            )
            height, width = display_array.shape
            qimg = QImage(
                display_array.data, width, height, width, QImage.Format.Format_Grayscale8
            ).copy()
            target.setPixmap(QPixmap.fromImage(qimg).scaled(
                max_size[0], max_size[1], Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

        def update_pair(index):
            upper, lower = self.images[index], self.images[index + 1]
            upper_title.setText(f"PROXIMAL / UPPER — {upper.path.name}")
            lower_title.setText(f"DISTAL / LOWER — {lower.path.name}")
            display(upper, upper_view)
            display(lower, lower_view)
            display(upper, upper_edge_view, "bottom", (540, 180))
            display(lower, lower_edge_view, "top", (540, 180))

        selector.currentIndexChanged.connect(update_pair)
        update_pair(0)
        note = QLabel(
            "This is a visual review aid, not an automatic overlap detector. "
            "Confirm that the two highlighted edge regions contain the same anatomy before stitching. "
            "The stitcher still rejects weak or inconsistent registration."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.accept)
        layout.addWidget(close_button)
        dialog.exec()

    def run_stitch(self):
        if not getattr(self, "image_order_confirmed", False):
            QMessageBox.warning(
                self, "Confirm exposure order",
                "Stitching is disabled because anatomical ordering was cancelled. "
                "Reopen the exposures and confirm their proximal-to-distal order first.",
            )
            return
        if len(self.images) < 2:
            QMessageBox.information(self, "Stitching", "Load at least two exposures and confirm their anatomical top-to-bottom order.")
            return
        # Never leave a previous mosaic visible after a new failed attempt.
        self.mosaic = None
        self.stitch_result = None
        try:
            result = stitch_sequence(self.images)
            self.stitch_result = result
            expected_ids = [image.source_id for image in self.images]
            returned_ids = [transform.source_id for transform in result.transforms]
            pair_count = len(result.diagnostics.get("pair_diagnostics", []))
            complete = (
                result.accepted
                and returned_ids == expected_ids
                and pair_count == len(self.images) - 1
            )
            self._log(
                f"Stitch attempt: requested_sources={len(self.images)}; "
                f"transformed_sources={len(returned_ids)}; completed_pairs={pair_count}; "
                f"accepted={result.accepted}; diagnostics={result.diagnostics}"
            )
            for transform in result.transforms:
                self._log(f"{transform.source_id}: {transform.method}; accepted={transform.accepted}; matrix={transform.matrix_source_to_mosaic}")
            if not complete:
                self.current_view_id = self.images[0].source_id
                self.current_view_source = self.images[0]
                self.current_view_pixels = self.images[0].pixels
                self.current_view_metadata = self.images[0].metadata
                self._show_current_view(preserve_view=False)
                message = (
                    "Stitching was NOT completed. At least one exposure pair failed, "
                    "or not every imported exposure was included. No mosaic has been accepted. "
                    f"Imported: {len(self.images)}; transformed: {len(returned_ids)}; "
                    f"completed pairs: {pair_count}."
                )
                self._log("STITCH INCOMPLETE — no mosaic published.")
                QMessageBox.warning(self, "Stitching incomplete", message)
                return

            self.mosaic = result.pixels
            self.current_view_id = "mosaic"
            self.current_view_source = None
            self.current_view_pixels = result.pixels
            self.current_view_metadata = self.images[0].metadata
            self.current_rois = None
            self.ai_suggestions = []
            self._show_current_view(preserve_view=False)
            self._log("All exposures were included in the prototype mosaic. Measurement geometry remains unverified.")
            QMessageBox.information(
                self, "Stitching completed",
                f"All {len(self.images)} exposures were registered in the prototype mosaic. "
                "Physical measurement geometry is still unverified; do not use this mosaic for clinical measurements."
            )
        except Exception as exc:
            self.mosaic = None
            self.stitch_result = None
            QMessageBox.critical(self, "Stitching failed", str(exc))
            self._log(f"STITCH FAILED: {exc}")

    def show_ai_model_library(self):
        message = """
        <h3>LLAA pretrained research model library</h3>
        <p><b>Integrated local research adapters</b></p>
        <ul>
          <li><b>pitt-cic Automated-CPAK U-Net:</b> eight landmark heatmaps per leg (hip, femoral/tibial
          knee references, ankle and four joint-line endpoints). The architecture and local adapter
          are integrated, but the upstream repository does not publish pretrained weights. Select
          a separately supplied checkpoint; confirm its license. DICOM frontal orientation is checked.
          <a href="https://github.com/pitt-cic/Automated-CPAK-Measurement">Code and demo</a>.</li>
          <li><b>ETRO-MIT SGR (2024):</b> hip, knee and ankle segmentation-guided coordinate regression,
          ROI detection and femoral-diaphysis segmentation. Local provider and optional checkpoint
          downloader are integrated. Pretrained weights are CC BY-NC-SA 4.0 (non-commercial research).
          <a href="https://huggingface.co/samador7/sgr-lnd-det-v1">Weights</a> ·
          <a href="https://github.com/ETRO-MIT/LowerLimbMalalignment-SGR">Code</a>.</li>
          <li><b>ETRO-MIT Lnd-Sgm (2025):</b> landmark probability maps and ROI detection. LLAA can
          download and hash-verify its four checkpoints. Pretrained weights are CC BY-NC-SA 4.0.</li>
          <li><b>YouOnlyLiftOnce U-Net:</b> femur/tibia contour masks. LLAA can retrieve an upstream
          checkpoint, convert its serialized PyTorch model once to a safe state dictionary, and
          cache it locally. Research-only.</li>
        </ul>
        <p><b>Weights/code not publicly available for integration in this review</b></p>
        <ul>
          <li><b>Raylytic / Tübingen:</b> Mask R-CNN bone/implant segmentation and region-specific landmarks.</li>
          <li><b>YARLA:</b> YOLOv4 ROI detection and ResNet landmark regression.</li>
          <li><b>SNUH enhanced model:</b> region-specific full-leg landmark detection.</li>
          <li><b>2026 two-stage YOLOv8 framework:</b> 28 landmarks and 18 alignment parameters.</li>
        </ul>
        <p><b>Foundation model — not a ready-made LLAA task model</b></p>
        <ul>
          <li><b>SKELEX:</b> musculoskeletal X-ray masked-autoencoder weights are public, but
          CC BY-NC-ND 4.0 restrictions prevent adapting/fine-tuning or redistributing derivatives
          without additional permission. Not enabled in LLAA.</li>
        </ul>
        <p>All model inference must remain local. AI outputs are unreviewed research suggestions:
        they never approve landmarks, change measurements, reorder exposures or authorize stitching.
        Verify the model's input view and coordinate frame before running it.</p>
        <p>Full details: <code>docs/AI_MODEL_CANDIDATES.md</code></p>
        """.strip()
        box = QMessageBox(self)
        box.setWindowTitle("Pretrained model library")
        box.setIcon(QMessageBox.Icon.Information)
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(message)
        box.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.setMinimumWidth(620)
        box.exec()

    def run_bone_segmentation_research(self):
        if len(self.images) != 1 or self.current_view_source is None or self.current_view_id == "mosaic":
            QMessageBox.information(
                self, "YouOnlyLiftOnce bone segmentation",
                "This model expects one complete bilateral full-length AP radiograph. "
                "Do not run it on separate proximal/middle/distal exposures or an LLAA mosaic.",
            )
            return
        answer = QMessageBox.warning(
            self,
            "Research-only model",
            "This pretrained model is for non-clinical research evaluation only. "
            "Its masks are unreviewed suggestions, not validated measurements or a clinical result. "
            "Continue on this local full-length image?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        from llaa.ai.model_assets import (
            default_models_dir, download_yol_checkpoint, convert_yol_checkpoint,
        )
        model_dir = default_models_dir() / "youonlyliftonce"
        state_dict_path = model_dir / "youonlyliftonce_llaa_state_dict.pth"
        weights_path = state_dict_path if state_dict_path.is_file() else None

        if weights_path is None:
            try:
                upstream_checkpoint = download_yol_checkpoint(model_dir)
            except Exception as download_error:
                selected, _ = QFileDialog.getOpenFileName(
                    self, "Select YouOnlyLiftOnce PyTorch checkpoint",
                    str(model_dir), "PyTorch checkpoint (*.pth *.pt);;All files (*)",
                )
                if not selected:
                    QMessageBox.warning(
                        self, "YouOnlyLiftOnce checkpoint unavailable",
                        "The automatic download from the upstream provider failed, and no local "
                        f"checkpoint was selected.\n\nDownload error: {download_error}",
                    )
                    return
                upstream_checkpoint = Path(selected)
            weights_path = upstream_checkpoint

        try:
            from llaa.ai.bone_segmentation_research import YouOnlyLiftOnceResearchPipeline
            try:
                self.bone_segmentation_pipeline = YouOnlyLiftOnceResearchPipeline(
                    weights_path, enable_research_only=True
                )
            except Exception as load_error:
                if Path(weights_path) == state_dict_path:
                    raise
                trust = QMessageBox.warning(
                    self,
                    "Convert upstream PyTorch checkpoint?",
                    "The selected file is not loadable as a tensor-only state_dict. "
                    "The upstream YouOnlyLiftOnce release serializes a complete Python model. "
                    "LLAA will convert it once using the bundled, permission-cleared upstream "
                    "model definition. This conversion must deserialize the trusted provider's "
                    "pickle and can execute embedded code. Continue only if this file came from "
                    "the official YouOnlyLiftOnce repository/provider.\n\n"
                    f"Initial loader message: {load_error}",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if trust != QMessageBox.StandardButton.Yes:
                    return
                state_dict_path = convert_yol_checkpoint(weights_path, state_dict_path)
                self.bone_segmentation_pipeline = YouOnlyLiftOnceResearchPipeline(
                    state_dict_path, enable_research_only=True
                )

            result = self.bone_segmentation_pipeline.segment(self.current_view_source)
            self.bone_segmentation_by_view[self.current_view_source.source_id] = result.labels
            self.bone_segmentation_metadata_by_view[self.current_view_source.source_id] = result.metadata
            self.show_bone_segmentation_checkbox.setChecked(True)
            self._show_current_view()
            femur_pixels = int(np.count_nonzero(result.labels == 1))
            tibia_pixels = int(np.count_nonzero(result.labels == 2))
            self._log(
                "YouOnlyLiftOnce research segmentation complete: "
                f"femur_pixels={femur_pixels}; tibia_pixels={tibia_pixels}; "
                f"metadata={result.metadata}. Masks remain unreviewed."
            )
            QMessageBox.information(
                self, "Research segmentation complete",
                "Femur and tibia masks were generated and shown as a separate overlay. "
                "They have not been reviewed, approved, or used for measurements. "
                f"Converted checkpoint (if applicable): {state_dict_path}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Bone segmentation failed", str(exc))
            self._log(f"YOULIFTONCE SEGMENTATION FAILED: {exc}")

    def export_bone_segmentation_research(self):
        view_id = self.current_view_id
        labels = self.bone_segmentation_by_view.get(view_id or "")
        if labels is None:
            QMessageBox.information(
                self, "Export research mask",
                "Run the research segmentation on an original full-length image first.",
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export unreviewed research mask", "llaa_bone_segmentation.png",
            "PNG mask (*.png)",
        )
        if not path:
            return
        try:
            Image.fromarray(np.asarray(labels, dtype=np.uint8)).save(path)
            metadata = dict(self.bone_segmentation_metadata_by_view.get(view_id, {}))
            metadata["mask_encoding"] = {"0": "background", "1": "femur", "2": "tibia"}
            metadata["mask_file"] = Path(path).name
            metadata["review_status"] = "unreviewed_research_segmentation"
            sidecar = str(Path(path).with_suffix(".json"))
            Path(sidecar).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            self._log(f"Exported unreviewed research mask: {path}; metadata: {sidecar}")
            QMessageBox.information(
                self, "Export research mask",
                "The 8-bit class mask and JSON provenance sidecar were exported. "
                "Class 0 = background, 1 = femur, 2 = tibia. The mask is not a clinical result.",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Mask export failed", str(exc))
            self._log(f"RESEARCH MASK EXPORT FAILED: {exc}")

    def run_automatic_landmark_placement(self):
        """Run the currently integrated local landmark-suggestion provider."""
        target_view_id = (
            self.images[0].source_id if len(self.images) == 1 else self.current_view_id
        )
        if target_view_id in self.locked_views:
            answer = QMessageBox.question(
                self, "Annotations are locked",
                "The current image annotations are locked. Unlock them and run automatic placement?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            self._enable_annotation_editing()
        provider, ok = QInputDialog.getItem(
            self,
            "Automatic landmark placement",
            "Choose a local research model:",
            [
                "CPAK — eight-landmark U-Net (local checkpoint required)",
                "SGR — coordinate regression (hip / knee / ankle)",
                "Lnd-Sgm — segmentation-guided candidate maps",
            ],
            0,
            False,
        )
        if not ok:
            return
        if provider.startswith("CPAK"):
            self.run_cpak_research()
        elif provider.startswith("SGR"):
            self.run_sgr_research()
        else:
            self.run_etro_research()

    def run_cpak_research(self):
        """Run the local CPAK eight-landmark U-Net as an unreviewed research provider."""
        if len(self.images) != 1:
            QMessageBox.information(
                self, "CPAK landmark model",
                "The CPAK model expects one complete bilateral full-length radiograph. "
                "Do not run it on separate station exposures or a stitched mosaic.",
            )
            return

        from llaa.ai.model_assets import default_models_dir
        default_checkpoint = default_models_dir() / "automated-cpak" / "best_model.pt"
        answer = QMessageBox.warning(
            self,
            "Research-only model and checkpoint",
            "The Automated-CPAK source code is MIT-licensed. Its repository does not "
            "publish pretrained weights, and the license/terms for any separately supplied "
            "checkpoint must be confirmed with its provider. This local adapter is experimental "
            "and not validated for clinical use. Predictions remain editable, unreviewed "
            "suggestions. Continue only for research?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        checkpoint, _ = QFileDialog.getOpenFileName(
            self,
            "Select Automated-CPAK PyTorch checkpoint",
            str(default_checkpoint if default_checkpoint.parent.exists() else default_models_dir()),
            "PyTorch checkpoints (*.pt *.pth);;All files (*)",
        )
        if not checkpoint:
            return

        try:
            from llaa.ai.cpak_research import CPAKResearchProvider
            self.cpak_pipeline = CPAKResearchProvider(
                checkpoint, enable_research_only=True,
            )
            suggestions = self.cpak_pipeline.suggest(self.images[0])
            self.ai_suggestions = []
            self.current_view_id = self.images[0].source_id
            self.current_view_source = self.images[0]
            self.current_view_pixels = self.images[0].pixels
            self.current_view_metadata = self.images[0].metadata
            self.current_rois = None
            self.current_roi_candidates = {}
            for suggestion in suggestions:
                editable_key = suggestion.key
                previous = self.manual_landmarks.setdefault(
                    self.current_view_id, {}
                ).get(editable_key)
                self.annotation_history.append(
                    (self.current_view_id, editable_key, deepcopy(previous))
                )
                self.manual_landmarks[self.current_view_id][editable_key] = suggestion

            self._show_current_view()
            self._log(
                f"CPAK inference complete: {len(suggestions)} editable, unreviewed suggestions. "
                "All eight outputs are mapped to corresponding LLAA canonical keys using the "
                "provider's inner=medial annotation convention; radiologist review is required."
            )
            self._log(f"CPAK preprocessing/prediction diagnostics: {self.cpak_pipeline.last_diagnostics}")
            self._log(f"CPAK model metadata: {self.cpak_pipeline.describe()}")
        except Exception as exc:
            QMessageBox.critical(self, "CPAK landmark inference failed", str(exc))
            self._log(f"CPAK RESEARCH FAILED: {exc}")

    def run_sgr_research(self):
        if len(self.images) != 1:
            QMessageBox.information(
                self, "SGR research model",
                "The SGR model expects one complete bilateral full-length radiograph. "
                "Do not run it on separate station exposures or a stitched mosaic.",
            )
            return
        answer = QMessageBox.warning(
            self,
            "Research-only model license and limitations",
            "The SGR source code is Apache-2.0, but its pretrained weights are CC BY-NC-SA 4.0 "
            "and restricted to non-commercial research. The models are not validated for clinical "
            "use. Hip and ankle outputs are still unreviewed suggestions; knee and diaphysis outputs "
            "remain provider-specific candidates. Continue only for non-commercial research?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        from llaa.ai.sgr_assets import download_sgr_weights, resolve_sgr_weights
        from llaa.ai.model_assets import default_models_dir
        default_weights = default_models_dir() / "sgr-lnd-det-v1" / "Weights"
        try:
            resolve_sgr_weights(default_weights)
            weights_dir = default_weights
        except Exception as local_error:
            download = QMessageBox.question(
                self,
                "SGR model weights not installed",
                "LLAA could not find all five SGR checkpoints locally. Download them from the "
                "official Hugging Face model repository? Files remain on this computer; patient "
                "images are never uploaded.\n\n"
                f"Local check: {local_error}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if download == QMessageBox.StandardButton.Yes:
                try:
                    weights_dir = download_sgr_weights()
                except Exception as download_error:
                    QMessageBox.warning(
                        self, "SGR automatic download failed",
                        "The SGR weights could not be downloaded or verified. Select the local "
                        "Weights folder manually.\n\n" f"{download_error}",
                    )
                    selected = QFileDialog.getExistingDirectory(
                        self, "Select SGR Weights folder", str(default_weights),
                    )
                    if not selected:
                        return
                    weights_dir = Path(selected)
            else:
                selected = QFileDialog.getExistingDirectory(
                    self, "Select SGR Weights folder", str(default_weights),
                )
                if not selected:
                    return
                weights_dir = Path(selected)

        try:
            resolve_sgr_weights(weights_dir)
        except Exception as exc:
            QMessageBox.critical(
                self, "Invalid SGR weights folder",
                "The selected folder does not contain all five expected SGR checkpoints.\n\n"
                f"{exc}",
            )
            return

        try:
            from llaa.ai.sgr_research import SGRResearchPipeline
            self.sgr_pipeline = SGRResearchPipeline(
                weights_dir, enable_research_only=True,
            )
            rois, suggestions = self.sgr_pipeline.suggest_with_rois(self.images[0])
            self.ai_suggestions = []
            self.current_view_id = self.images[0].source_id
            self.current_view_source = self.images[0]
            self.current_view_pixels = self.images[0].pixels
            self.current_view_metadata = self.images[0].metadata
            self.current_rois = rois
            self.current_roi_candidates = self.sgr_pipeline.last_roi_diagnostics.get("candidate_boxes", {})
            candidate_count = 0
            for suggestion in suggestions:
                editable_key = suggestion.key
                previous = self.manual_landmarks.setdefault(
                    self.current_view_id, {}
                ).get(editable_key)
                self.annotation_history.append(
                    (self.current_view_id, editable_key, deepcopy(previous))
                )
                self.manual_landmarks[self.current_view_id][editable_key] = suggestion
                candidate_count += 1
            self._show_current_view()
            self._log(
                f"SGR inference complete: {candidate_count} editable, unreviewed suggestions. "
                "Only hip centre and ankle midpoint use canonical keys; all points still require "
                "radiologist review before calculations."
            )
            self._log(f"SGR preprocessing diagnostics: {self.sgr_pipeline.last_preprocessing_diagnostics}")
            self._log(f"SGR ROI candidate/selection diagnostics: {self.sgr_pipeline.last_roi_diagnostics}")
            self._log(f"SGR raw model prediction diagnostics: {self.sgr_pipeline.last_prediction_diagnostics}")
            self._log(f"SGR region inference diagnostics: {self.sgr_pipeline.last_diagnostics}")
            self._log(f"SGR model metadata: {self.sgr_pipeline.describe()}")
            if not suggestions:
                QMessageBox.warning(
                    self, "SGR research model",
                    "No usable landmark suggestions were produced.",
                )
        except Exception as exc:
            QMessageBox.critical(self, "SGR research inference failed", str(exc))
            self._log(f"SGR RESEARCH FAILED: {exc}")
            if getattr(self, "sgr_pipeline", None) is not None:
                self.current_roi_candidates = getattr(
                    self.sgr_pipeline, "last_roi_diagnostics", {}
                ).get("candidate_boxes", {})
                if self.current_roi_candidates:
                    self.current_rois = None
                    self._show_current_view()
                self._log(
                    "SGR ROI candidate/selection diagnostics at failure: "
                    f"{getattr(self.sgr_pipeline, 'last_roi_diagnostics', {})}"
                )
                self._log(
                    "SGR preprocessing diagnostics at failure: "
                    f"{getattr(self.sgr_pipeline, 'last_preprocessing_diagnostics', {})}"
                )

    def run_etro_research(self):
        if len(self.images) != 1:
            QMessageBox.information(
                self, "ETRO research model",
                "The ETRO Lnd-Sgm model expects exactly one complete bilateral full-length "
                "radiograph. Do not run it on separate station exposures or a stitched mosaic.",
            )
            return
        answer = QMessageBox.warning(
            self,
            "Research-only model license and limitations",
            "The ETRO pretrained weights are licensed CC BY-NC-SA 4.0 and are explicitly "
            "research-only, not for diagnosis or clinical decisions. The model has not been "
            "validated on LLAA data. Predictions are unapproved suggestions only. "
            "Continue only for non-commercial research evaluation on a complete full-length image?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        from llaa.ai.model_assets import (
            default_models_dir, download_etro_weights, validate_etro_weights,
        )
        default_root = default_models_dir() / "etro-lnd-sgm"
        try:
            weight_paths = validate_etro_weights(default_root)
        except Exception as local_error:
            download = QMessageBox.question(
                self,
                "ETRO model weights not installed",
                "LLAA could not find a complete, hash-verified ETRO checkpoint set in its "
                "local model directory. Download the four required weights from the official "
                "Hugging Face repository now? The files will be stored locally; patient images "
                "are never uploaded.\n\n"
                f"Local check: {local_error}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if download == QMessageBox.StandardButton.Yes:
                try:
                    weight_paths = download_etro_weights(default_root)
                except Exception as download_error:
                    QMessageBox.warning(
                        self, "ETRO automatic download failed",
                        "Automatic download or SHA-256 verification failed. You can select an "
                        "existing Weights folder manually.\n\n"
                        f"Download error: {download_error}",
                    )
                    selected_root = QFileDialog.getExistingDirectory(
                        self, "Select ETRO Weights folder or its parent directory",
                        str(default_root),
                    )
                    if not selected_root:
                        return
                    weight_paths = validate_etro_weights(selected_root)
            else:
                selected_root = QFileDialog.getExistingDirectory(
                    self, "Select ETRO Weights folder or its parent directory",
                    str(default_root),
                )
                if not selected_root:
                    return
                weight_paths = validate_etro_weights(selected_root)

        try:
            from llaa.ai.etro_research import ETROResearchPipeline
            self.etro_pipeline = ETROResearchPipeline(
                weight_paths["roi"],
                weight_paths["femur"],
                weight_paths["knee"],
                weight_paths["ankle"],
                enable_research_only=True,
            )
            rois, suggestions = self.etro_pipeline.suggest_with_rois(self.images[0])
            self.ai_suggestions = []
            self.current_view_id = self.images[0].source_id
            self.current_view_source = self.images[0]
            self.current_view_pixels = self.images[0].pixels
            self.current_view_metadata = self.images[0].metadata
            self.current_rois = rois
            self.current_roi_candidates = self.etro_pipeline.last_roi_diagnostics.get("candidate_boxes", {})
            # Keep model-specific candidates in the editable annotation store, but
            # deliberately do not rename them to canonical measurement landmarks.
            # Their anatomy/channel mapping has not yet been validated.
            candidate_count = 0
            for suggestion in suggestions:
                raw_key = suggestion.key
                side = next((name for name in ("image_left", "image_right")
                             if raw_key.startswith(name + "_")), None)
                if side is None:
                    continue
                suffix = raw_key[len(side) + 1:]
                editable_key = f"{side}.ai_{suffix}"
                suggestion.key = editable_key
                previous = self.manual_landmarks.setdefault(self.current_view_id, {}).get(editable_key)
                self.annotation_history.append((self.current_view_id, editable_key, deepcopy(previous)))
                self.manual_landmarks[self.current_view_id][editable_key] = suggestion
                candidate_count += 1
            self._show_current_view()
            self._log(
                f"Automatic landmark inference complete: {candidate_count} editable AI candidates. "
                "They remain unreviewed and are not mapped to canonical calculation landmarks."
            )
            self._log(f"ETRO ROI candidate/selection diagnostics: {self.etro_pipeline.last_roi_diagnostics}")
            self._log(f"ETRO region inference diagnostics: {self.etro_pipeline.last_diagnostics}")
            self._log(
                "Mapping limitation: ETRO Lnd-Sgm channel outputs are displayed as editable "
                "AI candidates only. They are not substituted for LLAA hip/knee/shaft/joint-line "
                "landmarks until each channel-to-landmark definition is verified."
            )
            self._log(f"Model metadata: {self.etro_pipeline.describe()}")
            if not suggestions:
                QMessageBox.warning(
                    self, "ETRO research model",
                    "No usable landmark suggestions were produced.",
                )
        except Exception as exc:
            QMessageBox.critical(self, "ETRO research inference failed", str(exc))
            self._log(f"ETRO RESEARCH FAILED: {exc}")
            if getattr(self, "etro_pipeline", None) is not None:
                self.current_roi_candidates = getattr(
                    self.etro_pipeline, "last_roi_diagnostics", {}
                ).get("candidate_boxes", {})
                if self.current_roi_candidates:
                    self.current_rois = None
                    self._show_current_view()
                self._log(
                    "ETRO ROI candidate/selection diagnostics at failure: "
                    f"{getattr(self.etro_pipeline, 'last_roi_diagnostics', {})}"
                )

    def _show_current_view(self, preserve_view=True):
        if self.current_view_pixels is None:
            return
        manual = list(self.manual_landmarks.get(self.current_view_id or "", {}).values())
        self.image_view.show_array(
            self.current_view_pixels,
            metadata=self.current_view_metadata,
            landmarks=manual + self.ai_suggestions,
            rois=self.current_rois,
            roi_candidates=self.current_roi_candidates,
            hip_radii={key.split(".", 1)[1]: value for key, value in self.hip_radii.items() if key.startswith((self.current_view_id or "") + ".")},
            angle_values=self._current_angle_values(),
            segmentation_labels=(
                self.bone_segmentation_by_view.get(self.current_view_id)
                if self.show_bone_segmentation_checkbox.isChecked() and self.current_view_id
                else None
            ),
            show_annotations=self.show_annotations_checkbox.isChecked(),
            preserve_view=preserve_view,
        )

    def _current_angle_values(self):
        if self.current_view_source is None or self.current_view_id is None:
            return {}
        spacing = self.current_view_source.geometry.pixel_spacing
        if spacing is None:
            return {}
        points = self.manual_landmarks.get(self.current_view_id, {})
        required = {
            "hip", "femoral_knee", "tibial_knee", "ankle",
            "femur_shaft_prox", "femur_shaft_dist",
            "tibia_shaft_prox", "tibia_shaft_dist",
            "df_med", "df_lat", "tp_med", "tp_lat",
        }
        optional = {"dt_med", "dt_lat", "talar_dome_center"}
        result = {}
        for side in ("image_left", "image_right"):
            values = {name: points[f"{side}.{name}"] for name in required | optional if f"{side}.{name}" in points}
            if required.issubset(values):
                try:
                    result[side] = calculate_side(
                        values, spacing=spacing, side="Right" if side == "image_right" else "Left",
                        calibration_verified=self.current_view_source.geometry.calibration.status.value in {
                            "verified_dicom_calibration", "manual_fiducial_calibration"
                        },
                    )
                except Exception:
                    pass
        return result

    def _enable_annotation_editing(self):
        if self.current_view_id is None or self.current_view_source is None:
            QMessageBox.information(self, "Edit annotations", "Select an original source exposure first.")
            return
        self.locked_views.discard(self.current_view_id)
        self.annotation_mode.setChecked(True)
        self._log("Annotation editing enabled for the current source exposure.")

    def _finish_annotation_editing(self):
        if self.current_view_id is None:
            return
        self.locked_views.add(self.current_view_id)
        self.annotation_mode.setChecked(False)
        self._log("Annotations locked for the current source exposure. Choose Edit annotations to unlock.")

    def _undo_annotation(self):
        if not self.annotation_history:
            return
        group_size = 2 if len(self.annotation_history) in self._pair_undo_boundaries else 1
        self._pair_undo_boundaries.discard(len(self.annotation_history))
        restored = []
        for _ in range(group_size):
            if not self.annotation_history:
                break
            view_id, key, previous = self.annotation_history.pop()
            restored.append(key)
            if key.startswith("__hip_radius__."):
                side = key.split(".", 1)[1]
                radius_key = f"{view_id}.{side}"
                if previous is None:
                    self.hip_radii.pop(radius_key, None)
                else:
                    self.hip_radii[radius_key] = float(previous)
            else:
                current = self.manual_landmarks.setdefault(view_id, {})
                if previous is None:
                    current.pop(key, None)
                else:
                    current[key] = previous
        self._show_current_view()
        self._refresh_live_measurements()
        self._log("Undo: restored " + ", ".join(restored) + ".")

    def _on_handle_dragged(self, key: str, x: float, y: float):
        if self.current_view_id is None or self.current_view_id in self.locked_views or self.current_view_pixels is None:
            return
        if not (0 <= x < self.current_view_pixels.shape[1] and 0 <= y < self.current_view_pixels.shape[0]):
            return
        if key.startswith("__hip_radius__."):
            side = key.split(".", 1)[1]
            point = self.manual_landmarks.get(self.current_view_id, {}).get(f"{side}.hip")
            if point is None:
                return
            center = point.pixel_coordinates or (point.x, point.y)
            radius_key = f"{self.current_view_id}.{side}"
            if self._drag_original is None:
                self._drag_original = (self.current_view_id, key, self.hip_radii.get(radius_key, 30.0))
            radius = max(8.0, min(300.0, math.hypot(x - center[0], y - center[1])))
            self.hip_radii[radius_key] = radius
            for item in self.image_view.scene.items():
                item_key = item.data(0)
                if item_key == f"__hip_circle__.{side}":
                    item.setRect(center[0] - radius, center[1] - radius, 2 * radius, 2 * radius)
                elif item_key == key:
                    item.setPos(center[0] + radius, center[1])
            return
        point = self.manual_landmarks.get(self.current_view_id, {}).get(key)
        if point is None:
            return
        if self._drag_original is None:
            self._drag_original = (self.current_view_id, key, deepcopy(point))
        point.x, point.y = float(x), float(y)
        point.pixel_coordinates = (float(x), float(y))
        if self.current_view_source is not None and self.current_view_source.geometry.calibration.status.value in {
            "verified_dicom_calibration", "manual_fiducial_calibration"
        }:
            try:
                calibrated = pixel_to_calibrated_mm(y, x, self.current_view_source.geometry)
                point.x, point.y = float(calibrated[0]), float(calibrated[1])
                point.frame = CoordinateFrame.CALIBRATED
            except ValueError:
                point.frame = CoordinateFrame.PIXEL
        else:
            point.frame = CoordinateFrame.PIXEL
        point.status = ReviewStatus.EDITED
        # Move the existing graphics item in-place during drag. Rebuilding the
        # entire radiograph/annotation scene on every mouse event caused lag.
        points = self.manual_landmarks.get(self.current_view_id, {})
        side_name, landmark_name = key.split(".", 1)
        for item in self.image_view.scene.items():
            item_key = item.data(0)
            if item_key == key:
                item.setPos(float(x), float(y))
            elif item_key == f"__hip_circle__.{side_name}" and landmark_name == "hip":
                radius = float(self.hip_radii.get(f"{self.current_view_id}.{side_name}", 30.0))
                item.setRect(x - radius, y - radius, 2.0 * radius, 2.0 * radius)
            elif item_key == f"__hip_radius__.{side_name}" and landmark_name == "hip":
                radius = float(self.hip_radii.get(f"{self.current_view_id}.{side_name}", 30.0))
                item.setPos(x + radius, y)
            elif isinstance(item_key, str) and item_key.startswith("__anatomical_line__."):
                parts = item_key.split(".")
                if len(parts) != 4:
                    continue
                _, line_side, first, second = parts
                if line_side != side_name or landmark_name not in (first, second):
                    continue
                first_point = points.get(f"{line_side}.{first}")
                second_point = points.get(f"{line_side}.{second}")
                if first_point is None or second_point is None:
                    continue
                p1 = first_point.pixel_coordinates or (first_point.x, first_point.y)
                p2 = second_point.pixel_coordinates or (second_point.x, second_point.y)
                item.setLine(p1[0], p1[1], p2[0], p2[1])
        # Keep the measurement tables synchronized with the moving endpoint.
        self._refresh_live_measurements()

    def _on_handle_drag_finished(self, key: str):
        if self._drag_original is not None:
            view_id, original_key, previous = self._drag_original
            if original_key.startswith("__hip_radius__."):
                self.annotation_history.append((view_id, original_key, previous))
            else:
                self.annotation_history.append((view_id, original_key, previous))
        self._drag_original = None
        self._show_current_view()
        self._refresh_live_measurements()
        self._log(f"Adjusted annotation handle {key}.")

    def _on_annotation_selection_changed(self, current, previous=None):
        selection = current.data(Qt.ItemDataRole.UserRole) if current is not None else None
        is_pair = bool(selection and selection[0] == "pair")
        is_hip = bool(selection and selection[0] == "point" and selection[1] == "hip")
        self.image_view.hip_circle_placement_enabled = is_hip
        # Paired drawing is activated only when a line item is explicitly
        # selected; point items retain the safe single-click placement mode.
        self.image_view.pair_placement_enabled = is_pair

    def _place_landmark_at(self, side: str, landmark_name: str, x: float, y: float):
        if self.current_view_pixels is None or self.current_view_id is None:
            return
        height, width = self.current_view_pixels.shape
        if not (0 <= x < width and 0 <= y < height):
            return
        key = f"{side}.{landmark_name}"
        frame = CoordinateFrame.MOSAIC if self.current_view_source is None else CoordinateFrame.PIXEL
        value_x, value_y = float(x), float(y)
        notes = "Manually placed by user; image laterality must be verified."
        if self.current_view_source is not None:
            calibration = self.current_view_source.geometry.calibration
            if calibration.status.value in {"verified_dicom_calibration", "manual_fiducial_calibration"}:
                try:
                    calibrated = pixel_to_calibrated_mm(y, x, self.current_view_source.geometry)
                    value_x, value_y = float(calibrated[0]), float(calibrated[1])
                    frame = CoordinateFrame.CALIBRATED
                    notes += " Coordinates stored in calibrated local image-plane millimetres."
                except ValueError as exc:
                    notes += f" Calibration conversion blocked: {exc}"
        previous = self.manual_landmarks.setdefault(self.current_view_id, {}).get(key)
        self.annotation_history.append((self.current_view_id, key, deepcopy(previous)))
        self.manual_landmarks[self.current_view_id][key] = Landmark(
            key, value_x, value_y, frame, ReviewStatus.ACCEPTED,
            source="manual", notes=notes, pixel_coordinates=(float(x), float(y)),
        )
        if landmark_name == "hip":
            self.hip_radii.setdefault(f"{self.current_view_id}.{side}", 30.0)
        self._log(f"Placed {key} at pixel ({x:.1f}, {y:.1f}).")

    def _on_hip_circle_radius_changed(self, radius: float):
        if (not self.annotation_mode.isChecked() or self.current_view_id is None
                or self.current_view_id in self.locked_views):
            return
        side = self.side_selector.currentData()
        radius_key = f"{self.current_view_id}.{side}"
        if self._drag_original is None:
            self._drag_original = (self.current_view_id, f"__hip_radius__.{side}", self.hip_radii.get(radius_key))
        radius = max(1.0, min(300.0, float(radius)))
        self.hip_radii[radius_key] = radius
        point = self.manual_landmarks.get(self.current_view_id, {}).get(f"{side}.hip")
        if point is None:
            return
        center = point.pixel_coordinates or (point.x, point.y)
        for item in self.image_view.scene.items():
            item_key = item.data(0)
            if item_key == f"__hip_circle__.{side}":
                item.setRect(center[0] - radius, center[1] - radius, 2 * radius, 2 * radius)
            elif item_key == f"__hip_radius__.{side}":
                item.setPos(center[0] + radius, center[1])

    def _on_hip_circle_drawn(self, x: float, y: float, radius: float):
        if not self.annotation_mode.isChecked() or self.current_view_pixels is None:
            return
        if self.current_view_id in self.locked_views:
            self._log("Annotations are locked. Select Edit annotations first.")
            return
        side = self.side_selector.currentData()
        radius_key = f"{self.current_view_id}.{side}"
        previous_radius = self.hip_radii.get(radius_key)
        # Save the centre and fitted radius together as one drag operation.
        self._place_landmark_at(side, "hip", x, y)
        self.hip_radii[radius_key] = max(5.0, min(300.0, radius))
        self.annotation_history.append((
            self.current_view_id, f"__hip_radius__.{side}", previous_radius
        ))
        self._show_current_view()
        self._refresh_live_measurements()
        self._log(f"Placed femoral-head centre and fitted its circle by click-drag ({radius:.1f} px). The radius handle remains available for fine adjustment.")

    def _on_pair_drawn(self, x1: float, y1: float, x2: float, y2: float):
        if not self.annotation_mode.isChecked() or self.current_view_pixels is None:
            return
        if self.current_view_id in self.locked_views:
            self._log("Annotations are locked. Select Edit annotations first.")
            return
        selected = self.landmark_selector.currentItem()
        selection = selected.data(Qt.ItemDataRole.UserRole) if selected is not None else None
        if not selection or selection[0] != "pair":
            self._log("Select an anatomical line from the annotation list before dragging.")
            return
        first, second = selection[1]
        side = self.side_selector.currentData()
        h, w = self.current_view_pixels.shape
        if not (0 <= x1 < w and 0 <= y1 < h and 0 <= x2 < w and 0 <= y2 < h):
            self._log("Both pair endpoints must be inside the radiograph.")
            return
        if math.hypot(x2 - x1, y2 - y1) < 8:
            self._log("The paired landmarks are too close; drag farther to define the structure.")
            return
        self._place_landmark_at(side, first, x1, y1)
        self._place_landmark_at(side, second, x2, y2)
        self._pair_undo_boundaries.add(len(self.annotation_history))
        self._show_current_view()
        self._refresh_live_measurements()
        self._log(f"Created {first} → {second}; endpoints can now be adjusted independently.")

    def _on_canvas_click(self, x: float, y: float):
        if not self.annotation_mode.isChecked() or self.current_view_pixels is None:
            return
        if self.current_view_id in self.locked_views:
            self._log("Annotations are locked. Select Edit annotations first.")
            return
        selected = self.landmark_selector.currentItem()
        selection = selected.data(Qt.ItemDataRole.UserRole) if selected is not None else None
        if not selection:
            self._log("Select a point or anatomical line before annotating.")
            return
        if selection[0] != "point":
            self._log("This is a paired anatomical line. Click and drag from the first endpoint to the second.")
            return
        self._place_landmark_at(self.side_selector.currentData(), selection[1], x, y)
        self._show_current_view()
        self._refresh_live_measurements()
    def _refresh_live_measurements(self):
        """Refresh both side-specific angle tables from the current source image."""
        if self.current_view_source is None or self.current_view_id is None:
            self.measurement_summary.setText(
                "Select an individual source radiograph. Measurements on stitched mosaics are blocked until physical geometry is validated."
            )
            for table in self.angle_tables.values():
                for row in range(table.rowCount()):
                    table.item(row, 1).setText("—")
                    table.item(row, 2).setText("Mosaic / no source")
            return

        points = self.manual_landmarks.get(self.current_view_id, {})
        required = {
            "hip", "femoral_knee", "tibial_knee", "ankle",
            "femur_shaft_prox", "femur_shaft_dist",
            "tibia_shaft_prox", "tibia_shaft_dist",
            "df_med", "df_lat", "tp_med", "tp_lat",
        }
        spacing = self.current_view_source.geometry.pixel_spacing
        calibration = self.current_view_source.geometry.calibration
        calibrated = calibration.status.value in {
            "verified_dicom_calibration", "manual_fiducial_calibration"
        }
        any_points = False
        for side_key, table in self.angle_tables.items():
            side_points = {
                name: points[f"{side_key}.{name}"]
                for name in required | {"dt_med", "dt_lat", "talar_dome_center"}
                if f"{side_key}.{name}" in points
            }
            any_points = any_points or bool(side_points)
            missing = sorted(required - set(side_points))
            if not side_points:
                for row in range(table.rowCount()):
                    table.item(row, 1).setText("—")
                    table.item(row, 2).setText("Not started")
                continue
            if spacing is None:
                for row in range(table.rowCount()):
                    table.item(row, 1).setText("—")
                    table.item(row, 2).setText("PixelSpacing missing")
                continue
            try:
                result = calculate_side(
                    side_points, spacing=spacing,
                    side="Right" if side_key == "image_right" else "Left",
                    calibration_verified=calibrated,
                )
                for row, (key, label, definition) in enumerate(self.angle_table_rows):
                    value = result.get(key)
                    value_item, status_item = table.item(row, 1), table.item(row, 2)
                    if value is None:
                        value_item.setText("—")
                        dependencies = {
                            "HKA_included_angle_deg": ("hip", "femoral_knee", "tibial_knee", "ankle"),
                            "Mechanical_TFA_deviation_deg": ("hip", "femoral_knee", "tibial_knee", "ankle"),
                            "mLDFA_deg": ("hip", "femoral_knee", "df_med", "df_lat"),
                            "aLDFA_deg": ("femur_shaft_prox", "femur_shaft_dist", "df_med", "df_lat"),
                            "mMPTA_deg": ("ankle", "tibial_knee", "tp_med", "tp_lat"),
                            "aMPTA_deg": ("tibia_shaft_prox", "tibia_shaft_dist", "tp_med", "tp_lat"),
                            "JLCA_signed_deg": ("df_med", "df_lat", "tp_med", "tp_lat"),
                            "aTFA_lateral_deg": ("femur_shaft_prox", "femur_shaft_dist", "tibia_shaft_prox", "tibia_shaft_dist"),
                            "aMFA_deg": ("femur_shaft_prox", "femur_shaft_dist", "hip", "femoral_knee"),
                            "mLDTA_deg": ("dt_med", "dt_lat", "talar_dome_center", "tibial_knee"),
                        }
                        needed = dependencies.get(key, ())
                        absent = [name for name in needed if name not in side_points]
                        awaiting_review = [
                            name for name in needed
                            if name in side_points and side_points[name].status not in {
                                ReviewStatus.ACCEPTED, ReviewStatus.EDITED
                            }
                        ]
                        if awaiting_review:
                            status_item.setText("Awaiting review: " + ", ".join(awaiting_review))
                        elif absent:
                            status_item.setText("Awaiting " + ", ".join(absent))
                        else:
                            status_item.setText("Unavailable")
                        status_item.setToolTip(definition)
                    else:
                        value_item.setText(f"{value:+.1f}°" if key in {
                            "Mechanical_TFA_deviation_deg", "JLCA_signed_deg"
                        } else f"{value:.1f}°")
                        status_item.setText("Calibrated" if calibrated else "Provisional")
                        status_item.setToolTip(
                            "Calculated with DICOM PixelSpacing. " +
                            ("Physical calibration verified." if calibrated else
                             "Physical calibration is unverified; not a clinical result.")
                        )
            except Exception as exc:
                for row in range(table.rowCount()):
                    table.item(row, 1).setText("—")
                    table.item(row, 2).setText("Calculation blocked")
                    table.item(row, 2).setToolTip(str(exc))

        if not any_points:
            self.measurement_summary.setText(
                "Place landmarks on either side. Each side has its own live angle table."
            )
        elif spacing is None:
            self.measurement_summary.setText(
                "PixelSpacing is missing. Angle calculations are blocked because pixel aspect ratio is unknown."
            )
        elif not calibrated:
            self.measurement_summary.setText(
                "Live results are provisional: PixelSpacing is available, but physical calibration is unverified. Confirm patient laterality before interpreting signed results."
            )
        else:
            self.measurement_summary.setText(
                "Live angle preview. Confirm patient laterality and review all landmarks; research preview only, not validated for clinical decisions."
            )

    def calculate_measurement_preview(self):
        if self.current_view_source is None or self.current_view_id is None:
            QMessageBox.warning(
                self, "Measurement unavailable",
                "Measurements are blocked on the stitched mosaic because its physical measurement geometry is not verified.",
            )
            return
        points = self.manual_landmarks.get(self.current_view_id, {})
        lines = ["PRELIMINARY RESEARCH PREVIEW — NOT A CLINICAL REPORT"]
        calibration = self.current_view_source.geometry.calibration
        spacing = self.current_view_source.geometry.pixel_spacing
        if spacing is None:
            lines.append("PixelSpacing is absent. Angles are blocked because pixel aspect ratio is unknown.")
        elif calibration.status.value not in {"verified_dicom_calibration", "manual_fiducial_calibration"}:
            lines.append(
                "PixelSpacing is present but calibration is unverified. Aspect-ratio-corrected angles "
                "are provisional only; millimetre lengths and MAD are not clinically reportable."
            )
        for side_key, side_label in (("image_left", "Image-left"), ("image_right", "Image-right")):
            required = {
                "hip", "femoral_knee", "tibial_knee", "ankle",
                "femur_shaft_prox", "femur_shaft_dist",
                "tibia_shaft_prox", "tibia_shaft_dist",
                "df_med", "df_lat", "tp_med", "tp_lat",
            }
            side_points = {
                name: points[f"{side_key}.{name}"]
                for name in required | {"dt_med", "dt_lat", "talar_dome_center"}
                if f"{side_key}.{name}" in points
            }
            if not side_points:
                lines.append(f"{side_label}: no landmarks placed.")
                continue
            if spacing is None:
                lines.append(f"{side_label}: angle calculation blocked; physical pixel aspect ratio is unknown.")
                continue
            try:
                result = calculate_side(
                    side_points, spacing=spacing,
                    side="Right" if side_key == "image_right" else "Left",
                    calibration_verified=calibration.status.value in {
                        "verified_dicom_calibration", "manual_fiducial_calibration"
                    },
                )
                for name in (
                    "HKA_included_angle_deg", "Mechanical_TFA_deviation_deg",
                    "mLDFA_deg", "mMPTA_deg", "aLDFA_deg", "aMPTA_deg",
                    "JLCA_signed_deg", "JLCA_unsigned_deg", "aTFA_lateral_deg", "aMFA_deg", "mLDTA_deg",
                ):
                    value = result.get(name)
                    lines.append(f"{side_label} {name}: {value:.2f}°" if value is not None else f"{side_label} {name}: —")
                if "MAD_signed" in result:
                    lines.append(f"{side_label} MAD: {result['MAD_signed']:.2f} {result['MAD_unit']}")
                for name in ("Femoral_mechanical_length", "Tibial_mechanical_length",
                             "Femoral_anatomical_length_projected", "Tibial_anatomical_length_projected"):
                    if name in result:
                        lines.append(f"{side_label} {name}: {result[name]:.2f} {result['length_unit']}")
                if result.get("missing_landmarks"):
                    lines.append(f"{side_label}: missing accepted landmarks {', '.join(result['missing_landmarks'])}.")
                if result.get("unreviewed_landmarks"):
                    lines.append(f"{side_label}: AI suggestions awaiting review {', '.join(result['unreviewed_landmarks'])}.")
                lines.extend(f"  - {flag}" for flag in result.get("quality_flags", []))
                if calibration.status.value not in {"verified_dicom_calibration", "manual_fiducial_calibration"}:
                    lines.append("  - Provisional only: DICOM spacing/calibration is unverified.")
            except Exception as exc:
                lines.append(f"{side_label}: calculation blocked: {exc}")
        lines.append(
            "Image-left/right is not automatically equivalent to patient-left/right. Confirm laterality "
            "before interpreting signed varus/valgus, JLCA or MAD. Anatomical and mechanical axes are distinct. "
            "mLDTA is calculated only when distal plafond medial/lateral endpoints and a separately identified talar dome centre are present."
        )
        message = "\n".join(lines)
        self._log(message)
        QMessageBox.information(self, "Preliminary measurement preview", message)

    def export_annotations(self):
        if not self.manual_landmarks and not self.ai_suggestions:
            QMessageBox.information(self, "Export annotations", "There are no annotations to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export annotations", "llaa_annotations.json", "JSON (*.json)"
        )
        if not path:
            return
        def serialize(point: Landmark):
            return {
                "key": point.key, "x": point.x, "y": point.y,
                "frame": point.frame.value, "status": point.status.value,
                "confidence": point.confidence, "source": point.source,
                "model_id": point.model_id, "notes": point.notes,
                "pixel_coordinates": list(point.pixel_coordinates) if point.pixel_coordinates else None,
            }
        payload = {
            "application": "LLAA 3.0.0a1",
            "view_sources": {
                image.source_id: {
                    "filename": image.path.name,
                    "calibration_status": image.geometry.calibration.status.value,
                    "calibration_source": image.geometry.calibration.source,
                    "calibration_type": image.geometry.calibration.calibration_type,
                    "calibration_description": image.geometry.calibration.description,
                    "pixel_spacing": image.geometry.pixel_spacing,
                    "image_position_patient": image.geometry.image_position_patient,
                    "image_orientation_patient": image.geometry.image_orientation_patient,
                    "frame_of_reference_uid": image.geometry.frame_of_reference_uid,
                } for image in self.images
            },
            "mosaic_transforms": [asdict(t) for t in self.stitch_result.transforms] if self.stitch_result else [],
            "manual_landmarks_by_view": {
                view_id: [serialize(point) for point in points.values()]
                for view_id, points in self.manual_landmarks.items()
            },
            "hip_circle_radii_pixels_by_view_and_side": dict(self.hip_radii),
            "annotation_locked_views": sorted(self.locked_views),
            "ai_suggestions_unapproved": [serialize(point) for point in self.ai_suggestions],
            "warning": "AI suggestions are unapproved. Mosaic-coordinate annotations are not calibrated physical measurements.",
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._log(f"Exported annotation and suggestion provenance to {path}.")

    def save_mosaic(self):
        if self.mosaic is None:
            QMessageBox.information(self, "Export", "No mosaic is available.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export mosaic", "llaa_mosaic.tif", "TIFF (*.tif)")
        if not path:
            return
        # Preserve the mosaic's source intensity values; do not percentile-stretch
        # or rescale them during export. This is a derived display mosaic, not DICOM.
        Image.fromarray(np.asarray(self.mosaic, dtype=np.float32)).save(path)
        if self.stitch_result is not None:
            provenance = {
                "application": "LLAA 3.0.0a1",
                "export_type": "display_mosaic_not_original_source_pixels",
                "registration_quality_accepted": bool(self.stitch_result.accepted),
                "measurement_geometry_verified": bool(self.stitch_result.diagnostics.get("measurement_geometry_verified", False)),
                "accepted_for_measurement": False,
                "source_images": [
                    {
                        "source_id": image.source_id,
                        "filename": image.path.name,
                        "calibration_status": image.geometry.calibration.status.value,
                        "calibration_source": image.geometry.calibration.source,
                        "rows": image.geometry.rows,
                        "columns": image.geometry.columns,
                        "pixel_spacing": image.geometry.pixel_spacing,
                        "imager_pixel_spacing": image.metadata.get("imager_pixel_spacing"),
                        "pixel_spacing_calibration_type": image.geometry.calibration.calibration_type,
                        "pixel_spacing_calibration_description": image.geometry.calibration.description,
                        "image_position_patient": image.geometry.image_position_patient,
                        "image_orientation_patient": image.geometry.image_orientation_patient,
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
