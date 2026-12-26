"""Interactive radiograph canvas: precise landmarks, zoom/pan, edit lock and live angle callouts."""
import math

from PySide6.QtWidgets import (
    QGraphicsView, QGraphicsScene, QGraphicsPathItem, QGraphicsRectItem,
    QGraphicsLineItem, QGraphicsPolygonItem
)
from PySide6.QtGui import (
    QPixmap, QImage, QPen, QBrush, QColor, QFont, QPainterPath, QPolygonF
)
from PySide6.QtCore import Qt, Signal, QPointF


class ImageCanvas(QGraphicsView):
    point_clicked = Signal(float, float)
    point_moved = Signal(str, float, float)
    line_drawn = Signal(str, float, float, float, float)
    circle_changed = Signal(str, float)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.image_item = None
        self._pixmap = None
        self.pixel_spacing = None
        self.active_key = None
        self.active_kind = "point"
        self.editing_enabled = False
        self.points = {}
        self.circles = {}
        self._drag_key = None
        self._hover_key = None
        self._line_start = None
        self._preview_line = None
        self._drawing_circle = None
        self._resizing_circle = None
        self._circle_start = None
        self._pan_start = None
        self.setDragMode(QGraphicsView.NoDrag)
        self.setCursor(Qt.ArrowCursor)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)

    def set_image(self, rgb):
        h, w, _ = rgb.shape
        q = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(q)
        self.scene().clear()
        self.image_item = self.scene().addPixmap(self._pixmap)
        self.image_item.setZValue(-100)
        self.scene().setSceneRect(0, 0, w, h)
        self.reset_zoom()

    def fit_image(self):
        if self.image_item:
            self.resetTransform()
            self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def reset_zoom(self):
        self.fit_image()

    def _apply_zoom(self, factor, under_mouse=False):
        current = abs(self.transform().m11())
        target = max(0.04, min(20.0, current * factor))
        factor = target / current if current > 1e-9 else 1.0
        if abs(factor - 1.0) < 1e-6:
            return
        anchor = QGraphicsView.AnchorUnderMouse if under_mouse else QGraphicsView.AnchorViewCenter
        self.setTransformationAnchor(anchor)
        self.scale(factor, factor)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

    def zoom_in(self):
        self._apply_zoom(1.25, under_mouse=False)

    def zoom_out(self):
        self._apply_zoom(0.8, under_mouse=False)

    def wheelEvent(self, event):
        if self.image_item is None:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta:
            factor = 1.18 ** (delta / 120.0)
            self._apply_zoom(factor, under_mouse=True)
        event.accept()

    def set_scale(self, scale):
        self.pixel_spacing = scale
        self._redraw_overlay()

    def set_editing(self, enabled):
        self.editing_enabled = bool(enabled)
        if not self.editing_enabled:
            self._cancel_gesture()
            self._hover_key = None
        self.setCursor(Qt.ArrowCursor)
        self.viewport().update()

    def set_active(self, key, kind="point"):
        self.active_key = key
        self.active_kind = kind
        self.setCursor(Qt.ArrowCursor)

    def set_points(self, points, circles=None):
        self.points = dict(points)
        self.circles = dict(circles or {})
        self._redraw_overlay()

    def _cancel_gesture(self):
        if self._preview_line is not None:
            try:
                self.scene().removeItem(self._preview_line)
            except RuntimeError:
                pass
        self._preview_line = None
        self._drag_key = None
        self._line_start = None
        self._drawing_circle = None
        self._resizing_circle = None
        self._circle_start = None

    def _add_backed_text(self, text, x, y, color, size=16):
        item = self.scene().addText(text)
        item.setFont(QFont("Arial", size, QFont.Bold))
        item.setDefaultTextColor(color)
        item.setPos(x, y)
        # No opaque label plates: a soft drop shadow preserves readability
        # without obscuring anatomy beneath the annotation.
        from PySide6.QtWidgets import QGraphicsDropShadowEffect
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(5)
        shadow.setOffset(1.2, 1.2)
        shadow.setColor(QColor(0, 0, 0, 230))
        item.setGraphicsEffect(shadow)
        item.setZValue(11)
        return item

    def _redraw_overlay(self):
        if self._pixmap is None:
            return
        self.scene().clear()
        self.image_item = self.scene().addPixmap(self._pixmap)
        self.image_item.setZValue(-100)
        colors = {"Right": QColor(0, 220, 255), "Left": QColor(255, 180, 35)}
        connections = (
            ("femur_shaft_prox", "femur_shaft_dist", Qt.SolidLine),
            ("tibia_shaft_prox", "tibia_shaft_dist", Qt.SolidLine),
            ("df_med", "df_lat", Qt.SolidLine),
            ("tp_med", "tp_lat", Qt.SolidLine),
            ("hip", "ankle", Qt.DashLine),
        )
        for side in ("Right", "Left"):
            color = colors[side]
            for first, second, style in connections:
                a = self.points.get(f"{side}.{first}")
                b = self.points.get(f"{side}.{second}")
                if a is not None and b is not None:
                    pen = QPen(color, 7.0 if style == Qt.SolidLine else 5.0, style)
                    pen.setCapStyle(Qt.RoundCap)
                    self.scene().addLine(a[0], a[1], b[0], b[1], pen).setZValue(1)

            hip_key = f"{side}.hip"
            if hip_key in self.points and self.circles.get(hip_key, 0) > 0:
                x, y = self.points[hip_key]
                radius = self.circles[hip_key]
                circle_pen = QPen(QColor(80, 255, 130), 5.0, Qt.DashLine)
                self.scene().addEllipse(x-radius, y-radius, 2*radius, 2*radius,
                                        circle_pen, QBrush(Qt.NoBrush)).setZValue(2)
                self.scene().addEllipse(x+radius-8, y-8, 16, 16,
                                        QPen(QColor(0, 0, 0), 3),
                                        QBrush(QColor(80, 255, 130))).setZValue(6)

        self._draw_live_angles()

        # Keep the visual marker large, but the actual hit-test radius small (5.5 screen px).
        for key, (x, y) in self.points.items():
            side = key.split(".")[0]
            color = colors.get(side, QColor(255, 245, 80))
            marker_color = QColor(80, 255, 130) if key.endswith(".hip") else color
            highlighted = key == self._hover_key or key == self._drag_key
            outer = 18 if highlighted else 15
            self.scene().addEllipse(x-outer, y-outer, 2*outer, 2*outer,
                                    QPen(QColor(0, 0, 0), 5), QBrush(Qt.NoBrush)).setZValue(4)
            if highlighted:
                self.scene().addEllipse(x-13, y-13, 26, 26,
                                        QPen(QColor(255, 255, 0), 4), QBrush(Qt.NoBrush)).setZValue(5)
            self.scene().addEllipse(x-8, y-8, 16, 16,
                                    QPen(QColor(0, 0, 0), 3), QBrush(marker_color)).setZValue(6)
            self._add_backed_text(key.replace(".", " : "), x+15, y-29, color, 16)

    @staticmethod
    def _line_intersection(a, b, c, d):
        x1, y1 = a; x2, y2 = b; x3, y3 = c; x4, y4 = d
        den = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(den) < 1e-8:
            return None
        det1, det2 = x1*y2-y1*x2, x3*y4-y3*x4
        return ((det1*(x3-x4)-(x1-x2)*det2)/den,
                (det1*(y3-y4)-(y1-y2)*det2)/den)

    def _add_angle_annotation(self, vertex, ray1, ray2, label, color, radius=34):
        if vertex is None:
            return
        a = math.atan2(ray1[1]-vertex[1], ray1[0]-vertex[0])
        b = math.atan2(ray2[1]-vertex[1], ray2[0]-vertex[0])
        delta = (b-a+math.pi) % (2*math.pi)-math.pi
        mid = a + delta / 2
        rect = (vertex[0]-radius, vertex[1]-radius, 2*radius, 2*radius)
        path = QPainterPath()
        path.arcMoveTo(*rect, -math.degrees(a))
        path.arcTo(*rect, -math.degrees(a), -math.degrees(delta))
        arc = QGraphicsPathItem(path)
        arc.setPen(QPen(color, 5.0))
        arc.setZValue(8)
        self.scene().addItem(arc)

        # Place the text outward from the vertex; use a pointer to the midpoint of the measured arc.
        tx = vertex[0] + (radius + 68) * math.cos(mid) - 25
        ty = vertex[1] + (radius + 68) * math.sin(mid) - 12
        text_item = self._add_backed_text(label, tx, ty, color, 16)
        bounds = text_item.sceneBoundingRect()
        label_center = bounds.center()
        arc_target = QPointF(vertex[0] + (radius-2)*math.cos(mid),
                             vertex[1] + (radius-2)*math.sin(mid))
        dx, dy = arc_target.x()-label_center.x(), arc_target.y()-label_center.y()
        length = math.hypot(dx, dy)
        if length > 2:
            ux, uy = dx/length, dy/length
            start = QPointF(label_center.x()+ux*12, label_center.y()+uy*9)
            end = QPointF(arc_target.x()-ux*5, arc_target.y()-uy*5)
            line = QGraphicsLineItem(start.x(), start.y(), end.x(), end.y())
            line.setPen(QPen(color, 3.2))
            line.setZValue(9)
            self.scene().addItem(line)
            # Small arrow head at the arc end.
            perp = QPointF(-uy, ux)
            tip = end
            p1 = QPointF(tip.x()-ux*10+perp.x()*5, tip.y()-uy*10+perp.y()*5)
            p2 = QPointF(tip.x()-ux*10-perp.x()*5, tip.y()-uy*10-perp.y()*5)
            arrow = QGraphicsPolygonItem(QPolygonF([tip, p1, p2]))
            arrow.setBrush(QBrush(color))
            arrow.setPen(QPen(color, 1))
            arrow.setZValue(9)
            self.scene().addItem(arrow)

    def _draw_live_angles(self):
        from .geometry import calculate_side
        for side in ("Right", "Left"):
            p = {k.split(".", 1)[1]: v for k, v in self.points.items()
                 if k.startswith(side + ".")}
            if not p:
                continue
            values = calculate_side(p, self.pixel_spacing)
            color = QColor(255, 255, 255) if side == "Right" else QColor(255, 220, 90)

            def annotate(k1, k2, k3, k4, result_key, ray_a, ray_b):
                if all(k in p for k in (k1, k2, k3, k4)) and values.get(result_key) is not None:
                    vertex = self._line_intersection(p[k1], p[k2], p[k3], p[k4])
                    if vertex is not None:
                        self._add_angle_annotation(
                            vertex, p[ray_a], p[ray_b],
                            f"{result_key.replace('_deg','')}: {values[result_key]:.1f}°", color
                        )

            annotate("df_med", "df_lat", "tp_med", "tp_lat", "JLCA_unsigned_deg", "df_med", "tp_med")
            annotate("femur_shaft_prox", "femur_shaft_dist", "df_med", "df_lat", "aLDFA_deg", "femur_shaft_prox", "df_med")
            annotate("tibia_shaft_prox", "tibia_shaft_dist", "tp_med", "tp_lat", "aMPTA_deg", "tibia_shaft_prox", "tp_med")
            annotate("hip", "femoral_knee", "df_med", "df_lat", "mLDFA_deg", "hip", "df_med")
            annotate("tibial_knee", "ankle", "tp_med", "tp_lat", "mMPTA_deg", "ankle", "tp_med")
            annotate("femur_shaft_prox", "femur_shaft_dist", "tibia_shaft_prox", "tibia_shaft_dist", "aTFA_lateral_deg", "femur_shaft_prox", "tibia_shaft_prox")
            annotate("femur_shaft_prox", "femur_shaft_dist", "hip", "femoral_knee", "aMFA_deg", "femur_shaft_prox", "hip")
            annotate("hip", "femoral_knee", "tibial_knee", "ankle", "Mechanical_TFA_deviation_deg", "hip", "ankle")

    def _scene_pos(self, event):
        return self.mapToScene(event.position().toPoint())

    def _hit_tolerance(self):
        # Screen-space hit radius, independent of marker drawing size and zoom.
        return 5.5 / max(abs(self.transform().m11()), 1e-6)

    def _nearest_point(self, pos):
        tol = self._hit_tolerance()
        candidates = [(math.hypot(pos.x()-x, pos.y()-y), key)
                      for key, (x, y) in self.points.items()]
        if not candidates:
            return None
        distance, key = min(candidates)
        return key if distance <= tol else None

    def _circle_handle_hit(self, pos):
        tol = self._hit_tolerance()
        for key, radius in self.circles.items():
            if key not in self.points or radius <= 0:
                continue
            x, y = self.points[key]
            if math.hypot(pos.x()-(x+radius), pos.y()-y) <= tol:
                return key
        return None

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._pan_start = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.LeftButton and self.editing_enabled:
            pos = self._scene_pos(event)
            if self.image_item and self.scene().sceneRect().contains(pos):
                handle_key = self._circle_handle_hit(pos)
                if handle_key:
                    self._resizing_circle = handle_key
                    event.accept()
                    return
                hit_key = self._nearest_point(pos)
                if hit_key:
                    self._drag_key = hit_key
                    event.accept()
                    return
                if self.active_key:
                    if self.active_kind == "line":
                        self._line_start = (pos.x(), pos.y())
                        self._preview_line = self.scene().addLine(
                            pos.x(), pos.y(), pos.x(), pos.y(),
                            QPen(QColor(255, 255, 0), 7.0, Qt.DashLine))
                        self._preview_line.setZValue(20)
                    else:
                        self.point_clicked.emit(pos.x(), pos.y())
                        if self.active_key.endswith(".hip"):
                            self._drawing_circle = self.active_key
                            self._circle_start = (pos.x(), pos.y())
                            self.circle_changed.emit(self.active_key, 1.0)
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = self._scene_pos(event)
        if self._pan_start is not None:
            current = event.position().toPoint()
            delta = current - self._pan_start
            self._pan_start = current
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        if self._drag_key and self.editing_enabled:
            self.point_moved.emit(self._drag_key, pos.x(), pos.y())
            event.accept()
            return
        if self._line_start is not None and self.editing_enabled:
            if self._preview_line is not None:
                self._preview_line.setLine(self._line_start[0], self._line_start[1], pos.x(), pos.y())
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        if self._drawing_circle and self._circle_start is not None and self.editing_enabled:
            radius = math.hypot(pos.x()-self._circle_start[0], pos.y()-self._circle_start[1])
            self.circle_changed.emit(self._drawing_circle, max(radius, 1.0))
            event.accept()
            return
        if self._resizing_circle and self.editing_enabled:
            key = self._resizing_circle
            cx, cy = self.points[key]
            radius = math.hypot(pos.x()-cx, pos.y()-cy)
            self.circle_changed.emit(key, max(radius, 1.0))
            event.accept()
            return
        hovered = self._nearest_point(pos) if self.editing_enabled else None
        if hovered != self._hover_key:
            self._hover_key = hovered
            self._redraw_overlay()
        self.setCursor(Qt.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._pan_start = None
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        if event.button() == Qt.LeftButton:
            if self._line_start is not None and self.active_key and self.active_kind == "line" and self.editing_enabled:
                start = self._line_start
                end = self._scene_pos(event)
                if math.hypot(end.x()-start[0], end.y()-start[1]) >= 5:
                    self.line_drawn.emit(self.active_key.split(".", 1)[-1],
                                         start[0], start[1], end.x(), end.y())
            self._cancel_gesture()
            event.accept()
            return
        super().mouseReleaseEvent(event)
