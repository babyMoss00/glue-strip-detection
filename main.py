# -*- coding: utf-8 -*-
"""
Glue Strip Detection System v1.0
=================================
An industrial machine vision application for real-time glue strip
quality inspection on manufacturing production lines.

Features:
- Real-time camera acquisition (GigE Vision) with hardware trigger
- HSV-based color enhancement and green-channel glue detection
- Configurable OK/NG quality judgment (count, length, width)
- PySide6 GUI with live preview, parameter tuning, and statistics
- CSV data export for SPC / traceability

Author : AnneMoss (babyMoss00)
License: MIT
"""

import sys
import cv2
import numpy as np
import time
import csv
from datetime import datetime
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QPushButton, QVBoxLayout, QHBoxLayout,
    QFileDialog, QMessageBox, QLineEdit, QGroupBox,
    QSizePolicy, QSplitter, QTextEdit,
    QSpinBox, QDoubleSpinBox,
    QTabWidget,
)
from PySide6.QtGui import QPixmap, QImage, QAction
from PySide6.QtCore import Qt, QTimer, QThread, Signal
from camera_sdk import CameraWrapper
from queue import Queue, Empty


# ============================================================
# Image Processing Functions
# ============================================================

def enhance_green_purple(img_bgr,
                         green_shift=-29,
                         purple_shift=0,
                         sat_scale=2.5,
                         val_scale=2.0):
    """
    Enhance green and purple channels in HSV color space.
    This makes glue strips more distinguishable from the background.

    Args:
        img_bgr:      Input BGR image
        green_shift:   Hue shift for green channel (degrees)
        sat_scale:     Saturation multiplier
        val_scale:     Value (brightness) multiplier
    Returns:
        Enhanced BGR image
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    # Shift green hue range
    green_mask = (h >= 30) & (h <= 90)
    h[green_mask] = (h[green_mask] + green_shift) % 180

    # Shift purple hue range
    purple_mask = (h >= 120) & (h <= 150)
    h[purple_mask] = (h[purple_mask] + purple_shift) % 180

    # Scale saturation and brightness
    s = np.clip(s * sat_scale, 0, 255)
    v = np.clip(v * val_scale, 0, 255)

    hsv_enh = cv2.merge([h, s, v]).astype(np.uint8)
    return cv2.cvtColor(hsv_enh, cv2.COLOR_HSV2BGR)


def detect_glue_strips(img_bgr,
                       min_area=30000,
                       max_area=100000,
                       min_length=1500,
                       max_length=2500,
                       min_width=20,
                       max_width=50,
                       min_aspect_ratio=40):
    """
    Detect glue strips via multi-range HSV thresholding + morphology
    + contour filtering.

    Pipeline:
        1. Convert to HSV, apply 3 green-range masks, merge
        2. Morphological open (remove noise) + close (fill gaps)
        3. Find external contours
        4. Filter by area, length, width, aspect ratio

    Args:
        img_bgr:          Enhanced BGR image
        min_area/max_area: Contour area bounds (px²)
        min_length/max_length: Bounding-rect long side bounds (px)
        min_width/max_width:   Bounding-rect short side bounds (px)
        min_aspect_ratio:      Minimum length / width ratio

    Returns:
        (results, mask) — list of dicts + binary mask
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Multiple HSV ranges to cover varying illumination
    ranges = [
        (np.array([35, 80, 60]),  np.array([85, 255, 255])),
        (np.array([40, 100, 40]), np.array([80, 255, 200])),
        (np.array([30, 60, 100]), np.array([90, 255, 255])),
    ]
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))

    # Morphological cleanup
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    results = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 1000:
            continue

        rect = cv2.minAreaRect(contour)
        (cx, cy), (w, h), angle = rect
        length, width = max(w, h), min(w, h)
        aspect_ratio = length / width if width > 0 else 0

        if (min_area <= area <= max_area and
            min_length <= length <= max_length and
            min_width <= width <= max_width and
            aspect_ratio >= min_aspect_ratio):

            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0

            box = np.intp(cv2.boxPoints(rect))
            results.append({
                'box': box,
                'cx': cx, 'cy': cy,
                'length': length,
                'width': width,
                'area': area,
                'straightness': solidity,
            })

    return results, mask


def judge_ok(results, need_count=2, len_range=(1800, 2000), wid_range=(20, 50)):
    """
    Quality judgment: check strip count and dimensional tolerances.

    Returns:
        (is_ok: bool, reason: str)
    """
    if len(results) != need_count:
        return False, f"Strip count={len(results)}, expected {need_count}"
    for i, r in enumerate(results, 1):
        ll, ww = r['length'], r['width']
        if not (len_range[0] <= ll <= len_range[1] and
                wid_range[0] <= ww <= wid_range[1]):
            return False, f"Strip #{i} out of spec: L={ll:.0f} W={ww:.0f}"
    return True, "OK"


def draw_results(img, results, is_ok=True):
    """Draw bounding boxes, dimensions, and OK/NG verdict on image."""
    for idx, r in enumerate(results, 1):
        cv2.drawContours(img, [r['box']], -1, (0, 0, 255), 4)
        cv2.putText(img, f"{idx}: L={r['length']:.0f}, W={r['width']:.0f}",
                    (int(r['cx']) - 60, int(r['cy'])),
                    cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 255), 4, cv2.LINE_AA)

    txt, color = ('OK', (0, 255, 0)) if is_ok else ('NG', (0, 0, 255))
    fs, th = 7.0, 12
    (tw, th_), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    cv2.putText(img, txt, (20, 20 + th_),
                cv2.FONT_HERSHEY_SIMPLEX, fs, color, th, cv2.LINE_AA)


# ============================================================
# Processing Thread (runs detection off the GUI thread)
# ============================================================

class ProcessingThread(QThread):
    """Background thread that continuously processes camera frames."""

    image_processed = Signal(object, object, object, bool)
    log_message = Signal(str)
    processing_stats = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.is_running = True
        self.ok_count = 0
        self.ng_count = 0
        self.img_queue = Queue(maxsize=1)
        self.param_queue = Queue(maxsize=1)

        # Default detection parameters
        self.params = {
            'min_area': 30000,
            'len_min': 1500, 'len_max': 2500,
            'wid_min': 20, 'wid_max': 50,
            'green_shift': 0,
            'sat_scale': 0, 'val_scale': 0,
        }

    def set_image(self, image):
        """Push latest frame (drop old if full — keeps real-time)."""
        if self.img_queue.full():
            try:
                self.img_queue.get_nowait()
            except Empty:
                pass
        self.img_queue.put(image)

    def update_params(self, params: dict):
        """Push updated parameters atomically."""
        if self.param_queue.full():
            try:
                self.param_queue.get_nowait()
            except Empty:
                pass
        self.param_queue.put(params.copy())

    def stop(self):
        self.is_running = False
        self.log_message.emit("Processing thread stopping...")

    def run(self):
        self.log_message.emit("Processing thread started")
        while self.is_running:
            # 1. Get frame (block up to 100 ms)
            try:
                img = self.img_queue.get(timeout=0.1)
            except Empty:
                continue

            # 2. Get latest params (non-blocking)
            try:
                self.params = self.param_queue.get_nowait()
            except Empty:
                pass

            # 3. Process
            try:
                start = time.time()

                enh = enhance_green_purple(
                    img,
                    green_shift=self.params['green_shift'],
                    sat_scale=self.params['sat_scale'],
                    val_scale=self.params['val_scale'],
                )
                results, mask = detect_glue_strips(
                    enh,
                    min_area=self.params['min_area'],
                    min_length=self.params['len_min'],
                    max_length=self.params['len_max'],
                    min_width=self.params['wid_min'],
                    max_width=self.params['wid_max'],
                )
                is_ok, reason = judge_ok(
                    results, need_count=2,
                    len_range=(self.params['len_min'], self.params['len_max']),
                    wid_range=(self.params['wid_min'], self.params['wid_max']),
                )

                draw_img = img.copy()
                draw_results(draw_img, results, is_ok)

                if is_ok:
                    self.ok_count += 1
                else:
                    self.ng_count += 1

                cost_ms = (time.time() - start) * 1000
                self.log_message.emit(
                    f"Done: {len(results)} strips | {reason} | {cost_ms:.1f} ms"
                )
                self.image_processed.emit(img, draw_img, results, is_ok)
                self.processing_stats.emit(self.ok_count, self.ng_count)

            except Exception as e:
                self.log_message.emit(f"Processing error: {str(e)}")

        self.log_message.emit("Processing thread exited")


# ============================================================
# Main Window
# ============================================================

class GlueDetectorApp(QMainWindow):
    """PySide6 GUI for the glue strip detection system."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Glue Strip Detection System v1.0")
        self.setGeometry(100, 100, 1400, 900)

        self.original_image = None
        self.processed_image = None
        self.current_results = []
        self.ok_count = 0
        self.ng_count = 0
        self.processing_thread = None
        self.realtime_timer = QTimer()
        self.cam = CameraWrapper(log_func=self.log_message)

        self._build_ui()
        self.realtime_timer.timeout.connect(self._on_realtime_tick)

    # ---- UI construction ------------------------------------------------

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # --- Left: control panel ---
        control_panel = QGroupBox("Control Panel")
        control_panel.setFixedWidth(300)
        ctrl_layout = QVBoxLayout(control_panel)

        tabs = QTabWidget()

        # Tab 1: Basic controls
        basic_tab = QWidget()
        basic_layout = QVBoxLayout(basic_tab)

        # Camera connection
        cam_group = QGroupBox("Camera")
        cam_layout = QVBoxLayout(cam_group)

        self.camera_ip_edit = QLineEdit()
        self.camera_ip_edit.setPlaceholderText("Camera IP address")
        cam_layout.addWidget(self.camera_ip_edit)

        self.connect_camera_btn = QPushButton("Connect Camera")
        self.connect_camera_btn.clicked.connect(self.connect_camera)
        cam_layout.addWidget(self.connect_camera_btn)

        self.capture_btn = QPushButton("Capture Image")
        self.capture_btn.clicked.connect(self.capture_image)
        self.capture_btn.setEnabled(False)
        cam_layout.addWidget(self.capture_btn)

        trigger_layout = QHBoxLayout()
        trigger_layout.addWidget(QLabel("Trigger:"))
        self.trigger_status_label = QLabel("Hardware Trigger")
        self.trigger_status_label.setStyleSheet("color: orange; font-weight: bold;")
        trigger_layout.addWidget(self.trigger_status_label)
        cam_layout.addLayout(trigger_layout)

        # Real-time processing
        rt_group = QGroupBox("Real-time Processing")
        rt_layout = QVBoxLayout(rt_group)

        self.start_realtime_btn = QPushButton("Start Real-time")
        self.start_realtime_btn.clicked.connect(self.start_realtime_processing)
        rt_layout.addWidget(self.start_realtime_btn)

        self.stop_realtime_btn = QPushButton("Stop Real-time")
        self.stop_realtime_btn.clicked.connect(self.stop_realtime_processing)
        self.stop_realtime_btn.setEnabled(False)
        rt_layout.addWidget(self.stop_realtime_btn)

        basic_layout.addWidget(cam_group)
        basic_layout.addWidget(rt_group)

        # File operations
        file_group = QGroupBox("File Operations")
        file_layout = QVBoxLayout(file_group)

        self.open_image_btn = QPushButton("Open Image")
        self.open_image_btn.clicked.connect(self.open_image)
        file_layout.addWidget(self.open_image_btn)

        self.process_btn = QPushButton("Process Image")
        self.process_btn.clicked.connect(self.process_image)
        self.process_btn.setEnabled(False)
        file_layout.addWidget(self.process_btn)

        self.save_result_btn = QPushButton("Save Result")
        self.save_result_btn.clicked.connect(self.save_result)
        self.save_result_btn.setEnabled(False)
        file_layout.addWidget(self.save_result_btn)

        self.export_data_btn = QPushButton("Export CSV")
        self.export_data_btn.clicked.connect(self.export_data)
        self.export_data_btn.setEnabled(False)
        file_layout.addWidget(self.export_data_btn)

        basic_layout.addWidget(file_group)

        # Statistics
        stats_group = QGroupBox("Statistics")
        stats_layout = QVBoxLayout(stats_group)

        self.ok_label = QLabel("OK: 0")
        self.ng_label = QLabel("NG: 0")
        self.total_label = QLabel("Total: 0")
        self.yield_label = QLabel("Yield: 0.00%")

        for lbl in (self.ok_label, self.ng_label, self.total_label, self.yield_label):
            stats_layout.addWidget(lbl)

        self.reset_stats_btn = QPushButton("Reset Statistics")
        self.reset_stats_btn.clicked.connect(self.reset_statistics)
        stats_layout.addWidget(self.reset_stats_btn)

        basic_layout.addWidget(stats_group)
        basic_layout.addStretch()

        # Tab 2: Parameters
        params_tab = QWidget()
        params_layout = QVBoxLayout(params_tab)

        # Exposure
        exposure_group = QGroupBox("Exposure")
        exposure_layout = QVBoxLayout(exposure_group)
        exposure_layout.addWidget(QLabel("Exposure Time (ms):"))
        self.exposure_spin = QDoubleSpinBox()
        self.exposure_spin.setRange(0.1, 999.0)
        self.exposure_spin.setValue(20.0)
        self.exposure_spin.setSingleStep(0.1)
        self.exposure_spin.valueChanged.connect(self._on_exposure_changed)
        exposure_layout.addWidget(self.exposure_spin)
        params_layout.addWidget(exposure_group)

        # Detection params
        det_group = QGroupBox("Detection")
        det_layout = QVBoxLayout(det_group)

        self.min_area_spin = self._add_spin_row(det_layout, "Min Area:", 1, 999999, 30000)
        params_layout.addWidget(det_group)

        # OK/NG judgment params
        okng_group = QGroupBox("OK/NG Judgment")
        okng_layout = QVBoxLayout(okng_group)

        self.len_min_spin = self._add_spin_row(okng_layout, "Length Min (px):", 1, 999999, 1800)
        self.len_max_spin = self._add_spin_row(okng_layout, "Length Max (px):", 1, 999999, 2200)
        self.wid_min_spin = self._add_spin_row(okng_layout, "Width Min (px):", 1, 999999, 20)
        self.wid_max_spin = self._add_spin_row(okng_layout, "Width Max (px):", 1, 999999, 35)
        params_layout.addWidget(okng_group)

        # Enhancement params
        enh_group = QGroupBox("Image Enhancement")
        enh_layout = QVBoxLayout(enh_group)

        self.green_shift_spin = self._add_spin_row(enh_layout, "Green Shift:", -90, 90, -28)
        self.sat_scale_spin = self._add_double_spin_row(enh_layout, "Saturation Scale:", 0.1, 5.0, 2.6, 0.1)
        self.val_scale_spin = self._add_double_spin_row(enh_layout, "Brightness Scale:", 0.1, 5.0, 1.5, 0.1)
        params_layout.addWidget(enh_group)

        params_layout.addStretch()

        tabs.addTab(basic_tab, "Controls")
        tabs.addTab(params_tab, "Parameters")
        ctrl_layout.addWidget(tabs)

        # --- Right: image display + log ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        splitter = QSplitter(Qt.Horizontal)

        self.original_label = QLabel("Original image")
        self.original_label.setAlignment(Qt.AlignCenter)
        self.original_label.setMinimumSize(400, 400)
        self.original_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.original_label.setStyleSheet("border: 1px solid gray;")

        self.result_label = QLabel("Detection result")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setMinimumSize(400, 400)
        self.result_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.result_label.setStyleSheet("border: 1px solid gray;")

        splitter.addWidget(self.original_label)
        splitter.addWidget(self.result_label)
        splitter.setSizes([600, 600])
        right_layout.addWidget(splitter, 2)

        # Log
        log_group = QGroupBox("Processing Log")
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        log_layout.addWidget(self.log_text)

        self.clear_log_btn = QPushButton("Clear Log")
        self.clear_log_btn.clicked.connect(lambda: (self.log_text.clear(), self.log_message("Log cleared")))
        log_layout.addWidget(self.clear_log_btn)
        right_layout.addWidget(log_group, 1)

        main_layout.addWidget(control_panel)
        main_layout.addWidget(right_panel)

        self._build_menus()
        self.log_message("Glue Strip Detection System started")

    # ---- Helper: create spin box rows -----------------------------------

    def _add_spin_row(self, layout, label, min_val, max_val, default):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        spin = QSpinBox()
        spin.setRange(min_val, max_val)
        spin.setValue(default)
        spin.valueChanged.connect(self._update_processing_params)
        row.addWidget(spin)
        layout.addLayout(row)
        return spin

    def _add_double_spin_row(self, layout, label, min_val, max_val, default, step):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        spin = QDoubleSpinBox()
        spin.setRange(min_val, max_val)
        spin.setValue(default)
        spin.setSingleStep(step)
        spin.valueChanged.connect(self._update_processing_params)
        row.addWidget(spin)
        layout.addLayout(row)
        return spin

    # ---- Menus ----------------------------------------------------------

    def _build_menus(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("File")
        self._add_action(file_menu, "Open", "Ctrl+O", self.open_image)
        self._add_action(file_menu, "Save Result", "Ctrl+S", self.save_result)
        self._add_action(file_menu, "Export Data", "Ctrl+E", self.export_data)
        file_menu.addSeparator()
        self._add_action(file_menu, "Quit", "Ctrl+Q", self.close)

        proc_menu = menubar.addMenu("Process")
        self._add_action(proc_menu, "Start Real-time", None, self.start_realtime_processing)
        self._add_action(proc_menu, "Stop Real-time", None, self.stop_realtime_processing)

        help_menu = menubar.addMenu("Help")
        self._add_action(help_menu, "About", None, self.show_about)

    def _add_action(self, menu, text, shortcut, slot):
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(shortcut)
        action.triggered.connect(slot)
        menu.addAction(action)

    # ---- Camera ---------------------------------------------------------

    def connect_camera(self):
        ip = self.camera_ip_edit.text().strip()
        if not ip:
            QMessageBox.warning(self, "Warning", "Please enter camera IP")
            return
        try:
            self.cam.open_camera_by_ip(ip)
            self.cam.start_grabbing()
            self.capture_btn.setEnabled(True)
            self.trigger_status_label.setText("HW Trigger - Ready")
            self.trigger_status_label.setStyleSheet("color: orange; font-weight: bold;")
            self.log_message(f"Camera connected (HW trigger): {ip}")
            self._on_exposure_changed()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Connection failed: {str(e)}")
            self.log_message(f"Connection failed: {str(e)}")
            self.trigger_status_label.setText("Disconnected")
            self.trigger_status_label.setStyleSheet("color: red; font-weight: bold;")

    def _on_exposure_changed(self):
        if not self.cam.is_open:
            return
        try:
            ms = self.exposure_spin.value()
            self.cam.set_exposure_time(ms)
            self.log_message(f"Exposure set to {ms:.1f} ms")
        except Exception as e:
            QMessageBox.warning(self, "Warning", f"Set exposure failed: {str(e)}")

    def capture_image(self):
        try:
            self.log_message("Waiting for hardware trigger...")
            QApplication.setOverrideCursor(Qt.WaitCursor)
            img = self.cam.grab()
            QApplication.restoreOverrideCursor()

            if img is None:
                self.log_message("Trigger timeout — no signal received")
                return

            self._display_original(img)
            self.process_btn.setEnabled(True)
            self.log_message(f"Captured: shape={img.shape}")

        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Error", f"Capture failed: {str(e)}")

    # ---- Real-time processing -------------------------------------------

    def start_realtime_processing(self):
        try:
            if not self.cam.is_open:
                QMessageBox.warning(self, "Warning", "Connect camera first")
                return

            self._update_processing_params()
            self.processing_thread = ProcessingThread()
            self.processing_thread.image_processed.connect(self._on_image_processed)
            self.processing_thread.log_message.connect(self.log_message)
            self.processing_thread.processing_stats.connect(self.update_statistics)
            self.processing_thread.start()

            self.realtime_timer.start(10)

            self.start_realtime_btn.setEnabled(False)
            self.stop_realtime_btn.setEnabled(True)
            self.process_btn.setEnabled(False)
            self.log_message("Real-time processing started (HW trigger)")
            self.trigger_status_label.setText("HW Trigger - LIVE")
            self.trigger_status_label.setStyleSheet("color: green; font-weight: bold;")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Start failed: {str(e)}")

    def _on_realtime_tick(self):
        try:
            img = self.cam.grab(timeout=0.001)
            if img is None or img.size == 0:
                return
            if self.processing_thread and self.processing_thread.isRunning():
                self.processing_thread.set_image(img)
        except Exception as e:
            self.log_message(f"Grab error: {e}")

    def stop_realtime_processing(self):
        try:
            self.realtime_timer.stop()
            if self.processing_thread and self.processing_thread.isRunning():
                self.processing_thread.stop()
                self.processing_thread.wait(2000)
            self.cam.stop_grabbing()

            self.start_realtime_btn.setEnabled(True)
            self.stop_realtime_btn.setEnabled(False)
            self.process_btn.setEnabled(self.original_image is not None)
            self.trigger_status_label.setText("HW Trigger - Ready")
            self.trigger_status_label.setStyleSheet("color: orange; font-weight: bold;")
            self.log_message("Real-time processing stopped")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Stop failed: {str(e)}")

    def _on_image_processed(self, original, processed, results, is_ok):
        draw_results(processed, results, is_ok)
        self._display_original(original)
        self._display_result(processed)
        self.current_results = results
        self.save_result_btn.setEnabled(True)
        self.export_data_btn.setEnabled(True)

        # Auto-save result with timestamp
        txt = 'OK' if is_ok else 'NG'
        ms = datetime.now().strftime("%H%M%S_%f")[:-3]
        cv2.imwrite(f"result_{ms}_{txt}.png", processed)

    # ---- Manual processing ----------------------------------------------

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif);;All Files (*)")
        if path:
            try:
                image = cv2.imread(path)
                if image is None:
                    raise ValueError("Cannot read image")
                self._display_original(image)
                self.process_btn.setEnabled(True)
                self.log_message(f"Opened: {path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Open failed: {str(e)}")

    def process_image(self):
        if self.original_image is None:
            QMessageBox.warning(self, "Warning", "Open or capture an image first")
            return

        try:
            t0 = time.time()
            params = self._get_current_params()

            enh = enhance_green_purple(
                self.original_image,
                green_shift=params['green_shift'],
                sat_scale=params['sat_scale'],
                val_scale=params['val_scale'],
            )
            results, mask = detect_glue_strips(
                enh,
                min_area=params['min_area'],
                min_length=params['len_min'],
                max_length=params['len_max'],
                min_width=params['wid_min'],
                max_width=params['wid_max'],
            )
            is_ok, reason = judge_ok(
                results, need_count=2,
                len_range=(params['len_min'], params['len_max']),
                wid_range=(params['wid_min'], params['wid_max']),
            )

            result_img = self.original_image.copy()
            draw_results(result_img, results, is_ok)
            self._display_result(result_img)
            self.current_results = results
            self.save_result_btn.setEnabled(True)
            self.export_data_btn.setEnabled(True)

            if is_ok:
                self.ok_count += 1
            else:
                self.ng_count += 1
            self.update_statistics(self.ok_count, self.ng_count)

            dt = time.time() - t0
            self.log_message(f"Processed: {len(results)} strips, {dt:.3f}s")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Processing failed: {str(e)}")

    # ---- Display helpers ------------------------------------------------

    def _display_original(self, image):
        try:
            assert image.dtype == np.uint8 and len(image.shape) == 3
        except AssertionError:
            self.log_message("Invalid image format")
            return
        self.original_image = image.copy()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self.original_label.setPixmap(
            QPixmap.fromImage(qt_img).scaled(
                self.original_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _display_result(self, image):
        self.processed_image = image.copy()
        h, w, ch = image.shape
        qt_img = QImage(image.data, w, h, 3 * w, QImage.Format_BGR888)
        self.result_label.setPixmap(
            QPixmap.fromImage(qt_img).scaled(
                self.result_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # ---- Parameters -----------------------------------------------------

    def _get_current_params(self):
        return {
            'min_area': self.min_area_spin.value(),
            'len_min': self.len_min_spin.value(),
            'len_max': self.len_max_spin.value(),
            'wid_min': self.wid_min_spin.value(),
            'wid_max': self.wid_max_spin.value(),
            'green_shift': self.green_shift_spin.value(),
            'sat_scale': self.sat_scale_spin.value(),
            'val_scale': self.val_scale_spin.value(),
        }

    def _update_processing_params(self):
        params = self._get_current_params()
        if self.processing_thread and self.processing_thread.isRunning():
            self.processing_thread.update_params(params)

    # ---- Statistics -----------------------------------------------------

    def update_statistics(self, ok_count, ng_count):
        self.ok_count = ok_count
        self.ng_count = ng_count
        total = ok_count + ng_count
        yield_rate = (ok_count / total * 100) if total > 0 else 0
        self.ok_label.setText(f"OK: {ok_count}")
        self.ng_label.setText(f"NG: {ng_count}")
        self.total_label.setText(f"Total: {total}")
        self.yield_label.setText(f"Yield: {yield_rate:.2f}%")

    def reset_statistics(self):
        self.ok_count = 0
        self.ng_count = 0
        self.update_statistics(0, 0)
        self.log_message("Statistics reset")

    # ---- Save / Export --------------------------------------------------

    def save_result(self):
        if self.processed_image is None:
            QMessageBox.warning(self, "Warning", "No result to save")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Result", "",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;All Files (*)")
        if path:
            cv2.imwrite(path, self.processed_image)
            self.log_message(f"Result saved: {path}")

    def export_data(self):
        if not self.current_results:
            QMessageBox.warning(self, "Warning", "No data to export")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Data", "", "CSV (*.csv);;All Files (*)")
        if path:
            with open(path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=[
                    'Index', 'Center_X', 'Center_Y', 'Length', 'Width', 'Area', 'Timestamp'])
                writer.writeheader()
                for i, r in enumerate(self.current_results, 1):
                    writer.writerow({
                        'Index': i,
                        'Center_X': f"{r['cx']:.2f}",
                        'Center_Y': f"{r['cy']:.2f}",
                        'Length': f"{r['length']:.2f}",
                        'Width': f"{r['width']:.2f}",
                        'Area': f"{r['area']:.2f}",
                        'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    })
            self.log_message(f"Data exported: {path}")

    # ---- Misc -----------------------------------------------------------

    def log_message(self, message):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}] {message}")
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum())

    def show_about(self):
        QMessageBox.about(self, "About",
                          "Glue Strip Detection System v1.0\n\n"
                          "Industrial machine vision application for\n"
                          "real-time glue strip quality inspection.\n\n"
                          "Author: AnneMoss (babyMoss00)")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.original_image is not None:
            self._display_original(self.original_image)
        if self.processed_image is not None:
            self._display_result(self.processed_image)

    def closeEvent(self, event):
        self.stop_realtime_processing()
        if hasattr(self, 'cam'):
            self.cam.close()
        super().closeEvent(event)


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = GlueDetectorApp()
    window.show()
    sys.exit(app.exec())
