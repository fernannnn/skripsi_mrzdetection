# main_raspberry.py
# Sistem MRZ untuk Raspberry Pi
# Menggunakan ONNX Runtime karena tidak butuh PyTorch
# Kamera: JETE FHD 1080P W9 (USB)

import cv2
import time
import sys
import os
import threading
import numpy as np
import psutil
import datetime
import tkinter as tk
from tkinter import filedialog
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from preprocessor  import MRZPreprocessor
from ocr_engine    import TesseractOCR
from mrz_corrector import MRZCharacterCorrector
from mrz_parser    import MRZParser

import onnxruntime as ort

# =============================================
# KONFIGURASI
# =============================================

MODEL_PATH     = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "best.onnx"
)
CONF_THRESHOLD  = 0.45
IOU_THRESHOLD   = 0.45
INPUT_SIZE      = 640
OCR_INTERVAL    = 0.5
DETECT_INTERVAL = 2
DETECT_WIDTH    = 640
CAMERA_WIDTH    = 1280
CAMERA_HEIGHT   = 720
PANEL_HEIGHT    = 260
SCREENSHOT_DIR  = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output", "screenshots"
)

WINDOW_NAME     = "MRZ Passport Reader - Raspberry Pi"
RENDER_WIDTH    = 1280
RENDER_HEIGHT   = 800
DEFAULT_WIDTH   = RENDER_WIDTH
DEFAULT_HEIGHT  = RENDER_HEIGHT

COLOR_BG       = (20,  20,  20)
COLOR_PANEL    = (35,  35,  35)
COLOR_CARD     = (50,  50,  50)
COLOR_ACCENT   = (0,   170, 255)
COLOR_SUCCESS  = (0,   210, 80)
COLOR_DANGER   = (60,  60,  220)
COLOR_WHITE    = (240, 240, 240)
COLOR_GRAY     = (150, 150, 150)
COLOR_DARKGRAY = (80,  80,  80)
COLOR_YELLOW   = (0,   200, 200)
COLOR_TAB_ACT  = (0,   140, 220)
COLOR_TAB_INACT= (55,  55,  55)

# =============================================
# KELAS YOLOV8 ONNX
# Menggantikan Ultralytics karena tidak butuh PyTorch
# =============================================

class YOLOv8ONNX:
    """
    Inferensi YOLOv8 menggunakan ONNX Runtime.
    Digunakan di Raspberry Pi karena jauh lebih ringan
    dibandingkan menginstall PyTorch penuh.
    """

    def __init__(self, model_path, input_size=640):
        print(f"Memuat model ONNX dari: {model_path}")
        self.session    = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        print("Model ONNX berhasil dimuat!")

    def preprocess(self, frame):
        img = cv2.resize(frame, (self.input_size, self.input_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        return img

    def postprocess(self, outputs, orig_h, orig_w):
        preds  = outputs[0][0].T   # shape: [8400, 5]
        scores = preds[:, 4]
        mask   = scores >= CONF_THRESHOLD
        preds  = preds[mask]

        if len(preds) == 0:
            return []

        cx, cy = preds[:, 0], preds[:, 1]
        w,  h  = preds[:, 2], preds[:, 3]
        scores = preds[:, 4]

        scale_x = orig_w / self.input_size
        scale_y = orig_h / self.input_size

        x1 = ((cx - w / 2) * scale_x).astype(int)
        y1 = ((cy - h / 2) * scale_y).astype(int)
        x2 = ((cx + w / 2) * scale_x).astype(int)
        y2 = ((cy + h / 2) * scale_y).astype(int)

        boxes   = np.column_stack([x1, y1, x2, y2])
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(), scores.tolist(),
            CONF_THRESHOLD, IOU_THRESHOLD
        )

        results = []
        if len(indices) > 0:
            for i in indices.flatten():
                results.append({
                    "box" : boxes[i],
                    "conf": float(scores[i])
                })
        return results

    def detect(self, frame):
        orig_h, orig_w = frame.shape[:2]
        inp    = self.preprocess(frame)
        outs   = self.session.run(None, {self.input_name: inp})
        return self.postprocess(outs, orig_h, orig_w)

# =============================================
# KELAS CAMERA READER (thread terpisah, kurangi delay)
# =============================================

class CameraReader:
    """Ambil frame kamera di thread terpisah agar UI tidak terblokir."""

    def __init__(self, cap):
        self.cap     = cap
        self.frame   = None
        self.lock    = threading.Lock()
        self.running = True
        self.thread  = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            if not self.cap or not self.cap.isOpened():
                time.sleep(0.05)
                continue
            for _ in range(2):
                self.cap.grab()
            ret, frame = self.cap.read()
            if ret and frame is not None:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)

# =============================================
# KELAS DETECTOR THREAD (jalankan YOLOv8 di background,
# supaya render kamera tidak pernah menunggu inferensi selesai)
# =============================================

class DetectorThread:
    """Jalankan inferensi YOLOv8 di thread terpisah.

    Loop render utama cukup 'submit' frame terbaru dan 'get_result'
    kapan pun untuk ambil hasil terakhir yang sudah selesai diproses.
    Thread ini akan selalu memproses frame TERBARU yang di-submit
    (frame lama yang belum sempat diproses akan ditimpa/dibuang),
    sehingga inferensi yang lambat tidak pernah membuat antrian
    dan tidak pernah memblokir tampilan kamera.
    """

    def __init__(self, model):
        self.model         = model
        self.lock          = threading.Lock()
        self.pending_frame = None
        self.result        = None   # (detections, inv_scale, lat_yolo_ms)
        self.new_frame     = threading.Event()
        self.busy          = False
        self.running       = True
        self.thread        = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, frame):
        """Kirim frame terbaru untuk dideteksi. Non-blocking."""
        with self.lock:
            self.pending_frame = frame
        self.new_frame.set()

    def _loop(self):
        while self.running:
            self.new_frame.wait(timeout=0.1)
            if not self.running:
                break
            with self.lock:
                frame = self.pending_frame
                self.pending_frame = None
                self.busy = True
            self.new_frame.clear()

            if frame is None:
                with self.lock:
                    self.busy = False
                continue

            detect_frame, det_scale = resize_for_detect(frame)
            inv_scale = 1.0 / det_scale
            t0 = time.perf_counter()
            detections = self.model.detect(detect_frame)
            lat_yolo = (time.perf_counter() - t0) * 1000

            with self.lock:
                self.result = (detections, inv_scale, lat_yolo)
                self.busy   = False

    def get_result(self):
        with self.lock:
            return self.result

    def is_busy(self):
        with self.lock:
            return self.busy

    def stop(self):
        self.running = False
        self.new_frame.set()
        self.thread.join(timeout=1.0)

# =============================================
# KELAS OCR WORKER (jalankan preprocessing + Tesseract
# di background, supaya render kamera tidak pernah
# menunggu OCR selesai — OCR di Raspberry Pi bisa makan
# ratusan ms - >1 detik per panggilan)
# =============================================

class OCRWorker:
    """Jalankan preprocessing + OCR (Tesseract) di thread terpisah.

    Loop render utama cukup 'submit' crop MRZ saat tersedia dan
    'get_new_result' untuk ambil hasil terbaru (sekali pakai, akan
    mengembalikan None jika belum ada hasil baru sejak terakhir
    diambil). Thread ini tidak pernah membuat tampilan kamera lag,
    karena preprocessing dan OCR sepenuhnya berjalan di background.
    """

    def __init__(self, preprocessor, ocr, corrector):
        self.preprocessor = preprocessor
        self.ocr          = ocr
        self.corrector    = corrector
        self.lock         = threading.Lock()
        self.pending_crop = None
        self.result       = None   # (raw_l1, raw_l2, corr_l1, corr_l2, corrections, lat_prep, lat_ocr)
        self.new_crop     = threading.Event()
        self.busy         = False
        self.running      = True
        self.thread       = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, crop):
        """Kirim crop MRZ terbaru untuk diproses OCR. Non-blocking."""
        with self.lock:
            self.pending_crop = crop
        self.new_crop.set()

    def _loop(self):
        while self.running:
            self.new_crop.wait(timeout=0.1)
            if not self.running:
                break
            with self.lock:
                crop = self.pending_crop
                self.pending_crop = None
                self.busy = True
            self.new_crop.clear()

            if crop is None:
                with self.lock:
                    self.busy = False
                continue

            t_prep_start = time.perf_counter()
            preprocessed = self.preprocessor.process(crop)
            lat_prep     = (time.perf_counter() - t_prep_start) * 1000

            t_ocr_start = time.perf_counter()
            lines       = self.ocr.read(preprocessed)
            lat_ocr     = (time.perf_counter() - t_ocr_start) * 1000

            payload = None
            if len(lines) >= 2:
                raw_l1, raw_l2   = sort_mrz_lines(lines[0], lines[1])
                corr_l1, corr_l2 = self.corrector.correct(raw_l1, raw_l2)
                corrections      = (
                    self.corrector.count_corrections(raw_l1, corr_l1) +
                    self.corrector.count_corrections(raw_l2, corr_l2)
                )
                payload = (raw_l1, raw_l2, corr_l1, corr_l2,
                           corrections, lat_prep, lat_ocr)
            else:
                payload = (None, None, None, None, None, lat_prep, lat_ocr)

            with self.lock:
                self.result = payload
                self.busy   = False

    def get_new_result(self):
        """Ambil hasil OCR terbaru (sekali pakai). None jika belum ada."""
        with self.lock:
            r = self.result
            self.result = None
            return r

    def is_busy(self):
        with self.lock:
            return self.busy

    def stop(self):
        self.running = False
        self.new_crop.set()
        self.thread.join(timeout=1.0)

# =============================================
# KELAS SYSTEM MONITOR
# Mengukur performa sistem secara real-time
# =============================================

# =============================================
# KELAS SYSTEM MONITOR
# Mengukur performa sistem secara real-time
# =============================================

class SystemMonitor:
    """
    Monitor performa sistem secara real-time.
    Berjalan di thread terpisah agar tidak memperlambat main loop.
    """

    def __init__(self, interval=1.0):
        self.interval      = interval
        self.cpu_percent   = 0.0
        self.ram_used_mb   = 0.0
        self.ram_total_mb  = 0.0
        self.ram_percent   = 0.0
        self._running      = False
        self._thread       = None
        self._process      = psutil.Process()

        # Riwayat untuk grafik mini (simpan 30 data terakhir)
        self.cpu_history   = [0.0] * 30
        self.ram_history   = [0.0] * 30

        # Latensi komponen (diisi dari main loop)
        self.lat_yolo      = 0.0   # ms
        self.lat_prep      = 0.0   # ms
        self.lat_ocr       = 0.0   # ms
        self.lat_total     = 0.0   # ms
        self.fps           = 0.0

        # Akumulator untuk rata-rata
        self._lat_yolo_list  = []
        self._lat_prep_list  = []
        self._lat_ocr_list   = []
        self._frame_times    = []
        self._last_frame_t   = time.time()

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    # --- METHOD YANG MEMPERBAIKI ERROR (Fungsi Loop Utama Thread Monitor) ---
    def _run(self):
        while self._running:
            try:
                # Mengambil metrik CPU global
                self.cpu_percent = psutil.cpu_percent(interval=None)
                
                # Mengambil metrik RAM global
                mem = psutil.virtual_memory()
                self.ram_total_mb = mem.total / (1024 * 1024)
                self.ram_used_mb  = mem.used / (1024 * 1024)
                self.ram_percent  = mem.percent

                # Update riwayat untuk grafik mini di UI
                self.cpu_history.append(self.cpu_percent)
                self.ram_history.append(self.ram_percent)

                # Batasi riwayat maksimal 30 data terakhir
                if len(self.cpu_history) > 30:
                    self.cpu_history.pop(0)
                if len(self.ram_history) > 30:
                    self.ram_history.pop(0)

            except Exception as e:
                print(f"[Monitor Error]: {e}")
                
            time.sleep(self.interval)
    # ------------------------------------------------------------------------

    def update_latency(self, lat_yolo, lat_prep, lat_ocr):
        """Dipanggil dari main loop setelah satu siklus selesai."""
        self.lat_yolo  = lat_yolo
        self.lat_prep  = lat_prep
        self.lat_ocr   = lat_ocr
        self.lat_total = lat_yolo + lat_prep + lat_ocr

        # Simpan untuk rata-rata
        self._lat_yolo_list.append(lat_yolo)
        self._lat_prep_list.append(lat_prep)
        self._lat_ocr_list.append(lat_ocr)

        # Batasi panjang list
        for lst in [self._lat_yolo_list, self._lat_prep_list, self._lat_ocr_list]:
            if len(lst) > 50:
                lst.pop(0)

    def update_fps(self):
        """Dipanggil setiap frame untuk hitung FPS."""
        now = time.time()
        self._frame_times.append(now - self._last_frame_t)
        self._last_frame_t = now
        if len(self._frame_times) > 30:
            self._frame_times.pop(0)
        if self._frame_times:
            self.fps = 1.0 / (sum(self._frame_times) / len(self._frame_times))

    def get_avg_latency(self):
        yolo = sum(self._lat_yolo_list) / len(self._lat_yolo_list) \
               if self._lat_yolo_list else 0.0
        prep = sum(self._lat_prep_list) / len(self._lat_prep_list) \
               if self._lat_prep_list else 0.0
        ocr  = sum(self._lat_ocr_list)  / len(self._lat_ocr_list)  \
               if self._lat_ocr_list  else 0.0
        return yolo, prep, ocr

# =============================================
# FUNGSI HELPER UI
# =============================================

def put_text(img, text, x, y, font_scale, color, thickness=1):
    cv2.putText(img, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)

def put_text_centered(img, text, cx, y, font_scale, color, thickness=1):
    (tw, _), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    put_text(img, text, cx - tw // 2, y, font_scale, color, thickness)

def draw_rounded_rect(img, pt1, pt2, color, radius=8, thickness=-1):
    x1, y1 = pt1
    x2, y2 = pt2
    r = radius
    if thickness == -1:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx_e, cy_e, angle in [
            (x1 + r, y1 + r, 180),
            (x2 - r, y1 + r, 270),
            (x1 + r, y2 - r, 90),
            (x2 - r, y2 - r, 0)
        ]:
            cv2.ellipse(img, (cx_e, cy_e), (r, r),
                        angle, 0, 90, color, -1)

def crop_mrz(frame, box, pad_x=5, pad_y=5):
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1c = max(0, x1 - pad_x)
    y1c = max(0, y1 - pad_y)
    x2c = min(W, x2 + pad_x)
    y2c = min(H, y2 + pad_y)
    crop = frame[y1c:y2c, x1c:x2c]
    return crop if crop.size > 0 else None


def resize_for_detect(frame, target_w=DETECT_WIDTH):
    """Turunkan resolusi frame untuk inferensi YOLO di Pi."""
    h, w = frame.shape[:2]
    if w <= target_w:
        return frame, 1.0
    scale = target_w / w
    new_h = max(1, int(h * scale))
    small = cv2.resize(
        frame, (target_w, new_h), interpolation=cv2.INTER_LINEAR
    )
    return small, scale


def scale_detection_box(box, inv_scale):
    """Kembalikan koordinat bbox ke resolusi frame asli."""
    x1, y1, x2, y2 = box
    s = inv_scale
    return [
        int(x1 * s), int(y1 * s),
        int(x2 * s), int(y2 * s),
    ]


def get_window_size(window_name, fallback_w, fallback_h):
    """
    Ambil ukuran window OpenCV dengan fallback aman.
    cv2.getWindowImageRect() sering tidak akurat di Raspberry Pi OS.
    """
    try:
        _, _, w, h = cv2.getWindowImageRect(window_name)
        if w > 100 and h > 100:
            aspect = w / h
            if 1.0 <= aspect <= 2.5:
                return w, h
    except Exception:
        pass
    return fallback_w, fallback_h


def sort_mrz_lines(line_a, line_b):
    """
    Pastikan urutan baris MRZ benar:
    - L1 = baris nama, dimulai dengan P/I/A/C (tipe dokumen)
    - L2 = baris data, dimulai dengan nomor dokumen (alfanumerik)
    Jika OCR mengembalikan terbalik, tukar otomatis.
    """
    def score_as_line1(s):
        score = 0
        if len(s) < 2:
            return score
        if s[0] in ('P', 'I', 'A', 'C'):
            score += 4
        if not s[1].isdigit():
            score += 2
        if '<<' in s:
            score += 3
        if len(s) > 9 and not s[9].isdigit():
            score += 2
        return score

    score_a = score_as_line1(line_a)
    score_b = score_as_line1(line_b)

    if score_a >= score_b:
        return line_a, line_b
    else:
        print(">>> URUTAN BARIS TERTUKAR - auto-swap L1/L2")
        return line_b, line_a

# =============================================
# RENDER TAB SCANNER
# =============================================

def draw_scanner_tab(canvas, camera_frame, detection,
                     result, corrections, mode, source_name=""):
    H, W = canvas.shape[:2]

    canvas[:] = COLOR_BG

    # Area kamera
    cam_h = H - PANEL_HEIGHT
    cam_w = W

    if camera_frame is not None:
        cf_h, cf_w = camera_frame.shape[:2]
        scale      = min(cam_w / cf_w, cam_h / cf_h)
        new_w      = max(1, int(cf_w * scale))
        new_h      = max(1, int(cf_h * scale))
        resized    = cv2.resize(
            camera_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR
        )
        x_off      = (cam_w - new_w) // 2
        y_off      = (cam_h - new_h) // 2
        canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized

        if detection is not None:
            x1, y1, x2, y2 = detection["box"]
            bx1 = int(x1 * scale) + x_off
            by1 = int(y1 * scale) + y_off
            bx2 = int(x2 * scale) + x_off
            by2 = int(y2 * scale) + y_off
            color = COLOR_SUCCESS if (result and result["valid"]) \
                    else COLOR_ACCENT
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 2)
            label = f"MRZ {detection['conf']:.0%}"
            draw_rounded_rect(canvas,
                              (bx1, by1 - 24),
                              (bx1 + 85, by1),
                              color, radius=4)
            put_text(canvas, label, bx1 + 4, by1 - 7, 0.45, (0, 0, 0), 1)
    else:
        put_text_centered(
            canvas,
            "Kamera tidak tersedia. Tekan F untuk buka gambar.",
            W // 2, cam_h // 2, 0.7, COLOR_GRAY, 1
        )

    # Panel bawah
    panel_y = cam_h
    cv2.rectangle(canvas, (0, panel_y), (W, H), COLOR_PANEL, -1)
    cv2.line(canvas, (0, panel_y), (W, panel_y), COLOR_ACCENT, 1)

    pb_x1  = 20
    pb_x2  = W - 20
    pb_y   = panel_y + 10
    pb_h   = 10

    draw_rounded_rect(canvas, (pb_x1, pb_y), (pb_x2, pb_y + pb_h),
                      COLOR_DARKGRAY, radius=4)

    if result and result["valid"]:
        draw_rounded_rect(canvas, (pb_x1, pb_y), (pb_x2, pb_y + pb_h),
                          COLOR_SUCCESS, radius=4)
        bar_text = "ANALISIS SELESAI — STRUKTUR L1 & CHECKSUM L2 VALID"
    elif result:
        draw_rounded_rect(canvas, (pb_x1, pb_y), (int(W * 0.5), pb_y + pb_h),
                          COLOR_DANGER, radius=4)
        err_msg = result["errors"][0] if result.get("errors") else "Kesalahan data"
        bar_text = f"MRZ TERDETEKSI — TIDAK VALID: {err_msg}"
    else:
        bar_text = "Mencari Area Paspor..."

    put_text(canvas, bar_text, pb_x1, panel_y + 38, 0.45, COLOR_WHITE, 1)

    mode_text = "KAMERA" if mode == "camera" else f"GAMBAR: {source_name}"
    put_text(canvas, f"Sumber: {mode_text}",
             W - 350, panel_y + 38, 0.45, COLOR_YELLOW, 1)

    info_y = panel_y + 60
    cv2.line(canvas, (20, info_y - 8), (W - 20, info_y - 8),
             COLOR_DARKGRAY, 1)

    if result:
        raw_l1 = result.get("ocr_line1", "")
        raw_l2 = result.get("ocr_line2", "")
        put_text(canvas, "MRZ L1:", 20, info_y + 10, 0.42, COLOR_GRAY, 1)
        put_text(canvas, raw_l1[:44], 90, info_y + 10, 0.42, COLOR_YELLOW, 1)
        put_text(canvas, "MRZ L2:", 20, info_y + 30, 0.42, COLOR_GRAY, 1)
        put_text(canvas, raw_l2[:44], 90, info_y + 30, 0.42, COLOR_YELLOW, 1)

        b1_ok = (
            result["valid_doc_type"] and
            result["valid_country"] and
            result["valid_name_chars"]
        )
        b1_col = COLOR_SUCCESS if b1_ok else COLOR_DANGER
        put_text(canvas, f"Struktur L1: {'OK' if b1_ok else 'ERR'}",
                 W - 460, info_y + 10, 0.42, b1_col, 1)

        passed = result["checksum_passed"]
        cs_col = COLOR_SUCCESS if passed == 5 else COLOR_DANGER
        put_text(canvas, f"Checksum L2: {passed}/5",
                 W - 460, info_y + 30, 0.42, cs_col, 1)

        put_text(canvas, f"Koreksi: {corrections} karakter",
                 20, info_y + 52, 0.42, COLOR_GRAY, 1)
    else:
        msg = ("Belum ada data MRZ. Arahkan kamera ke area MRZ paspor."
               if not detection else
               "Tahan paspor dengan stabil...")
        put_text(canvas, msg, 20, info_y + 20, 0.5, COLOR_GRAY, 1)

    # Panduan tombol
    btn_y  = H - 12
    guides = [
        ("Q", "Keluar"), ("F", "Buka Gambar"),
        ("C", "Kamera"), ("R", "Reset"),
        ("S", "Screenshot"), ("TAB", "Lihat Hasil"),
        ("M", "Metrik"),
    ]
    bx = 20
    for key, label in guides:
        kw = max(30, len(key) * 10 + 10)
        draw_rounded_rect(canvas, (bx, btn_y - 18),
                          (bx + kw, btn_y + 2), COLOR_DARKGRAY, radius=3)
        put_text_centered(canvas, key, bx + kw // 2,
                          btn_y - 4, 0.38, COLOR_WHITE, 1)
        put_text(canvas, label, bx + kw + 4, btn_y - 4, 0.38, COLOR_GRAY, 1)
        bx += kw + len(label) * 8 + 20

    return canvas

# =============================================
# RENDER TAB HASIL
# =============================================

def draw_result_tab(canvas, result):
    H, W = canvas.shape[:2]
    canvas[:] = COLOR_BG

    if result is None:
        put_text_centered(
            canvas, "Belum ada data. Kembali ke tab Scanner.",
            W // 2, H // 2, 0.8, COLOR_GRAY, 1
        )
        put_text_centered(
            canvas, "Tekan TAB untuk kembali",
            W // 2, H // 2 + 40, 0.55, COLOR_DARKGRAY, 1
        )
        return canvas

    is_valid   = result.get("valid", False)
    status_col = COLOR_SUCCESS if is_valid else COLOR_DANGER
    status_txt = "VALID" if is_valid else "INVALID"

    # Header
    header_h = 70
    cv2.rectangle(canvas, (0, 0), (W, header_h), COLOR_PANEL, -1)
    cv2.line(canvas, (0, header_h), (W, header_h), status_col, 2)

    badge_w = 120
    draw_rounded_rect(canvas, (20, 12), (20 + badge_w, 55),
                      status_col, radius=6)
    put_text_centered(canvas, status_txt, 20 + badge_w // 2, 40,
                      0.8, (0, 0, 0), 2)

    put_text(canvas, "INFORMASI PASPOR", 160, 32, 0.9, COLOR_WHITE, 2)
    put_text(canvas, "Verifikasi struktural Baris 1 & checksum Baris 2 (ICAO 9303)",
             160, 55, 0.45, COLOR_GRAY, 1)

    b1_ok = (
        result.get("valid_doc_type", False) and
        result.get("valid_country", False) and
        result.get("valid_name_chars", False)
    )
    passed   = result.get("checksum_passed", 0)
    b1_color = COLOR_SUCCESS if b1_ok else COLOR_DANGER
    cs_color = COLOR_SUCCESS if passed == 5 else COLOR_DANGER
    put_text(canvas, f"Struktur L1: {'OK' if b1_ok else 'GAGAL'}",
             W - 220, 32, 0.55, b1_color, 1)
    put_text(canvas, f"Checksum L2: {passed}/5",
             W - 220, 55, 0.55, cs_color, 1)

    # Konten dua kolom
    content_y = header_h + 15
    col1_x    = 20
    col2_x    = W // 2 + 10
    col_w     = W // 2 - 30

    def draw_card(x, y, w, h, title, value, ok=None, digit=None):
        draw_rounded_rect(canvas, (x, y), (x + w, y + h),
                          COLOR_CARD, radius=8)
        put_text(canvas, title, x + 12, y + 22, 0.4, COLOR_GRAY, 1)
        cv2.line(canvas, (x + 12, y + 28), (x + w - 12, y + 28),
                 COLOR_DARKGRAY, 1)
        put_text(canvas, str(value)[:30], x + 12, y + 55,
                 0.7, COLOR_WHITE, 2)
        if ok is not None:
            ok_col = COLOR_SUCCESS if ok else COLOR_DANGER
            ok_txt = f"[{digit}] OK" if ok else f"[{digit}] GAGAL"
            put_text(canvas, ok_txt, x + w - 100, y + 55,
                     0.4, ok_col, 1)

    # Kolom kiri
    surname   = result.get("surname", "-")
    given     = result.get("given_name", "-")
    full_name = f"{surname}, {given}"
    cy = content_y
    draw_rounded_rect(canvas, (col1_x, cy),
                      (col1_x + col_w, cy + 90), COLOR_CARD, radius=8)
    put_text(canvas, "NAMA LENGKAP",
             col1_x + 12, cy + 22, 0.4, COLOR_GRAY, 1)
    cv2.line(canvas, (col1_x + 12, cy + 28),
             (col1_x + col_w - 12, cy + 28), COLOR_DARKGRAY, 1)
    if len(full_name) > 28:
        put_text(canvas, surname, col1_x + 12, cy + 52,
                 0.65, COLOR_WHITE, 1)
        put_text(canvas, given, col1_x + 12, cy + 76,
                 0.55, COLOR_ACCENT, 1)
    else:
        put_text(canvas, full_name, col1_x + 12, cy + 60,
                 0.7, COLOR_WHITE, 2)

    cy += 100
    draw_card(col1_x, cy, col_w, 70, "NOMOR DOKUMEN",
              result.get("doc_number", "-"),
              result.get("checksum_doc", False),
              result.get("digit_doc", "?"))

    cy += 80
    draw_card(col1_x, cy, col_w, 70, "TANGGAL LAHIR",
              result.get("birth_date", "-"),
              result.get("checksum_birth", False),
              result.get("digit_birth", "?"))

    cy += 80
    draw_card(col1_x, cy, col_w, 70, "BERLAKU HINGGA",
              result.get("expiry_date", "-"),
              result.get("checksum_expiry", False),
              result.get("digit_expiry", "?"))

    # Kolom kanan
    cy = content_y
    draw_rounded_rect(canvas, (col2_x, cy),
                      (col2_x + col_w, cy + 90), COLOR_CARD, radius=8)
    put_text(canvas, "KEWARGANEGARAAN & JENIS KELAMIN",
             col2_x + 12, cy + 22, 0.4, COLOR_GRAY, 1)
    cv2.line(canvas, (col2_x + 12, cy + 28),
             (col2_x + col_w - 12, cy + 28), COLOR_DARKGRAY, 1)
    put_text(canvas, result.get("nationality", "-"),
             col2_x + 12, cy + 55, 1.0, COLOR_ACCENT, 2)
    sex_map = {"M": "LAKI-LAKI", "F": "PEREMPUAN", "<": "TIDAK DIKETAHUI"}
    put_text(canvas, sex_map.get(result.get("sex", "<"), "-"),
             col2_x + 12, cy + 78, 0.5, COLOR_WHITE, 1)

    cy += 100
    draw_rounded_rect(canvas, (col2_x, cy),
                      (col2_x + col_w, cy + 95), COLOR_CARD, radius=8)
    put_text(canvas, "VERIFIKASI STRUKTURAL BARIS 1",
             col2_x + 12, cy + 22, 0.4, COLOR_GRAY, 1)
    cv2.line(canvas, (col2_x + 12, cy + 28),
             (col2_x + col_w - 12, cy + 28), COLOR_DARKGRAY, 1)

    doc_type    = result.get("doc_type", "") or "-"
    issuing_cty = result.get("issuing_country", "") or "-"
    name_ok     = result.get("valid_name_chars", False)

    l1_items = [
        ("Tipe Dokumen (P/Paspor)", result.get("valid_doc_type", False), doc_type),
        ("Kode Negara (ICAO)",      result.get("valid_country", False),  issuing_cty),
        ("Karakter Area Nama",      name_ok,
         "Valid A-Z" if name_ok else "Karakter ilegal"),
    ]
    for i, (label, ok, val) in enumerate(l1_items):
        row_y = cy + 46 + i * 16
        v_col = COLOR_SUCCESS if ok else COLOR_DANGER
        cv2.circle(canvas, (col2_x + 20, row_y - 4), 4, v_col, -1)
        put_text(canvas, f"{label}: {val}",
                 col2_x + 32, row_y, 0.38, COLOR_WHITE, 1)
        put_text(canvas, "OK" if ok else "GAGAL",
                 col2_x + col_w - 55, row_y, 0.38, v_col, 1)

    cy += 105
    draw_rounded_rect(canvas, (col2_x, cy),
                      (col2_x + col_w, cy + 115), COLOR_CARD, radius=8)
    put_text(canvas, "DETAIL CHECKSUM BARIS 2",
             col2_x + 12, cy + 22, 0.4, COLOR_GRAY, 1)
    cv2.line(canvas, (col2_x + 12, cy + 28),
             (col2_x + col_w - 12, cy + 28), COLOR_DARKGRAY, 1)

    cs_detail = [
        ("Nomor Dokumen",  result.get("checksum_doc",       False), result.get("digit_doc",       "?")),
        ("Tanggal Lahir",  result.get("checksum_birth",     False), result.get("digit_birth",     "?")),
        ("Tgl Kadaluarsa", result.get("checksum_expiry",    False), result.get("digit_expiry",    "?")),
        ("Data Opsional",  result.get("checksum_optional",  False), result.get("digit_optional",  "?")),
        ("Komposit",       result.get("checksum_composite", False), result.get("digit_composite", "?")),
    ]
    for i, (lbl, ok, digit) in enumerate(cs_detail):
        row_y  = cy + 44 + i * 15
        cx_dot = col2_x + 22
        col_cs = COLOR_SUCCESS if ok else COLOR_DANGER
        cv2.circle(canvas, (cx_dot, row_y - 4), 4, col_cs, -1)
        put_text(canvas, lbl, col2_x + 34, row_y, 0.38, COLOR_WHITE, 1)
        status = "OK" if ok else "GAGAL"
        put_text(canvas, f"[{digit}] {status}",
                 col2_x + col_w - 90, row_y, 0.38, col_cs, 1)

    # MRZ mentah
    cy += 125
    if cy + 65 < H - 50:
        draw_rounded_rect(canvas, (col2_x, cy),
                          (col2_x + col_w, cy + 80), COLOR_CARD, radius=8)
        put_text(canvas, "DATA MRZ MENTAH",
                 col2_x + 12, cy + 22, 0.4, COLOR_GRAY, 1)
        cv2.line(canvas, (col2_x + 12, cy + 28),
                 (col2_x + col_w - 12, cy + 28), COLOR_DARKGRAY, 1)
        raw_l1 = result.get("raw_line1", "")
        raw_l2 = result.get("raw_line2", "")
        fs = min(0.38, (col_w - 24) / (max(len(raw_l1), 1) * 9.5))
        put_text(canvas, raw_l1[:44], col2_x + 12, cy + 50, fs, COLOR_YELLOW, 1)
        put_text(canvas, raw_l2[:44], col2_x + 12, cy + 68, fs, COLOR_YELLOW, 1)

    # Footer
    footer_y = H - 35
    cv2.line(canvas, (0, footer_y - 8), (W, footer_y - 8),
             COLOR_DARKGRAY, 1)
    put_text_centered(
        canvas,
        "Tekan TAB untuk kembali ke Scanner   |   S = Screenshot",
        W // 2, footer_y + 10, 0.42, COLOR_GRAY, 1
    )
    return canvas

# =============================================
# TAB 3 — METRIK PENGUJIAN
# =============================================

def draw_mini_graph(canvas, data, x, y, w, h, color, max_val=100.0):
    """Gambar grafik mini dari data historis."""
    if not data or max_val <= 0:
        return
    cv2.rectangle(canvas, (x, y), (x + w, y + h), COLOR_DARKGRAY, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), COLOR_CARD, 1)
    n = len(data)
    if n < 2:
        return
    step = w / (n - 1)
    pts  = []
    for i, val in enumerate(data):
        px = int(x + i * step)
        py = int(y + h - (val / max_val) * h)
        py = max(y, min(y + h, py))
        pts.append((px, py))
    for i in range(len(pts) - 1):
        cv2.line(canvas, pts[i], pts[i+1], color, 1)


def draw_metric_tab(canvas, monitor, result, corrections,
                    detection_conf, platform_name="Raspberry Pi"):
    H, W = canvas.shape[:2]
    canvas[:] = COLOR_BG

    # ---- Header ----
    header_h = 55
    cv2.rectangle(canvas, (0, 0), (W, header_h), COLOR_PANEL, -1)
    cv2.line(canvas, (0, header_h), (W, header_h), COLOR_ACCENT, 2)

    put_text(canvas, "METRIK PENGUJIAN SISTEM", 16, 28,
             0.8, COLOR_WHITE, 2)
    put_text(canvas, f"Platform: {platform_name}",
             16, 48, 0.4, COLOR_GRAY, 1)

    ts = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    put_text(canvas, ts, W - 220, 28, 0.42, COLOR_GRAY, 1)

    # ---- Layout: 3 kolom ----
    cy       = header_h + 12
    col_w    = (W - 48) // 3
    col1_x   = 16
    col2_x   = col1_x + col_w + 8
    col3_x   = col2_x + col_w + 8

    CARD_H   = 110
    CARD_GAP = 10

    def draw_metric_card(x, y, w, h, title, value_str,
                         sub_str="", val_color=None, graph_data=None,
                         graph_max=100.0, graph_color=None):
        draw_rounded_rect(canvas, (x, y), (x + w, y + h),
                          COLOR_CARD, radius=8)
        put_text(canvas, title, x + 10, y + 18, 0.38, COLOR_GRAY, 1)
        cv2.line(canvas, (x + 10, y + 24), (x + w - 10, y + 24),
                 COLOR_DARKGRAY, 1)
        vc = val_color if val_color else COLOR_WHITE
        put_text(canvas, value_str, x + 10, y + 52, 0.75, vc, 2)
        if sub_str:
            put_text(canvas, sub_str, x + 10, y + 72, 0.38, COLOR_GRAY, 1)
        if graph_data and graph_color:
            draw_mini_graph(canvas, graph_data,
                            x + 10, y + 78, w - 20, 24,
                            graph_color, max_val=graph_max)

    # ======================
    # KOLOM 1 — Performa CPU
    # ======================
    cpu_col = COLOR_SUCCESS if monitor.cpu_percent < 70 \
              else (COLOR_YELLOW if monitor.cpu_percent < 90 else COLOR_DANGER)

    draw_metric_card(
        col1_x, cy, col_w, CARD_H,
        "CPU USAGE",
        f"{monitor.cpu_percent:.1f}%",
        f"Real-time CPU utilization",
        val_color=cpu_col,
        graph_data=monitor.cpu_history,
        graph_max=100.0,
        graph_color=cpu_col
    )

    cy2 = cy + CARD_H + CARD_GAP
    ram_col = COLOR_SUCCESS if monitor.ram_percent < 60 \
              else (COLOR_YELLOW if monitor.ram_percent < 80 else COLOR_DANGER)

    draw_metric_card(
        col1_x, cy2, col_w, CARD_H,
        "RAM USAGE",
        f"{monitor.ram_used_mb:.0f} MB",
        f"{monitor.ram_percent:.1f}% dari {monitor.ram_total_mb:.0f} MB",
        val_color=ram_col,
        graph_data=monitor.ram_history,
        graph_max=100.0,
        graph_color=ram_col
    )

    cy3 = cy2 + CARD_H + CARD_GAP
    fps_col = COLOR_SUCCESS if monitor.fps >= 20 \
              else (COLOR_YELLOW if monitor.fps >= 10 else COLOR_DANGER)

    draw_metric_card(
        col1_x, cy3, col_w, CARD_H,
        "FPS (FRAME RATE)",
        f"{monitor.fps:.1f} fps",
        "Frame kamera per detik",
        val_color=fps_col
    )

    # ======================
    # KOLOM 2 — Latensi
    # ======================
    cy_c2 = cy
    avg_yolo, avg_prep, avg_ocr = monitor.get_avg_latency()

    draw_metric_card(
        col2_x, cy_c2, col_w, CARD_H,
        "LATENSI YOLOV8 (CURRENT / AVG)",
        f"{monitor.lat_yolo:.0f} ms",
        f"Avg {avg_yolo:.0f} ms  |  Inferensi deteksi MRZ",
        val_color=COLOR_ACCENT
    )

    cy_c2 += CARD_H + CARD_GAP
    draw_metric_card(
        col2_x, cy_c2, col_w, CARD_H,
        "LATENSI PREPROCESSING (CURRENT / AVG)",
        f"{monitor.lat_prep:.1f} ms",
        f"Avg {avg_prep:.1f} ms  |  Grayscale, CLAHE, Otsu",
        val_color=COLOR_ACCENT
    )

    cy_c2 += CARD_H + CARD_GAP
    draw_metric_card(
        col2_x, cy_c2, col_w, CARD_H,
        "LATENSI TESSERACT OCR (CURRENT / AVG)",
        f"{monitor.lat_ocr:.0f} ms",
        f"Avg {avg_ocr:.0f} ms  |  Baca karakter MRZ",
        val_color=COLOR_ACCENT
    )

    cy_c2 += CARD_H + CARD_GAP
    total_color = COLOR_SUCCESS if monitor.lat_total < 500 \
                  else (COLOR_YELLOW if monitor.lat_total < 1000 else COLOR_DANGER)

    draw_metric_card(
        col2_x, cy_c2, col_w, CARD_H,
        "LATENSI TOTAL PER FRAME",
        f"{monitor.lat_total:.0f} ms",
        f"Siklus pemrosesan langsung tanpa delay",
        val_color=total_color
    )

    # ======================
    # KOLOM 3 — Akurasi & Deteksi
    # ======================
    cy_c3 = cy

    det_col = COLOR_SUCCESS if detection_conf >= 0.8 \
              else (COLOR_YELLOW if detection_conf >= 0.5 else COLOR_DANGER)
    draw_metric_card(
        col3_x, cy_c3, col_w, CARD_H,
        "CONFIDENCE DETEKSI YOLOV8",
        f"{detection_conf:.1%}",
        "Saat paspor valid terdeteksi (untuk laporan)",
        val_color=det_col
    )

    cy_c3 += CARD_H + CARD_GAP
    corr_col = COLOR_SUCCESS if corrections == 0 \
               else (COLOR_YELLOW if corrections <= 3 else COLOR_DANGER)
    draw_metric_card(
        col3_x, cy_c3, col_w, CARD_H,
        "KOREKSI KARAKTER (MRZ CORRECTOR)",
        f"{corrections} karakter",
        "Jumlah koreksi ICAO pada pembacaan ini",
        val_color=corr_col
    )

    cy_c3 += CARD_H + CARD_GAP
    if result:
        b1_ok = (
            result.get('valid_doc_type', False) and
            result.get('valid_country', False) and
            result.get('valid_name_chars', False)
        )
        passed = result.get("checksum_passed", 0)
        l1_str = "Struktur L1 OK" if b1_ok else "Struktur L1 GAGAL"
        cs_str = f"{passed}/5 checksum"
        cs_sub = (
            f"VALID — {l1_str}" if result.get("valid")
            else f"INVALID — {l1_str}, {cs_str}"
        )
        cs_col = COLOR_SUCCESS if result.get("valid") else COLOR_DANGER
    else:
        cs_col = COLOR_GRAY
        cs_str = "—"
        cs_sub = "Belum ada hasil"

    draw_metric_card(
        col3_x, cy_c3, col_w, CARD_H,
        "VALIDASI INTEGRITAS MRZ",
        cs_str,
        cs_sub,
        val_color=cs_col
    )

    # ---- Footer ----
    footer_y = H - 40
    cv2.line(canvas, (0, footer_y - 8), (W, footer_y - 8),
             COLOR_DARKGRAY, 1)

    put_text_centered(canvas, "MODE PEMROSESAN INSTANT (SINGLE FRAME REAL-TIME)", W // 2, footer_y + 13,
                      0.40, COLOR_WHITE, 1)

    return canvas

# =============================================
# FUNGSI FIT TO WINDOW
# =============================================

def fit_to_window(frame, win_w, win_h):
    h, w = frame.shape[:2]
    if w == 0 or h == 0:
        return frame
    scale   = min(win_w / w, win_h / h)
    new_w   = int(w * scale)
    new_h   = int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h),
                         interpolation=cv2.INTER_LINEAR)
    canvas  = cv2.copyMakeBorder(
        resized,
        top        = (win_h - new_h) // 2,
        bottom     = (win_h - new_h + 1) // 2,
        left       = (win_w - new_w) // 2,
        right      = (win_w - new_w + 1) // 2,
        borderType = cv2.BORDER_CONSTANT,
        value      = (0, 0, 0)
    )
    return canvas

# =============================================
# FUNGSI BUKA FILE DIALOG
# =============================================

def open_file_dialog():
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        file_path = filedialog.askopenfilename(
            title="Pilih Gambar Paspor",
            filetypes=[
                ("Semua format gambar", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("JPEG", "*.jpg *.jpeg"),
                ("PNG",  "*.png"),
                ("Semua file", "*.*"),
            ]
        )
        root.destroy()
        return file_path if file_path else None
    except Exception as e:
        print(f"File dialog error: {e}")
        return None

# =============================================
# PROSES GAMBAR FILE (MODE FILE)
# =============================================

def process_image_file(image_path, model, preprocessor,
                       ocr, corrector, parser):
    frame = cv2.imread(image_path)
    if frame is None:
        return None, None, 0.0, None, 0, 0.0

    h, w = frame.shape[:2]
    max_w, max_h = RENDER_WIDTH, RENDER_HEIGHT - PANEL_HEIGHT
    if w > max_w or h > max_h:
        scale = min(max_w / w, max_h / h)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)

    detections = model.detect(frame)
    best, best_conf = None, 0.0
    for d in detections:
        if d["conf"] > best_conf:
            best_conf = d["conf"]
            best = d

    result, corrections, avg_conf = None, 0, 0.0

    if best is not None:
        crop = crop_mrz(frame, best["box"])
        if crop is not None:
            buf1, buf2 = [], []
            for _ in range(10):
                preprocessed = preprocessor.process(crop)
                lines = ocr.read(preprocessed)
                if len(lines) >= 2:
                    l1, l2 = sort_mrz_lines(lines[0], lines[1])
                    buf1.append(l1[:44].ljust(44, "<"))
                    buf2.append(l2[:44].ljust(44, "<"))

            if buf1 and buf2:
                voted_l1 = "".join(
                    Counter(line[i] for line in buf1
                            if i < len(line)).most_common(1)[0][0]
                    for i in range(44)
                )
                voted_l2 = "".join(
                    Counter(line[i] for line in buf2
                            if i < len(line)).most_common(1)[0][0]
                    for i in range(44)
                )

                conf_sum = 0.0
                for buf in [buf1, buf2]:
                    for pos in range(44):
                        chars = [line[pos] for line in buf
                                 if pos < len(line)]
                        if chars:
                            top       = Counter(chars).most_common(1)[0][1]
                            conf_sum += top / len(chars)
                avg_conf = conf_sum / (44 * 2)

                corr_l1, corr_l2 = corrector.correct(voted_l1, voted_l2)
                corrections = (
                    corrector.count_corrections(voted_l1, corr_l1) +
                    corrector.count_corrections(voted_l2, corr_l2)
                )
                result = parser.parse(
                    corr_l1, corr_l2,
                    line1_raw=voted_l1,
                    line2_raw=voted_l2
                )

                print(f"\n--- Hasil Gambar: {os.path.basename(image_path)} ---")
                print(f"OCR L1   : {voted_l1}")
                print(f"OCR L2   : {voted_l2}")
                print(f"Koreksi  : {corrections} karakter")
                print(f"Status   : {'VALID' if result['valid'] else 'INVALID'}")
                print(f"Checksum : {result['checksum_passed']}/5")
                print("-" * 55)

    return frame, best, best_conf, result, corrections, avg_conf

# =============================================
# MAIN LOOP
# =============================================

def main():
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    print("Memuat sistem MRZ untuk Raspberry Pi...")
    model        = YOLOv8ONNX(MODEL_PATH, INPUT_SIZE)
    detector     = DetectorThread(model)
    preprocessor = MRZPreprocessor(target_height=100)
    ocr          = TesseractOCR()
    corrector    = MRZCharacterCorrector()
    parser       = MRZParser()
    ocr_worker   = OCRWorker(preprocessor, ocr, corrector)
    monitor = SystemMonitor(interval=1.0)
    monitor.start()
    platform_name = "Raspberry Pi"
    print("Sistem siap!\n")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, RENDER_WIDTH, RENDER_HEIGHT)
    cv2.setWindowProperty(
        WINDOW_NAME, cv2.WND_PROP_ASPECT_RATIO, cv2.WINDOW_KEEPRATIO
    )

    print("=== SISTEM BERJALAN ===")
    print("TAB : ganti tab Scanner/Hasil")
    print("Q   : keluar")
    print("S   : screenshot")
    print("R   : reset voting")
    print("F   : buka gambar")
    print("C   : kembali ke kamera")
    print("M   : buka metrik pengujian")
    print("ESC : keluar (sama seperti Q)")
    print("======================\n")

    active_tab     = "scanner"
    mode           = "camera"
    source_name    = ""

    result         = None
    corrections    = 0
    avg_conf       = 0.0
    last_ocr_time  = 0
    prev_had_box   = False
    best_det       = None
    best_conf      = 0.0
    current_frame  = None

    # Inisialisasi awal latensi komponen
    lat_yolo       = 0.0
    lat_prep       = 0.0
    lat_ocr        = 0.0

    # Hasil dan koordinat deteksi yang sudah dikunci (valid)
    frozen_result      = None
    frozen_corrections = 0
    frozen_avg_conf    = 0.0
    frozen_conf_cam    = 0.0   # Menyimpan confidence YOLO saat valid
    frozen_box_cam     = None  # Menyimpan bounding box YOLO saat valid
    scanning_locked    = False # True = deteksi+OCR berhenti, menampilkan frozen result

    image_frame       = None
    image_det         = None
    image_conf        = 0.0
    image_result      = None
    image_corrections = 0
    image_avg_conf    = 0.0

    screenshot_idx = 0
    frame_counter  = 0
    cam_reader     = None

    # Buka kamera JETE W9 (USB)
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Index 0 gagal, mencoba index 1...")
        cap = cv2.VideoCapture(1, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("Kamera tidak ditemukan. Gunakan tombol F.")
            cap = None

    if cap:
        # Paksa format MJPG agar webcam mengirim frame terkompresi, bukan raw
        # YUYV — penting di USB2 Raspberry Pi karena YUYV di resolusi tinggi
        # bisa melebihi bandwidth USB dan bikin frame rate anjlok/patah-patah
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS,          30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
        cam_reader = CameraReader(cap)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_str = "".join([chr((actual_fourcc >> 8 * i) & 0xFF) for i in range(4)])
        print(f"Kamera aktif: {actual_w}x{actual_h} ({fourcc_str})")

    while True:
        win_w, win_h = get_window_size(
            WINDOW_NAME, RENDER_WIDTH, RENDER_HEIGHT
        )
        canvas = np.zeros((RENDER_HEIGHT, RENDER_WIDTH, 3), dtype=np.uint8)

        # Update state kamera di background
        if mode == "camera" and cam_reader:
            cam_frame = cam_reader.read()
            if cam_frame is not None:
                current_frame = cam_frame
                now           = time.time()
                frame_counter += 1

                # Jika hasil sudah dikunci (valid), hentikan proses deteksi+OCR
                if scanning_locked:
                    best_det  = None
                    # Jangan di-nolkan di sini agar tetap terbaca ke fungsi draw
                else:
                    # Kirim frame terbaru ke detector thread HANYA jika thread
                    # sedang tidak sibuk — render loop tidak pernah menunggu
                    # YOLOv8 selesai, inferensi jalan sepenuhnya di background
                    # sesuai kecepatan Raspberry Pi (bisa 1-5 fps sekalipun,
                    # tanpa membuat preview kamera ikut lag)
                    if not detector.is_busy():
                        detector.submit(cam_frame)

                    det_result = detector.get_result()
                    if det_result is not None:
                        detections, inv_scale, lat_yolo = det_result

                        best_det   = None
                        best_conf  = 0.0
                        for d in detections:
                            if d["conf"] > best_conf:
                                best_conf = d["conf"]
                                best_det  = {
                                    "box": scale_detection_box(d["box"], inv_scale),
                                    "conf": d["conf"],
                                }

                        if best_det is None and prev_had_box:
                            result = None
                        prev_had_box = best_det is not None

                    # Kirim crop MRZ ke OCR worker HANYA jika thread sedang
                    # tidak sibuk dan sudah lewat OCR_INTERVAL — render loop
                    # tidak pernah menunggu preprocessing/Tesseract selesai
                    if (best_det is not None and not ocr_worker.is_busy()
                            and (now - last_ocr_time) > OCR_INTERVAL):
                        crop = crop_mrz(cam_frame, best_det["box"])
                        if crop is not None:
                            ocr_worker.submit(crop)
                        last_ocr_time = now

                    # Ambil hasil OCR terbaru (jika sudah selesai diproses
                    # di background sejak submit terakhir)
                    ocr_result = ocr_worker.get_new_result()
                    if ocr_result is not None:
                        (raw_l1, raw_l2, corr_l1, corr_l2,
                         corrections_new, lat_prep, lat_ocr) = ocr_result

                        # Update monitor latensi
                        monitor.update_latency(lat_yolo, lat_prep, lat_ocr)

                        if raw_l1 is not None:
                            corrections = corrections_new
                            avg_conf    = 1.0   # tanpa voting, confidence = 1 per frame
                            result      = parser.parse(
                                corr_l1, corr_l2,
                                line1_raw=raw_l1,
                                line2_raw=raw_l2
                            )

                            print(f"\n--- Hasil OCR ---")
                            print(f"L1 : {raw_l1}")
                            print(f"L2 : {raw_l2}")
                            print(f"Koreksi  : {corrections}")
                            print(f"Status   : {'VALID' if result['valid'] else 'INVALID'}")
                            print(f"Checksum : {result['checksum_passed']}/5")
                            print("-" * 50)

                            # AUTO-SWITCH hanya jika SEMUA 5 checksum lulus
                            if result["valid"] and result["checksum_passed"] == 5:
                                frozen_result      = result
                                frozen_corrections = corrections
                                frozen_avg_conf    = avg_conf

                                # Kunci data deteksi YOLO saat valid
                                if best_det is not None:
                                    frozen_conf_cam = best_det["conf"]
                                    frozen_box_cam  = best_det["box"]

                                scanning_locked = True
                                active_tab      = "result"
                                print(">>> SEMUA CHECKSUM VALID (5/5) - OCR DIKUNCI, pindah ke tab HASIL")
                                print(">>> Tekan C atau R untuk mulai scan ulang.")

                                # Auto-save dengan bounding box
                                try:
                                    os.makedirs(SCREENSHOT_DIR, exist_ok=True)
                                    surname   = result.get("surname", "UNKNOWN").replace(" ", "_").replace(",", "")[:20]
                                    given     = result.get("given_name", "").replace(" ", "_")[:15]
                                    doc_num   = result.get("doc_number", "NODOC")
                                    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

                                    ss_frame = current_frame.copy()
                                    if frozen_box_cam is not None:
                                        x1, y1, x2, y2 = frozen_box_cam
                                        cv2.rectangle(ss_frame, (x1, y1), (x2, y2), (0, 210, 80), 2)
                                        label = f"MRZ {frozen_conf_cam:.0%}"
                                        cv2.putText(ss_frame, label, (x1, y1 - 10),
                                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                                    (0, 210, 80), 2, cv2.LINE_AA)

                                    auto_fname = os.path.join(
                                        SCREENSHOT_DIR,
                                        f"valid_{surname}_{given}_{doc_num}_{timestamp}.jpg"
                                    )
                                    cv2.imwrite(auto_fname, ss_frame)
                                    print(f">>> Auto-saved dengan BBox: {auto_fname}")
                                except Exception as e:
                                    print(f">>> Auto-save gagal: {e}")
                            else:
                                print(f">>> Checksum {result['checksum_passed']}/5 - lanjut deteksi...")

        # Update FPS setiap frame
        monitor.update_fps()

        # Render tab aktif
        if active_tab == "scanner":
            if mode == "camera":
                # Jika terkunci, gunakan deteksi yang dibekukan agar konstan di monitor laporan
                if scanning_locked and frozen_box_cam is not None:
                    display_det = {"box": frozen_box_cam, "conf": frozen_conf_cam}
                else:
                    display_det = best_det

                draw_scanner_tab(
                    canvas, current_frame, display_det,
                    result, corrections, "camera"
                )
            else:
                draw_scanner_tab(
                    canvas, image_frame, image_det,
                    image_result, image_corrections,
                    "image", source_name
                )
        elif active_tab == "metric":
            active_result = frozen_result if mode == "camera" \
                            and frozen_result else result
            if mode == "image":
                active_result = image_result
            
            # Gunakan confidence konstan saat terdeteksi paspor valid
            active_yolo_conf = frozen_conf_cam if (mode == "camera" and scanning_locked) else (best_conf if mode == "camera" else image_conf)

            draw_metric_tab(
                canvas,
                monitor,
                active_result,
                frozen_corrections if scanning_locked else corrections,
                active_yolo_conf,
                platform_name
            )
        else:
            if mode == "camera":
                active_result = frozen_result if frozen_result is not None else result
            else:
                active_result = image_result
            draw_result_tab(canvas, active_result)

        # Tab indicator
        tab_names = [
            ("SCANNER", "scanner"),
            ("HASIL",   "result"),
            ("METRIK",  "metric"),
        ]
        tab_x = win_w - 295
        for i, (tname, tkey) in enumerate(tab_names):
            tx1    = tab_x + i * 95
            tx2    = tx1 + 93
            is_act = (active_tab == tkey)
            tcol   = COLOR_TAB_ACT if is_act else COLOR_TAB_INACT
            cv2.rectangle(canvas, (tx1, 0), (tx2, 30), tcol, -1)
            put_text_centered(
                canvas, tname, tx1 + 47, 20,
                0.45, COLOR_WHITE if is_act else COLOR_GRAY, 1
            )

        display = fit_to_window(canvas, win_w, win_h)
        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:   # 'q' atau ESC
            break

        elif key == ord("w"):
            # Toggle fullscreen <-> window biasa
            current_prop = cv2.getWindowProperty(
                WINDOW_NAME, cv2.WND_PROP_FULLSCREEN
            )
            if current_prop == cv2.WINDOW_FULLSCREEN:
                cv2.setWindowProperty(
                    WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL
                )
                cv2.resizeWindow(WINDOW_NAME, RENDER_WIDTH, RENDER_HEIGHT)
                print("Mode window biasa")
            else:
                cv2.setWindowProperty(
                    WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                )
                print("Mode fullscreen")

        elif key == 9:   # TAB
            if active_tab == "scanner":
                active_tab = "result"
            elif active_tab == "result":
                active_tab = "metric"
            else:
                active_tab = "scanner"

        elif key == ord('m'):
            active_tab = "metric"

        elif key == ord("s"):
            fname = os.path.join(
                SCREENSHOT_DIR,
                f"screenshot_{screenshot_idx:03d}.jpg"
            )
            cv2.imwrite(fname, canvas)
            print(f"Screenshot UI: {fname}")
            screenshot_idx += 1

        elif key == ord("r") or key == ord("c"):
            mode               = "camera"
            source_name        = ""
            image_frame        = None
            image_result       = None
            result             = None
            
            # Reset variabel lock agar bisa mendeteksi ulang secara realtime
            frozen_result      = None
            frozen_corrections = 0
            frozen_avg_conf    = 0.0
            frozen_conf_cam    = 0.0
            frozen_box_cam     = None
            
            scanning_locked    = False
            active_tab         = "scanner"
            print("Kembali ke mode kamera. Scan ulang dimulai.")

        elif key == ord("f"):
            file_path = open_file_dialog()
            if file_path:
                mode        = "image"
                source_name = os.path.basename(file_path)
                active_tab  = "scanner"
                print(f"Memproses: {source_name}")

                out = process_image_file(
                    file_path, model, preprocessor,
                    ocr, corrector, parser
                )

                if out and out[0] is not None:
                    (image_frame, image_det, image_conf,
                     image_result, image_corrections,
                     image_avg_conf) = out

                    if image_result and image_result["valid"]:
                        active_tab = "result"
                        print(">>> AUTO-SWITCH ke tab HASIL")
                else:
                    print("Gagal memproses gambar.")

    monitor.stop()
    detector.stop()
    ocr_worker.stop()
    if cam_reader:
        cam_reader.stop()
    if cap:
        cap.release()
    cv2.destroyAllWindows()
    print("Sistem selesai.")


if __name__ == "__main__":
    main()