import cv2
import time
import sys
import os
import tkinter as tk
from tkinter import filedialog
import numpy as np
import psutil
import threading
import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from ultralytics   import YOLO
from preprocessor  import MRZPreprocessor
from ocr_engine    import TesseractOCR
from mrz_corrector import MRZCharacterCorrector
from mrz_parser    import MRZParser


MODEL_PATH     = "models/best.pt"
CONF_THRESHOLD = 0.45
OCR_INTERVAL   = 0.3
SCREENSHOT_DIR = "output/screenshots"

WINDOW_NAME    = "MRZ Passport Reader"
DEFAULT_WIDTH  = 1280
DEFAULT_HEIGHT = 800


COLOR_BG        = (20,  20,  20)
COLOR_PANEL     = (35,  35,  35)
COLOR_CARD      = (50,  50,  50)
COLOR_ACCENT    = (0,   170, 255)
COLOR_SUCCESS   = (0,   210, 80)
COLOR_DANGER    = (60,  60,  220)
COLOR_WHITE     = (240, 240, 240)
COLOR_GRAY      = (150, 150, 150)
COLOR_DARKGRAY  = (80,  80,  80)
COLOR_YELLOW    = (0,   200, 200)
COLOR_TAB_ACT   = (0,   140, 220)
COLOR_TAB_INACT = (55,  55,  55)


def open_file_dialog():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    file_path = filedialog.askopenfilename(
        title="Pilih Gambar Paspor",
        filetypes=[
            ("Semua format gambar", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
            ("JPEG", "*.jpg *.jpeg"),
            ("PNG",  "*.png"),
            ("Semua file", "*.*"),
        ]
    )
    root.destroy()
    return file_path if file_path else None


class SystemMonitor:

    def __init__(self, interval=1.0):
        self.interval      = interval
        self.cpu_percent   = 0.0
        self.ram_used_mb   = 0.0
        self.ram_total_mb  = 0.0
        self.ram_percent   = 0.0
        self._running      = False
        self._thread       = None
        self._process      = psutil.Process()


        self.cpu_history   = [0.0] * 30
        self.ram_history   = [0.0] * 30


        self.lat_yolo      = 0.0
        self.lat_prep      = 0.0
        self.lat_ocr       = 0.0
        self.lat_total     = 0.0
        self.fps           = 0.0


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

    def _run(self):
        while self._running:
            self.cpu_percent  = psutil.cpu_percent(interval=self.interval)
            mem               = psutil.virtual_memory()
            self.ram_total_mb = mem.total / 1024 / 1024
            self.ram_used_mb  = self._process.memory_info().rss / 1024 / 1024
            self.ram_percent  = self.ram_used_mb / self.ram_total_mb * 100


            self.cpu_history.append(self.cpu_percent)
            self.cpu_history.pop(0)
            self.ram_history.append(self.ram_percent)
            self.ram_history.pop(0)

    def update_latency(self, lat_yolo, lat_prep, lat_ocr):
        self.lat_yolo  = lat_yolo
        self.lat_prep  = lat_prep
        self.lat_ocr   = lat_ocr
        self.lat_total = lat_yolo + lat_prep + lat_ocr


        self._lat_yolo_list.append(lat_yolo)
        self._lat_prep_list.append(lat_prep)
        self._lat_ocr_list.append(lat_ocr)


        for lst in [self._lat_yolo_list, self._lat_prep_list, self._lat_ocr_list]:
            if len(lst) > 50:
                lst.pop(0)

    def update_fps(self):
        now = time.time()
        self._frame_times.append(now - self._last_frame_t)
        self._last_frame_t = now
        if len(self._frame_times) > 30:
            self._frame_times.pop(0)
        if self._frame_times:
            self.fps = 1.0 / (sum(self._frame_times) / len(self._frame_times))

    def get_avg_latency(self):
        yolo = sum(self._lat_yolo_list) / len(self._lat_yolo_list)               if self._lat_yolo_list else 0.0
        prep = sum(self._lat_prep_list) / len(self._lat_prep_list)               if self._lat_prep_list else 0.0
        ocr  = sum(self._lat_ocr_list)  / len(self._lat_ocr_list)               if self._lat_ocr_list  else 0.0
        return yolo, prep, ocr


def draw_rounded_rect(img, pt1, pt2, color, radius=8, thickness=-1):
    x1, y1 = pt1
    x2, y2 = pt2
    r = radius

    if thickness == -1:

        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, -1)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, -1)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r),  90, 0, 90, color, -1)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r),   0, 0, 90, color, -1)
    else:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.rectangle(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.rectangle(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.rectangle(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r),  90, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r),   0, 0, 90, color, thickness)

def put_text_centered(img, text, center_x, y, font_scale, color,
                      thickness=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = center_x - tw // 2
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness,
                cv2.LINE_AA)

def put_text(img, text, x, y, font_scale, color, thickness=1,
             font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness,
                cv2.LINE_AA)


def draw_scanner_tab(canvas, camera_frame, box, conf_yolo,
                     result, corrections, mode, source_name=""):
    H, W              = canvas.shape[:2]


    canvas[:] = COLOR_BG


    cam_h = H - 260
    cam_w = W

    if camera_frame is not None:

        cf_h, cf_w = camera_frame.shape[:2]
        scale      = min(cam_w / cf_w, cam_h / cf_h)
        new_w      = int(cf_w * scale)
        new_h      = int(cf_h * scale)
        resized    = cv2.resize(camera_frame, (new_w, new_h))


        x_off = (cam_w - new_w) // 2
        y_off = (cam_h - new_h) // 2
        canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized


        if box is not None:
            x1, y1, x2, y2 = box

            bx1 = int(x1 * scale) + x_off
            by1 = int(y1 * scale) + y_off
            bx2 = int(x2 * scale) + x_off
            by2 = int(y2 * scale) + y_off

            color = COLOR_SUCCESS if (result and result['valid'])                    else COLOR_ACCENT
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 2)


            label = f"MRZ {conf_yolo:.0%}"
            draw_rounded_rect(canvas,
                              (bx1, by1 - 24), (bx1 + 80, by1),
                              color, radius=4)
            put_text(canvas, label, bx1 + 4, by1 - 8,
                     0.45, (0, 0, 0), 1)

    else:

        put_text_centered(
            canvas,
            "Kamera tidak tersedia — Tekan 'F' untuk buka gambar",
            W // 2, cam_h // 2,
            0.7, COLOR_GRAY, 1
        )


    panel_y = cam_h
    cv2.rectangle(canvas, (0, panel_y), (W, H), COLOR_PANEL, -1)
    cv2.line(canvas, (0, panel_y), (W, panel_y), COLOR_ACCENT, 1)


    pb_x1  = 20
    pb_x2  = W - 20
    pb_y   = panel_y + 16
    pb_h   = 8

    draw_rounded_rect(canvas, (pb_x1, pb_y), (pb_x2, pb_y + pb_h),
                      COLOR_DARKGRAY, radius=4)

    if result and result['valid']:
        draw_rounded_rect(canvas, (pb_x1, pb_y), (pb_x2, pb_y + pb_h),
                          COLOR_SUCCESS, radius=4)
        bar_text = 'ANALISIS SELESAI — STRUKTUR L1 & CHECKSUM L2 VALID'
    elif result:
        draw_rounded_rect(canvas, (pb_x1, pb_y), (int(W * 0.5), pb_y + pb_h),
                          COLOR_DANGER, radius=4)
        err_msg = result['errors'][0] if result.get('errors') else 'Kesalahan data'
        bar_text = f'MRZ TERDETEKSI — TIDAK VALID: {err_msg}'
    else:
        bar_text = 'Mencari Area Paspor...'

    put_text(canvas, bar_text, pb_x1, panel_y + 40,
             0.45, COLOR_WHITE, 1)


    mode_text  = "KAMERA" if mode == "camera" else f"GAMBAR: {source_name}"
    mode_color = COLOR_ACCENT if mode == "camera" else COLOR_YELLOW
    put_text(canvas, f"Sumber: {mode_text}",
             W - 350, panel_y + 40, 0.45, mode_color, 1)


    info_y = panel_y + 65
    cv2.line(canvas, (20, info_y - 10), (W - 20, info_y - 10),
             COLOR_DARKGRAY, 1)

    if result:

        raw_l1 = result.get('ocr_line1', '')
        raw_l2 = result.get('ocr_line2', '')

        put_text(canvas, "MRZ L1:", 20, info_y + 10,
                 0.42, COLOR_GRAY, 1)
        put_text(canvas, raw_l1[:44], 90, info_y + 10,
                 0.42, COLOR_YELLOW, 1)

        put_text(canvas, "MRZ L2:", 20, info_y + 32,
                 0.42, COLOR_GRAY, 1)
        put_text(canvas, raw_l2[:44], 90, info_y + 32,
                 0.42, COLOR_YELLOW, 1)


        b1_ok = (
            result['valid_doc_type'] and
            result['valid_country'] and
            result['valid_name_chars']
        )
        b1_col = COLOR_SUCCESS if b1_ok else COLOR_DANGER
        put_text(canvas, f"Struktur L1: {'OK' if b1_ok else 'ERR'}",
                 W - 460, info_y + 10, 0.42, b1_col, 1)

        passed = result['checksum_passed']
        cs_col = COLOR_SUCCESS if passed == 5 else COLOR_DANGER
        put_text(canvas, f"Checksum L2: {passed}/5",
                 W - 460, info_y + 32, 0.42, cs_col, 1)


        put_text(canvas,
                 f"Koreksi: {corrections} karakter",
                 20, info_y + 55, 0.42, COLOR_GRAY, 1)

    else:
        put_text(canvas,
                 "Belum ada data MRZ. Arahkan kamera ke area MRZ paspor.",
                 20, info_y + 20, 0.45, COLOR_GRAY, 1)


    btn_y = H - 12
    guides = [
        ("Q", "Keluar"),
        ("F", "Buka Gambar"),
        ("C", "Kamera"),
        ("R", "Reset"),
        ("S", "Screenshot"),
        ("TAB", "Lihat Hasil"),
        ("M", "Metrik"),
    ]
    bx = 20
    for key, label in guides:

        kw = max(30, len(key) * 10 + 10)
        draw_rounded_rect(canvas, (bx, btn_y - 18),
                          (bx + kw, btn_y + 2),
                          COLOR_DARKGRAY, radius=3)
        put_text_centered(canvas, key, bx + kw // 2,
                          btn_y - 4, 0.38, COLOR_WHITE, 1)
        put_text(canvas, label, bx + kw + 4, btn_y - 4,
                 0.38, COLOR_GRAY, 1)
        bx += kw + len(label) * 8 + 20

    return canvas


def draw_result_tab(canvas, result, passport_img=None):
    H, W = canvas.shape[:2]
    canvas[:] = COLOR_BG

    if result is None:
        put_text_centered(
            canvas,
            "Belum ada data. Kembali ke tab Scanner.",
            W // 2, H // 2, 0.8, COLOR_GRAY, 1
        )
        put_text_centered(
            canvas, "Tekan TAB untuk kembali",
            W // 2, H // 2 + 40, 0.55, COLOR_DARKGRAY, 1
        )
        return canvas

    is_valid   = result.get('valid', False)
    status_col = COLOR_SUCCESS if is_valid else COLOR_DANGER
    status_txt = "VALID" if is_valid else "INVALID"


    header_h = 70
    cv2.rectangle(canvas, (0, 0), (W, header_h), COLOR_PANEL, -1)
    cv2.line(canvas, (0, header_h), (W, header_h), status_col, 2)


    badge_w = 120
    draw_rounded_rect(canvas, (20, 12), (20 + badge_w, 55),
                      status_col, radius=6)
    put_text_centered(canvas, status_txt,
                      20 + badge_w // 2, 40,
                      0.8, (0, 0, 0), 2)


    put_text(canvas, "INFORMASI PASPOR", 160, 32,
             0.9, COLOR_WHITE, 2)
    put_text(canvas, "Verifikasi struktural Baris 1 & checksum Baris 2 (ICAO 9303)",
             160, 55, 0.45, COLOR_GRAY, 1)


    b1_ok = (
        result.get('valid_doc_type', False) and
        result.get('valid_country', False) and
        result.get('valid_name_chars', False)
    )
    passed   = result.get('checksum_passed', 0)
    b1_color = COLOR_SUCCESS if b1_ok else COLOR_DANGER
    cs_color = COLOR_SUCCESS if passed == 5 else COLOR_DANGER
    put_text(canvas, f"Struktur L1: {'OK' if b1_ok else 'GAGAL'}",
             W - 220, 32, 0.55, b1_color, 1)
    put_text(canvas, f"Checksum L2: {passed}/5",
             W - 220, 55, 0.55, cs_color, 1)


    content_y = header_h + 15
    col1_x    = 20
    col2_x    = W // 2 + 10
    col_w     = W // 2 - 30


    card_y = content_y
    draw_rounded_rect(canvas,
                      (col1_x, card_y),
                      (col1_x + col_w, card_y + 90),
                      COLOR_CARD, radius=8)

    surname    = result.get('surname', '-')
    given_name = result.get('given_name', '-')
    full_name  = f"{surname}, {given_name}" if surname else given_name

    put_text(canvas, "NAMA LENGKAP",
             col1_x + 12, card_y + 22, 0.4, COLOR_GRAY, 1)
    cv2.line(canvas,
             (col1_x + 12, card_y + 28),
             (col1_x + col_w - 12, card_y + 28),
             COLOR_DARKGRAY, 1)


    if len(full_name) > 30:
        put_text(canvas, surname,
                 col1_x + 12, card_y + 52, 0.65, COLOR_WHITE, 1)
        put_text(canvas, given_name,
                 col1_x + 12, card_y + 76, 0.55, COLOR_ACCENT, 1)
    else:
        put_text(canvas, full_name,
                 col1_x + 12, card_y + 60, 0.7, COLOR_WHITE, 2)


    card_y += 100
    draw_rounded_rect(canvas,
                      (col1_x, card_y),
                      (col1_x + col_w, card_y + 70),
                      COLOR_CARD, radius=8)
    put_text(canvas, "NOMOR DOKUMEN",
             col1_x + 12, card_y + 22, 0.4, COLOR_GRAY, 1)
    cv2.line(canvas,
             (col1_x + 12, card_y + 28),
             (col1_x + col_w - 12, card_y + 28),
             COLOR_DARKGRAY, 1)

    doc_num   = result.get('doc_number', '-')
    doc_ok    = result.get('checksum_doc', False)
    doc_digit = result.get('digit_doc', '?')
    doc_col   = COLOR_SUCCESS if doc_ok else COLOR_DANGER
    put_text(canvas, doc_num,
             col1_x + 12, card_y + 55, 0.8, COLOR_WHITE, 2)
    doc_label = f"[{doc_digit}] OK" if doc_ok else f"[{doc_digit}] GAGAL"
    put_text(canvas, doc_label,
             col1_x + col_w - 100, card_y + 55, 0.4, doc_col, 1)


    card_y += 80
    draw_rounded_rect(canvas,
                      (col1_x, card_y),
                      (col1_x + col_w, card_y + 70),
                      COLOR_CARD, radius=8)
    put_text(canvas, "TANGGAL LAHIR",
             col1_x + 12, card_y + 22, 0.4, COLOR_GRAY, 1)
    cv2.line(canvas,
             (col1_x + 12, card_y + 28),
             (col1_x + col_w - 12, card_y + 28),
             COLOR_DARKGRAY, 1)

    birth       = result.get('birth_date', '-')
    birth_ok    = result.get('checksum_birth', False)
    birth_digit = result.get('digit_birth', '?')
    birth_col   = COLOR_SUCCESS if birth_ok else COLOR_DANGER
    put_text(canvas, birth,
             col1_x + 12, card_y + 55, 0.8, COLOR_WHITE, 2)
    birth_label = f"[{birth_digit}] OK" if birth_ok else f"[{birth_digit}] GAGAL"
    put_text(canvas, birth_label,
             col1_x + col_w - 100, card_y + 55, 0.4, birth_col, 1)


    card_y += 80
    draw_rounded_rect(canvas,
                      (col1_x, card_y),
                      (col1_x + col_w, card_y + 70),
                      COLOR_CARD, radius=8)
    put_text(canvas, "BERLAKU HINGGA",
             col1_x + 12, card_y + 22, 0.4, COLOR_GRAY, 1)
    cv2.line(canvas,
             (col1_x + 12, card_y + 28),
             (col1_x + col_w - 12, card_y + 28),
             COLOR_DARKGRAY, 1)

    expiry       = result.get('expiry_date', '-')
    expiry_ok    = result.get('checksum_expiry', False)
    expiry_digit = result.get('digit_expiry', '?')
    expiry_col   = COLOR_SUCCESS if expiry_ok else COLOR_DANGER
    put_text(canvas, expiry,
             col1_x + 12, card_y + 55, 0.8, COLOR_WHITE, 2)
    expiry_label = f"[{expiry_digit}] OK" if expiry_ok else f"[{expiry_digit}] GAGAL"
    put_text(canvas, expiry_label,
             col1_x + col_w - 100, card_y + 55, 0.4, expiry_col, 1)


    card_y = content_y


    draw_rounded_rect(canvas,
                      (col2_x, card_y),
                      (col2_x + col_w, card_y + 90),
                      COLOR_CARD, radius=8)
    put_text(canvas, "KEWARGANEGARAAN & JENIS KELAMIN",
             col2_x + 12, card_y + 22, 0.4, COLOR_GRAY, 1)
    cv2.line(canvas,
             (col2_x + 12, card_y + 28),
             (col2_x + col_w - 12, card_y + 28),
             COLOR_DARKGRAY, 1)

    nationality = result.get('nationality', '-')
    sex_raw     = result.get('sex', '<')
    sex_map     = {'M': 'LAKI-LAKI', 'F': 'PEREMPUAN', '<': 'TIDAK DIKETAHUI'}
    sex_text    = sex_map.get(sex_raw, sex_raw)

    put_text(canvas, nationality,
             col2_x + 12, card_y + 55, 1.0, COLOR_ACCENT, 2)
    put_text(canvas, sex_text,
             col2_x + 12, card_y + 78, 0.5, COLOR_WHITE, 1)


    card_y += 100
    draw_rounded_rect(canvas,
                      (col2_x, card_y),
                      (col2_x + col_w, card_y + 95),
                      COLOR_CARD, radius=8)
    put_text(canvas, "VERIFIKASI STRUKTURAL BARIS 1",
             col2_x + 12, card_y + 22, 0.4, COLOR_GRAY, 1)
    cv2.line(canvas,
             (col2_x + 12, card_y + 28),
             (col2_x + col_w - 12, card_y + 28),
             COLOR_DARKGRAY, 1)

    doc_type    = result.get('doc_type', '') or '-'
    issuing_cty = result.get('issuing_country', '') or '-'
    name_ok     = result.get('valid_name_chars', False)

    l1_items = [
        ("Tipe Dokumen (P/Paspor)", result.get('valid_doc_type', False), doc_type),
        ("Kode Negara (ICAO)",      result.get('valid_country', False),  issuing_cty),
        ("Karakter Area Nama",      name_ok,
         "Valid A-Z" if name_ok else "Karakter ilegal"),
    ]
    for i, (label, ok, val) in enumerate(l1_items):
        row_y  = card_y + 46 + i * 16
        v_col  = COLOR_SUCCESS if ok else COLOR_DANGER
        cv2.circle(canvas, (col2_x + 20, row_y - 4), 4, v_col, -1)
        put_text(canvas, f"{label}: {val}",
                 col2_x + 32, row_y, 0.38, COLOR_WHITE, 1)
        put_text(canvas, "OK" if ok else "GAGAL",
                 col2_x + col_w - 55, row_y, 0.38, v_col, 1)


    card_y += 105
    draw_rounded_rect(canvas,
                      (col2_x, card_y),
                      (col2_x + col_w, card_y + 115),
                      COLOR_CARD, radius=8)
    put_text(canvas, "DETAIL CHECKSUM BARIS 2",
             col2_x + 12, card_y + 22, 0.4, COLOR_GRAY, 1)
    cv2.line(canvas,
             (col2_x + 12, card_y + 28),
             (col2_x + col_w - 12, card_y + 28),
             COLOR_DARKGRAY, 1)

    cs_detail = [
        ("Nomor Dokumen",  result.get('checksum_doc',       False), result.get('digit_doc',       '?')),
        ("Tanggal Lahir",  result.get('checksum_birth',     False), result.get('digit_birth',     '?')),
        ("Tgl Kadaluarsa", result.get('checksum_expiry',    False), result.get('digit_expiry',    '?')),
        ("Data Opsional",  result.get('checksum_optional',  False), result.get('digit_optional',  '?')),
        ("Komposit",       result.get('checksum_composite', False), result.get('digit_composite', '?')),
    ]

    for i, (label, ok, digit) in enumerate(cs_detail):
        row_y   = card_y + 44 + i * 15
        col_cs  = COLOR_SUCCESS if ok else COLOR_DANGER
        status  = "OK" if ok else "GAGAL"

        cx_dot = col2_x + 22
        cv2.circle(canvas, (cx_dot, row_y - 4), 4, col_cs, -1)
        put_text(canvas, label, col2_x + 34, row_y,
                 0.38, COLOR_WHITE, 1)
        put_text(canvas, f"[{digit}] {status}",
                 col2_x + col_w - 90, row_y, 0.38, col_cs, 1)


    card_y += 125
    if card_y + 65 < H - 50:
        draw_rounded_rect(canvas,
                          (col2_x, card_y),
                          (col2_x + col_w, card_y + 80),
                          COLOR_CARD, radius=8)
        put_text(canvas, "DATA MRZ MENTAH",
                 col2_x + 12, card_y + 22, 0.4, COLOR_GRAY, 1)
        cv2.line(canvas,
                 (col2_x + 12, card_y + 28),
                 (col2_x + col_w - 12, card_y + 28),
                 COLOR_DARKGRAY, 1)

        raw_l1 = result.get('raw_line1', '')
        raw_l2 = result.get('raw_line2', '')

        font_scale = min(0.38,
                         (col_w - 24) / (max(len(raw_l1), 1) * 9.5))
        put_text(canvas, raw_l1[:44],
                 col2_x + 12, card_y + 50, font_scale,
                 COLOR_YELLOW, 1)
        put_text(canvas, raw_l2[:44],
                 col2_x + 12, card_y + 68, font_scale,
                 COLOR_YELLOW, 1)


    footer_y = H - 35
    cv2.line(canvas, (0, footer_y - 8), (W, footer_y - 8),
             COLOR_DARKGRAY, 1)
    put_text_centered(
        canvas,
        "Tekan C untuk scan paspor baru  |  TAB = Scanner  |  S = Screenshot",
        W // 2, footer_y + 10, 0.42, COLOR_GRAY, 1
    )

    return canvas


def draw_mini_graph(canvas, data, x, y, w, h, color, max_val=100.0):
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
                    detection_conf, platform_name="Laptop"):
    H, W = canvas.shape[:2]
    canvas[:] = COLOR_BG


    header_h = 55
    cv2.rectangle(canvas, (0, 0), (W, header_h), COLOR_PANEL, -1)
    cv2.line(canvas, (0, header_h), (W, header_h), COLOR_ACCENT, 2)

    put_text(canvas, "METRIK PENGUJIAN SISTEM", 16, 28,
             0.8, COLOR_WHITE, 2)
    put_text(canvas, f"Platform: {platform_name}",
             16, 48, 0.4, COLOR_GRAY, 1)

    ts = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    put_text(canvas, ts, W - 220, 28, 0.42, COLOR_GRAY, 1)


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


    cpu_col = COLOR_SUCCESS if monitor.cpu_percent < 70              else (COLOR_YELLOW if monitor.cpu_percent < 90 else COLOR_DANGER)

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
    ram_col = COLOR_SUCCESS if monitor.ram_percent < 60              else (COLOR_YELLOW if monitor.ram_percent < 80 else COLOR_DANGER)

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
    fps_col = COLOR_SUCCESS if monitor.fps >= 20              else (COLOR_YELLOW if monitor.fps >= 10 else COLOR_DANGER)

    draw_metric_card(
        col1_x, cy3, col_w, CARD_H,
        "FPS (FRAME RATE)",
        f"{monitor.fps:.1f} fps",
        "Frame kamera per detik",
        val_color=fps_col
    )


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
    total_color = COLOR_SUCCESS if monitor.lat_total < 500                  else (COLOR_YELLOW if monitor.lat_total < 1000 else COLOR_DANGER)

    draw_metric_card(
        col2_x, cy_c2, col_w, CARD_H,
        "LATENSI TOTAL PER FRAME",
        f"{monitor.lat_total:.0f} ms",
        f"Siklus pemrosesan langsung tanpa delay",
        val_color=total_color
    )


    cy_c3 = cy

    det_col = COLOR_SUCCESS if detection_conf >= 0.8              else (COLOR_YELLOW if detection_conf >= 0.5 else COLOR_DANGER)
    draw_metric_card(
        col3_x, cy_c3, col_w, CARD_H,
        "CONFIDENCE DETEKSI YOLOV8",
        f"{detection_conf:.1%}",
        "Saat paspor valid terdeteksi (untuk laporan)",
        val_color=det_col
    )

    cy_c3 += CARD_H + CARD_GAP
    corr_col = COLOR_SUCCESS if corrections == 0               else (COLOR_YELLOW if corrections <= 3 else COLOR_DANGER)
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


    footer_y = H - 40
    cv2.line(canvas, (0, footer_y - 8), (W, footer_y - 8),
             COLOR_DARKGRAY, 1)

    put_text_centered(canvas, "MODE PEMROSESAN INSTANT (SINGLE FRAME REAL-TIME)", W // 2, footer_y + 13,
                      0.40, COLOR_WHITE, 1)

    return canvas


def crop_mrz(frame, box, pad_x=5, pad_y=5):
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1c = max(0, x1 - pad_x)
    y1c = max(0, y1 - pad_y)
    x2c = min(W, x2 + pad_x)
    y2c = min(H, y2 + pad_y)
    crop = frame[y1c:y2c, x1c:x2c]
    return crop if crop.size > 0 else None


def sort_mrz_lines(line_a, line_b):
    def score_as_line1(s):
        s = s.strip()
        if len(s) < 2:
            return 0
        score = 0
        if s[0] in ('P', 'I', 'A', 'C'):
            score += 3
        if s[1] == '<' or (s[1].isalpha() and not s[1].isdigit()):
            score += 2
        if '<<' in s:
            score += 2
        if len(s) > 9 and not s[9].isdigit():
            score += 1
        return score

    score_a_l1 = score_as_line1(line_a)
    score_b_l1 = score_as_line1(line_b)

    if score_a_l1 >= score_b_l1:
        return line_a, line_b
    else:
        print(">>> URUTAN BARIS TERTUKAR — auto-swap L1/L2")
        return line_b, line_a


def process_image_file(image_path, model, preprocessor,
                       ocr, corrector, parser):
    frame = cv2.imread(image_path)
    if frame is None:
        return None, None, 0.0, None, 0

    h, w = frame.shape[:2]
    max_w, max_h = DEFAULT_WIDTH, DEFAULT_HEIGHT - 260
    if w > max_w or h > max_h:
        scale = min(max_w / w, max_h / h)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)

    detections = model(frame, conf=CONF_THRESHOLD, verbose=False)[0].boxes

    best_box  = None
    best_conf = 0.0

    if detections and len(detections) > 0:
        for box in detections:
            conf = float(box.conf[0])
            if conf > best_conf:
                best_conf = conf
                best_box  = box.xyxy[0].cpu().numpy().astype(int)

    result            = None
    corrections       = 0

    if best_box is not None:
        crop = crop_mrz(frame, best_box)
        if crop is not None:
            preprocessed = preprocessor.process(crop)
            ocr_lines    = ocr.read(preprocessed)

            if len(ocr_lines) >= 2:
                l1, l2 = sort_mrz_lines(ocr_lines[0], ocr_lines[1])
                l1_padded = l1[:44].ljust(44, '<')
                l2_padded = l2[:44].ljust(44, '<')

                corr_l1, corr_l2 = corrector.correct(l1_padded, l2_padded)
                corrections = (
                    corrector.count_corrections(l1_padded, corr_l1) +
                    corrector.count_corrections(l2_padded, corr_l2)
                )
                result = parser.parse(
                    corr_l1, corr_l2,
                    line1_raw=l1_padded,
                    line2_raw=l2_padded
                )

                print(f"\n--- Hasil Gambar: {os.path.basename(image_path)} ---")
                print(f"OCR L1   : {l1_padded}")
                print(f"OCR L2   : {l2_padded}")
                print(f"Koreksi  : {corrections} karakter")
                b1_ok = (
                    result['valid_doc_type'] and
                    result['valid_country'] and
                    result['valid_name_chars']
                )
                print(f"Status   : {'VALID' if result['valid'] else 'INVALID'}")
                print(f"Struktur L1: {'OK' if b1_ok else 'GAGAL'}")
                print(f"Checksum L2: {result['checksum_passed']}/5")
                if result.get('errors'):
                    print(f"Errors   : {result['errors']}")
                print('-' * 55)

    return frame, best_box, best_conf, result, corrections


def main():
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    print('Memuat model YOLOv8...')
    model        = YOLO(MODEL_PATH)
    preprocessor = MRZPreprocessor(target_height=100)
    ocr          = TesseractOCR()
    corrector    = MRZCharacterCorrector()
    parser       = MRZParser()
    monitor = SystemMonitor(interval=1.0)
    monitor.start()
    platform_name = "Laptop"
    print('Sistem siap!\n')

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DEFAULT_WIDTH, DEFAULT_HEIGHT)

    print('=== SISTEM BERJALAN ===')
    print("TAB      : cycle tab Scanner/Hasil/Metrik")
    print("M        : langsung ke tab Metrik")
    print("Q        : keluar")
    print("S        : screenshot")
    print("R        : reset scanner")
    print("F        : buka gambar")
    print("C        : kembali ke kamera")
    print('=======================\n')


    active_tab     = "scanner"
    mode           = "camera"
    source_name    = ""


    result         = None
    corrections    = 0
    last_ocr_time  = 0
    best_box_cam   = None
    best_conf_cam  = 0.0
    current_frame  = None


    frozen_result      = None
    frozen_corrections = 0
    frozen_conf_cam    = 0.0
    frozen_box_cam     = None
    scanning_locked    = False


    image_frame       = None
    image_box         = None
    image_conf        = 0.0
    image_result      = None
    image_corrections = 0

    screenshot_idx = 0


    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Mencoba kamera index 0...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Tidak ada kamera tersedia.")
            cap = None

    if cap:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)

    while True:

        try:
            _, _, win_w, win_h = cv2.getWindowImageRect(WINDOW_NAME)
            if win_w <= 50 or win_h <= 50:
                win_w, win_h = DEFAULT_WIDTH, DEFAULT_HEIGHT
        except Exception:
            win_w, win_h = DEFAULT_WIDTH, DEFAULT_HEIGHT

        canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)


        if mode == "camera" and cap and cap.isOpened():
            ret, cam_frame = cap.read()
            if ret:
                current_frame = cam_frame
                now           = time.time()

                if scanning_locked:
                    best_box_cam  = None
                    best_conf_cam = 0.0
                else:
                    t_yolo_start = time.perf_counter()
                    detections = model(
                        cam_frame, conf=CONF_THRESHOLD, verbose=False
                    )[0].boxes
                    lat_yolo = (time.perf_counter() - t_yolo_start) * 1000

                    best_box_cam  = None
                    best_conf_cam = 0.0

                    if detections and len(detections) > 0:
                        for box in detections:
                            conf = float(box.conf[0])
                            if conf > best_conf_cam:
                                best_conf_cam = conf
                                best_box_cam  = box.xyxy[0].cpu().numpy().astype(int)

                    if best_box_cam is None:
                        result = None


                    if best_box_cam is not None and (now - last_ocr_time) > OCR_INTERVAL:
                        crop = crop_mrz(cam_frame, best_box_cam)
                        if crop is not None:
                            t_prep_start = time.perf_counter()
                            preprocessed = preprocessor.process(crop)
                            lat_prep     = (time.perf_counter() - t_prep_start) * 1000

                            t_ocr_start = time.perf_counter()
                            ocr_lines   = ocr.read(preprocessed)
                            lat_ocr     = (time.perf_counter() - t_ocr_start) * 1000

                            monitor.update_latency(lat_yolo, lat_prep, lat_ocr)

                            if len(ocr_lines) >= 2:
                                l1, l2 = sort_mrz_lines(ocr_lines[0], ocr_lines[1])
                                l1_padded = l1[:44].ljust(44, '<')
                                l2_padded = l2[:44].ljust(44, '<')

                                corr_l1, corr_l2 = corrector.correct(l1_padded, l2_padded)
                                corrections = (
                                    corrector.count_corrections(l1_padded, corr_l1) +
                                    corrector.count_corrections(l2_padded, corr_l2)
                                )
                                result = parser.parse(
                                    corr_l1, corr_l2,
                                    line1_raw=l1_padded,
                                    line2_raw=l2_padded
                                )

                                print(f"\n--- Hasil Ekstraksi Instant Frame ---")
                                print(f"L1 OCR  : {l1_padded}")
                                print(f"L2 OCR  : {l2_padded}")
                                print(f"Koreksi : {corrections}")
                                b1_ok = (
                                    result['valid_doc_type'] and
                                    result['valid_country'] and
                                    result['valid_name_chars']
                                )
                                print(f"Status  : {'VALID' if result['valid'] else 'INVALID'}")
                                print(f"Struktur L1: {'OK' if b1_ok else 'GAGAL'}")
                                print(f"Checksum L2: {result['checksum_passed']}/5")
                                if result.get('errors'):
                                    print(f"Errors  : {result['errors']}")
                                print('-' * 50)


                                if result['valid']:
                                    frozen_result      = result
                                    frozen_corrections = corrections
                                    frozen_conf_cam    = best_conf_cam
                                    frozen_box_cam     = best_box_cam
                                    scanning_locked    = True
                                    active_tab         = "result"
                                    print(">>> PASPOR VALID — Struktur L1 & Checksum L2 OK, beralih ke tab HASIL")
                                    print(">>> Tekan C untuk memindai ulang.")

                                    try:
                                        import datetime
                                        os.makedirs(SCREENSHOT_DIR, exist_ok=True)
                                        surname    = result.get('surname', 'UNKNOWN').replace(' ', '_').replace(',', '')[:20]
                                        given      = result.get('given_name', '').replace(' ', '_')[:15]
                                        doc_num    = result.get('doc_number', 'NODOC')
                                        timestamp  = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                                        auto_fname = os.path.join(
                                            SCREENSHOT_DIR,
                                            f'valid_{surname}_{given}_{doc_num}_{timestamp}.jpg'
                                        )

                                        save_frame = current_frame.copy()
                                        if frozen_box_cam is not None:
                                            bx1, by1, bx2, by2 = frozen_box_cam
                                            cv2.rectangle(save_frame, (bx1, by1), (bx2, by2), COLOR_SUCCESS, 3)
                                            label = f"MRZ {frozen_conf_cam:.1%}"
                                            cv2.rectangle(save_frame, (bx1, by1 - 28), (bx1 + 140, by1), COLOR_SUCCESS, -1)
                                            cv2.putText(save_frame, label, (bx1 + 5, by1 - 8),
                                                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)

                                        cv2.imwrite(auto_fname, save_frame)
                                        print(f">>> Auto-saved: {auto_fname}")
                                    except Exception as e:
                                        print(f">>> Auto-save gagal: {e}")

                        last_ocr_time = now


        if active_tab == "scanner":
            if mode == "camera":
                display_frame = current_frame
                box_to_show   = best_box_cam
                conf_to_show  = best_conf_cam
                res_to_show   = result
                corr_to_show  = corrections
            else:
                display_frame = image_frame
                box_to_show   = image_box
                conf_to_show  = image_conf
                res_to_show   = image_result
                corr_to_show  = image_corrections

            draw_scanner_tab(
                canvas,
                display_frame,
                box_to_show,
                conf_to_show,
                res_to_show,
                corr_to_show,
                mode,
                source_name
            )

        elif active_tab == "metric":
            active_result = frozen_result if mode == "camera" and frozen_result else result
            if mode == "image":
                active_result = image_result
            conf_for_metric = frozen_conf_cam if scanning_locked else best_conf_cam

            draw_metric_tab(
                canvas,
                monitor,
                active_result,
                frozen_corrections if scanning_locked else corrections,
                conf_for_metric if mode == "camera" else image_conf,
                platform_name
            )

        else:
            if mode == "camera":
                active_result = frozen_result if frozen_result is not None else result
            else:
                active_result = image_result
            draw_result_tab(canvas, active_result)

        monitor.update_fps()


        tab_names  = [
            ("SCANNER", "scanner"),
            ("HASIL",   "result"),
            ("METRIK",  "metric"),
        ]
        tab_x      = win_w - 295
        tab_y_top  = 0
        tab_h      = 30
        tab_w      = 93

        for i, (tname, tkey) in enumerate(tab_names):
            tx1    = tab_x + i * tab_w
            tx2    = tx1 + tab_w - 2
            is_act = (active_tab == tkey)
            tcol   = COLOR_TAB_ACT if is_act else COLOR_TAB_INACT
            cv2.rectangle(canvas, (tx1, tab_y_top), (tx2, tab_y_top + tab_h), tcol, -1)
            tcol_txt = COLOR_WHITE if is_act else COLOR_GRAY
            put_text_centered(canvas, tname, tx1 + tab_w // 2, tab_y_top + 20, 0.45, tcol_txt, 1)

        cv2.imshow(WINDOW_NAME, canvas)


        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('\t') or key == 9:
            tab_cycle = ["scanner", "result", "metric"]
            cur_idx   = tab_cycle.index(active_tab) if active_tab in tab_cycle else 0
            active_tab = tab_cycle[(cur_idx + 1) % len(tab_cycle)]

        elif key == ord('m'):
            active_tab = "metric"

        elif key == ord('s'):
            fname = os.path.join(SCREENSHOT_DIR, f'screenshot_{screenshot_idx:03d}.jpg')
            cv2.imwrite(fname, canvas)
            print(f"Screenshot: {fname}")
            screenshot_idx += 1

        elif key == ord('r') and mode == "camera":
            result             = None
            frozen_result      = None
            frozen_corrections = 0
            frozen_conf_cam    = 0.0
            frozen_box_cam     = None
            scanning_locked    = False
            active_tab         = "scanner"
            print("Sistem direset, kembali ke mode scan.")

        elif key == ord('c'):
            mode               = "camera"
            image_frame        = None
            image_result       = None
            result             = None
            frozen_result      = None
            frozen_corrections = 0
            frozen_conf_cam    = 0.0
            frozen_box_cam     = None
            scanning_locked    = False
            active_tab         = "scanner"
            print("Kembali ke mode kamera. Scan ulang dimulai.")

        elif key == ord('f'):
            file_path = open_file_dialog()
            if file_path:
                mode        = "image"
                source_name = os.path.basename(file_path)
                active_tab  = "scanner"
                print(f"Memproses file: {source_name}")

                out = process_image_file(file_path, model, preprocessor, ocr, corrector, parser)

                if out and out[0] is not None:
                    (image_frame, image_box, image_conf, image_result, image_corrections) = out
                    if image_result and image_result['valid']:
                        active_tab = "result"
                        print(">>> AUTO-SWITCH ke tab HASIL (status VALID)")
                else:
                    print("Gagal memproses gambar.")

    monitor.stop()
    if cap:
        cap.release()
    cv2.destroyAllWindows()
    print("Sistem selesai.")


if __name__ == '__main__':
    main()