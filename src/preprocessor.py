import cv2
import numpy as np

class MRZPreprocessor:
    def __init__(self, target_height=100):
        self.target_height = target_height

    def resize(self, img):
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return img
        if h < self.target_height:
            scale = self.target_height / h
            new_w = int(w * scale)
            new_h = int(h * scale)
            img   = cv2.resize(img, (new_w, new_h),
                               interpolation=cv2.INTER_CUBIC)
        return img

    def to_grayscale(self, img):
        if len(img.shape) == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    def normalize_brightness(self, img):
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )
        return clahe.apply(img)

    def binarize(self, img):
        _, binary = cv2.threshold(
            img, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return binary

    def binarize_adaptive(self, img):
        return cv2.adaptiveThreshold(
            img, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=15,
            C=8
        )

    def denoise(self, img):
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (2, 2)
        )
        return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)

    def process(self, crop_bgr):
        if crop_bgr is None or crop_bgr.size == 0:
            return crop_bgr

        img = self.resize(crop_bgr)
        img = self.to_grayscale(img)
        img = self.normalize_brightness(img)

        binary_otsu = self.binarize(img)
        white_ratio = np.sum(binary_otsu == 255) / binary_otsu.size

        if white_ratio < 0.3 or white_ratio > 0.95:
            img = self.binarize_adaptive(img)
        else:
            img = binary_otsu

        img = self.denoise(img)
        return img