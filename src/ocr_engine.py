import pytesseract
import cv2
import numpy as np
import re


class TesseractOCR:
    def __init__(self):
        WHITELIST = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<'

        self.config_primary = (
            '--oem 1 --psm 6 '
            f'-c tessedit_char_whitelist={WHITELIST}'
        )

        self.config_fallback = (
            '--oem 1 --psm 7 '
            f'-c tessedit_char_whitelist={WHITELIST}'
        )

        self.lang = self._detect_best_lang()
        print(f"OCR menggunakan model: {self.lang}")

    def _detect_best_lang(self):
        try:
            langs = pytesseract.get_languages()
            for preferred in ['mrz_custom', 'ocrb', 'eng']:
                if preferred in langs:
                    return preferred
            return 'eng'
        except Exception:
            return 'ocrb'

    def read(self, preprocessed_img):
        results = []

        r1 = self._run_ocr(preprocessed_img,
                           self.lang, self.config_primary)
        if r1:
            results.extend(r1)

        r2 = self._run_ocr(preprocessed_img,
                           self.lang, self.config_fallback)
        if r2:
            results.extend(r2)

        if not results:
            r3 = self._run_ocr(preprocessed_img,
                               'eng', self.config_primary)
            if r3:
                results.extend(r3)

        return self._select_best_lines(results)

    def _run_ocr(self, img, lang, config):
        try:
            raw = pytesseract.image_to_string(
                img, lang=lang, config=config
            )
            return self._clean(raw)
        except Exception:
            return []

    def _clean(self, raw_text):
        lines = []
        for line in raw_text.strip().split('\n'):
            line = re.sub(r'[^A-Z0-9<]', '<',
                          line.upper().strip())
            if len(line) >= 30:
                lines.append(line)
        return lines

    def _select_best_lines(self, all_lines):
        if not all_lines:
            return []

        scored = []
        for line in all_lines:
            score = abs(len(line) - 44)
            scored.append((score, line))

        scored.sort(key=lambda x: x[0])

        seen = set()
        best = []
        for _, line in scored:
            normalized = line[:44].ljust(44, '<')
            if normalized not in seen:
                seen.add(normalized)
                best.append(normalized)
            if len(best) >= 2:
                break

        if len(best) == 2:
            best[0], best[1] = self._sort_lines(best[0], best[1])

        return best

    def _sort_lines(self, line_a, line_b):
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
            return line_b, line_a   