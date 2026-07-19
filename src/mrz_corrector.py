class MRZCharacterCorrector:
    DIGIT_CORRECTIONS = {
        'O': '0', 'Q': '0', 'D': '0',
        'I': '1', 'L': '1', 'T': '1',
        'Z': '2', 'S': '5', 'G': '6',
        'B': '8', 'A': '4',
    }

    ALPHA_CORRECTIONS = {
        '0': 'O', '1': 'I', '2': 'Z',
        '4': 'A', '5': 'S', '6': 'G', '8': 'B',
    }

    LINE1_TYPES = {
        **{i: 'alpha' for i in range(0, 5)},
        **{i: 'alpha' for i in range(5, 44)},
    }

    LINE2_TYPES = {
        **{i: 'any'   for i in range(0, 9)},
        9:             'digit',
        **{i: 'alpha' for i in range(10, 13)},
        **{i: 'digit' for i in range(13, 19)},
        19:            'digit',
        20:            'sex',
        **{i: 'digit' for i in range(21, 27)},
        27:            'digit',
        **{i: 'any'   for i in range(28, 42)},
        42:            'digit',   
        43:            'digit',   
    }

    def correct_char(self, char, field_type):
        char = char.upper()
        if char == '<':
            return '<'
        if field_type == 'digit':
            return self.DIGIT_CORRECTIONS.get(char, char)
        elif field_type == 'alpha':
            corrected = self.ALPHA_CORRECTIONS.get(char, char)
            return corrected if corrected.isalpha() else char
        elif field_type == 'sex':
            if char in ['M', 'F']:
                return char
            return '<'
        return char

    def correct_line(self, line, type_map):
        line = line.upper().strip()[:44].ljust(44, '<')
        return ''.join(
            self.correct_char(c, type_map.get(i, 'any'))
            for i, c in enumerate(line)
        )

    def correct(self, line1, line2):
        l1 = self.correct_line(line1, self.LINE1_TYPES)
        l2 = self.correct_line(line2, self.LINE2_TYPES)

        l2 = self._correct_by_checksum(l2)

        return l1, l2

    def _correct_by_checksum(self, line2):
        line2 = list(line2[:44].ljust(44, '<'))

        def char_value(c):
            if c == '<':    return 0
            if c.isdigit(): return int(c)
            if c.isalpha(): return ord(c.upper()) - ord('A') + 10
            return 0

        def calc_checksum(s):
            weights = [7, 3, 1]
            total   = sum(
                char_value(c) * weights[i % 3]
                for i, c in enumerate(s)
            )
            return str(total % 10)

        doc_field = ''.join(line2[0:9])
        doc_check = line2[9]

        if calc_checksum(doc_field) != doc_check:
            for pos in range(9):
                original = line2[pos]
                candidates = []
                if original in self.DIGIT_CORRECTIONS:
                    candidates.append(self.DIGIT_CORRECTIONS[original])
                if original in self.ALPHA_CORRECTIONS:
                    candidates.append(self.ALPHA_CORRECTIONS[original])

                for candidate in candidates:
                    line2[pos] = candidate
                    new_field  = ''.join(line2[0:9])
                    if calc_checksum(new_field) == doc_check:
                        break
                    else:
                        line2[pos] = original

        birth_field = ''.join(line2[13:19])
        birth_check = line2[19]

        if calc_checksum(birth_field) != birth_check:
            for pos in range(13, 19):
                original = line2[pos]
                corrected = self.DIGIT_CORRECTIONS.get(original, original)
                if corrected != original:
                    line2[pos]    = corrected
                    new_field     = ''.join(line2[13:19])
                    if calc_checksum(new_field) == birth_check:
                        pass  
                    else:
                        line2[pos] = original  # kembalikan

        expiry_field = ''.join(line2[21:27])
        expiry_check = line2[27]

        if calc_checksum(expiry_field) != expiry_check:
            for pos in range(21, 27):
                original  = line2[pos]
                corrected = self.DIGIT_CORRECTIONS.get(original, original)
                if corrected != original:
                    line2[pos]   = corrected
                    new_field    = ''.join(line2[21:27])
                    if calc_checksum(new_field) == expiry_check:
                        pass
                    else:
                        line2[pos] = original

        optional_field = ''.join(line2[28:42])
        optional_check = line2[42]
        optional_is_empty = optional_field.replace('<', '') == ''

        if not optional_is_empty and calc_checksum(optional_field) != optional_check:
            for pos in range(28, 42):
                original  = line2[pos]
                corrected = self.DIGIT_CORRECTIONS.get(original, original)
                if corrected != original:
                    line2[pos] = corrected
                    new_field  = ''.join(line2[28:42])
                    if calc_checksum(new_field) == optional_check:
                        pass
                    else:
                        line2[pos] = original

        return ''.join(line2)

    def count_corrections(self, original, corrected):
        return sum(o != c for o, c in zip(original, corrected))