class MRZParser:

    WEIGHTS = [7, 3, 1]

    ICAO_COUNTRIES = {
        "AFG", "ALB", "DZA", "AND", "AGO", "ATG", "ARG", "ARM", "AUS", "AUT", "AZE",
        "BHS", "BHR", "BGD", "BRB", "BLR", "BEL", "BLZ", "BEN", "BTN", "BOL", "BIH",
        "BWA", "BRA", "BRN", "BGR", "BFA", "BDI", "CPV", "KHM", "CMR", "CAN", "CAF",
        "TCD", "CHL", "CHN", "COL", "COM", "COG", "COD", "CRI", "CIV", "HRV", "CUB",
        "CYP", "CZE", "DNK", "DJI", "DMA", "DOM", "ECU", "EGY", "SLV", "GNQ", "ERI",
        "EST", "SWZ", "ETH", "FJI", "FIN", "FRA", "GAB", "GMB", "GEO", "DEU", "GHA",
        "GRC", "GRD", "GTM", "GIN", "GNB", "GUY", "HTI", "HND", "HUN", "ISL", "IND",
        "IDN", "IRN", "IRQ", "IRL", "ISR", "ITA", "JAM", "JPN", "JOR", "KAZ", "KEN",
        "KIR", "PRK", "KOR", "KWT", "KGZ", "LAO", "LVA", "LBN", "LSO", "LBR", "LBY",
        "LIE", "LTU", "LUX", "MKD", "MDG", "MWI", "MYS", "MDV", "MLI", "MLT", "MHL",
        "MRT", "MUS", "MEX", "FSM", "MDA", "MCO", "MNG", "MNE", "MAR", "MOZ", "MMR",
        "NAM", "NRU", "NPL", "NLD", "NZL", "NIC", "NER", "NGA", "NOR", "OMN", "PAK",
        "PLW", "PAN", "PNG", "PRY", "PER", "PHL", "POL", "PRT", "QAT", "ROU", "RUS",
        "RWA", "KNA", "LCA", "VCT", "WSM", "SMR", "STP", "SAU", "SEN", "SRB", "SYC",
        "SLE", "SGP", "SVK", "SVN", "SLB", "SOM", "ZAF", "SSD", "ESP", "LKA", "SDN",
        "SUR", "SWE", "CHE", "SYR", "TWN", "TJK", "TZA", "THA", "TLS", "TGO", "TON",
        "TTO", "TUN", "TUR", "TKM", "TUV", "UGA", "UKR", "ARE", "GBR", "USA", "URY",
        "UZB", "VUT", "VAT", "VEN", "VNM", "YEM", "ZMB", "ZWE", "PLS", "XKX", "HKG",
        "MAC", "PRI", "GUM", "FLK", "GRL", "FRO", "CUW", "ABW", "PYF", "NCL", "REU",
        "UNO", "UNA", "UNK", "XXA", "XXB", "XXC", "XXX", "XOM"
    }

    def _char_value(self, c):
        if c == '<':    return 0
        if c.isdigit(): return int(c)
        if c.isalpha(): return ord(c.upper()) - ord('A') + 10
        return 0

    def checksum(self, s):
        total = sum(
            self._char_value(c) * self.WEIGHTS[i % 3]
            for i, c in enumerate(s)
        )
        return str(total % 10)

    def validate(self, field, check_digit):
        return self.checksum(field) == check_digit

    def parse(self, line1, line2, line1_raw=None, line2_raw=None):
        result = {
            'doc_type'           : '',
            'issuing_country'    : '',
            'surname'            : '',
            'given_name'         : '',
            'doc_number'         : '',
            'nationality'        : '',
            'birth_date'         : '',
            'sex'                : '',
            'expiry_date'        : '',

            'valid_doc_type'     : False,
            'valid_country'      : False,
            'valid_name_chars'   : False,

            'checksum_doc'       : False,
            'checksum_birth'     : False,
            'checksum_expiry'    : False,
            'checksum_optional'  : False,
            'checksum_composite' : False,
            'checksum_passed'    : 0,

            'digit_doc'          : '?',
            'digit_birth'        : '?',
            'digit_expiry'       : '?',
            'digit_optional'     : '?',
            'digit_composite'    : '?',

            'valid'              : False,
            'errors'             : [],

            'raw_line1'          : line1,
            'raw_line2'          : line2,
            'ocr_line1'          : line1_raw or line1,
            'ocr_line2'          : line2_raw or line2,
        }

        line1 = line1[:44].ljust(44, '<')
        line2 = line2[:44].ljust(44, '<')

        doc_type_raw = line1[0:2]
        country_raw  = line1[2:5]
        name_field   = line1[5:44]

        result['doc_type']        = doc_type_raw.replace('<', '').strip()
        result['issuing_country'] = country_raw.replace('<', '').strip()
        
        name_parts           = name_field.split('<<')
        result['surname']    = name_parts[0].replace('<', ' ').strip() if len(name_parts) > 0 else ''
        result['given_name'] = name_parts[1].replace('<', ' ').strip() if len(name_parts) > 1 else ''

        icao_doc_types = {"P", "P<", "PP", "PS", "PO"}
        if doc_type_raw in icao_doc_types:
            result['valid_doc_type'] = True
        else:
            result['errors'].append(
                f"Format tipe dokumen tidak valid: '{doc_type_raw}'. "
                f"Harus salah satu dari resmi ICAO (P, P<, PP, PS, PO)."
            )

        if result['issuing_country'] in self.ICAO_COUNTRIES:
            result['valid_country'] = True
        else:
            result['errors'].append(f"Kode negara pengeluar tidak dikenali: '{result['issuing_country']}'")

        if all(c.isalpha() or c == '<' for c in name_field):
            result['valid_name_chars'] = True
        else:
            invalid_chars = set([c for c in name_field if not (c.isalpha() or c == '<')])
            result['errors'].append(f"Area nama mengandung karakter ilegal: {list(invalid_chars)}")


        doc_num         = line2[0:9]
        doc_num_check   = line2[9]
        nationality     = line2[10:13]
        birth_date      = line2[13:19]
        birth_check     = line2[19]
        sex             = line2[20]
        expiry_date     = line2[21:27]
        expiry_check    = line2[27]
        optional        = line2[28:42]   
        optional_check  = line2[42]      
        composite_check = line2[43]

        result['doc_number']  = doc_num.replace('<', '').strip()
        result['nationality'] = nationality.replace('<', '').strip()
        result['sex']         = sex

        result['digit_doc']       = doc_num_check   if doc_num_check.isdigit()   else '?'
        result['digit_birth']     = birth_check     if birth_check.isdigit()     else '?'
        result['digit_expiry']    = expiry_check    if expiry_check.isdigit()    else '?'
        result['digit_optional']  = optional_check  if optional_check.isdigit()  else '?'
        result['digit_composite'] = composite_check if composite_check.isdigit() else '?'

        if birth_date[0:2].isdigit():
            yy = int(birth_date[0:2])
            century = '19' if yy > 24 else '20'
            result['birth_date'] = f"{century}{birth_date[0:2]}/{birth_date[2:4]}/{birth_date[4:6]}"

        if expiry_date[0:2].isdigit():
            result['expiry_date'] = f"20{expiry_date[0:2]}/{expiry_date[2:4]}/{expiry_date[4:6]}"

        result['checksum_doc']     = self.validate(doc_num, doc_num_check)
        result['checksum_birth']   = self.validate(birth_date, birth_check)
        result['checksum_expiry']  = self.validate(expiry_date, expiry_check)

        optional_is_empty = optional.replace('<', '') == ''
        if optional_is_empty and optional_check in ('<', '0'):
            result['checksum_optional'] = True
        else:
            result['checksum_optional'] = self.validate(optional, optional_check)

        composite_str = (
            doc_num + doc_num_check +
            birth_date + birth_check +
            expiry_date + expiry_check +
            optional + optional_check
        )
        result['checksum_composite'] = self.validate(composite_str, composite_check)

        passed = sum([
            result['checksum_doc'],
            result['checksum_birth'],
            result['checksum_expiry'],
            result['checksum_optional'],
            result['checksum_composite'],
        ])
        result['checksum_passed'] = passed

        checks = [
            ('checksum_doc',       'Checksum nomor dokumen GAGAL'),
            ('checksum_birth',     'Checksum tanggal lahir GAGAL'),
            ('checksum_expiry',    'Checksum tanggal kadaluarsa GAGAL'),
            ('checksum_optional',  'Checksum data opsional GAGAL'),
            ('checksum_composite', 'Checksum komposit GAGAL'),
        ]
        for key, msg in checks:
            if not result[key]:
                result['errors'].append(msg)

        result['valid'] = (
            result['valid_doc_type'] and 
            result['valid_country'] and 
            result['valid_name_chars'] and 
            passed == 5
        )

        return result