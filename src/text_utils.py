"""Text normalization shared by preprocessing and error analysis."""

import re
import unicodedata


def normalize_sundanese_text(text) -> str:
    if text is None or text != text:  # None or NaN
        return ""
    text = str(text).lower().strip()
    # Hapus tag bracket jika ada (misal [laughter], [noise])
    text = re.sub(r'\[.*?\]', ' ', text)
    # Hapus tanda kurung biasa tapi pertahankan kata di dalamnya (misal (bnh) -> bnh)
    text = re.sub(r'[()]', ' ', text)
    # Normalisasi karakter beraksen (é, è, ê -> e) agar ortografi K2 & K9 seragam
    text = unicodedata.normalize('NFD', text)
    text = ''.join(ch for ch in text if unicodedata.category(ch) != 'Mn')
    # Hapus tanda baca kecuali tanda hubung kata ulang (misal isuk-isuk)
    text = re.sub(r'[^\w\s-]', ' ', text)
    text = re.sub(r'(?<!\w)-|-(?!\w)', ' ', text)
    # Rapikan spasi berlebih
    text = re.sub(r'\s+', ' ', text).strip()
    return text
