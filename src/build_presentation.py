import argparse
import json

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

from asr_utils import DEFAULT_MODEL, resolve_path


NAVY = RGBColor(24, 49, 83)
BLUE = RGBColor(39, 96, 145)
PALE = RGBColor(239, 244, 249)
WHITE = RGBColor(255, 255, 255)
DARK = RGBColor(37, 48, 60)


def parse_args():
    parser = argparse.ArgumentParser(description="Build a presentation from available project results.")
    parser.add_argument("--output", default="report/Presentasi_Fase2_QwenAudio.pptx")
    return parser.parse_args()


def read_csv(path):
    file_path = resolve_path(path)
    return pd.read_csv(file_path) if file_path.is_file() else pd.DataFrame()


def read_json(path, fallback=None):
    file_path = resolve_path(path)
    if not file_path.is_file():
        return fallback if fallback is not None else {}
    return json.loads(file_path.read_text(encoding="utf-8"))


def add_text(slide, text, x, y, width, height, size=20, color=DARK, bold=False, align=None):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.text = str(text)
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    if align is not None:
        paragraph.alignment = align
    return shape


def add_slide(prs, title, page_number):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = WHITE
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.85))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()
    add_text(slide, title, 0.55, 0.08, 12.2, 0.62, 25, WHITE, True)
    add_text(slide, f"IF4071 | {page_number}", 11.2, 7.12, 1.55, 0.22, 9, BLUE, False, PP_ALIGN.RIGHT)
    return slide


def add_bullets(slide, items, x=0.8, y=1.35, width=11.7, height=5.3, size=22):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = f"• {item}"
        paragraph.level = 0
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = DARK
        paragraph.space_after = Pt(16)
    return shape


def add_table(slide, rows, x, y, width, height, font_size=14):
    table_shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(width), Inches(height))
    table = table_shape.table
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            cell = table.cell(row_index, col_index)
            cell.text = str(value)
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if row_index == 0 else (PALE if row_index % 2 == 0 else WHITE)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = "Aptos"
                paragraph.font.size = Pt(font_size)
                paragraph.font.bold = row_index == 0
                paragraph.font.color.rgb = WHITE if row_index == 0 else DARK
    return table_shape


def main():
    args = parse_args()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    metadata = read_csv("dataset/metadata_combined.csv")
    splits = {name: read_csv(f"dataset/splits/{name}.csv") for name in ("train", "val", "test")}
    comparison = read_csv("results/experiment_comparison.csv")
    error_samples = read_csv("results/error_analysis_samples.csv")
    evaluation = read_json("results/evaluation_summary.json")
    config = read_json("model/config.json", {"base_model": DEFAULT_MODEL, "experiments": {}})

    cover = prs.slides.add_slide(prs.slide_layouts[6])
    cover.background.fill.solid()
    cover.background.fill.fore_color.rgb = NAVY
    add_text(cover, "Pengenalan Ucapan Spontan Bahasa Sunda", 0.9, 1.65, 11.5, 1.1, 31, WHITE, True, PP_ALIGN.CENTER)
    add_text(cover, "Evaluasi Qwen2-Audio dengan baseline zero-shot dan fine-tuning LoRA", 1.5, 2.95, 10.3, 0.85, 21, WHITE, False, PP_ALIGN.CENTER)
    add_text(cover, "Tugas Besar Fase 2 | IF4071 Pemrosesan Ucapan", 1.5, 4.4, 10.3, 0.5, 16, WHITE, False, PP_ALIGN.CENTER)
    add_text(cover, "Nama dan NIM anggota kelompok", 2, 5.35, 9.3, 0.5, 16, WHITE, False, PP_ALIGN.CENTER)

    slide = add_slide(prs, "Tujuan dan Ruang Lingkup", 2)
    add_bullets(slide, [
        "Membangun transkripsi otomatis untuk tuturan spontan Bahasa Sunda.",
        "Membandingkan kemampuan Qwen2-Audio pretrained dengan dua fine-tuning LoRA.",
        "Mengukur hasil dengan Word Error Rate dan Character Error Rate.",
        "Meninjau kesalahan bahasa, penutur, dan kualitas rekaman.",
    ])

    slide = add_slide(prs, "Korpus dan Pemisahan Data", 3)
    corpus_count = len(metadata)
    speakers = metadata["Speaker"].nunique() if not metadata.empty and "Speaker" in metadata else 0
    add_text(slide, f"Korpus gabungan: {corpus_count:,} segmen | {speakers} penutur", 0.8, 1.2, 11.5, 0.5, 23, BLUE, True)
    split_rows = [["Partisi", "Segmen", "Penutur"]]
    for label, key in (("Training", "train"), ("Validation", "val"), ("Testing", "test")):
        frame = splits[key]
        speaker_count = frame["Speaker"].nunique() if not frame.empty and "Speaker" in frame else 0
        split_rows.append([label, len(frame), speaker_count])
    add_table(slide, split_rows, 0.9, 2.0, 8.2, 2.2, 18)
    add_text(slide, "Split speaker-independent menjaga penutur uji tetap terpisah dari data latih dan validasi.", 0.9, 4.7, 11.5, 0.8, 20)

    slide = add_slide(prs, "Model dan Skenario Eksperimen", 4)
    add_text(slide, f"Model dasar: {config.get('base_model', DEFAULT_MODEL)}", 0.8, 1.2, 11.8, 0.45, 21, BLUE, True)
    config_rows = [["Run", "Learning rate", "Epoch", "Rank", "Alpha"]]
    for name, learning_rate, epochs in (("Exp 1", "1e-4", 3), ("Exp 2", "2e-4", 4)):
        config_rows.append([name, learning_rate, epochs, 16, 32])
    add_table(slide, config_rows, 0.9, 2.0, 9.7, 2.0, 17)
    add_bullets(slide, [
        "Baseline: pilih prompt berdasarkan WER pada validation set.",
        "Fine-tuning: adapter LoRA pada proyeksi perhatian model.",
        "Pemilihan checkpoint berdasarkan loss validation terendah.",
    ], y=4.35, height=2.3, size=17)

    slide = add_slide(prs, "Hasil WER dan CER", 5)
    if comparison.empty:
        rows = [["Eksperimen", "WER", "CER"], ["Belum dijalankan", "Belum tersedia", "Belum tersedia"]]
    else:
        rows = [["Eksperimen", "WER", "CER"]]
        for row in comparison.itertuples(index=False):
            rows.append([row.experiment, f"{row.wer:.4f}", f"{row.cer:.4f}"])
    add_table(slide, rows, 1.0, 1.7, 8.8, 2.5, 18)
    add_text(slide, f"Jumlah segmen test: {evaluation.get('test_samples', len(splits['test']))}", 1.0, 4.65, 10.8, 0.5, 19)
    add_text(slide, "Masukkan interpretasi hasil setelah seluruh eksperimen selesai.", 1.0, 5.25, 10.8, 0.65, 18, BLUE)

    slide = add_slide(prs, "Analisis Kesalahan", 6)
    categories = [
        "Bias terjemahan dan code-switching",
        "Variasi penutur, dialek, kecepatan bicara, dan artikulasi",
        "Kualitas rekaman dan derau latar",
        "Kata langka, partikel Sunda, pengulangan, dan disfluensi",
    ]
    review_complete = not error_samples.empty and "review_category" in error_samples and error_samples["review_category"].fillna("").astype(str).str.strip().ne("").any()
    status = "Sampel sudah diberi review manual." if review_complete else "Sampel error tersedia untuk review manual setelah evaluasi dijalankan."
    add_text(slide, status, 0.8, 1.25, 11.8, 0.6, 19, BLUE, True)
    add_bullets(slide, categories, y=2.05, height=4.2, size=20)

    slide = add_slide(prs, "Kesimpulan dan Keterbatasan", 7)
    if comparison.empty:
        conclusion = "Lengkapi kesimpulan berdasarkan hasil WER/CER setelah eksperimen dijalankan."
    else:
        best = comparison.iloc[0]
        conclusion = f"Run dengan WER terendah adalah {best['experiment']} dengan WER {best['wer']:.4f} dan CER {best['cer']:.4f}."
    add_bullets(slide, [
        conclusion,
        "Korpus relatif kecil dan mencakup variasi penutur serta lingkungan rekaman.",
        "Fine-tuning model 7B membutuhkan akses dan memori GPU yang memadai.",
        "Analisis linguistik kesalahan memerlukan review audio dan transkripsi manual.",
    ], size=19)

    slide = add_slide(prs, "Referensi dan Repositori", 8)
    add_bullets(slide, [
        "Qwen2-Audio Technical Report, https://arxiv.org/abs/2407.10759",
        "Transformers Qwen2-Audio, https://huggingface.co/docs/transformers/model_doc/qwen2_audio",
        "PEFT LoRA, https://huggingface.co/docs/peft/package_reference/lora",
        "Korpus Kelompok 2 dan Kelompok 9, didokumentasikan di dataset/CORPUS_PHASE_1.md",
        "Tautan repositori GitHub: lengkapi sebelum presentasi.",
    ], y=1.45, height=4.8, size=17)

    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output_path)
    print(f"Presentation generated at {output_path}")


if __name__ == "__main__":
    main()
