import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

import charts
from analyze_errors import EXPERIMENTS, ROOT_DIR
from report_data import (
    ARCHITECTURE_STEPS, LABELS, TECHNIQUE_REASONS, Project, artifact_url, members, pct, repository_url, shorten,
)


NAVY = RGBColor(24, 49, 83)
BLUE = RGBColor(39, 96, 145)
PALE = RGBColor(239, 244, 249)
WHITE = RGBColor(255, 255, 255)
DARK = RGBColor(37, 48, 60)


def parse_args():
    parser = argparse.ArgumentParser(description="Build a presentation from the project results.")
    parser.add_argument("--output", default="report/Presentasi_Fase2_QwenAudio.pptx")
    return parser.parse_args()


def style_paragraph(paragraph, size, color=DARK, bold=False, align=None):
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    if align is not None:
        paragraph.alignment = align


def add_text(slide, text, x, y, width, height, size=20, color=DARK, bold=False, align=None):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.paragraphs[0].text = str(text)
    style_paragraph(frame.paragraphs[0], size, color, bold, align)
    return shape


def add_bullets(slide, items, x=0.8, y=1.35, width=11.7, height=5.3, size=20, space=10):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = shape.text_frame
    frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = f"• {item}"
        style_paragraph(paragraph, size)
        paragraph.space_after = Pt(space)
    return shape


def add_table(slide, rows, x, y, widths, row_height=0.4, font_size=14):
    table = slide.shapes.add_table(
        len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(widths)), Inches(row_height * len(rows)),
    ).table
    for index, width in enumerate(widths):
        table.columns[index].width = Inches(width)
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            cell = table.cell(row_index, col_index)
            cell.text = str(value)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if row_index == 0 else (PALE if row_index % 2 == 0 else WHITE)
            for paragraph in cell.text_frame.paragraphs:
                style_paragraph(paragraph, font_size, WHITE if row_index == 0 else DARK, row_index == 0)


class Deck:
    def __init__(self):
        self.presentation = Presentation()
        self.presentation.slide_width = Inches(13.333)
        self.presentation.slide_height = Inches(7.5)

    def blank(self, color=WHITE):
        slide = self.presentation.slides.add_slide(self.presentation.slide_layouts[6])
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = color
        return slide

    def slide(self, title):
        slide = self.blank()
        band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.85))
        band.fill.solid()
        band.fill.fore_color.rgb = NAVY
        band.line.fill.background()
        add_text(slide, title, 0.55, 0.08, 12.2, 0.62, 25, WHITE, True)
        number = len(self.presentation.slides)
        add_text(slide, f"IF4071 | {number}", 11.2, 7.1, 1.55, 0.25, 9, BLUE, False, PP_ALIGN.RIGHT)
        return slide


def add_flow(slide, y):
    width, gap = 1.8, 0.28
    for index, (title, detail) in enumerate(ARCHITECTURE_STEPS):
        x = 0.55 + index * (width + gap)
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(width), Inches(2.3))
        box.fill.solid()
        box.fill.fore_color.rgb = PALE
        box.line.color.rgb = BLUE
        frame = box.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = Inches(0.06)
        frame.paragraphs[0].text = title
        style_paragraph(frame.paragraphs[0], 15, NAVY, True, PP_ALIGN.CENTER)
        paragraph = frame.add_paragraph()
        paragraph.text = detail
        style_paragraph(paragraph, 12, DARK, False, PP_ALIGN.CENTER)
        if index:
            arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x - gap + 0.02), Inches(y + 1.02), Inches(gap - 0.04), Inches(0.26))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = BLUE
            arrow.line.fill.background()


def build_deck(project):
    deck = Deck()
    train, validation, test = (project.splits[n] for n in ("train", "val", "test"))
    total = f"{len(project.metadata):,}".replace(",", ".")
    names = members()

    cover = deck.blank(NAVY)
    add_text(cover, "Pengenalan Ucapan Spontan Bahasa Sunda", 0.9, 1.5, 11.5, 1.1, 31, WHITE, True, PP_ALIGN.CENTER)
    add_text(cover, "Qwen2-Audio: baseline zero-shot dan fine-tuning LoRA", 1.5, 2.8, 10.3, 0.7, 21, WHITE, False, PP_ALIGN.CENTER)
    add_text(cover, "Tugas Besar Fase 2 | IF4071 Pemrosesan Ucapan", 1.5, 4.0, 10.3, 0.5, 16, WHITE, False, PP_ALIGN.CENTER)
    add_text(cover, "   |   ".join(names) if names else "Nama dan NIM anggota kelompok: [belum diisi]", 0.9, 5.2, 11.5, 0.9, 15, WHITE, False, PP_ALIGN.CENTER)

    slide = deck.slide("Bahasa Sunda dan Karakteristik Korpus")
    add_table(slide, project.corpus_rows(), 0.8, 1.3, [3.0, 2.4, 1.8, 2.2, 2.3], 0.45, 15)
    topics = ", ".join(str(t).replace("_", " ") for t in project.metadata.Topic.value_counts().index)
    add_bullets(slide, [
        "Tuturan spontan: partikel, filler, pengulangan, dan campur kode.",
        f"Topik: {topics}.",
        "WAV mono 16 kHz 16-bit, mutu Good atau Acceptable, seluruhnya indoor.",
        f"Gabungan data Fase 1 Kelompok 2 dan 9: {total} segmen.",
    ], y=3.5, height=3.3)

    slide = deck.slide("Pembagian Data Speaker-Independent")
    add_table(slide, project.split_rows(), 0.8, 1.3, [1.9, 1.9, 5.7, 1.1, 1.1], 0.6, 14)
    add_bullets(slide, [
        "Tidak ada penutur yang muncul di lebih dari satu partisi.",
        "Gender seimbang dan kedua kelompok sumber terwakili di validation dan test.",
        f"Keterbatasan: split tetap dengan {test.Speaker.nunique()} penutur uji, tanpa cross-validation.",
    ], y=4.2, height=2.6)

    slide = deck.slide("Teknik: Audio-Language Model")
    add_bullets(slide, TECHNIQUE_REASONS, y=1.5, size=21, space=20)

    slide = deck.slide("Arsitektur dan Alur Kerja")
    add_flow(slide, 1.5)
    trainable = project.trainable_parameters()
    add_bullets(slide, [
        "Model dasar: Qwen/Qwen2-Audio-7B-Instruct, dimuat 4-bit (NF4).",
        "LoRA rank 16, alpha 32 pada q_proj, k_proj, v_proj, o_proj.",
        f"Parameter dilatih: {trainable:,}".replace(",", ".") + " (sekitar 0,25%)." if trainable else "Hanya adapter LoRA yang dilatih.",
    ], y=4.4, height=2.4, size=19)

    slide = deck.slide("Implementasi dan Skenario Eksperimen")
    rows = [["Skenario", "Learning rate", "Epoch", "Prompt"]]
    candidates = project.prompts.get("candidates", [])

    def prompt_number(text):
        return next((str(i["prompt_number"]) for i in candidates if i["prompt"] == text), "-")

    rows.append(["Zero-shot", "-", "-", prompt_number(project.zeroshot_prompt)])
    for name in ("exp1", "exp2"):
        item = project.config.get("experiments", {}).get(name, {})
        rows.append([LABELS[name], f"{item.get('learning_rate'):.0e}", item.get("epochs"), prompt_number(project.finetune_prompt)])
    add_table(slide, rows, 0.8, 1.3, [3.5, 3.0, 2.0, 2.0], 0.48, 16)
    environment = project.log.get("environment", {})
    add_bullets(slide, [
        "Preprocessing: potong segmen, 16 kHz mono, normalisasi teks.",
        "Batch 1, gradient accumulation 8, AdamW 8-bit, bf16, gradient checkpointing.",
        "Checkpoint dipilih dari loss validation terendah.",
        "Decoding greedy, maksimal 192 token baru.",
        f"PyTorch, Transformers, PEFT, bitsandbytes; GPU {environment.get('gpu', 'Colab')}.",
    ], y=3.6, height=3.3, size=18, space=8)

    slide = deck.slide("Hasil WER dan CER")
    slide.shapes.add_picture(charts.metric_chart(project), Inches(0.5), Inches(1.15), width=Inches(8.2))
    rows = [["Skenario", "WER", "CER"]] + [[LABELS[n], pct(project.official[n][0]), pct(project.official[n][1])] for n in EXPERIMENTS]
    add_table(slide, rows, 8.9, 1.9, [1.5, 1.2, 1.2], 0.5, 16)
    add_text(slide, f"{len(test)} segmen uji", 8.9, 4.1, 3.9, 0.4, 14, BLUE)
    add_bullets(slide, project.result_findings()[1:], y=5.1, height=1.9, size=16, space=6)

    slide = deck.slide("Proses Pelatihan")
    if project.log["experiments"]:
        slide.shapes.add_picture(charts.loss_chart(project), Inches(2.0), Inches(1.1), width=Inches(9.3))
    add_table(slide, project.training_rows(), 1.2, 5.2, [1.4, 1.2, 1.0, 1.9, 3.0, 2.4], 0.42, 14)
    add_text(slide, "Loss validasi naik setelah epoch terpilih (overfitting).", 1.2, 6.55, 10.9, 0.4, 15, BLUE)

    if project.has_extra_experiments():
        slide = deck.slide("Eksperimen Tambahan: Kontrol Prompt & Beam Search")
        add_table(slide, project.extra_comparison_rows(), 0.5, 1.2, [2.8, 1.25, 1.25, 1.65, 1.3, 0.95, 1.5, 1.6], 0.42, 12)
        findings = project.extra_findings()
        if findings:
            add_bullets(slide, findings, y=4.35, height=2.5, size=15, space=6)

    slide = deck.slide("Contoh Audio dan Transkripsi")
    examples = project.examples()
    chosen = examples.drop_duplicates(["category", "experiment"])
    rows = [["Audio", "Model", "Transkripsi", "WER", "CER"]]
    for index, (path, subset) in enumerate(chosen.groupby("Segment_Path", sort=False), 1):
        rows.append([f"{index} ({subset.category.iloc[0]})", "Referensi", subset.reference.iloc[0], "", ""])
        for item in subset.itertuples(index=False):
            rows.append(["", LABELS[item.experiment], shorten(item.prediction, 95), pct(item.wer), pct(item.cer)])
    add_table(slide, rows, 0.5, 1.1, [1.8, 1.4, 7.2, 0.95, 0.95], 0.37, 12)
    files = "; ".join(f"{i}: {Path(p).name}" for i, p in enumerate(chosen.Segment_Path.drop_duplicates(), 1))
    add_text(slide, files, 0.5, 6.55, 12.3, 0.45, 10, BLUE)

    slide = deck.slide("Analisis: Kata Sering Salah dan Kata Langka")
    add_text(slide, f"Kesalahan terbanyak {LABELS[project.best]} (jumlah)", 0.8, 1.05, 11.7, 0.4, 16, BLUE, True)
    add_table(slide, project.confusion_rows(project.best, 5), 0.8, 1.5, [4.7, 3.5, 3.5], 0.36, 14)
    add_text(slide, "Proporsi kata referensi yang salah menurut frekuensi di data latih", 0.8, 4.1, 11.7, 0.4, 16, BLUE, True)
    add_table(slide, project.frequency_rows(), 0.8, 4.55, [3.7, 2.6, 1.8, 1.8, 1.8], 0.4, 14)

    slide = deck.slide("Analisis: Pengaruh Penutur dan Rekaman")
    slide.shapes.add_picture(charts.speaker_chart(project), Inches(2.4), Inches(1.0), width=Inches(8.5))
    add_bullets(slide, project.speaker_findings(), y=5.0, height=2.05, size=14, space=3)

    slide = deck.slide("Tantangan: Bahasa Lisan dan Tulisan")
    add_bullets(slide, project.orthography_findings(), y=1.2, height=4.0, size=17, space=8)
    add_bullets(slide, [project.baseline_findings()[1], project.condition_limits()], y=5.15, height=1.85, size=14, space=4)

    slide = deck.slide("Demonstrasi Sistem")
    demo = project.demo()
    add_text(slide, "Perintah", 0.8, 1.3, 11.7, 0.4, 17, BLUE, True)
    add_text(slide, demo["command"], 0.8, 1.8, 11.7, 0.9, 15)
    add_table(slide, [["", "Teks"], ["Referensi", demo["reference"]], ["Prediksi Exp 2", demo["prediction"]]], 0.8, 3.2, [2.5, 9.2], 0.6, 17)
    add_text(slide, "Masukan: audio Bahasa Sunda. Keluaran: transkripsi dari model.", 0.8, 5.5, 11.7, 0.5, 17)

    slide = deck.slide("Kesimpulan dan Pengembangan")
    add_text(slide, "Kesimpulan", 0.8, 1.1, 11.7, 0.4, 17, BLUE, True)
    add_bullets(slide, project.conclusions(), y=1.55, height=2.4, size=16, space=5)
    add_text(slide, "Pengembangan", 0.8, 4.1, 11.7, 0.4, 17, BLUE, True)
    add_bullets(slide, project.suggestions()[:4], y=4.55, height=2.4, size=16, space=5)

    slide = deck.slide("Referensi dan Repositori")
    links = [
        "Qwen2-Audio Technical Report: https://arxiv.org/abs/2407.10759",
        "LoRA: https://arxiv.org/abs/2106.09685   |   QLoRA: https://arxiv.org/abs/2305.14314",
        "Whisper: https://arxiv.org/abs/2212.04356",
        f"Repositori: {repository_url()}",
    ]
    if artifact_url():
        links.append(f"Model dan artefak: {artifact_url()}")
    links.append("Daftar library dan korpus lengkap ada pada Bab 11 dan 12 laporan.")
    add_bullets(slide, links, y=1.4, size=16, space=14)
    return deck.presentation


def main():
    args = parse_args()
    output = Path(args.output)
    output = output if output.is_absolute() else ROOT_DIR / output
    output.parent.mkdir(parents=True, exist_ok=True)
    build_deck(Project()).save(output)
    print(f"Presentation generated at {output}")


if __name__ == "__main__":
    main()
