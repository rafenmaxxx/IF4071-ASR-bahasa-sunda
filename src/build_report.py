import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from asr_utils import DEFAULT_MODEL, ROOT_DIR, resolve_path


def parse_args():
    parser = argparse.ArgumentParser(description="Build the required 12-chapter project report as a PDF.")
    parser.add_argument("--output", default="report/Laporan_Fase2_QwenAudio.pdf")
    return parser.parse_args()


def read_csv(path):
    file_path = resolve_path(path)
    return pd.read_csv(file_path) if file_path.is_file() else pd.DataFrame()


def read_json(path, fallback=None):
    file_path = resolve_path(path)
    if not file_path.is_file():
        return fallback if fallback is not None else {}
    return json.loads(file_path.read_text(encoding="utf-8"))


def format_metric(value):
    return "Belum tersedia" if pd.isna(value) else f"{float(value):.4f}"


def paragraph(text, style):
    from xml.sax.saxutils import escape

    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def make_table(rows, widths, styles):
    cells = []
    for row_index, row in enumerate(rows):
        cells.append([
            paragraph(cell, styles["table_header"] if row_index == 0 else styles["table_cell"])
            for cell in row
        ])
    table = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#274060")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D3DF")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F9")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


def repository_url():
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT_DIR), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "Belum dikonfigurasi pada remote Git origin"


def build_story(output_path):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#183153"), spaceAfter=14))
    styles.add(ParagraphStyle(name="Chapter", parent=styles["Heading1"], textColor=colors.HexColor("#183153"), spaceBefore=12, spaceAfter=8))
    styles.add(ParagraphStyle(name="BodyTextSmall", parent=styles["BodyText"], leading=14, spaceAfter=6))
    styles.add(ParagraphStyle(name="TableHeader", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=8, leading=10, textColor=colors.white))
    styles.add(ParagraphStyle(name="TableCell", parent=styles["BodyText"], fontSize=7.5, leading=9))
    style_map = {"table_header": styles["TableHeader"], "table_cell": styles["TableCell"]}

    metadata = read_csv("dataset/metadata_combined.csv")
    train = read_csv("dataset/splits/train.csv")
    validation = read_csv("dataset/splits/val.csv")
    test = read_csv("dataset/splits/test.csv")
    comparison = read_csv("results/experiment_comparison.csv")
    error_samples = read_csv("results/error_analysis_samples.csv")
    evaluation = read_json("results/evaluation_summary.json")
    config = read_json("model/config.json", {"base_model": DEFAULT_MODEL, "experiments": {}})
    training_metrics = {name: read_json(f"results/{name}_training_metrics.json") for name in ("exp1", "exp2")}

    source_rows = [["Sumber", "Segmen", "Durasi total (menit)"]]
    if not metadata.empty and {"Source_Group", "Segment_Duration"}.issubset(metadata.columns):
        grouped = metadata.groupby("Source_Group").agg(count=("Segment_Duration", "size"), seconds=("Segment_Duration", "sum"))
        for source, row in grouped.iterrows():
            source_rows.append([str(source), str(int(row["count"])), f"{row['seconds'] / 60:.2f}"])
    else:
        source_rows.append(["Data korpus belum tersedia", "Belum tersedia", "Belum tersedia"])

    split_rows = [["Partisi", "Segmen", "Penutur", "Durasi total (menit)"]]
    for name, frame in (("Training", train), ("Validation", validation), ("Testing", test)):
        speakers = frame["Speaker"].nunique() if not frame.empty and "Speaker" in frame else 0
        duration = frame["Segment_Duration"].sum() / 60 if not frame.empty and "Segment_Duration" in frame else 0
        split_rows.append([name, str(len(frame)), str(speakers), f"{duration:.2f}"])

    metric_rows = [["Eksperimen", "WER", "CER", "Jumlah sampel"]]
    if comparison.empty:
        metric_rows.append(["Hasil belum tersedia. Jalankan pipeline eksperimen dan evaluasi terlebih dahulu.", "", "", ""])
        conclusion_text = "Kesimpulan akhir harus mengikuti metrik yang diperoleh setelah eksperimen dijalankan."
    else:
        for row in comparison.itertuples(index=False):
            metric_rows.append([row.experiment, format_metric(row.wer), format_metric(row.cer), str(row.samples)])
        best = comparison.sort_values(["wer", "cer"]).iloc[0]
        conclusion_text = f"Eksperimen dengan WER terendah adalah {best['experiment']} dengan WER {best['wer']:.4f} dan CER {best['cer']:.4f}. Bandingkan juga stabilitas loss validation dan catatan error analysis sebelum menetapkan kesimpulan akhir."

    config_rows = [["Eksperimen", "LR", "Epoch", "Rank", "Alpha", "Loss validasi"]]
    for name in ("exp1", "exp2"):
        experiment = config.get("experiments", {}).get(name, {})
        metrics = training_metrics[name]
        config_rows.append([
            name,
            str(experiment.get("learning_rate", "1e-4" if name == "exp1" else "2e-4")),
            str(experiment.get("epochs", 3 if name == "exp1" else 4)),
            str(experiment.get("lora_rank", 16)),
            str(experiment.get("lora_alpha", 32)),
            format_metric(metrics.get("eval_loss", float("nan"))),
        ])

    story = [
        Spacer(1, 3 * cm),
        Paragraph("Laporan Tugas Besar Fase 2", styles["ReportTitle"]),
        Paragraph("Pengenalan Ucapan Spontan Bahasa Sunda dengan Qwen2-Audio", styles["Heading2"]),
        Spacer(1, 1 * cm),
        paragraph("IF4071 Pemrosesan Ucapan | Semester 1 2026/2027 | Institut Teknologi Bandung", styles["BodyText"]),
        paragraph("Nama anggota kelompok dan NIM: lengkapi sebelum pengumpulan.", styles["BodyText"]),
        PageBreak(),
    ]

    chapters = [
        ("1. Pendahuluan dan Tujuan", [
            "Tugas ini membangun sistem Automatic Speech Recognition untuk tuturan spontan Bahasa Sunda. Tujuan eksperimen adalah mengukur kemampuan model Qwen2-Audio dalam mengenali Bahasa Sunda pada data berjumlah terbatas, membandingkan baseline pretrained dengan fine-tuning LoRA, serta memeriksa kesalahan secara kuantitatif dan kualitatif.",
        ]),
        ("2. Deskripsi Korpus Bahasa Daerah", [
            "Korpus menggabungkan rekaman Kelompok 2 dan Kelompok 9 dari proyek Fase 1. Total awal yang didokumentasikan adalah 3.179 segmen dari 20 penutur. Split mengecualikan delapan segmen yang lebih panjang dari 30 detik.",
        ]),
        ("3. Teknik Pemodelan ASR", [
            "Sistem menggunakan model audio-language Qwen2-Audio-7B-Instruct. Model menerima audio beserta instruksi transkripsi dalam format percakapan. Instruksi meminta transkripsi verbatim Bahasa Sunda, mempertahankan pengulangan dan code-switching, serta tidak menerjemahkan ujaran.",
        ]),
        ("4. Arsitektur dan Konfigurasi Model", [
            f"Model dasar: {config.get('base_model', DEFAULT_MODEL)}. Pelatihan menggunakan adapter LoRA pada proyeksi perhatian q_proj, k_proj, v_proj, dan o_proj. Opsi 4-bit menggunakan NF4 dengan double quantization. Versi pustaka aktual dicatat pada hasil eksperimen.",
        ]),
        ("5. Implementasi dan Preprocessing", [
            "Audio diproses sebagai WAV mono dengan laju sampling 16 kHz. Teks dinormalisasi menjadi huruf kecil, tag nonverbal dan tanda baca dibersihkan, lalu spasi dirapikan. Partisi dilakukan berdasarkan identitas penutur untuk mencegah kebocoran antara training, validation, dan testing.",
        ]),
        ("6. Skenario Eksperimen", [
            "Eksperimen pertama mengevaluasi model pretrained zero-shot. Prompt dipilih dengan WER pada sampel validation. Eksperimen kedua memakai LoRA dengan learning rate 1e-4, rank 16, alpha 32, dan tiga epoch. Eksperimen ketiga mengubah learning rate menjadi 2e-4 dan menggunakan empat epoch. Checkpoint dipilih berdasarkan loss validation terendah.",
        ]),
        ("7. Hasil dan Evaluasi", [
            "WER dan CER dihitung pada test set yang sama untuk setiap skenario. Hasil aktual ditambahkan otomatis jika berkas perbandingan tersedia.",
        ]),
        ("8. Analisis Kesalahan", [
            "Sampel error terbaik, moderat, dan terburuk dipilih untuk ditinjau. Gunakan kolom review_category dan review_notes pada error_analysis_samples.csv untuk mencatat bias terjemahan atau code-switching, variasi penutur dan dialek, kualitas rekaman, serta kata langka atau disfluensi. Ringkasan kuantitatif per penutur, kualitas, lingkungan, dan sumber tersedia pada error_analysis_summary.csv.",
        ]),
        ("9. Kesimpulan dan Keterbatasan", [
            conclusion_text + " Keterbatasan yang perlu dibahas meliputi ukuran korpus, variasi dialek dan perangkat, kualitas audio, ketergantungan pada sumber daya GPU, serta kemungkinan bias model terhadap Bahasa Indonesia.",
        ]),
        ("10. Saran Perbaikan", [
            "Pengembangan berikutnya dapat menambah penutur dan variasi lingkungan rekaman, menguji normalisasi audio dan pemangkasan senyap sebagai eksperimen terkontrol, memperbaiki prompt, serta menguji model pada korpus eksternal yang tetap mempertahankan pemisahan penutur.",
        ]),
        ("11. Referensi", [
            "Chu, Y. et al. Qwen2-Audio Technical Report. https://arxiv.org/abs/2407.10759",
            "Hugging Face Transformers, dokumentasi Qwen2-Audio. https://huggingface.co/docs/transformers/model_doc/qwen2_audio",
            "Hugging Face PEFT, dokumentasi LoRA. https://huggingface.co/docs/peft/package_reference/lora",
            "Korpus Fase 1 Kelompok 2. https://github.com/rafenmaxxx/Korpus_Bahasa_Sunda",
            "Korpus Fase 1 Kelompok 9. https://github.com/BagasNoor/IF_4071_Repository_Corpus_Sunda",
        ]),
        ("12. Tautan Repositori", [repository_url()]),
    ]

    story.extend([
        Paragraph("Ringkasan Korpus", styles["Chapter"]),
        make_table(source_rows, [6 * cm, 4 * cm, 5 * cm], style_map),
        Spacer(1, 8),
        Paragraph("Ringkasan Split", styles["Chapter"]),
        make_table(split_rows, [4 * cm, 3 * cm, 3 * cm, 5 * cm], style_map),
    ])

    for title, paragraphs in chapters:
        story.append(Paragraph(title, styles["Chapter"]))
        for content in paragraphs:
            story.append(paragraph(content, styles["BodyTextSmall"]))
        if title.startswith("4."):
            story.append(make_table(config_rows, [2.5 * cm, 2 * cm, 1.7 * cm, 1.5 * cm, 1.5 * cm, 3.8 * cm], style_map))
        if title.startswith("7."):
            story.append(make_table(metric_rows, [3 * cm, 2.5 * cm, 2.5 * cm, 3 * cm], style_map))
            if not error_samples.empty:
                columns = [column for column in ("File", "Speaker", "clean_text", "zeroshot", "exp1", "exp2", "sample_wer", "sample_cer") if column in error_samples]
                sample_rows = [["Audio", "Speaker", "Referensi", "Zero-shot", "Exp 1", "Exp 2", "WER", "CER"]]
                for row in error_samples[columns].head(15).itertuples(index=False, name=None):
                    sample_rows.append([str(value)[:180] for value in row])
                story.append(Spacer(1, 8))
                story.append(make_table(sample_rows, [1.6 * cm, 1.1 * cm, 3.2 * cm, 2.7 * cm, 2.7 * cm, 2.7 * cm, 1.1 * cm, 1.1 * cm], style_map))

    story.extend([
        Spacer(1, 12),
        paragraph(f"Jumlah sampel uji yang dievaluasi: {evaluation.get('test_samples', len(test))}.", styles["BodyTextSmall"]),
        paragraph("Sebelum laporan dikumpulkan, isi nama dan NIM anggota serta lengkapi catatan analisis manual berdasarkan audio.", styles["BodyTextSmall"]),
    ])
    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="Laporan Tugas Besar Fase 2 Qwen2-Audio",
        author="Kelompok IF4071",
    )
    document.build(story)


def main():
    args = parse_args()
    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    build_story(output_path)
    print(f"Report generated at {output_path}")


if __name__ == "__main__":
    main()
