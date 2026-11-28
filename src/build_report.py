import argparse
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import charts
from analyze_errors import EXPERIMENTS, ROOT_DIR
from report_data import (
    ARCHITECTURE_STEPS, CORPUS_REPOSITORIES, LABELS, REFERENCES, TECHNIQUE_REASONS,
    Project, artifact_url, members, pct, repository_url, shorten,
)


TEXT_WIDTH = 17.4 * cm
NAVY = colors.HexColor("#183153")


def parse_args():
    parser = argparse.ArgumentParser(description="Build the required 12-chapter project report as a PDF.")
    parser.add_argument("--output", default="report/Laporan_Fase2_QwenAudio.pdf")
    return parser.parse_args()


def register_fonts():
    # DejaVu dibundel bersama matplotlib, tersedia di semua platform dan mendukung é serta panah.
    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, filename in (("Body", "DejaVuSans.ttf"), ("Body-Bold", "DejaVuSans-Bold.ttf"),
                           ("Body-Italic", "DejaVuSans-Oblique.ttf"), ("Body-BoldItalic", "DejaVuSans-BoldOblique.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(folder / filename)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic")


def make_styles():
    sheet = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=sheet["BodyText"], fontName="Body", fontSize=9, leading=13.5,
                          spaceAfter=6, alignment=TA_JUSTIFY)
    return {
        "title": ParagraphStyle("T", parent=sheet["Title"], fontName="Body-Bold", fontSize=18, leading=24, textColor=NAVY),
        "subtitle": ParagraphStyle("S", parent=body, fontSize=12, leading=17, alignment=TA_CENTER),
        "chapter": ParagraphStyle("H1", parent=sheet["Heading1"], fontName="Body-Bold", fontSize=13, leading=17,
                                  textColor=NAVY, spaceBefore=12, spaceAfter=7),
        "section": ParagraphStyle("H2", parent=sheet["Heading2"], fontName="Body-Bold", fontSize=10, leading=14,
                                  textColor=NAVY, spaceBefore=7, spaceAfter=4),
        "body": body,
        "bullet": ParagraphStyle("B", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=3, alignment=0),
        "caption": ParagraphStyle("C", parent=body, fontName="Body-Italic", fontSize=7.5, leading=10, alignment=0),
        "cell": ParagraphStyle("TC", parent=body, fontSize=7.2, leading=9.2, spaceAfter=0, alignment=0),
        "head": ParagraphStyle("TH", parent=body, fontName="Body-Bold", fontSize=7.2, leading=9.2, spaceAfter=0,
                               alignment=0, textColor=colors.white),
    }


class Report:
    def __init__(self):
        self.styles = make_styles()
        self.story = []
        self.tables = 0
        self.figures = 0

    def chapter(self, title):
        self.story.append(CondPageBreak(4.5 * cm))
        self.story.append(Paragraph(escape(title), self.styles["chapter"]))

    def section(self, title):
        self.story.append(CondPageBreak(3.5 * cm))
        self.story.append(Paragraph(escape(title), self.styles["section"]))

    def text(self, *paragraphs):
        for content in paragraphs:
            self.story.append(Paragraph(escape(str(content)), self.styles["body"]))

    def bullets(self, items):
        for item in items:
            self.story.append(Paragraph(escape(str(item)), self.styles["bullet"], bulletText="•"))
        self.story.append(Spacer(1, 4))

    def table(self, caption, rows, widths, group=0):
        """widths: relative column widths. group: body rows that must stay on one page."""
        self.tables += 1
        scale = TEXT_WIDTH / sum(widths)
        cells = [
            [Paragraph(escape(str(value)), self.styles["head" if r == 0 else "cell"]) for value in row]
            for r, row in enumerate(rows)
        ]
        table = Table(cells, colWidths=[w * scale for w in widths], repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#274060")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D3DF")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F9")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            *[("NOSPLIT", (0, start), (-1, start + group - 1)) for start in range(1, len(rows), group or len(rows)) if group],
        ]))
        title = Paragraph(f"Tabel {self.tables}. {escape(caption)}", self.styles["caption"])
        block = [title, table, Spacer(1, 8)]
        if len(rows) <= 14:
            self.story.append(KeepTogether(block))
        else:
            self.story.extend(block)

    def figure(self, caption, buffer):
        self.figures += 1
        width_px, height_px = PILImage.open(buffer).size
        buffer.seek(0)
        width = TEXT_WIDTH * 0.95
        self.story.append(KeepTogether([
            Image(buffer, width=width, height=width * height_px / width_px),
            Paragraph(f"Gambar {self.figures}. {escape(caption)}", self.styles["caption"]),
            Spacer(1, 6),
        ]))


def cover(report, repository):
    names = members()
    report.story.extend([
        Spacer(1, 4 * cm),
        Paragraph("Laporan Tugas Besar Fase 2", report.styles["title"]),
        Paragraph("Pengenalan Ucapan Spontan Bahasa Sunda dengan Qwen2-Audio", report.styles["subtitle"]),
        Spacer(1, 1 * cm),
        Paragraph("IF4071 Pemrosesan Ucapan<br/>Semester 1 2026/2027<br/>Institut Teknologi Bandung", report.styles["subtitle"]),
        Spacer(1, 2 * cm),
        Paragraph("<br/>".join(escape(n) for n in names) if names else "Nama anggota kelompok dan NIM: [belum diisi]", report.styles["subtitle"]),
        Spacer(1, 2 * cm),
        Paragraph(escape(repository), report.styles["subtitle"]),
        PageBreak(),
    ])


def build_report(project, report):
    repository = repository_url()
    train, validation, test = (project.splits[n] for n in ("train", "val", "test"))
    train_speakers = train.Speaker.nunique()
    total_speakers = project.metadata.Speaker.nunique()
    total = f"{len(project.metadata):,}".replace(",", ".")
    environment = project.log.get("environment", {})
    trainable = project.trainable_parameters()
    cover(report, repository)

    report.chapter("1. Pendahuluan dan Tujuan")
    report.text(
        "Bahasa Sunda memiliki penutur yang banyak, tetapi data ucapan bertranskrip yang tersedia untuk Automatic Speech Recognition (ASR) masih terbatas, terutama untuk tuturan spontan. Tuturan spontan memuat partikel, pengulangan, filler, dan campur kode yang jarang muncul pada teks tulis.",
        "Tugas ini membangun sistem ASR Bahasa Sunda dari korpus yang dikumpulkan pada Fase 1 dengan teknik Audio-Language Model. Tujuannya:",
    )
    report.bullets([
        "mengukur kemampuan Qwen2-Audio pretrained (zero-shot) pada tuturan spontan Bahasa Sunda;",
        "mengukur pengaruh fine-tuning LoRA pada dua konfigurasi pelatihan;",
        "menganalisis jenis dan sumber kesalahan pengenalan; dan",
        "memahami tantangan ASR untuk bahasa dengan sumber daya terbatas.",
    ])

    report.chapter("2. Deskripsi Korpus Bahasa Daerah")
    report.text(
        f"Korpus menggabungkan data Fase 1 Kelompok 2 dan Kelompok 9, berisi {total} segmen tuturan spontan dari {total_speakers} penutur. "
        "Audio berformat WAV mono 16 kHz 16-bit dengan transkripsi dan metadata penutur. Hanya rekaman berlabel mutu Good atau Acceptable yang dipakai. "
        "Penutur diberi identitas dengan awalan K2 atau K9 agar tidak bertabrakan setelah digabung.",
    )
    report.table("Sumber korpus", project.corpus_rows(), [3, 2.6, 1.6, 2.2, 2.4])
    report.table("Sebaran topik (jumlah segmen)", project.count_rows("Topic", "Topik"), [3.5, 1.4, 1.6, 1.4, 1.4])
    report.table("Sebaran mutu rekaman (jumlah segmen)", project.count_rows("Quality", "Mutu"), [3.5, 1.4, 1.6, 1.4, 1.4])
    report.table("Sebaran perangkat rekam (jumlah segmen)", project.count_rows("Device", "Perangkat"), [3.5, 1.4, 1.6, 1.4, 1.4])
    report.text(
        f"Durasi segmen berkisar {project.metadata.Segment_Duration.min():.2f} sampai {project.metadata.Segment_Duration.max():.2f} detik. "
        "Perangkat berlabel Unknown berarti tidak tercatat pada metadata sumber. " + project.condition_limits()
    )

    report.chapter("3. Teknik Pemodelan ASR yang Dipilih")
    report.text(
        "Teknik yang dipilih adalah Qwen-Audio / Audio-Language Model, yaitu model yang menerima audio dan instruksi teks lalu menghasilkan teks. "
        "Transkripsi diperlakukan sebagai tugas pembangkitan teks bersyarat pada audio, tanpa dekoder CTC atau language model terpisah. Alasan pemilihan:",
    )
    report.bullets(TECHNIQUE_REASONS)
    report.text(
        "Low-Rank Adaptation (LoRA) membekukan bobot pretrained W dan menambahkan pembaruan berperingkat rendah: h = Wx + (α/r) BAx, dengan r sebagai rank dan α sebagai faktor skala. "
        "Hanya matriks A dan B yang dilatih. QLoRA menggabungkan LoRA dengan bobot dasar terkuantisasi 4-bit untuk menekan kebutuhan memori GPU.",
    )

    report.chapter("4. Arsitektur dan Konfigurasi Model")
    base_model = project.config.get("base_model", "Qwen/Qwen2-Audio-7B-Instruct")
    report.text(f"Model dasar adalah {base_model}, diunduh dari Hugging Face. Alur pemrosesannya:")
    report.table("Alur kerja sistem", [["Urutan", "Komponen", "Keterangan"]] + [
        [index, step, detail] for index, (step, detail) in enumerate(ARCHITECTURE_STEPS, 1)
    ], [1.2, 4, 8])
    first = project.config.get("experiments", {}).get("exp2", {})
    report.table("Konfigurasi model dan adapter", [
        ["Parameter", "Nilai"],
        ["Rank / alpha LoRA", f"{first.get('lora_rank')} / {first.get('lora_alpha')}"],
        ["Dropout LoRA", first.get("lora_dropout")],
        ["Modul target", ", ".join(first.get("target_modules", []))],
        ["Quantization", "4-bit NF4, double quantization, komputasi bfloat16"],
        ["Parameter yang dilatih", f"{trainable:,}".replace(",", ".") + " (sekitar 0,25% dari 8,4 miliar)" if trainable else "tidak dicatat"],
    ], [4, 10])
    if trainable == 20_709_376:
        report.text(
            "Nama modul target terdapat pada decoder bahasa maupun audio encoder. Jumlah parameter terlatih sesuai dengan 32 lapisan decoder x 4 proyeksi x 131.072 (16.777.216) ditambah 32 lapisan audio encoder x 3 proyeksi x 40.960 (3.932.160). "
            "Jadi adapter melatih perhatian pada kedua komponen; proyeksi keluaran audio encoder (out_proj) tidak termasuk karena namanya berbeda."
        )

    report.chapter("5. Implementasi dan Preprocessing")
    report.section("5.1 Preprocessing audio dan teks")
    report.bullets([
        "Menggabungkan metadata dan anotasi kedua kelompok, memperbaiki salah ketik label mutu, dan menyeragamkan nama topik.",
        "Rekaman panjang Kelompok 2 dipotong menurut waktu awal dan akhir pada anotasi; data Kelompok 9 sudah tersegmentasi.",
        "Audio diubah menjadi WAV mono 16 kHz PCM 16-bit.",
        "Teks diubah menjadi huruf kecil, tag dalam kurung siku dibuang, diakritik dihapus (é menjadi e), dan tanda baca dibuang kecuali tanda hubung kata ulang.",
        "Segmen tanpa teks atau berdurasi kurang dari 0,3 detik dibuang; segmen lebih dari 30 detik tidak dimasukkan ke split.",
        "Ekstraksi log-Mel dan tokenisasi memakai processor bawaan model. Vocabulary tidak diubah. VAD dan normalisasi amplitudo tidak dipakai.",
    ])
    report.section("5.2 Pembagian data speaker-independent")
    report.table("Pembagian data", project.split_rows(), [2.2, 2.2, 6.5, 1.4, 1.4])
    report.text(
        f"Penutur dibagi tetap: {train_speakers} untuk training, {validation.Speaker.nunique()} untuk validation, dan {test.Speaker.nunique()} untuk testing, dengan jumlah laki-laki dan perempuan seimbang serta mewakili kedua kelompok sumber. Tidak ada penutur yang muncul di lebih dari satu partisi. "
        "Keterbatasannya, hasil bergantung pada penutur yang kebetulan terpilih; n-fold cross-validation antar-penutur tidak dilakukan, karena setiap fold memerlukan pelatihan ulang model 7B."
    )
    report.section("5.3 Implementasi, library, dan perangkat")
    report.text(
        "Collator menyusun percakapan berisi audio, instruksi, dan transkripsi referensi. Label token pada bagian instruksi dan padding diberi nilai -100, sehingga loss hanya dihitung pada transkripsi. "
        "Seluruh kode ditulis di folder src: preprocessing.py, split_data.py, eval_zeroshot.py, train_lora.py, inference.py, evaluate.py, dan analyze_errors.py; notebook/colab_pipeline.ipynb menjalankannya berurutan."
    )
    if environment.get("gpu"):
        report.text(f"Eksperimen dijalankan di Google Colab dengan GPU {environment['gpu']} (sekitar {environment.get('vram_gb', 0):.0f} GB VRAM).")
    report.table("Library dan framework", project.library_rows(), [3, 3.5, 7])

    report.chapter("6. Skenario Eksperimen")
    experiments = project.config.get("experiments", {})
    scenario_rows = [["Skenario", "Model", "Pelatihan"], ["Zero-shot", "pretrained", "tanpa pelatihan"]]
    for name in ("exp1", "exp2"):
        item = experiments.get(name, {})
        scenario_rows.append([LABELS[name], "pretrained + adapter LoRA", f"learning rate {item.get('learning_rate'):.0e}, {item.get('epochs')} epoch"])
    report.table("Skenario", scenario_rows, [2.5, 4.5, 6])
    report.table("Konfigurasi pelatihan (sama untuk Exp 1 dan Exp 2)", [
        ["Parameter", "Nilai"],
        ["Batch size / gradient accumulation", "1 / 8 (batch efektif 8)"],
        ["Optimizer", "AdamW 8-bit (paged_adamw_8bit)"],
        ["Penjadwalan learning rate", "linear menurun, bawaan Trainer"],
        ["Presisi dan memori", "bf16, gradient checkpointing"],
        ["Evaluasi dan checkpoint", "setiap epoch; dipilih loss validation terendah"],
    ], [5, 9])
    report.section("6.1 Pemilihan prompt")
    candidates = project.prompts.get("candidates", [])
    if candidates:
        report.table("Kandidat prompt pada sampel validation (zero-shot)", [["No.", "Prompt", "WER"]] + [
            [item["prompt_number"], item["prompt"], pct(item["wer"])] for item in candidates
        ], [0.9, 11.5, 1.4])
        selected = project.prompts.get("selected", {}).get("prompt_number")
        used = next((i["prompt_number"] for i in candidates if i["prompt"] == project.finetune_prompt), "lain")
        report.text(f"Baseline zero-shot memakai prompt {selected}, yaitu WER validation terendah. Pelatihan dan inferensi model fine-tuned memakai prompt {used}.")
    report.section("6.2 Decoding dan inferensi")
    report.text(
        "Inferensi memakai greedy decoding (tanpa sampling), maksimal 192 token baru, satu audio per batch, dalam quantization 4-bit. "
        "Pasca-pemrosesan hanya membuang awalan seperti 'transcription:' atau 'transkripsi:' pada keluaran."
    )

    report.chapter("7. Hasil dan Evaluasi")
    report.text(
        "WER = (S + D + I) / N, dengan S substitusi, D penghapusan, I penyisipan, dan N jumlah kata referensi. CER dihitung serupa pada karakter, termasuk spasi. "
        f"Keduanya dihitung secara agregat pada {len(test)} segmen uji. Referensi sudah dinormalisasi, sedangkan metrik resmi memakai prediksi apa adanya."
    )
    metric_rows = [["Skenario", "WER", "CER", "Substitusi", "Terhapus", "Tersisip", "Ujaran tepat"]]
    for name in EXPERIMENTS:
        item = project.metric(name)
        metric_rows.append([LABELS[name], pct(item.wer), pct(item.cer), item.substitutions, item.deletions, item.insertions, f"{item.exact_utterances}/{item.samples}"])
    report.table("Hasil resmi pada test set", metric_rows, [2.4, 1.5, 1.5, 1.8, 1.6, 1.6, 2])
    report.figure("Perbandingan WER dan CER", charts.metric_chart(project))
    report.bullets(project.result_findings())
    variant_rows = [["Perlakuan prediksi", *[f"{LABELS[n]} WER / CER" for n in EXPERIMENTS]]]
    for variant, label in (("raw", "Apa adanya (resmi)"), ("normalized", "Dinormalisasi seperti referensi"),
                           ("normalized_no_preamble", "Dinormalisasi, pengantar dibuang")):
        variant_rows.append([label] + [
            f"{pct(project.metric(n, variant).wer)} / {pct(project.metric(n, variant).cer)}" for n in EXPERIMENTS
        ])
    report.table("Pengaruh pasca-pemrosesan (analisis tambahan)", variant_rows, [5, 3, 3, 3])
    report.bullets(project.baseline_findings())

    report.section("7.1 Proses pelatihan")
    report.table("Ringkasan pelatihan", project.training_rows(), [1.4, 1.2, 1.1, 1.9, 2.8, 2.2])
    if project.log["experiments"]:
        report.figure("Loss validasi tiap epoch", charts.loss_chart(project))
        report.text(
            "Loss validasi turun sampai epoch terpilih lalu naik, tanda model mulai overfit. Tambahan epoch setelah titik tersebut tidak dipakai karena checkpoint terbaik yang disimpan. "
            "Nilai loss training pada log berskala jauh lebih besar daripada loss validation (diduga akumulasi gradien tidak dirata-ratakan pada log), sehingga tidak dibandingkan di sini."
        )

    report.section("7.2 Contoh hasil pengenalan")
    report.text("Contoh dipilih otomatis dari ujaran minimal lima kata menurut WER Exp 2: dua terbaik, dua di sekitar median, dan dua terburuk.")
    examples = project.examples()
    rows = [["Audio", "Referensi", "Model", "Prediksi", "WER", "CER"]]
    for index, (path, subset) in enumerate(examples.groupby("Segment_Path", sort=False), 1):
        for position, item in enumerate(subset.itertuples(index=False)):
            rows.append([
                f"{index} ({item.category})" if position == 0 else "",
                item.reference if position == 0 else "",
                LABELS[item.experiment], shorten(item.prediction), pct(item.wer), pct(item.cer),
            ])
    report.table("Contoh transkripsi", rows, [1.9, 4, 1.5, 5.2, 1.3, 1.3], group=len(EXPERIMENTS))
    report.table("Berkas audio contoh", [["No.", "Berkas"]] + [
        [index, path] for index, path in enumerate(examples.Segment_Path.drop_duplicates(), 1)
    ], [1, 12])
    demo = project.demo()
    report.section("7.3 Demonstrasi sistem")
    report.text("Satu audio dapat ditranskripsi dengan perintah berikut.", demo["command"],
                f"Referensi: {demo['reference']}. Prediksi: {demo['prediction']}.")
    if project.has_extra_experiments():
        report.section("7.4 Eksperimen tambahan: kontrol prompt dan variasi decoding")
        report.text(
            "Eksperimen tambahan mengevaluasi zero-shot menggunakan Prompt 1 (sama dengan prompt pelatihan LoRA) "
            "serta decoding beam search pada adapter Exp 2 tanpa pelatihan ulang."
        )
        report.table(
            "Perbandingan baseline dan eksperimen tambahan pada test set",
            project.extra_comparison_rows(),
            [3.2, 1.4, 1.4, 1.9, 1.6, 1.1, 1.6, 1.8],
        )
        findings = project.extra_findings()
        if findings:
            report.bullets(findings)
        diff_rows = project.extra_beam_diff_rows()
        if len(diff_rows) > 1:
            report.table(
                "Contoh perbedaan prediksi Exp 2 Greedy vs Beam Search",
                diff_rows,
                [2.2, 3.6, 3.6, 3.6, 1.8],
            )

    report.chapter("8. Analisis Kesalahan")
    report.text(
        "Analisis berikut diperoleh dari penyelarasan kata antara referensi dan prediksi. Sebelum diselaraskan, prediksi dinormalisasi dan kalimat pengantar yang terdeteksi dibuang."
    )
    report.section("8.1 Kata yang sering salah")
    report.table(f"Kesalahan terbanyak {LABELS[project.best]} (jumlah dalam kurung)", project.confusion_rows(project.best), [6, 4, 4])
    words = project.analysis["hard_words"]
    words = words[words.experiment == project.best].head(10)
    report.table(f"Kata referensi dengan kesalahan terbanyak ({LABELS[project.best]})",
                 [["Kata", "Salah", "Kemunculan di test", "Proporsi salah", "Frekuensi di train"]] + [
                     [r.word, r.errors, r.occurrences, pct(r.error_share), r.train_count] for r in words.itertuples(index=False)
                 ], [3, 1.5, 2.8, 2.4, 2.6])
    report.section("8.2 Kata langka")
    report.table("Proporsi kata referensi yang salah menurut frekuensinya di data latih", project.frequency_rows(), [4.5, 3, 2.2, 2.2, 2.2])
    report.text("Setelah fine-tuning, kata yang sering muncul di data latih jauh lebih sering dikenali dengan benar dibanding kata yang tidak pernah muncul. Angka ini tidak menghitung kata sisipan.")
    report.section("8.3 Pengaruh penutur, rekaman, dan durasi")
    report.figure("WER per penutur uji", charts.speaker_chart(project))
    report.bullets(project.speaker_findings())
    for dimension, label in (("Gender", "Gender"), ("Topic", "Topik"), ("Quality", "Mutu"), ("Source_Group", "Sumber"), ("Duration_Bucket", "Durasi")):
        wer, cer = project.group_table(dimension), project.group_table(dimension, "cer")
        report.table(f"WER / CER menurut {label.lower()}", [[label, "Segmen", *[LABELS[n] for n in EXPERIMENTS]]] + [
            [str(wer.group[i]).replace("_", " "), wer.samples[i]] + [f"{pct(wer[n][i])} / {pct(cer[n][i])}" for n in EXPERIMENTS]
            for i in range(len(wer))
        ], [3.5, 1.4, 3, 3, 3])
    report.section("8.4 Noise dan dialek")
    report.text(project.condition_limits())
    report.section("8.5 Bahasa lisan dan bentuk penulisan")
    report.bullets(project.orthography_findings())
    report.section("8.6 Perilaku model pretrained")
    report.bullets(project.baseline_findings()[:2])
    numbers = project.analysis["numbers"]
    if not numbers.empty:
        report.table("Ujaran yang memuat angka pada referensi atau prediksi (maksimal empat)", [["Model", "Referensi", "Prediksi"]] + [
            [LABELS[r.experiment], r.reference, shorten(r.prediction, 180)] for r in numbers.itertuples(index=False)
        ], [1.8, 4.5, 7.5])
    review = project.manual_review()
    if not review.empty:
        report.section("8.7 Review manual dengan audio")
        report.table("Hasil review manual", [["Audio", "Penutur", "Kategori", "Catatan"]] + [
            [Path(r.Segment_Path).name, r.Speaker, r.review_category, r.review_notes] for r in review.itertuples(index=False)
        ], [4.5, 1.6, 2.5, 6])

    report.chapter("9. Kesimpulan dan Keterbatasan")
    report.bullets(project.conclusions())
    report.section("Keterbatasan")
    report.bullets(project.limitations())

    report.chapter("10. Saran Perbaikan")
    report.bullets(project.suggestions())

    report.chapter("11. Referensi")
    for index, reference in enumerate(REFERENCES, 1):
        report.story.append(Paragraph(escape(reference), report.styles["bullet"], bulletText=f"{index}."))

    report.chapter("12. Tautan Repositori")
    links = [["Isi", "Tautan"], ["Folder tugas besar (source code, hasil, split)", repository]]
    if artifact_url():
        links.append(["Model hasil fine-tuning (adapter LoRA) dan arsip audio", artifact_url()])
    links.extend([f"Korpus Fase 1 {name.replace('_', ' ')}", url] for name, url in CORPUS_REPOSITORIES.items())
    report.table("Tautan", links, [4.5, 9.5])


def main():
    args = parse_args()
    output = Path(args.output)
    output = output if output.is_absolute() else ROOT_DIR / output
    output.parent.mkdir(parents=True, exist_ok=True)
    register_fonts()
    report = Report()
    build_report(Project(), report)

    def page_number(canvas, document):
        if document.page > 1:
            canvas.setFont("Body", 7.5)
            canvas.drawRightString(A4[0] - 1.8 * cm, 0.9 * cm, str(document.page))

    SimpleDocTemplate(
        str(output), pagesize=A4, rightMargin=1.8 * cm, leftMargin=1.8 * cm, topMargin=1.6 * cm,
        bottomMargin=1.6 * cm, title="Laporan Tugas Besar Fase 2 Qwen2-Audio", author="Kelompok IF4071",
    ).build(report.story, onFirstPage=page_number, onLaterPages=page_number)
    print(f"Report generated at {output}")


if __name__ == "__main__":
    main()
