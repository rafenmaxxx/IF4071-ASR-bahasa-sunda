"""Build the project report as a PDF that follows the group's report template."""

import argparse
import re
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Frame, Image, Indenter, KeepTogether, PageBreak, PageTemplate, Paragraph, Spacer,
    Table, TableStyle,
)
from reportlab.platypus import tableofcontents

import charts
from analyze_errors import EXPERIMENTS, ROOT_DIR
from report_data import (
    ARCHITECTURE_STEPS, CODE_FILES, GROUP_STATEMENT, CORPUS_REPOSITORIES, LABELS, PREPROCESSING_STEPS, REFERENCES, TECHNIQUE_REASONS,
    Project, artifact_url, group_name, members, num, pct, repository_url, shorten, thousands, title_case,
)


PAGE_WIDTH, PAGE_HEIGHT = letter
# Ukuran halaman mengikuti templat laporan
MARGIN = 72
RIGHT_MARGIN = 69      # teks templat berakhir di 543 pt
TEXT_WIDTH = PAGE_WIDTH - MARGIN - RIGHT_MARGIN
TABLE_INSET = 3        # tabel templat berakhir di 540 pt
FIRST_LINE = 36        # indentasi baris pertama paragraf pembuka
TEXT_INDENT = 31.5     # isi di bawah subbab
BLOCK_INDENT = 36      # tabel dan gambar di dalam subbab
LIST_NUMBER, LIST_TEXT = 54, 72   # daftar bernomor, satu tab lebih ke kanan dari templat
SINGLE = 13.8          # spasi tunggal 12 pt, dipakai di dalam tabel
LEADING = 15.9         # spasi 1,15 untuk isi 12 pt
LINK = "#1155cc"
DURATION_NAMES = {"<=2 s": "Sampai 2 detik", "2-5 s": "2 sampai 5 detik", "5-10 s": "5 sampai 10 detik", "10-30 s": "Di atas 10 detik"}


def parse_args():
    parser = argparse.ArgumentParser(description="Build the project report as a PDF.")
    parser.add_argument("--output", default="report/Laporan_Fase2_QwenAudio.pdf")
    return parser.parse_args()


def register_fonts():
    """Times New Roman, Courier New and Cambria Math as in the template, with bundled fallbacks."""
    windows = Path("C:/Windows/Fonts")
    bundled = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    times = ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")
    if all((windows / name).is_file() for name in times):
        files = [windows / name for name in times]
    else:
        files = [bundled / f"DejaVuSerif{suffix}.ttf" for suffix in ("", "-Bold", "-Italic", "-BoldItalic")]
    for name, path in zip(("Body", "Body-Bold", "Body-Italic", "Body-BoldItalic"), files):
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic")
    courier = windows / "cour.ttf"
    pdfmetrics.registerFont(TTFont("Mono", str(courier if courier.is_file() else bundled / "DejaVuSansMono.ttf")))
    cambria = windows / "cambria.ttc"
    if cambria.is_file():
        pdfmetrics.registerFont(TTFont("Math", str(cambria), subfontIndex=1))
    else:
        pdfmetrics.registerFont(TTFont("Math", str(bundled / "DejaVuSerif.ttf")))


def rich(text):
    """Escape for ReportLab and turn *foreign terms* into italics."""
    return re.sub(r"\*(.+?)\*", r"<i>\1</i>", escape(str(text)))


def plain(text):
    return str(text).replace("*", "")


def make_styles():
    body = ParagraphStyle("body", fontName="Body", fontSize=12, leading=LEADING, spaceAfter=12, alignment=TA_JUSTIFY)
    center = ParagraphStyle("center", parent=body, alignment=TA_CENTER)
    heading = ParagraphStyle("heading", parent=body, alignment=TA_LEFT)
    return {
        "body": body,
        "chapter": ParagraphStyle("chapter", parent=center, fontName="Body-Bold", fontSize=18, leading=23.8, spaceAfter=6.4),
        "section": ParagraphStyle("section", parent=heading, fontName="Body-Bold", fontSize=15, leading=19.8,
                                  leftIndent=36, bulletIndent=0, bulletFontName="Body-Bold", bulletFontSize=15,
                                  spaceBefore=4, spaceAfter=10),
        "subsection": ParagraphStyle("subsection", parent=heading, fontName="Body-Bold", fontSize=14, leading=18.5,
                                     textColor=colors.HexColor("#434343"), leftIndent=TEXT_INDENT + 36, bulletIndent=18,
                                     bulletFontName="Body-Bold", bulletFontSize=14, spaceBefore=4, spaceAfter=12),
        "plain_section": ParagraphStyle("plain_section", parent=heading, fontName="Body-Bold", spaceBefore=4),
        "caption": ParagraphStyle("caption", parent=center, fontName="Body-Bold", spaceAfter=13.6),
        "figure_caption": ParagraphStyle("figure_caption", parent=center, spaceAfter=16),
        "formula": ParagraphStyle("formula", parent=center, fontName="Math"),
        "code": ParagraphStyle("code", parent=heading, fontName="Mono"),
    }


def draw_cover(canvas):
    """Cover page with the same baselines as the template."""
    center = MARGIN + TEXT_WIDTH / 2

    def line(baseline, text, size=16, bold=True):
        canvas.setFont("Body-Bold" if bold else "Body", size)
        canvas.drawCentredString(center, PAGE_HEIGHT - baseline, text)

    line(87.3, "IF4071 PEMROSESAN UCAPAN")
    line(108.3, "LAPORAN TUGAS BESAR FASE 2")
    line(129.3, "SISTEM PENGENAL UCAPAN BAHASA SUNDA")
    canvas.drawImage(str(ROOT_DIR / "report" / "assets" / "logo_itb.png"), 194, PAGE_HEIGHT - 364, 224, 224, mask="auto")
    line(399.3, "Disusun oleh")
    line(441.3, group_name())
    canvas.setFont("Body", 12)
    for index, member in enumerate(members()):
        y = PAGE_HEIGHT - (461.7 + index * 21.7)
        canvas.drawString(202, y, member["name"])
        canvas.drawString(361, y, member["nim"])
    for index, text in enumerate(("PROGRAM STUDI TEKNIK INFORMATIKA", "SEKOLAH TEKNIK ELEKTRO DAN INFORMATIKA",
                                  "INSTITUT TEKNOLOGI BANDUNG", "JL. GANESA 10, BANDUNG 40132", "2026")):
        line(622.3 + index * 20.8, text)


class ReportDocument(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=letter, title="Laporan Tugas Besar Fase 2", author="Kelompok IF4071")
        # Baseline baris pertama disamakan dengan templat
        frame = Frame(MARGIN, MARGIN, TEXT_WIDTH, PAGE_HEIGHT - 2 * MARGIN + 1, 0, 0, 0, 0)
        self.addPageTemplates([PageTemplate("page", [frame], onPage=self.draw_page)])

    @staticmethod
    def draw_page(canvas, document):
        if document.page == 1:
            draw_cover(canvas)

    def afterFlowable(self, flowable):
        entry = getattr(flowable, "toc_entry", None)
        if entry:
            level, text = entry
            key = f"toc-{level}-{abs(hash(text))}"
            self.canv.bookmarkPage(key)
            self.notify("TOCEntry", (level, escape(text), self.page, key))


class Report:
    def __init__(self):
        self.styles = make_styles()
        self.story = [Spacer(1, 1)]  # tempat untuk halaman sampul
        self.number = ""
        self.table_count = 0
        self.figure_count = 0
        self.indent = 0
        self.block_indent = 0
        self._after_heading = False

    # Judul
    def _heading(self, text, style, level, bullet=None, label=None):
        chosen = self.styles[style]
        if self._after_heading:
            chosen = ParagraphStyle("stacked", parent=chosen, spaceBefore=0)
        paragraph = Paragraph(rich(text), chosen, bulletText=bullet)
        paragraph.toc_entry = (level, plain(label or text))
        self.story.append(paragraph)
        self._after_heading = True

    def _append(self, *flowables):
        self.story.extend(flowables)
        self._after_heading = False

    def chapter(self, title):
        self.story.append(PageBreak())
        self.number, self.table_count, self.indent, self.block_indent = "", 0, 0, 0
        self._after_heading = False
        self._heading(title, "chapter", 0)

    def _numbered_heading(self, number, title, style, level, room):
        if not self._after_heading:
            self.story.append(CondPageBreak(room))
        self.number, self.table_count = number, 0
        self.indent, self.block_indent = TEXT_INDENT, BLOCK_INDENT
        self._heading(title, style, level, f"{number}.", f"{number}. {title}")

    def section(self, number, title):
        self._numbered_heading(number, title, "section", 1, 120)

    def subsection(self, number, title):
        self._numbered_heading(number, title, "subsection", 2, 100)

    def plain_section(self, title):
        self.story.append(CondPageBreak(90))
        self._heading(title, "plain_section", 3)

    # Isi
    def _style(self, **changes):
        return ParagraphStyle("local", parent=self.styles["body"], **changes)

    def text(self, *paragraphs, first_line=False):
        style = self._style(leftIndent=self.indent, firstLineIndent=FIRST_LINE if first_line else 0)
        for content in paragraphs:
            self._append(Paragraph(rich(content), style))

    def numbered(self, items):
        """Items are strings or (title, explanation) pairs."""
        number = self._style(leftIndent=LIST_TEXT, bulletIndent=LIST_NUMBER, bulletFontName="Body", bulletFontSize=12)
        detail = self._style(leftIndent=LIST_TEXT)
        for index, item in enumerate(items, 1):
            if isinstance(item, tuple):
                title = Paragraph(f"<b>{rich(item[0])}</b>", number, bulletText=f"{index}.")
                self._append(KeepTogether([title, Paragraph(rich(item[1]), detail)]))
            else:
                tight = ParagraphStyle("item", parent=number, spaceAfter=0 if index < len(items) else 12)
                self._append(Paragraph(rich(item), tight, bulletText=f"{index}."))

    def formula(self, text):
        self._append(Paragraph(escape(text), self.styles["formula"]))

    def code(self, text):
        self._append(Paragraph(escape(text), ParagraphStyle("c", parent=self.styles["code"], leftIndent=self.indent)))

    def table(self, caption, rows, widths, spans=(), group=0):
        """widths are relative. group keeps that many body rows on the same page."""
        self.table_count += 1
        width = TEXT_WIDTH - self.block_indent - TABLE_INSET
        scale = width / sum(widths)
        cell = ParagraphStyle("cell", fontName="Body", fontSize=12, leading=SINGLE, alignment=TA_LEFT)
        head = ParagraphStyle("head", parent=cell, alignment=TA_CENTER)
        cells = [[Paragraph(rich(value), head if r == 0 else cell) for value in row] for r, row in enumerate(rows)]
        table = Table(cells, colWidths=[w * scale for w in widths], repeatRows=1, hAlign="RIGHT")
        commands = table_commands() + [("SPAN", start, end) for start, end in spans]
        if group:
            commands += [("NOSPLIT", (0, start), (-1, start + group - 1)) for start in range(1, len(rows), group)]
        table.setStyle(TableStyle(commands))
        table.spaceAfter = 12  # jarak setelah tabel
        label = f"Tabel {self.number}.{self.table_count}." if self.number else f"Tabel {self.table_count}."
        title = Paragraph(f"{label} {rich(caption)}",
                          ParagraphStyle("cap", parent=self.styles["caption"], leftIndent=self.block_indent))
        placed = [Indenter(right=TABLE_INSET), table, Indenter(right=-TABLE_INSET)]
        if len(rows) <= 14:
            self._append(KeepTogether([title, *placed]))
        else:
            self._append(CondPageBreak(140), title, *placed)

    def figure(self, caption, buffer, share=1.0):
        self.figure_count += 1
        width_px, height_px = PILImage.open(buffer).size
        buffer.seek(0)
        width = (TEXT_WIDTH - self.block_indent) * share
        image = Image(buffer, width=width, height=width * height_px / width_px)
        image.hAlign = "RIGHT" if self.block_indent else "CENTER"
        label = Paragraph(f"Gambar {self.figure_count}. {rich(caption)}",
                          ParagraphStyle("fig", parent=self.styles["figure_caption"], leftIndent=self.block_indent))
        self._append(KeepTogether([image, Spacer(1, 4), label]))


def table_commands():
    return [
        ("GRID", (0, 0), (-1, -1), 1, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f3f3f3")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.2), ("RIGHTPADDING", (0, 0), (-1, -1), 5.2),
        ("TOPPADDING", (0, 0), (-1, -1), 4.4), ("BOTTOMPADDING", (0, 0), (-1, -1), 6.8),
    ]


def tight_dots():
    """Use closely spaced leader dots as in the template."""
    original = tableofcontents.drawPageNumbers
    if getattr(original, "tight", False):
        return

    def draw(canvas, style, pages, width, height, dot=" . ", formatter=None):
        original(canvas, style, pages, width, height, "." if dot == " . " else dot, formatter)

    draw.tight = True
    tableofcontents.drawPageNumbers = draw


def contents(report):
    tight_dots()
    report.chapter("Daftar Isi")
    no_padding = TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        *[(side, (0, 0), (-1, -1), 0) for side in ("LEFTPADDING", "RIGHTPADDING", "TOPPADDING", "BOTTOMPADDING")],
    ])
    table = tableofcontents.TableOfContents(dotsMinLevel=0, tableStyle=no_padding)
    base = ParagraphStyle("toc0", fontName="Body-Bold", fontSize=11, leading=15.6, rightIndent=18)
    table.levelStyles = [
        base,
        ParagraphStyle("toc1", parent=base, leftIndent=18),     # 2.x
        ParagraphStyle("toc2", parent=base, leftIndent=36),     # 2.x.x
        ParagraphStyle("toc3", parent=base, fontName="Body", leftIndent=18),
    ]
    report._append(table)


def introduction(project, report):
    report.chapter("Pendahuluan")
    report.text(
        "Pada Tugas Besar Fase 2 mata kuliah IF4071 Pemrosesan Ucapan, kami melanjutkan pekerjaan Fase 1 dengan membangun sistem *Automatic Speech Recognition* atau ASR untuk Bahasa Sunda. "
        "Korpus yang dipakai berisi tuturan spontan yang sudah dikumpulkan dan diberi transkripsi pada fase sebelumnya.",
        "Tuturan spontan lebih sulit dikenali daripada bacaan. Di dalamnya ada partikel, pengulangan, bunyi pengisi, dan campur kode yang jarang muncul dalam teks tertulis. "
        "Data bertranskrip untuk bahasa daerah juga masih terbatas, sehingga model harus belajar dari contoh yang sedikit.",
        "Teknik yang kami pilih adalah *Audio-Language Model* dengan model Qwen2-Audio. Model diuji dalam keadaan asli sebagai *baseline*, lalu disesuaikan melalui *fine-tuning* LoRA dengan dua konfigurasi. "
        "Ketiga hasilnya dibandingkan pada data uji yang sama.",
        first_line=True,
    )
    report.figure("Alur kerja sistem pengenal ucapan", charts.flow_chart(ARCHITECTURE_STEPS))
    report.text("Pengerjaan tugas ini memiliki tujuan sebagai berikut.")
    report.numbered([
        "Mengukur kemampuan Qwen2-Audio tanpa pelatihan tambahan pada tuturan spontan Bahasa Sunda.",
        "Mengukur pengaruh *fine-tuning* LoRA pada dua konfigurasi pelatihan.",
        "Menganalisis jenis dan sumber kesalahan pengenalan.",
        "Memahami tantangan membangun ASR untuk bahasa dengan sumber daya terbatas.",
    ])


def corpus(project, report):
    metadata = project.metadata
    speakers = metadata.drop_duplicates("Speaker")
    report.section("2.1", "Deskripsi Korpus Bahasa Sunda")
    report.text(
        f"Korpus kami merupakan gabungan data Fase 1 dari Kelompok 2 dan Kelompok 9. Totalnya {thousands(len(metadata))} segmen tuturan spontan dari {len(speakers)} penutur, "
        f"terdiri atas {(speakers.Gender == 'M').sum()} laki-laki dan {(speakers.Gender == 'F').sum()} perempuan. Seluruh audio berformat WAV mono 16 kHz 16 bit dan dilengkapi transkripsi serta metadata penutur.",
        GROUP_STATEMENT,
        "Kami hanya memakai rekaman berlabel mutu *Good* atau *Acceptable*. Setiap penutur diberi awalan K2 atau K9 supaya identitasnya tidak bentrok setelah kedua korpus digabung.",
    )
    report.table("Sumber korpus", project.corpus_rows(), [2.2, 1.4, 1.7, 1.4, 1.3, 1.4])
    report.table("Jumlah segmen menurut topik", project.count_rows("Topic", "Topik"), [2.4, 1, 1.1, 1, 1])
    report.table("Jumlah segmen menurut mutu rekaman", project.count_rows("Quality", "Mutu"), [2.4, 1, 1.1, 1, 1])
    report.table("Jumlah segmen menurut perangkat rekam", project.count_rows("Device", "Perangkat"), [2.4, 1, 1.1, 1, 1])
    report.text(
        f"Durasi segmen berada di antara {num(metadata.Segment_Duration.min(), 2)} dan {num(metadata.Segment_Duration.max(), 2)} detik. "
        "Label *Unknown* dipakai untuk rekaman tanpa keterangan perangkat. Semua rekaman dibuat di dalam ruangan."
    )


def technique(project, report):
    report.section("2.2", "Teknik Pemodelan ASR")
    report.text(
        "Teknik yang dipilih adalah *Qwen-Audio* atau *Audio-Language Model*. Model jenis ini menerima audio bersama instruksi teks, lalu menghasilkan teks. "
        "Transkripsi diperlakukan sebagai tugas menyusun teks dari audio, sehingga tidak diperlukan dekoder CTC maupun model bahasa terpisah."
    )
    report.subsection("2.2.1", "Alasan Pemilihan")
    report.numbered(TECHNIQUE_REASONS)
    report.subsection("2.2.2", "LoRA dan Quantization")
    report.text("*Low-Rank Adaptation* atau LoRA membekukan bobot asli W, lalu menambahkan koreksi berperingkat rendah. Keluaran sebuah lapisan dihitung dengan rumus berikut.")
    report.formula("h = Wx + (\u03b1 / r) BAx")
    report.text(
        "Pada rumus tersebut, r adalah *rank* dan \u03b1 adalah faktor skala. Hanya matriks A dan B yang diperbarui selama pelatihan. "
        "QLoRA menggabungkan cara ini dengan bobot dasar berpresisi 4 bit sehingga kebutuhan memori GPU turun."
    )


def architecture(project, report):
    config = project.config.get("experiments", {}).get("exp2", {})
    trainable = project.trainable_parameters()
    report.section("2.3", "Arsitektur dan Konfigurasi Model")
    report.text(
        f"Model dasar yang kami pakai adalah {project.config.get('base_model')} dari Hugging Face. Audio diubah menjadi *log-Mel spectrogram*, diproses oleh *audio encoder*, "
        "lalu diteruskan ke *decoder* bahasa bersama instruksi teks. Urutannya dirangkum pada tabel berikut."
    )
    report.table("Komponen sistem", [["Urutan", "Komponen", "Keterangan"]] + [
        [index, step, detail] for index, (step, detail) in enumerate(ARCHITECTURE_STEPS, 1)
    ], [0.9, 2.4, 4.4])
    rows = [
        ["Parameter", "Nilai"],
        ["Versi model", "Qwen2-Audio-7B-Instruct, revisi main"],
        ["Sumber unduhan", "huggingface.co/Qwen/Qwen2-Audio-7B-Instruct"],
        ["Rank LoRA", config.get("lora_rank")],
        ["Alpha LoRA", config.get("lora_alpha")],
        ["Dropout LoRA", num(config.get("lora_dropout", 0), 2)],
        ["Modul target", ", ".join(config.get("target_modules", []))],
        ["Quantization", "4 bit NF4 dengan *double quantization* dan komputasi bfloat16"],
    ]
    if trainable:
        rows.append(["Parameter dilatih", f"{thousands(trainable)} atau sekitar 0,25% dari 8,4 miliar"])
    report.table("Konfigurasi model dan adapter", rows, [2.4, 5.3])
    if trainable == 20_709_376:
        report.text(
            "Nama modul target terdapat pada *decoder* bahasa maupun *audio encoder*. Jumlah parameter yang dilatih sama dengan 16.777.216 parameter dari 32 lapisan *decoder* ditambah 3.932.160 parameter dari 32 lapisan *audio encoder*. "
            "Artinya *adapter* ikut melatih bagian atensi pada kedua komponen. Proyeksi keluaran *audio encoder* tidak ikut karena modulnya bernama out_proj."
        )


def implementation(project, report):
    environment = project.log.get("environment", {})
    test, val, train = (project.splits[n] for n in ("test", "val", "train"))
    report.section("2.4", "Implementasi dan Preprocessing")
    report.subsection("2.4.1", "Preprocessing Audio dan Teks")
    report.text("Data dari kedua kelompok disiapkan melalui tahapan berikut.")
    report.numbered([(name, detail) for name, detail, _ in PREPROCESSING_STEPS])
    report.text("Ekstraksi fitur log-Mel dan tokenisasi dikerjakan oleh *processor* bawaan model, sehingga kosakata tidak diubah. Kami tidak memakai *voice activity detection* maupun normalisasi amplitudo.")
    report.subsection("2.4.2", "Pembagian Data")
    report.text(
        f"Pembagian dilakukan berdasarkan penutur dan ditetapkan di awal. Sebanyak {train.Speaker.nunique()} penutur dipakai untuk pelatihan, {val.Speaker.nunique()} untuk validasi, dan {test.Speaker.nunique()} untuk pengujian. "
        "Jumlah laki-laki dan perempuan dibuat seimbang, dan kedua kelompok sumber hadir pada data validasi maupun uji. Tidak ada penutur yang muncul di lebih dari satu bagian."
    )
    report.text(
        "Data latih dipakai untuk *fine-tuning*. Data validasi dipakai untuk memantau *loss*, memilih *checkpoint*, dan memilih instruksi. "
        "Data uji hanya dipakai untuk evaluasi akhir. Transkripsi dan metadata tersimpan pada berkas dataset/metadata_combined.csv, "
        "sedangkan daftar segmen setiap bagian ada di folder dataset/splits bersama dokumentasinya pada split_summary.md."
    )
    report.table("Pembagian data berdasarkan penutur", project.split_rows(), [1.4, 1.1, 1.4, 1.1, 1, 2.6])
    report.text("Pembagian tetap dipilih karena *cross-validation* antar penutur memerlukan pelatihan ulang model berukuran besar pada setiap lipatan. Hasil evaluasi dengan demikian mencerminkan penutur yang terpilih sebagai data uji.")
    report.subsection("2.4.3", "Kode Program dan Library")
    gpu = environment.get("gpu")
    hardware = f" di Google Colab dengan GPU {gpu} berkapasitas sekitar {environment.get('vram_gb', 0):.0f} GB" if gpu else ""
    report.text(f"Kode program berada di folder src. Notebook colab_pipeline.ipynb menjalankan tahapannya secara berurutan{hardware}.")
    report.table("Berkas kode utama", [["Berkas", "Fungsi"]] + [list(item) for item in CODE_FILES], [2.5, 5])
    report.text(
        "Saat pelatihan, setiap contoh disusun sebagai percakapan berisi audio, instruksi, dan transkripsi acuan. "
        "Token pada bagian instruksi dan *padding* diberi label -100 sehingga *loss* hanya dihitung pada transkripsi."
    )
    report.table("Library yang digunakan", project.library_rows(), [2, 2, 3.8])


def scenarios(project, report):
    experiments = project.config.get("experiments", {})
    report.section("2.5", "Skenario Eksperimen")
    report.text("Kami menjalankan satu skenario *baseline* dan dua skenario *fine-tuning*.")
    rows = [["Skenario", "Model", "Learning rate", "Epoch", "Instruksi"],
            ["Zero-shot", "Asli", "-", "-", project.prompt_number(project.zeroshot_prompt)]]
    for name in ("exp1", "exp2"):
        item = experiments.get(name, {})
        rows.append([LABELS[name], "Adapter LoRA", f"{item.get('learning_rate'):.0e}", item.get("epochs"), project.prompt_number(project.finetune_prompt)])
    report.table("Skenario yang dibandingkan", rows, [1.8, 2, 1.8, 1, 1.2])
    report.subsection("2.5.1", "Baseline dan Pemilihan Instruksi")
    candidates = project.prompts.get("candidates", [])
    report.text(f"Tiga instruksi dicoba pada {project.prompts.get('validation_samples')} segmen validasi pertama. Instruksi dengan WER terendah dipakai untuk menguji *baseline* pada data uji.")
    report.table("Instruksi yang diuji pada data validasi", [["No", "Instruksi", "WER"]] + [
        [item["prompt_number"], item["prompt"], pct(item["wer"])] for item in candidates
    ], [0.6, 6, 1])
    report.text(
        f"Instruksi nomor {project.prompts.get('selected', {}).get('prompt_number')} memberi WER terendah sehingga dipakai pada *baseline*. "
        f"Model hasil *fine-tuning* dilatih dan diuji dengan instruksi nomor {project.prompt_number(project.finetune_prompt)}."
    )
    report.subsection("2.5.2", "Fine-tuning")
    report.text("Exp 1 dan Exp 2 berbeda pada *learning rate* dan jumlah epoch. Pengaturan lainnya dibuat sama seperti pada tabel berikut.")
    report.table("Pengaturan pelatihan", [
        ["Parameter", "Nilai"],
        ["Batch size", "1"],
        ["Gradient accumulation", "8 langkah"],
        ["Optimizer", "AdamW 8 bit"],
        ["Penjadwalan learning rate", "Turun secara linear"],
        ["Presisi", "bfloat16 dengan *gradient checkpointing*"],
        ["Pemilihan checkpoint", "*Loss* validasi terendah, diperiksa setiap epoch"],
    ], [3, 4.6])
    report.subsection("2.5.3", "Inferensi")
    report.text(
        "Inferensi memakai *greedy decoding* tanpa *sampling* dengan paling banyak 192 token baru. Setiap audio diproses satu per satu pada model 4 bit. "
        "Setelah itu kami hanya membuang kata pembuka seperti *transcription* atau transkripsi apabila muncul di awal keluaran."
    )


def results(project, report):
    test = project.splits["test"]
    report.section("2.6", "Hasil dan Evaluasi")
    report.subsection("2.6.1", "WER dan CER")
    report.text("Kinerja diukur dengan *Word Error Rate* atau WER dan *Character Error Rate* atau CER. Pada rumus berikut, S adalah jumlah kata yang tertukar, D yang terhapus, I yang tersisip, dan N jumlah seluruh kata acuan.")
    report.formula("WER = (S + D + I) / N")
    report.text(f"CER dihitung dengan cara yang sama pada tingkat karakter, termasuk spasi. Keduanya dihitung dari seluruh {len(test)} segmen uji. Transkripsi acuan sudah dinormalisasi, sedangkan prediksi dinilai apa adanya.")
    rows = [["Skenario", "WER", "CER", "Tertukar", "Terhapus", "Tersisip", "Tepat"]]
    for name in EXPERIMENTS:
        item = project.metric(name)
        rows.append([LABELS[name], pct(item.wer), pct(item.cer), thousands(item.substitutions), thousands(item.deletions), thousands(item.insertions), item.exact_utterances])
    report.table("Hasil pada data uji", rows, [1.7, 1.2, 1.1, 1.3, 1.3, 1.3, 1])
    report.text(f"Kolom Tertukar, Terhapus, dan Tersisip menunjukkan jumlah kata. Kolom Tepat menunjukkan banyaknya ujaran dari {len(test)} yang dikenali tanpa satu pun kesalahan.")
    report.figure("Perbandingan WER dan CER", charts.metric_chart(project))
    report.text(project.result_paragraph())

    report.subsection("2.6.2", "Pengaruh Pasca-pemrosesan")
    report.text("Kami juga menghitung ulang metrik setelah teks prediksi dirapikan. Hasilnya disajikan sebagai analisis tambahan.")
    rows, spans = [["Perlakuan prediksi", "Metrik", *[LABELS[n] for n in EXPERIMENTS]]], []
    for variant, label in (("raw", "Apa adanya"), ("normalized", "Dinormalisasi"), ("normalized_no_preamble", "Dinormalisasi tanpa pengantar")):
        start = len(rows)
        for metric in ("wer", "cer"):
            values = [pct(getattr(project.metric(n, variant), metric)) for n in EXPERIMENTS]
            rows.append([label if metric == "wer" else "", metric.upper(), *values])
        spans.append(((0, start), (0, start + 1)))
    report.table("Pengaruh pasca-pemrosesan terhadap metrik", rows, [2.8, 1.1, 1.3, 1.1, 1.1], spans=spans, group=2)
    report.text(project.baseline_paragraph())

    report.subsection("2.6.3", "Proses Pelatihan")
    report.table("Ringkasan pelatihan", project.training_rows(), [1.3, 1.5, 0.9, 1.3, 1.3, 1.4])
    if project.log["experiments"]:
        report.figure("Loss validasi pada setiap epoch. Titik besar menandai checkpoint terpilih", charts.loss_chart(project))
        report.text(project.training_paragraph())

    report.subsection("2.6.4", "Contoh Hasil Pengenalan")
    report.text(
        "Contoh dipilih otomatis dari ujaran yang berisi minimal lima kata dan diurutkan menurut WER Exp 2. "
        "Ujaran 1 dan 2 termasuk yang terbaik, ujaran 3 dan 4 berada di sekitar median, sedangkan ujaran 5 dan 6 termasuk yang terburuk."
    )
    examples = project.examples()
    mine = examples[examples.experiment == project.best]
    report.table(f"Contoh hasil pengenalan ucapan pada {LABELS[project.best]}",
                 [["Audio / Ujaran", "Transkripsi Referensi", "Prediksi Model", "WER", "CER"]] + [
                     [f"Audio {index}", r.reference, r.prediction, pct(r.wer), pct(r.cer)]
                     for index, r in enumerate(mine.itertuples(index=False), 1)
                 ], [1.4, 2.6, 2.6, 1.1, 1.1])
    report.text("Tabel berikut membandingkan prediksi ketiga skenario untuk ujaran yang sama.")
    rows, spans = [["No", "Sumber", "Teks", "WER", "CER"]], []
    for index, (_, subset) in enumerate(examples.groupby("Segment_Path", sort=False), 1):
        start = len(rows)
        rows.append([index, "Acuan", subset.reference.iloc[0], "-", "-"])
        for item in subset.itertuples(index=False):
            rows.append(["", LABELS[item.experiment], shorten(item.prediction), pct(item.wer), pct(item.cer)])
        spans.append(((0, start), (0, len(rows) - 1)))
    report.table("Perbandingan transkripsi tiga skenario", rows, [0.5, 1.4, 4.3, 1.1, 1.1], spans=spans, group=len(EXPERIMENTS) + 1)
    report.table("Berkas audio pada contoh", [["Audio", "Nama berkas"]] + [
        [f"Audio {index}", Path(path).name] for index, path in enumerate(examples.Segment_Path.drop_duplicates(), 1)
    ], [0.7, 6.5])

    demo = project.demo()
    report.subsection("2.6.5", "Demonstrasi Sistem")
    report.text("Satu berkas audio dapat ditranskripsi dengan menjalankan perintah berikut.")
    report.code(demo["command"])
    report.table("Hasil demonstrasi", [["Bagian", "Teks"], ["Acuan", demo["reference"]], ["Prediksi Exp 2", demo["prediction"]]], [2, 5.5])


def error_analysis(project, report):
    best = LABELS[project.best]
    report.section("2.7", "Analisis Kesalahan")
    report.text("Bagian ini disusun dengan menyelaraskan setiap kata prediksi terhadap kata acuan. Sebelum diselaraskan, prediksi dinormalisasi dan kalimat pengantar yang terdeteksi dibuang.")
    report.subsection("2.7.1", "Kata yang Sering Salah")
    report.table(f"Pasangan kata yang paling sering tertukar pada {best}", [["Kata acuan", "Prediksi", "Jumlah"]] + [
        [r.reference, r.prediction, r.count] for r in project.confusions("substitution").itertuples(index=False)
    ], [3, 3, 1.2])
    deleted = list(project.confusions("deletion", 8).itertuples(index=False))
    inserted = list(project.confusions("insertion", 8).itertuples(index=False))
    report.table(f"Kata yang paling sering terhapus dan tersisip pada {best}", [["Kata terhapus", "Jumlah", "Kata tersisip", "Jumlah"]] + [
        [d.reference, d.count, i.prediction, i.count] for d, i in zip(deleted, inserted)
    ], [2.4, 1.1, 2.4, 1.1])
    report.table(f"Kata acuan dengan kesalahan terbanyak pada {best}", [["Kata", "Salah", "Muncul di data uji", "Proporsi salah", "Muncul di data latih"]] + [
        [r.word, r.errors, r.occurrences, pct(r.error_share), r.train_count] for r in project.hard_words().itertuples(index=False)
    ], [1.6, 1, 1.7, 1.5, 1.8])

    report.subsection("2.7.2", "Kata Langka")
    frequency = project.analysis["word_frequency"]
    rows = [["Kemunculan di data latih", "Kata uji", *[LABELS[n] for n in EXPERIMENTS]]]
    for label in frequency.train_frequency.drop_duplicates():
        subset = frequency[frequency.train_frequency == label].set_index("experiment")
        name = {"0 (tidak ada di train)": "Tidak pernah", "1-2": "1 sampai 2 kali", "3-10": "3 sampai 10 kali", ">10": "Lebih dari 10 kali"}[label]
        rows.append([name, thousands(subset.ref_words.iloc[0]), *[pct(subset.error_share[n]) for n in EXPERIMENTS]])
    report.table("Proporsi kata acuan yang salah menurut kemunculannya di data latih", rows, [2.8, 1.2, 1.3, 1.1, 1.1])
    report.text(project.frequency_paragraph())

    report.subsection("2.7.3", "Pengaruh Penutur, Rekaman, dan Durasi")
    report.figure("WER untuk setiap penutur uji", charts.speaker_chart(project))
    report.numbered(project.speaker_sentences())
    for metric, label in (("wer", "WER"), ("cer", "CER")):
        rows, spans = [["Kategori", "Nilai", "Segmen", *[LABELS[n] for n in EXPERIMENTS]]], []
        for dimension, title in (("Gender", "Gender"), ("Topic", "Topik"), ("Quality", "Mutu"), ("Source_Group", "Sumber"), ("Duration_Bucket", "Durasi")):
            table = project.group_table(dimension, metric)
            start = len(rows)
            for i in range(len(table)):
                value = str(table.group[i])
                value = {"F": "Perempuan", "M": "Laki-laki", **DURATION_NAMES}.get(value, title_case(value))
                rows.append([title if i == 0 else "", value, table.samples[i], *[pct(table[n][i]) for n in EXPERIMENTS]])
            spans.append(((0, start), (0, len(rows) - 1)))
        report.table(f"{label} menurut kategori data uji", rows, [1.4, 2.2, 1.1, 1.2, 1.1, 1.1], spans=spans)

    report.subsection("2.7.4", "Kondisi Rekaman, Dialek, dan Aksen")
    report.text(project.recording_conditions(), project.accent_paragraph())

    report.subsection("2.7.5", "Bahasa Lisan dan Bentuk Tulisan")
    report.text(f"Sebagian kesalahan muncul karena bahasa lisan bisa ditulis dengan lebih dari satu cara. Hal berikut ditemukan pada keluaran {best}.")
    report.numbered(project.orthography_findings())
    numbers = project.analysis["numbers"]
    if not numbers.empty:
        rows, spans = [["Sumber", "Teks"]], []
        for _, subset in numbers.groupby("Segment_Path", sort=False):
            rows.append(["Acuan", subset.reference.iloc[0]])
            rows.extend([[LABELS[r.experiment], shorten(r.prediction, 170)] for r in subset.itertuples(index=False)])
        report.table("Contoh ujaran dengan angka pada acuan atau prediksi", rows, [1.6, 6], group=len(EXPERIMENTS) + 1)

    review = project.manual_review()
    if not review.empty:
        report.subsection("2.7.6", "Peninjauan Audio")
        report.table("Hasil peninjauan audio", [["Audio", "Penutur", "Kategori", "Catatan"]] + [
            [Path(r.Segment_Path).name, r.Speaker, r.review_category, r.review_notes] for r in review.itertuples(index=False)
        ], [2.6, 1.2, 1.4, 2.6])


def closing(project, report):
    report.chapter("Kesimpulan dan Saran")
    report.plain_section("Kesimpulan")
    report.text(*project.conclusion_paragraphs(), first_line=True)
    report.plain_section("Keterbatasan")
    report.text("Pengerjaan tugas ini memiliki keterbatasan berikut.")
    report.numbered(project.limitations())
    report.plain_section("Saran Perbaikan")
    report.text("Untuk pengembangan selanjutnya, kami menyarankan beberapa hal berikut.")
    report.numbered(project.suggestions())

    report.chapter("Pembagian Tugas")
    cell = ParagraphStyle("task", fontName="Body", fontSize=12, leading=LEADING, alignment=TA_LEFT)
    strong = ParagraphStyle("task_bold", parent=cell, fontName="Body-Bold", alignment=TA_CENTER)
    rows = [[Paragraph(text, strong) for text in ("NIM", "Nama", "Deskripsi Tugas")]]
    item = ParagraphStyle("task_item", parent=cell, leftIndent=12, bulletIndent=0, bulletFontName="Body", bulletFontSize=12)

    def task_list(text):
        parts = [part.strip() for part in text.split("|") if part.strip()]
        if len(parts) < 2:
            return Paragraph(rich(text), cell)
        return [Paragraph(rich(part), item, bulletText="•") for part in parts]

    rows += [[Paragraph(escape(m["nim"]), strong), Paragraph(escape(m["name"]), strong), task_list(m["task"])]
             for m in members()]
    tasks = Table(rows, colWidths=[72, 80, 288], hAlign="LEFT", spaceBefore=12)
    tasks.setStyle(TableStyle(table_commands() + [
        ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
    ]))
    report._append(tasks)

    report.chapter("Referensi")
    entry = ParagraphStyle("ref", parent=report.styles["body"], alignment=TA_LEFT, leftIndent=LIST_TEXT,
                           bulletIndent=LIST_NUMBER, bulletFontName="Body", bulletFontSize=12, spaceAfter=0)
    for index, (text, url) in enumerate(REFERENCES, 1):
        markup = f'{rich(text)} Tersedia di <link href="{escape(url)}" color="{LINK}"><u>{escape(url)}</u></link>'
        report._append(Paragraph(markup, entry, bulletText=f"{index}."))

    report.chapter("Tautan Repositori")
    report.text("Seluruh berkas tugas besar dapat diakses melalui tautan berikut.")
    links = [("Folder tugas besar berisi kode, hasil, dan pembagian data", repository_url())]
    if artifact_url():
        links.append(("Adapter LoRA hasil pelatihan dan arsip audio", artifact_url()))
    links.extend((f"Korpus Fase 1 {title_case(name)}", url) for name, url in CORPUS_REPOSITORIES.items())
    spaced = ParagraphStyle("link", parent=entry, spaceAfter=12)
    for index, (title, url) in enumerate(links, 1):
        markup = f'<b>{escape(title)}</b><br/><link href="{escape(url)}" color="{LINK}"><u>{escape(url)}</u></link>'
        report._append(Paragraph(markup, spaced, bulletText=f"{index}."))


def main():
    args = parse_args()
    output = Path(args.output)
    output = output if output.is_absolute() else ROOT_DIR / output
    output.parent.mkdir(parents=True, exist_ok=True)
    register_fonts()
    project = Project()
    report = Report()
    contents(report)
    introduction(project, report)
    report.chapter("Pembahasan")
    for build in (corpus, technique, architecture, implementation, scenarios, results, error_analysis):
        build(project, report)
    closing(project, report)
    ReportDocument(output).multiBuild(report.story)
    print(f"Report generated at {output}")


if __name__ == "__main__":
    main()
