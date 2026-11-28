"""Data and wording shared by the report and the presentation.

Words wrapped in *asterisks* are foreign terms printed in italics.
"""

import json
import re
import subprocess

import pandas as pd

from analyze_errors import DURATION_LABELS, EXPERIMENTS, ROOT_DIR, run_analysis


LABELS = {"zeroshot": "Zero-shot", "exp1": "Exp 1", "exp2": "Exp 2"}
# Satu warna tetap untuk setiap skenario
COLORS = {"zeroshot": "#2a78d6", "exp1": "#eb6834", "exp2": "#1baf7a"}
FALLBACK_REPOSITORY = "https://github.com/rafenmaxxx/IF4071-ASR-bahasa-sunda"
CORPUS_REPOSITORIES = {
    "Kelompok_2": "https://github.com/rafenmaxxx/Korpus_Bahasa_Sunda",
    "Kelompok_9": "https://github.com/BagasNoor/IF_4071_Repository_Corpus_Sunda",
}

GROUP_STATEMENT = (
    "Kelompok kami adalah Kelompok 2 pada Fase 1. Kelompok 9 memilih bahasa Sunda dan teknik *Audio-Language Model* "
    "yang sama, sehingga korpus kedua kelompok digabungkan."
)

TECHNIQUE_REASONS = [
    ("Sudah dilatih awal", "Qwen2-Audio sudah belajar dari data audio berskala besar. Korpus kami yang kecil cukup dipakai untuk menyesuaikan model, bukan melatihnya dari nol."),
    ("Bisa diarahkan lewat instruksi", "Instruksi teks dapat meminta transkripsi apa adanya dalam Bahasa Sunda tanpa perlu mengubah kosakata model."),
    ("Mudah dibandingkan", "Model asli bisa langsung dipakai sebagai *baseline*, lalu dibandingkan dengan hasil *fine-tuning* pada data uji yang sama."),
    ("Hemat memori", "Dengan LoRA dan *quantization* 4 bit, model dengan sekitar 8,4 miliar parameter bisa dilatih memakai satu GPU."),
]

ARCHITECTURE_STEPS = [
    ("Audio masukan", "WAV mono 16 kHz, paling lama 30 detik"),
    ("Log-Mel spectrogram", "128 kanal, jendela 25 ms, geser 10 ms"),
    ("Audio encoder", "Berbasis encoder Whisper-large-v3 dengan pooling"),
    ("Proyeksi multimodal", "Fitur audio disisipkan pada posisi token audio"),
    ("Decoder Qwen 7B", "Mengolah fitur audio bersama instruksi teks"),
    ("Transkripsi", "Dihasilkan token demi token secara greedy"),
]

PREPROCESSING_STEPS = [
    ("Penggabungan data", "Metadata dan anotasi kedua kelompok digabung, salah ketik label mutu diperbaiki, dan nama topik diseragamkan.", "Kedua korpus memakai format yang berbeda"),
    ("Segmentasi", "Rekaman panjang Kelompok 2 dipotong menurut waktu pada anotasi. Data Kelompok 9 sudah berbentuk segmen.", "Model menerima satu ujaran pendek"),
    ("Format audio", "Audio diubah menjadi WAV mono 16 kHz PCM 16 bit.", "Sesuai ketentuan dan masukan model"),
    ("Normalisasi teks", "Huruf dikecilkan, lalu tag, diakritik, dan tanda baca dibuang. Tanda hubung kata ulang tetap dipertahankan.", "Ejaan kedua kelompok jadi seragam"),
    ("Penyaringan", "Segmen tanpa teks, lebih pendek dari 0,3 detik, atau lebih panjang dari 30 detik tidak dipakai.", "Menjaga mutu data latih"),
]

CODE_FILES = [
    ("preprocessing.py", "Menggabungkan korpus dan menyiapkan segmen audio"),
    ("split_data.py", "Membagi data berdasarkan penutur"),
    ("eval_zeroshot.py", "Memilih instruksi dan menguji baseline"),
    ("train_lora.py", "Menjalankan fine-tuning LoRA"),
    ("inference.py", "Mentranskripsi satu berkas audio"),
    ("evaluate.py", "Menghitung WER dan CER"),
    ("analyze_errors.py", "Menganalisis kesalahan dari prediksi"),
]

REFERENCES = [
    ("Chu, Y. et al. (2024). *Qwen2-Audio Technical Report*.", "https://arxiv.org/abs/2407.10759"),
    ("Radford, A. et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*.", "https://arxiv.org/abs/2212.04356"),
    ("Hu, E. J. et al. (2021). *LoRA, Low-Rank Adaptation of Large Language Models*.", "https://arxiv.org/abs/2106.09685"),
    ("Dettmers, T. et al. (2023). *QLoRA, Efficient Finetuning of Quantized LLMs*.", "https://arxiv.org/abs/2305.14314"),
    ("Qwen Team. *Qwen2-Audio-7B-Instruct*.", "https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct"),
    ("Hugging Face. *Dokumentasi Qwen2-Audio pada Transformers*.", "https://huggingface.co/docs/transformers/model_doc/qwen2_audio"),
    ("PyTorch Foundation. *PyTorch*.", "https://pytorch.org"),
    ("Hugging Face. *Transformers*.", "https://github.com/huggingface/transformers"),
    ("Hugging Face. *PEFT*.", "https://github.com/huggingface/peft"),
    ("Hugging Face. *Accelerate*.", "https://github.com/huggingface/accelerate"),
    ("bitsandbytes Foundation. *bitsandbytes*.", "https://github.com/bitsandbytes-foundation/bitsandbytes"),
    ("OpenAI. *tiktoken*.", "https://github.com/openai/tiktoken"),
    ("librosa Developers. *librosa*.", "https://librosa.org"),
    ("Bechtold, B. *python-soundfile*.", "https://github.com/bastibe/python-soundfile"),
    ("NumPy Developers. *NumPy*.", "https://numpy.org"),
    ("pandas Development Team. *pandas*.", "https://pandas.pydata.org"),
    ("Jitsi. *JiWER*.", "https://github.com/jitsi/jiwer"),
    ("Matplotlib Development Team. *Matplotlib*.", "https://matplotlib.org"),
    ("ReportLab. *ReportLab Open Source*.", "https://www.reportlab.com/opensource/"),
    ("lxml Developers. *lxml*.", "https://lxml.de"),
    ("Clark, J. A. et al. *Pillow*.", "https://python-pillow.org"),
    ("Kelompok 2 IF4071. *Korpus Bahasa Sunda Fase 1*.", CORPUS_REPOSITORIES["Kelompok_2"]),
    ("Kelompok 9 IF4071. *Korpus Bahasa Sunda Fase 1*.", CORPUS_REPOSITORIES["Kelompok_9"]),
]


def num(value, digits=1):
    """Indonesian decimal comma."""
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value):
    return num(value * 100) + "%"


def thousands(value):
    return f"{int(value):,}".replace(",", ".")


def title_case(value):
    return str(value).replace("_", " ")


def join_words(items):
    items = list(items)
    if len(items) < 3:
        return " dan ".join(items)
    return ", ".join(items[:-1]) + ", dan " + items[-1]


def shorten(text, limit=140):
    text = str(text)
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def read_json(path, fallback=None):
    file_path = ROOT_DIR / path
    if not file_path.is_file():
        return fallback if fallback is not None else {}
    return json.loads(file_path.read_text(encoding="utf-8"))


def read_csv(path, **kwargs):
    file_path = ROOT_DIR / path
    return pd.read_csv(file_path, **kwargs) if file_path.is_file() else pd.DataFrame()


def repository_url():
    try:
        url = subprocess.run(
            ["git", "-C", str(ROOT_DIR), "remote", "get-url", "origin"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return FALLBACK_REPOSITORY
    url = re.sub(r"//[^/@]+@", "//", url)  # buang kredensial dari URL remote
    return url[:-4] if url.endswith(".git") else url


def artifact_url():
    readme = ROOT_DIR / "README.md"
    if readme.is_file():
        match = re.search(r"https://drive\.google\.com/\S+", readme.read_text(encoding="utf-8"))
        if match:
            return match.group(0)
    return None


def group_name():
    path = ROOT_DIR / "report" / "kelompok.txt"
    return path.read_text(encoding="utf-8").strip() if path.is_file() else "[Nama Kelompok]"


def members():
    """Members from report/anggota.csv with the columns Nama, NIM and Tugas."""
    frame = read_csv("report/anggota.csv", dtype=str)
    if frame.empty or not {"Nama", "NIM"}.issubset(frame.columns):
        return [{"name": f"[Nama Anggota {i}]", "nim": "[NIM]", "task": "[Isi deskripsi tugas]"} for i in range(1, 6)]
    frame = frame.fillna("").sort_values("NIM")  # urut NIM
    return [
        {"name": row["Nama"], "nim": row["NIM"], "task": row.get("Tugas", "") or "[Isi deskripsi tugas]"}
        for row in frame.to_dict("records")
    ]


class Project:
    def __init__(self):
        self.analysis = run_analysis()
        self.metadata = read_csv("dataset/metadata_combined.csv")
        self.splits = {name: read_csv(f"dataset/splits/{name}.csv") for name in ("train", "val", "test")}
        self.comparison = read_csv("results/experiment_comparison.csv")
        self.prompts = read_json("results/prompt_selection.json")
        self.config = read_json("model/config.json")
        self.training_metrics = {n: read_json(f"results/{n}_training_metrics.json") for n in ("exp1", "exp2")}
        self.log = self.analysis["training_log"]
        self.review = read_csv("results/error_analysis_samples.csv")

        baseline = read_csv("results/zeroshot_predictions.csv")
        self.zeroshot_prompt = str(baseline["prompt"].iloc[0]) if "prompt" in baseline else ""
        self.finetune_prompt = self.config.get("experiments", {}).get("exp2", {}).get("prompt", "")

        if self.comparison.empty:
            raise FileNotFoundError("results/experiment_comparison.csv missing; run src/evaluate.py first.")
        self.official = {row.experiment: (row.wer, row.cer) for row in self.comparison.itertuples(index=False)}
        # Angka analisis harus sama dengan metrik resmi
        for name in EXPERIMENTS:
            recomputed = self.metric(name, "raw")
            if abs(recomputed.wer - self.official[name][0]) > 5e-4 or abs(recomputed.cer - self.official[name][1]) > 5e-4:
                raise ValueError(f"{name}: predictions and experiment_comparison.csv disagree; rerun src/evaluate.py.")
        self.best = min(EXPERIMENTS, key=lambda n: self.official[n])

    # Metrik
    def metric(self, experiment, variant="raw"):
        frame = self.analysis["metrics"]
        return frame[(frame.experiment == experiment) & (frame.variant == variant)].iloc[0]

    def group_table(self, dimension, value="wer"):
        frame = self.analysis["by_group"]
        subset = frame[frame.dimension == dimension]
        table = subset.pivot_table(index=["group", "samples"], columns="experiment", values=value).reset_index()
        if dimension == "Duration_Bucket":
            table = table.sort_values("group", key=lambda column: column.map(DURATION_LABELS.index)).reset_index(drop=True)
        return table

    def frequency(self, experiment):
        frame = self.analysis["word_frequency"]
        return frame[frame.experiment == experiment].set_index("train_frequency").error_share

    def confusions(self, kind, limit=10):
        frame = self.analysis["confusions"]
        return frame[(frame.experiment == self.best) & (frame["type"] == kind)].head(limit)

    def hard_words(self, limit=10):
        frame = self.analysis["hard_words"]
        return frame[frame.experiment == self.best].head(limit)

    def trainable_parameters(self):
        return self.log["experiments"].get("exp2", {}).get("trainable_parameters")

    def prompt_number(self, text):
        return next((i["prompt_number"] for i in self.prompts.get("candidates", []) if i["prompt"] == text), "-")

    def total_minutes(self):
        return self.metadata.Segment_Duration.sum() / 60

    # Tabel
    def corpus_rows(self):
        rows = [["Sumber", "Laki-laki", "Perempuan", "Segmen", "Durasi menit", "Rata-rata detik"]]
        groups = list(self.metadata.groupby("Source_Group")) + [("Gabungan", self.metadata)]
        for name, frame in groups:
            speakers = frame.drop_duplicates("Speaker")
            rows.append([
                title_case(name), int((speakers.Gender == "M").sum()), int((speakers.Gender == "F").sum()),
                thousands(len(frame)), num(frame.Segment_Duration.sum() / 60, 2), num(frame.Segment_Duration.mean(), 2),
            ])
        return rows

    def count_rows(self, column, title):
        rows = [[title, "Latih", "Validasi", "Uji", "Total"]]
        for value in self.metadata[column].value_counts().index:
            counts = [int((self.splits[n][column] == value).sum()) for n in ("train", "val", "test")]
            rows.append([title_case(value), *[thousands(c) for c in counts], thousands(sum(counts))])
        return rows

    def split_rows(self):
        rows = [["Bagian", "Laki-laki", "Perempuan", "Segmen", "Menit", "ID penutur"]]
        for label, key in (("Latih", "train"), ("Validasi", "val"), ("Uji", "test")):
            frame = self.splits[key]
            speakers = frame.drop_duplicates("Speaker")
            rows.append([
                label, int((speakers.Gender == "M").sum()), int((speakers.Gender == "F").sum()),
                thousands(len(frame)), num(frame.Segment_Duration.sum() / 60, 2),
                ", ".join(sorted(speakers.Speaker)),
            ])
        return rows

    def library_rows(self):
        versions = self.log.get("environment", {}).get("versions", {})
        usage = {
            "torch": "Komputasi dan pelatihan", "transformers": "Model, processor, dan Trainer",
            "peft": "Adapter LoRA", "accelerate": "Penempatan model saat pelatihan",
            "bitsandbytes": "Quantization 4 bit dan optimizer 8 bit", "jiwer": "Perhitungan WER dan CER",
            "librosa": "Mengubah sampling rate", "soundfile": "Membaca dan menulis WAV", "pandas": "Pengolahan tabel data",
        }
        required = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8")
        minimum = dict(re.findall(r"^([\w-]+)>=([\d.]+)", required, re.MULTILINE))
        rows = [["Library", "Versi", "Kegunaan"]]
        for name, purpose in usage.items():
            rows.append([name, versions.get(name, f"{minimum.get(name, '-')} ke atas"), purpose])
        return rows

    def training_rows(self):
        rows = [["Skenario", "Learning rate", "Epoch", "Epoch terpilih", "Loss validasi", "Lama pelatihan"]]
        for name in ("exp1", "exp2"):
            setting = self.config.get("experiments", {}).get(name, {})
            log = self.log["experiments"].get(name, {})
            seconds = log.get("train_runtime_seconds")
            rows.append([
                LABELS[name], f"{setting.get('learning_rate', float('nan')):.0e}", setting.get("epochs", "-"),
                log.get("best_epoch", "-"), num(self.training_metrics[name].get("eval_loss", float("nan")), 4),
                f"{num(seconds / 3600, 2)} jam" if seconds else "-",
            ])
        return rows

    # Narasi
    def result_paragraph(self):
        zero, one, two = (self.official[n] for n in EXPERIMENTS)
        best = self.official[self.best]
        speakers = self.group_table("Speaker")
        better = int((speakers.exp2 < speakers.exp1).sum())
        return (
            f"Hasil terbaik diperoleh {LABELS[self.best]} dengan WER {pct(best[0])} dan CER {pct(best[1])}. "
            f"Dibanding *baseline* yang WER-nya {pct(zero[0])}, *fine-tuning* menurunkan WER sebesar {num((zero[0] - best[0]) * 100)} poin persentase. "
            f"Selisih antara Exp 1 dan Exp 2 jauh lebih kecil, yaitu {num((one[0] - two[0]) * 100)} poin pada WER dan {num((one[1] - two[1]) * 100, 2)} poin pada CER. "
            f"Jika dilihat per penutur, Exp 2 lebih baik pada {better} dari {len(speakers)} penutur uji."
        )

    def baseline_paragraph(self):
        raw, normalized, stripped = (self.metric("zeroshot", v) for v in ("raw", "normalized", "normalized_no_preamble"))
        return (
            f"WER *baseline* melebihi 100% karena jumlah kesalahannya lebih banyak daripada jumlah kata acuan, terutama akibat kata tersisip. "
            f"Sebanyak {raw.preamble_count} dari {raw.samples} prediksinya juga dibuka dengan kalimat pengantar berbahasa Inggris, padahal instruksinya meminta transkripsi saja. "
            f"Setelah teks prediksi dinormalisasi, WER *baseline* turun menjadi {pct(normalized.wer)}. "
            f"Jika kalimat pengantar yang terdeteksi ikut dibuang, nilainya menjadi {pct(stripped.wer)}. "
            "Angka model hasil *fine-tuning* hampir tidak berubah, sehingga urutan peringkatnya tetap sama."
        )

    def training_paragraph(self):
        return (
            "Pada kedua percobaan, *loss* validasi turun sampai epoch terpilih lalu naik lagi. Ini tanda model mulai *overfitting*. "
            "Model yang dipakai untuk pengujian adalah *checkpoint* dengan *loss* validasi terendah."
        )

    def frequency_paragraph(self):
        mine = self.frequency(self.best)
        return (
            f"Kata yang tidak pernah muncul di data latih salah dikenali pada {pct(mine.iloc[0])} kemunculannya. "
            f"Untuk kata yang muncul lebih dari sepuluh kali, angkanya hanya {pct(mine.iloc[-1])}. "
            "Perbedaan ini menunjukkan bahwa *fine-tuning* sangat bergantung pada kosakata yang tersedia saat pelatihan. Kata tersisip tidak ikut dihitung pada tabel tersebut."
        )

    def orthography_findings(self):
        """Findings on spoken and written forms with their counts."""
        findings = []
        confusions = self.analysis["confusions"]
        mine = confusions[confusions.experiment == self.best]

        def count(reference, prediction):
            subset = mine[(mine["type"] == "substitution") & (mine.reference == reference) & (mine.prediction == prediction)]
            return int(subset["count"].sum())

        pairs = [(a, b, count(a, b)) for a, b in (("kitu", "gitu"), ("seeur", "seueur"), ("jeng", "jeung"), ("naik", "naek"))]
        pairs = [f"kata {a} ditulis {b} sebanyak {n} kali" for a, b, n in pairs if n]
        if pairs:
            findings.append(("Variasi ejaan", "Sebagian kesalahan berupa perbedaan ejaan atau lafal. Contohnya " + join_words(pairs) + "."))
        spacing = int(self.metric(self.best).spacing_only_utterances)
        if spacing:
            findings.append(("Pemenggalan kata", f"Ada {spacing} ujaran yang hanya berbeda pada spasi atau tanda hubung."))
        words = self.analysis["hard_words"]
        words = words[words.experiment == self.best].set_index("word")
        if "na" in words.index:
            row = words.loc["na"]
            findings.append(("Partikel na", f"Partikel na yang ditulis terpisah salah pada {int(row.errors)} dari {int(row.occurrences)} kemunculan. Model cenderung menempelkannya pada kata sebelumnya."))
        if "e" in words.index and words.loc["e"].train_count == 0:
            row = words.loc["e"]
            findings.append(("Bunyi pengisi", f"Bunyi pengisi e tidak pernah muncul di data latih. Di data uji, bunyi ini salah pada {int(row.errors)} dari {int(row.occurrences)} kemunculan."))
        number_count = self.analysis["number_utterances"]
        if number_count:
            findings.append(("Penulisan angka", f"Pada {number_count} ujaran ada angka di acuan atau prediksi. Contohnya tahun 2025 pada acuan ditulis model sebagai dua ribu dua lima."))
        return findings

    def speaker_sentences(self):
        speakers = self.group_table("Speaker").sort_values(self.best)
        easy, hard = speakers.iloc[0], speakers.iloc[-1]
        gender = self.group_table("Gender").set_index("group")
        quality = self.group_table("Quality").set_index("group")
        duration = self.group_table("Duration_Bucket").set_index("group")
        counts = self.splits["test"].drop_duplicates("Speaker").Gender.value_counts()
        items = [("Penutur", f"WER {LABELS[self.best]} berkisar dari {pct(easy[self.best])} pada {easy.group} sampai {pct(hard[self.best])} pada {hard.group}.")]
        if {"F", "M"}.issubset(gender.index):
            items.append(("Gender", f"WER penutur perempuan {pct(gender[self.best]['F'])} dan laki-laki {pct(gender[self.best]['M'])}. Data uji berisi {counts.get('F', 0)} perempuan dan {counts.get('M', 0)} laki-laki, sehingga selisih ini juga mencerminkan perbedaan antar penutur."))
        if {"Good", "Acceptable"}.issubset(quality.index):
            items.append(("Mutu rekaman", f"Rekaman berlabel Good menghasilkan WER {pct(quality[self.best]['Good'])}, sedangkan Acceptable {pct(quality[self.best]['Acceptable'])}."))
        if "<=2 s" in duration.index and "5-10 s" in duration.index:
            items.append(("Durasi", f"Ujaran paling lama 2 detik lebih sulit dengan WER {pct(duration[self.best]['<=2 s'])}. Pada ujaran 5 sampai 10 detik angkanya {pct(duration[self.best]['5-10 s'])}."))
        return items

    def recording_conditions(self):
        test = self.splits["test"]
        quality = test.Quality.value_counts()
        return (
            "Seluruh rekaman uji dibuat di dalam ruangan sehingga kondisi deraunya relatif seragam. "
            f"Pengaruh rekaman dilihat melalui label mutu, yaitu {thousands(quality.get('Good', 0))} segmen Good dan "
            f"{thousands(quality.get('Acceptable', 0))} segmen Acceptable. Perbandingan kinerja keduanya ada pada tabel di bagian sebelumnya."
        )

    def speaker_habits(self, words=("jeng", "na", "e"), share=0.8):
        """Test words that come mostly from one speaker, as (word, speaker, count, total)."""
        test = self.splits["test"]
        habits = []
        for word in words:
            counts = test.clean_text.str.split().apply(lambda tokens: tokens.count(word)).groupby(test.Speaker).sum()
            if counts.sum() and counts.max() >= share * counts.sum():
                habits.append((word, counts.idxmax(), int(counts.max()), int(counts.sum())))
        return habits

    def accent_paragraph(self):
        speakers = self.group_table("Speaker").set_index("group")[self.best].sort_values(ascending=False)
        habits = [
            f"bentuk {word} pada {speaker} sebanyak {count} dari {total} kemunculan"
            for word, speaker, count, total in self.speaker_habits()
        ]
        text = (
            "Seluruh penutur diberi label bahasa Sunda tanpa rincian dialek atau daerah asal, sehingga pengaruh dialek dan aksen "
            "diamati melalui perbedaan antar penutur dan bentuk kata yang mereka pakai. "
        )
        if habits:
            text += "Beberapa bentuk kata terkumpul pada penutur tertentu, yaitu " + join_words(habits) + ". "
        text += (
            f"Dua penutur dengan WER tertinggi adalah {speakers.index[0]} sebesar {pct(speakers.iloc[0])} dan "
            f"{speakers.index[1]} sebesar {pct(speakers.iloc[1])}."
        )
        return text

    def manual_review(self):
        if self.review.empty or "review_category" not in self.review:
            return pd.DataFrame()
        filled = self.review["review_category"].fillna("").astype(str).str.strip().ne("")
        return self.review[filled]

    def conclusion_paragraphs(self):
        zero, best = self.official["zeroshot"], self.official[self.best]
        mine = self.frequency(self.best)
        return [
            f"Kami berhasil membangun sistem pengenal ucapan Bahasa Sunda dengan Qwen2-Audio. Tanpa pelatihan tambahan, model menghasilkan WER {pct(zero[0])}. "
            f"Setelah *fine-tuning* dengan LoRA, hasil terbaik diperoleh {LABELS[self.best]} dengan WER {pct(best[0])} dan CER {pct(best[1])}.",
            f"Kesalahan yang tersisa banyak berkaitan dengan kosakata dan cara penulisan. Kata yang tidak ada di data latih salah pada {pct(mine.iloc[0])} kemunculan, sementara kata yang sering muncul hanya {pct(mine.iloc[-1])}. "
            "Perbedaan ejaan, pemenggalan kata, dan bunyi pengisi dalam transkripsi lisan juga ikut menaikkan WER. Hasil antar penutur pun masih sangat bervariasi.",
        ]

    def limitations(self):
        test, val = self.splits["test"], self.splits["val"]
        return [
            ("Jumlah penutur", f"Data uji berisi {test.Speaker.nunique()} penutur dan data validasi {val.Speaker.nunique()} penutur dengan pembagian yang tetap."),
            ("Ukuran korpus", f"Korpus berisi {thousands(len(self.metadata))} segmen atau sekitar {num(self.total_minutes())} menit, sehingga kosakata yang dipelajari model masih sedikit."),
            ("Lingkungan rekaman", "Seluruh rekaman dibuat di dalam ruangan, sehingga hasilnya menggambarkan kinerja pada lingkungan yang relatif tenang."),
            ("Sumber daya komputasi", "Pelatihan model berukuran sekitar 8,4 miliar parameter membutuhkan waktu GPU yang panjang, sehingga percobaan difokuskan pada dua konfigurasi."),
        ]

    def suggestions(self):
        return [
            ("Mencoba variasi instruksi", "Gunakan beberapa bentuk instruksi saat *fine-tuning* lalu bandingkan hasilnya."),
            ("Menyeragamkan transkripsi", "Sepakati pedoman ejaan, partikel, bunyi pengisi, dan angka antar kelompok, lalu terapkan pada acuan maupun prediksi."),
            ("Menerapkan early stopping", "Hentikan pelatihan ketika *loss* validasi mulai naik dan coba lebih banyak nilai *learning rate*."),
            ("Menambah data", "Tambah penutur dan lingkungan rekaman, lalu evaluasi dengan *cross-validation* antar penutur."),
            ("Memperluas perbandingan", "Coba augmentasi audio dan bandingkan hasilnya dengan teknik CTC atau Whisper dari kelompok lain pada data uji yang sama."),
        ]

    def demo(self):
        predictions = read_csv("results/exp2_predictions.csv")
        row = predictions.iloc[0]
        return {
            "command": "python src/inference.py --audio " + row.Segment_Path + " --experiment exp2 --quantization 4bit",
            "audio": row.Segment_Path, "reference": row.clean_text, "prediction": row.prediction,
        }

    def examples(self):
        return self.analysis["examples"]
