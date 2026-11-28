"""Data and shared text used by both the report and the presentation builders.

Every number is derived from the dataset, result files, or the training log so the
documents stay consistent with the experiments.
"""

import json
import re
import subprocess

import pandas as pd

from analyze_errors import DURATION_LABELS, EXPERIMENTS, ROOT_DIR, extra_experiment_label, run_analysis


LABELS = {"zeroshot": "Zero-shot", "exp1": "Exp 1", "exp2": "Exp 2"}
COLORS = {"zeroshot": "#2a78d6", "exp1": "#eb6834", "exp2": "#1baf7a"}
FALLBACK_REPOSITORY = "https://github.com/rafenmaxxx/IF4071-ASR-bahasa-sunda"
CORPUS_REPOSITORIES = {
    "Kelompok_2": "https://github.com/rafenmaxxx/Korpus_Bahasa_Sunda",
    "Kelompok_9": "https://github.com/BagasNoor/IF_4071_Repository_Corpus_Sunda",
}

TECHNIQUE_REASONS = [
    "Qwen2-Audio sudah dilatih awal pada data audio berskala besar, sehingga korpus kecil hanya dipakai untuk adaptasi.",
    "Instruksi teks memungkinkan model diarahkan ke transkripsi verbatim Bahasa Sunda tanpa mengubah vocabulary.",
    "Model pretrained dapat dipakai langsung sebagai baseline, lalu dibandingkan dengan hasil fine-tuning pada test set yang sama.",
    "LoRA dengan quantization 4-bit membuat fine-tuning model 7B muat pada satu GPU.",
]

ARCHITECTURE_STEPS = [
    ("Audio WAV 16 kHz", "mono, maksimal 30 detik"),
    ("Log-Mel spectrogram", "128 kanal, window 25 ms, hop 10 ms"),
    ("Audio encoder", "berbasis encoder Whisper-large-v3, pooling stride 2"),
    ("Proyeksi multimodal", "fitur audio disisipkan pada posisi token audio"),
    ("Decoder Qwen 7B", "menerima fitur audio dan instruksi teks"),
    ("Transkripsi", "dihasilkan token demi token (greedy)"),
]

REFERENCES = [
    "Chu, Y. et al. (2024). Qwen2-Audio Technical Report. https://arxiv.org/abs/2407.10759",
    "Radford, A. et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision (Whisper). https://arxiv.org/abs/2212.04356",
    "Hu, E. J. et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. https://arxiv.org/abs/2106.09685",
    "Dettmers, T. et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. https://arxiv.org/abs/2305.14314",
    "Model Qwen/Qwen2-Audio-7B-Instruct. https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct",
    "Dokumentasi Qwen2-Audio pada Transformers. https://huggingface.co/docs/transformers/model_doc/qwen2_audio",
    "PyTorch. https://pytorch.org",
    "Hugging Face Transformers. https://github.com/huggingface/transformers",
    "Hugging Face PEFT. https://github.com/huggingface/peft",
    "Hugging Face Accelerate. https://github.com/huggingface/accelerate",
    "bitsandbytes. https://github.com/bitsandbytes-foundation/bitsandbytes",
    "tiktoken. https://github.com/openai/tiktoken",
    "librosa. https://librosa.org",
    "python-soundfile. https://github.com/bastibe/python-soundfile",
    "NumPy. https://numpy.org",
    "pandas. https://pandas.pydata.org",
    "JiWER. https://github.com/jitsi/jiwer",
    "Matplotlib. https://matplotlib.org",
    "ReportLab. https://www.reportlab.com/opensource/",
    "python-pptx. https://github.com/scanny/python-pptx",
    "Korpus Fase 1 Kelompok 2. " + CORPUS_REPOSITORIES["Kelompok_2"],
    "Korpus Fase 1 Kelompok 9. " + CORPUS_REPOSITORIES["Kelompok_9"],
]


def read_json(path, fallback=None):
    file_path = ROOT_DIR / path
    if not file_path.is_file():
        return fallback if fallback is not None else {}
    return json.loads(file_path.read_text(encoding="utf-8"))


def read_csv(path):
    file_path = ROOT_DIR / path
    return pd.read_csv(file_path) if file_path.is_file() else pd.DataFrame()


def repository_url():
    try:
        url = subprocess.run(
            ["git", "-C", str(ROOT_DIR), "remote", "get-url", "origin"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return FALLBACK_REPOSITORY
    url = re.sub(r"//[^/@]+@", "//", url)  # jangan pernah mencetak kredensial pada remote
    return url[:-4] if url.endswith(".git") else url


def artifact_url():
    readme = ROOT_DIR / "README.md"
    if readme.is_file():
        match = re.search(r"https://drive\.google\.com/\S+", readme.read_text(encoding="utf-8"))
        if match:
            return match.group(0)
    return None


def members():
    """Optional report/anggota.csv with columns Nama,NIM."""
    frame = read_csv("report/anggota.csv")
    if frame.empty or not {"Nama", "NIM"}.issubset(frame.columns):
        return []
    return [f"{row.Nama} ({row.NIM})" for row in frame.itertuples(index=False)]


def pct(value):
    return f"{value * 100:.1f}%"


class Project:
    def __init__(self):
        self.analysis = run_analysis()
        self.metadata = read_csv("dataset/metadata_combined.csv")
        self.splits = {name: read_csv(f"dataset/splits/{name}.csv") for name in ("train", "val", "test")}
        self.comparison = read_csv("results/experiment_comparison.csv")
        self.prompts = read_json("results/prompt_selection.json")
        self.zeroshot = read_json("results/zeroshot_metrics.json")
        self.config = read_json("model/config.json")
        self.training_metrics = {n: read_json(f"results/{n}_training_metrics.json") for n in ("exp1", "exp2")}
        self.log = self.analysis["training_log"]
        self.review = read_csv("results/error_analysis_samples.csv")
        self.extra_comparison = read_csv("results/new_experiments_comparison.csv")
        self.extra_summary = read_json("results/new_experiments_summary.json")

        baseline = read_csv("results/zeroshot_predictions.csv")
        self.zeroshot_prompt = str(baseline["prompt"].iloc[0]) if "prompt" in baseline else ""
        self.finetune_prompt = self.config.get("experiments", {}).get("exp2", {}).get("prompt", "")

        if self.comparison.empty:
            raise FileNotFoundError("results/experiment_comparison.csv missing; run src/evaluate.py first.")
        self.official = {row.experiment: (row.wer, row.cer) for row in self.comparison.itertuples(index=False)}
        # Analisis offline harus mereproduksi metrik resmi; jika tidak, berkas hasil sudah usang.
        for name in EXPERIMENTS:
            recomputed = self.metric(name, "raw")
            if abs(recomputed.wer - self.official[name][0]) > 5e-4 or abs(recomputed.cer - self.official[name][1]) > 5e-4:
                raise ValueError(f"{name}: predictions and experiment_comparison.csv disagree; rerun src/evaluate.py.")
        self.best = min(EXPERIMENTS, key=lambda n: self.official[n])

    # -- metrics ---------------------------------------------------------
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

    # -- descriptions ----------------------------------------------------
    def corpus_rows(self):
        rows = [["Sumber", "Penutur (L/P)", "Segmen", "Durasi (menit)", "Rata-rata (detik)"]]
        groups = list(self.metadata.groupby("Source_Group")) + [("Gabungan", self.metadata)]
        for name, frame in groups:
            speakers = frame.drop_duplicates("Speaker")
            rows.append([
                name.replace("_", " "),
                f"{len(speakers)} ({(speakers.Gender == 'M').sum()}/{(speakers.Gender == 'F').sum()})",
                f"{len(frame):,}".replace(",", "."),
                f"{frame.Segment_Duration.sum() / 60:.2f}",
                f"{frame.Segment_Duration.mean():.2f}",
            ])
        return rows

    def count_rows(self, column, title):
        rows = [[title, "Train", "Validation", "Test", "Total"]]
        for value in self.metadata[column].value_counts().index:
            counts = [int((self.splits[n][column] == value).sum()) for n in ("train", "val", "test")]
            rows.append([str(value).replace("_", " "), *counts, sum(counts)])
        return rows

    def split_rows(self):
        rows = [["Partisi", "Penutur (L/P)", "ID penutur", "Segmen", "Menit"]]
        for label, key in (("Training", "train"), ("Validation", "val"), ("Testing", "test")):
            frame = self.splits[key]
            speakers = frame.drop_duplicates("Speaker")
            rows.append([
                label,
                f"{len(speakers)} ({(speakers.Gender == 'M').sum()}/{(speakers.Gender == 'F').sum()})",
                ", ".join(sorted(speakers.Speaker)),
                len(frame),
                f"{frame.Segment_Duration.sum() / 60:.2f}",
            ])
        return rows

    def library_rows(self):
        versions = self.log.get("environment", {}).get("versions", {})
        usage = {
            "torch": "komputasi dan pelatihan", "transformers": "model, processor, Trainer",
            "peft": "adapter LoRA", "accelerate": "penempatan model dan pelatihan",
            "bitsandbytes": "quantization 4-bit dan optimizer 8-bit", "jiwer": "WER dan CER",
            "librosa": "resampling audio", "soundfile": "baca/tulis WAV", "pandas": "pengolahan data",
        }
        rows = [["Library", "Versi saat eksperimen", "Kegunaan"]]
        for name, purpose in usage.items():
            rows.append([name, versions.get(name, "tidak dicatat"), purpose])
        return rows

    def training_rows(self):
        rows = [["Run", "LR", "Epoch", "Epoch terbaik", "Loss validasi terbaik", "Waktu training"]]
        for name in ("exp1", "exp2"):
            setting = self.config.get("experiments", {}).get(name, {})
            log = self.log["experiments"].get(name, {})
            seconds = log.get("train_runtime_seconds")
            rows.append([
                LABELS[name], f"{setting.get('learning_rate', float('nan')):.0e}", setting.get("epochs", "-"),
                log.get("best_epoch", "-"), f"{self.training_metrics[name].get('eval_loss', float('nan')):.4f}",
                f"{seconds / 3600:.2f} jam" if seconds else "tidak dicatat",
            ])
        return rows

    def trainable_parameters(self):
        return self.log["experiments"].get("exp2", {}).get("trainable_parameters")

    # -- findings --------------------------------------------------------
    def result_findings(self):
        zero, one, two = (self.official[n] for n in EXPERIMENTS)
        best = self.official[self.best]
        speakers = self.group_table("Speaker")
        better = int((speakers.exp2 < speakers.exp1).sum())
        return [
            f"{LABELS[self.best]} memberi hasil terbaik: WER {pct(best[0])} dan CER {pct(best[1])}.",
            f"Dibanding zero-shot (WER {pct(zero[0])}), fine-tuning menurunkan WER sebesar {(zero[0] - best[0]) * 100:.1f} poin persentase.",
            f"Selisih Exp 1 dan Exp 2 jauh lebih kecil: WER {(one[0] - two[0]) * 100:.1f} poin dan CER {(one[1] - two[1]) * 100:.2f} poin. Exp 2 lebih baik pada {better} dari {len(speakers)} penutur uji.",
        ]

    def baseline_findings(self):
        raw, normalized, stripped = (self.metric("zeroshot", v) for v in ("raw", "normalized", "normalized_no_preamble"))
        return [
            "WER di atas 100% berarti jumlah kesalahan melebihi jumlah kata referensi, terutama karena kata sisipan.",
            f"{raw.preamble_count} dari {raw.samples} prediksi zero-shot diawali kalimat pengantar berbahasa Inggris walaupun instruksi meminta transkripsi saja.",
            f"WER zero-shot menjadi {pct(normalized.wer)} setelah normalisasi teks, dan {pct(stripped.wer)} jika kalimat pengantar yang terdeteksi juga dibuang. Metrik fine-tuning hampir tidak berubah, sehingga urutan peringkat tetap sama.",
        ]

    def frequency_rows(self):
        frame = self.analysis["word_frequency"]
        rows = [["Frekuensi kata di train", "Jumlah kata referensi", *[f"Salah: {LABELS[n]}" for n in EXPERIMENTS]]]
        for label in frame.train_frequency.drop_duplicates():
            subset = frame[frame.train_frequency == label].set_index("experiment")
            rows.append([label, int(subset.ref_words.iloc[0]), *[pct(subset.error_share[n]) for n in EXPERIMENTS]])
        return rows

    def confusion_rows(self, experiment, limit=10):
        frame = self.analysis["confusions"]
        columns = {}
        for kind in ("substitution", "deletion", "insertion"):
            subset = frame[(frame.experiment == experiment) & (frame["type"] == kind)].head(limit)
            values = []
            for row in subset.itertuples(index=False):
                if kind == "substitution":
                    values.append(f"{row.reference} → {row.prediction} ({row.count})")
                else:
                    values.append(f"{row.reference if kind == 'deletion' else row.prediction} ({row.count})")
            columns[kind] = values + ["-"] * (limit - len(values))
        rows = [["Substitusi (referensi → prediksi)", "Terhapus", "Tersisip"]]
        rows.extend(list(values) for values in zip(columns["substitution"], columns["deletion"], columns["insertion"]))
        return rows

    def orthography_findings(self):
        """Observations about spoken vs written forms, each backed by counts."""
        findings = []
        confusions = self.analysis["confusions"]
        mine = confusions[confusions.experiment == self.best]

        def count(kind, reference, prediction=None):
            subset = mine[(mine["type"] == kind) & (mine.reference == reference)]
            if prediction:
                subset = subset[subset.prediction == prediction]
            return int(subset["count"].sum())

        variants = [(a, b, count("substitution", a, b)) for a, b in (("kitu", "gitu"), ("seeur", "seueur"), ("jeng", "jeung"), ("naik", "naek"))]
        variants = [f"{a} → {b} ({n} kali)" for a, b, n in variants if n]
        if variants:
            findings.append("Variasi ejaan atau lafal dihitung sebagai kesalahan, misalnya " + ", ".join(variants) + ".")
        spacing = int(self.metric(self.best).spacing_only_utterances)
        if spacing:
            findings.append(f"{spacing} ujaran hanya berbeda pada spasi atau tanda hubung (pemenggalan kata), tetapi tetap menambah WER.")
        words = self.analysis["hard_words"]
        words = words[words.experiment == self.best].set_index("word")
        if "na" in words.index:
            row = words.loc["na"]
            findings.append(f"Partikel 'na' yang ditulis terpisah di referensi salah pada {int(row.errors)} dari {int(row.occurrences)} kemunculan; model cenderung menggabungkannya dengan kata sebelumnya.")
        if "e" in words.index:
            row = words.loc["e"]
            findings.append(f"Filler 'e' tidak pernah muncul di data latih dan salah pada {int(row.errors)} dari {int(row.occurrences)} kemunculan di data uji." if row.train_count == 0 else f"Filler 'e' salah pada {int(row.errors)} dari {int(row.occurrences)} kemunculan.")
        number_count = self.analysis["number_utterances"]
        if number_count:
            findings.append(f"Pada {number_count} ujaran, angka muncul di referensi atau prediksi. Perbedaan bentuk angka (2025 dan 'dua ribu dua lima') memperbesar WER walaupun ucapannya bisa jadi dikenali.")
        return findings

    def speaker_findings(self):
        speakers = self.group_table("Speaker").sort_values(self.best)
        easy, hard = speakers.iloc[0], speakers.iloc[-1]
        gender = self.group_table("Gender").set_index("group")
        quality = self.group_table("Quality").set_index("group")
        duration = self.group_table("Duration_Bucket").set_index("group")
        test_gender = self.splits["test"].drop_duplicates("Speaker").Gender.value_counts()
        findings = [
            f"Penutur berpengaruh besar: WER {LABELS[self.best]} berkisar dari {pct(easy[self.best])} ({easy.group}) sampai {pct(hard[self.best])} ({hard.group}).",
        ]
        if {"F", "M"}.issubset(gender.index):
            findings.append(f"WER penutur perempuan {pct(gender[self.best]['F'])} dan laki-laki {pct(gender[self.best]['M'])}. Dengan hanya {test_gender.get('F', 0)} penutur perempuan dan {test_gender.get('M', 0)} laki-laki di data uji, efek gender tidak bisa dipisahkan dari efek penutur.")
        if {"Good", "Acceptable"}.issubset(quality.index):
            findings.append(f"Rekaman Good memiliki WER {pct(quality[self.best]['Good'])} dan Acceptable {pct(quality[self.best]['Acceptable'])}.")
        if "<=2 s" in duration.index and "5-10 s" in duration.index:
            findings.append(f"Ujaran sangat pendek (<=2 detik) lebih sulit: WER {pct(duration[self.best]['<=2 s'])}, dibanding {pct(duration[self.best]['5-10 s'])} pada 5-10 detik.")
        return findings

    def condition_limits(self):
        test = self.splits["test"]
        events = int((test.Special_Event.fillna("-").astype(str) != "-").sum())
        environments = ", ".join(sorted(test.Environment.astype(str).unique()))
        return (
            f"Semua rekaman uji berlabel lingkungan {environments} dan {events} segmen uji memiliki label kejadian khusus, "
            "sehingga pengaruh noise tidak dapat diukur langsung. Metadata gabungan juga tidak memuat dialek atau daerah asal, "
            "sehingga pengaruh dialek belum dianalisis."
        )

    def manual_review(self):
        if self.review.empty or "review_category" not in self.review:
            return pd.DataFrame()
        filled = self.review["review_category"].fillna("").astype(str).str.strip().ne("")
        return self.review[filled]

    def conclusions(self):
        frequency = self.analysis["word_frequency"]
        mine = frequency[frequency.experiment == self.best].set_index("train_frequency")
        unseen, common = mine.error_share.iloc[0], mine.error_share.iloc[-1]
        return [
            *self.result_findings()[:2],
            f"Kata yang tidak ada di data latih salah pada {pct(unseen)} kemunculan, sedangkan kata yang sering muncul hanya {pct(common)}.",
            "Variasi penutur serta perbedaan konvensi penulisan lisan menjadi sumber kesalahan yang menonjol.",
        ]

    def limitations(self):
        items = [
            f"Test set hanya {self.splits['test'].Speaker.nunique()} penutur dan validation {self.splits['val'].Speaker.nunique()} penutur dengan satu split tetap, tanpa cross-validation.",
        ]
        has_p1 = "zeroshot_prompt1_vs_prompt3" in self.extra_summary.get("deltas", {})
        if self.zeroshot_prompt != self.finetune_prompt and not has_p1:
            items.append("Prompt zero-shot (dipilih dari validation) berbeda dengan prompt yang dipakai saat fine-tuning dan inferensinya, sehingga perbandingan tidak murni menguji efek fine-tuning.")
        elif has_p1:
            items.append("Baseline resmi zero-shot memakai Prompt 3 sementara fine-tuning memakai Prompt 1; pembanding terkontrol dengan Prompt 1 disajikan terpisah pada Subbab 7.4.")
        selection = int(self.prompts.get("validation_samples", 0))
        speakers = self.splits["val"].head(selection).Speaker.nunique() if selection else 0
        if selection:
            items.append(f"Pemilihan prompt memakai {selection} segmen validation pertama yang berasal dari {speakers} penutur.")
        items.append("Exp 2 mengubah learning rate dan jumlah epoch sekaligus, sehingga pengaruh masing-masing tidak terpisah.")
        items.append("Setiap konfigurasi dijalankan satu kali; variasi antar-run dan signifikansi selisih belum diukur.")
        items.append("Revisi (commit) model pretrained di Hugging Face tidak dicatat.")
        if self.manual_review().empty:
            items.append("Analisis kesalahan berdasarkan perbandingan teks; review dengan mendengarkan audio belum dilakukan.")
        return items

    def suggestions(self):
        has_p1 = "zeroshot_prompt1_vs_prompt3" in self.extra_summary.get("deltas", {})
        items = []
        if not has_p1:
            items.append("Samakan prompt zero-shot dan fine-tuning, atau evaluasi zero-shot dengan prompt yang sama sebagai pembanding tambahan.")
        items.extend([
            "Seragamkan pedoman transkripsi (ejaan, partikel, filler, angka) antar-kelompok dan terapkan normalisasi yang sama pada referensi dan prediksi.",
            "Variasikan satu faktor per eksperimen dan gunakan early stopping, karena loss validasi naik setelah epoch terbaik.",
            "Tambah penutur dan lingkungan rekaman, serta gunakan cross-validation antar-penutur.",
            "Coba augmentasi audio (kecepatan, noise) dan bandingkan dengan teknik CTC atau Whisper dari kelompok lain pada test set yang sama.",
        ])
        return items

    def demo(self):
        predictions = read_csv("results/exp2_predictions.csv")
        row = predictions.iloc[0]
        return {
            "command": "python src/inference.py --audio " + row.Segment_Path + " --experiment exp2 --quantization 4bit",
            "audio": row.Segment_Path, "reference": row.clean_text, "prediction": row.prediction,
        }

    def examples(self):
        return self.analysis["examples"]

    def has_extra_experiments(self):
        return not self.extra_comparison.empty

    def extra_comparison_rows(self):
        if self.extra_comparison.empty:
            return []
        raw = self.extra_comparison[self.extra_comparison["variant"] == "raw"].copy()
        clean = self.extra_comparison[self.extra_comparison["variant"] == "normalized_no_preamble"].set_index("experiment")
        rows = [["Skenario", "WER", "CER", "WER (bersih)", "Pengantar", "CJK", "Tepat", "Detik/uji"]]
        for row in raw.itertuples(index=False):
            clean_wer = clean.loc[row.experiment, "wer"] if row.experiment in clean.index else row.wer
            latency = f"{row.seconds_per_sample:.2f}" if pd.notna(row.seconds_per_sample) else "-"
            rows.append([
                row.label,
                pct(row.wer),
                pct(row.cer),
                pct(clean_wer),
                int(row.preamble_count),
                int(row.cjk_utterances),
                f"{int(row.exact_utterances)}/{int(row.samples)}",
                latency,
            ])
        return rows

    def extra_findings(self):
        findings = []
        deltas = self.extra_summary.get("deltas", {})
        if "zeroshot_prompt1_vs_prompt3" in deltas:
            item = deltas["zeroshot_prompt1_vs_prompt3"]
            findings.append(
                f"Zero-shot Prompt 1 vs Prompt 3: selisih WER mentah {item['wer_raw_diff'] * 100:+.1f} poin "
                f"(WER bersih {item['wer_clean_diff'] * 100:+.1f} poin), kalimat pengantar {item['preamble_prompt1']} vs {item['preamble_prompt3']}, "
                f"dan aksara CJK {item['cjk_prompt1']} vs {item['cjk_prompt3']} ujaran."
            )
        for beam in self.extra_summary.get("beam_comparisons", []):
            lat = f" dengan waktu {beam['seconds_per_sample']:.2f} detik/ujaran" if beam.get("seconds_per_sample") else ""
            beam_label = extra_experiment_label(beam["beam"])
            findings.append(
                f"{beam_label} vs Exp 2 Greedy: selisih WER {beam['wer_raw_diff'] * 100:+.2f} poin "
                f"(CER {beam['cer_raw_diff'] * 100:+.2f} poin){lat}; "
                f"{beam['improved_utterances']} ujaran membaik, {beam['worsened_utterances']} memburuk, "
                f"{beam['unchanged_wer_utterances']} tetap."
            )
        return findings

    def extra_beam_diff_rows(self, limit=4):
        beams = self.extra_summary.get("beam_comparisons", [])
        if not beams:
            return []
        examples = beams[0].get("examples", [])[:limit]
        if not examples:
            return []
        rows = [["Penutur", "Referensi", "Exp 2 Greedy", extra_experiment_label(beams[0]["beam"]), "Delta WER"]]
        for item in examples:
            rows.append([
                item["Speaker"],
                shorten(item["reference"], 90),
                shorten(item["greedy"], 90),
                shorten(item["beam"], 90),
                f"{item['delta_wer'] * 100:+.1f}%",
            ])
        return rows


def shorten(text, limit=140):
    text = str(text)
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."
