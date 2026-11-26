# IF4071 — Sundanese Spontaneous Speech Recognition (ASR) with Qwen-Audio

Repositori ini berisi implementasi sistem *Automatic Speech Recognition* (ASR) untuk tuturan spontan Bahasa Sunda dalam rangka Tugas Besar Fase 2 mata kuliah **IF4071 Pemrosesan Ucapan** (Semester 1 2026/2027, Institut Teknologi Bandung). Sistem dibangun menggunakan pendekatan *Audio-Language Model* (**Qwen-Audio** / **Qwen2-Audio**) dengan skema evaluasi *zero-shot baseline* dan *parameter-efficient fine-tuning* (LoRA/QLoRA) pada skenario *low-resource language*.

---

## 📌 Gambaran Umum Proyek & Dataset

* **Bahasa / Dialek:** Bahasa Sunda (tuturan spontan percakapan sehari-hari)
* **Model Utama:** Qwen-Audio (`Qwen/Qwen2-Audio-7B-Instruct` / `Qwen/Qwen-Audio-Chat`)
* **Sumber Korpus Gabungan:**
  * **Kelompok 2 (`K2`):** 10 penutur (`K2_S01`–`K2_S10`, 5L/5P) — 1.285 segmen valid (97,25 menit)
  * **Kelompok 9 (`K9`):** 10 penutur (`K9_S01`–`K9_S10`, 5L/5P) — 1.894 segmen valid (126,77 menit)
  * **Total Korpus:** 20 penutur unik, 3.179 segmen valid (224,02 menit; rata-rata 4,23 detik/segmen)
* **Spesifikasi Sinyal Audio:** WAV (Linear PCM), 16.000 Hz (16 kHz), 16-bit, Mono
* **Strategi Partisi Data:** *Strict Speaker-Independent Split* (14 penutur *Training*, 2 penutur *Validation*, 4 penutur *Testing* dengan keseimbangan gender dan asal kelompok; segmen berdurasi >30 detik disaring agar tidak terpotong oleh encoder audio).

---

## 📁 Struktur Direktori

```text
IF4071-ASR-bahasa-sunda/
├── README.md                        # Dokumentasi utama & panduan eksekusi pipeline
├── TODO.md                          # Rencana kerja lanjutan (Tahap 3, 4, & 5)
├── requirements.txt                 # Daftar dependensi library Python
├── .gitignore                       # Mengecualikan folder audio lokal & checkpoint berat
│
├── dataset/
│   ├── CORPUS_PHASE_1.md            # Tautan & dokumentasi korpus Fase 1 (Kelompok 2 & 9)
│   ├── metadata_combined.csv        # Metadata & transkripsi bersih hasil konsolidasi
│   ├── audio_raw/                   # Data mentah kelompok_2 & kelompok_9
│   ├── audio_segments/              # Klip audio 16kHz hasil pemotongan
│   └── splits/                      # Manifest hasil speaker-independent split
│       ├── split_summary.md         # Rincian distribusi penutur & durasi per partisi
│       ├── train.csv                # Data pelatihan (14 penutur)
│       ├── val.csv                  # Data validasi (2 penutur)
│       └── test.csv                 # Data pengujian terisolasi (4 penutur)
│
├── src/
│   ├── preprocessing.py             # Konsolidasi metadata, slicing audio, & normalisasi teks
│   ├── split_data.py                # Pembagian speaker-independent & validasi anti-leakage
│   ├── eval_zeroshot.py             # Inferensi baseline Qwen-Audio pretrained
│   ├── train_lora.py                # Fine-tuning Qwen-Audio menggunakan LoRA / QLoRA
│   ├── inference.py                 # Skrip decoding & demo audio tunggal
│   └── evaluate.py                  # Kalkulasi WER/CER & ekstraksi sampel error analysis
│
├── model/                           # Konfigurasi & adapter weights LoRA terbaik
├── results/                         # Log metrik eksperimen (WER/CER) & tabel prediksi
└── report/                          # Laporan akhir Tugas Besar Fase 2

```

---

## ⚙️ Panduan Setup Lingkungan & Persiapan Data (Tahap 1 & 2)

Karena berkas audio mentah dan hasil potongan segmen berukuran besar diabaikan oleh Git (`.gitignore`), jalankan langkah berikut secara lokal untuk merekonstruksi `dataset/audio_segments/` dan `dataset/splits/`:

### 1. Buat & Aktifkan Virtual Environment

Jalankan perintah berikut di terminal (PowerShell Windows) pada direktori root repositori:

```powershell
# Buat virtual environment
py -m venv .venv

# Aktifkan virtual environment
.\.venv\Scripts\Activate.ps1

# Instal dependensi utama
python -m pip install --upgrade pip
pip install -r requirements.txt

```

*(Untuk lingkungan Linux/macOS atau Google Colab, gunakan `source .venv/bin/activate`)*

### 2. Siapkan Data Mentah Korpus Fase 1
Letakkan folder korpus asli kedua kelompok ke dalam direktori lokal `dataset/audio_raw/` dengan struktur berikut:

```text
dataset/
└── audio_raw/
    ├── kelompok_2/
    │   ├── audio/
    │   │   ├── S01/
    │   │   └── ... (hingga S10/)
    │   ├── annotation/
    │   │   └── annotation.csv
    │   └── metadata/
    │       └── metadata.csv
    │
    └── kelompok_9/
        ├── audio/
        │   ├── S01/
        │   └── ... (hingga S10/)
        ├── annotation/
        │   └── annotation.csv
        └── metadata/
            └── metadata.csv

```

### 3. Jalankan Preprocessing (`src/preprocessing.py`)

Tahap ini menggabungkan metadata kedua kelompok, memfilter kualitas (`Good` dan `Acceptable`), menambahkan prefiks penutur (`K2_` / `K9_`), menormalisasi teks transkripsi Sunda, serta memotong seluruh rekaman menjadi klip pendek berformat WAV 16 kHz Mono:

```powershell
py src/preprocessing.py

```

**Output yang dihasilkan:**

* `dataset/audio_segments/` — Berisi 3.179 berkas klip audio `.wav` (16 kHz, 16-bit, Mono).
* `dataset/metadata_combined.csv` — Tabel induk yang memuat jalur segmen, metadata penutur, dan kolom `clean_text`.

### 4. Jalankan Speaker-Independent Split (`src/split_data.py`)

Tahap ini mempartisi dataset secara ketat berdasarkan identitas penutur (`Speaker`) agar penutur pada *testing set* tidak pernah terlihat saat pelatihan (*0% speaker overlap*):

```powershell
py src/split_data.py

```

**Output yang dihasilkan:**

* `dataset/splits/train.csv` — 14 penutur (*Training set*)
* `dataset/splits/val.csv` — 2 penutur (`K2_S03`, `K9_S06` — *Validation set*)
* `dataset/splits/test.csv` — 4 penutur (`K2_S09`, `K2_S10`, `K9_S07`, `K9_S08` — *Testing set*)
* `dataset/splits/split_summary.md` — Dokumentasi statistik pembagian partisi.

---

## 📊 Metrik Evaluasi

Kinerja model dievaluasi secara kuantitatif pada `dataset/splits/test.csv` menggunakan dua metrik utama:

* **Word Error Rate (WER):** Mengukur persentase kesalahan substitusi, delesi, dan insersi pada tingkat kata.
* **Character Error Rate (CER):** Mengukur akurasi transkripsi pada tingkat karakter untuk menangkap kedekatan fonetik dan variasi imbuhan Bahasa Sunda.