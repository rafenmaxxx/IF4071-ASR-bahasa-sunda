# TODO — Roadmap Penyelesaian Tugas Besar Fase 2 (Tahap 3–5)

Status saat ini: **Tahap 1 (Konsolidasi & Preprocessing) dan Tahap 2 (Speaker-Independent Split) telah selesai.**
Berikut adalah daftar pekerjaan berurutan untuk menyelesaikan eksperimen pemodelan, evaluasi, laporan, dan demonstrasi Minggu ke-15:

---

## 🚀 Tahap 3: Eksperimen Baseline & Fine-Tuning Qwen-Audio

### 3.1 Persiapan Infrastruktur Komputasi (GPU)
- [ ] Kompresi folder `dataset/audio_segments/` menjadi `audio_segments.zip` dan unggah ke Google Drive atau Kaggle Dataset agar siap diakses di lingkungan GPU (T4 / P100 / A100).
- [ ] Pastikan lingkungan GPU telah memasang pustaka `torch`, `transformers`, `peft`, `bitsandbytes`, `accelerate`, dan `jiwer`.

### 3.2 Eksperimen 1 — Zero-Shot Pretrained Baseline (`src/eval_zeroshot.py`)
- [ ] Muat model *pretrained* `Qwen/Qwen2-Audio-7B-Instruct` (atau `Qwen/Qwen-Audio-Chat`) dalam konfigurasi kuantisasi 4-bit / FP16.
- [ ] Lakukan pengujian *prompt engineering* pada sampel *validation set* (`val.csv`) untuk memilih instruksi yang meminimalkan halusinasi serta mencegah *translation bias* (model menerjemahkan ucapan Sunda ke Bahasa Indonesia).
- [ ] Jalankan inferensi *zero-shot* pada seluruh `dataset/splits/test.csv` dan simpan prediksi ke `results/zeroshot_predictions.csv`.
- [ ] Hitung skor **WER** dan **CER** awal sebagai tolok ukur (*baseline*).

### 3.3 Eksperimen 2 & 3 — Fine-Tuning dengan LoRA / QLoRA (`src/train_lora.py`)
- [ ] Bangun *data collator* yang memformat pasangan `(Segment_Path, prompt_instruksi, clean_text)` dari `train.csv` ke dalam templat percakapan Qwen-Audio.
- [ ] Jalankan skenario pelatihan **Fine-Tuning 1 (Konfigurasi Dasar):** latih *adapter* LoRA (misal: `r=16`, `lora_alpha=32`, `lr=1e-4`, 3 *epoch*) sambil memantau *loss* pada `val.csv`.
- [ ] Jalankan skenario pelatihan **Fine-Tuning 2 (Variasi Hyperparameter / Preprocessing):** uji variasi yang terukur (misal: penyesuaian *learning rate* `2e-4`, penambahan jumlah *epoch*, atau penerapan *audio peak normalization* / *silence trimming*).
- [ ] Simpan bobot *adapter* terbaik ke dalam folder `model/lora_weights/` dan catat konfigurasinya di `model/config.json`.

---

## 📊 Tahap 4: Evaluasi Kuantitatif & Error Analysis

### 4.1 Perhitungan Metrik & Rekapitulasi (`src/evaluate.py`)
- [ ] Jalankan evaluasi WER dan CER menggunakan pustaka `jiwer` pada `test.csv` untuk seluruh skenario eksperimen (*Zero-Shot* vs *Fine-Tuned Exp 1* vs *Fine-Tuned Exp 2*).
- [ ] Simpan tabel perbandingan akhir ke `results/experiment_comparison.csv`.

### 4.2 Analisis Kesalahan Kualitatif (*Error Analysis*)
- [ ] Ekstrak 10–15 sampel ujaran dari `test.csv` (mencakup prediksi terbaik, moderat, dan terburuk) untuk disusun dalam tabel perbandingan: *Audio ID | Transkripsi Referensi | Prediksi Zero-Shot | Prediksi Fine-Tuned | WER | CER*.
- [ ] Kategorikan dan analisis akar penyebab kesalahan secara mendalam untuk Bab 8 Laporan:
  - [ ] **Bias Bahasa (*Translation / Code-Switching Bias*):** Kecenderungan model mengganti kata Sunda dengan padanan Bahasa Indonesia atau kesalahan pada kata serapan Inggris/Indonesia.
  - [ ] **Variasi Penutur & Dialek:** Perbedaan performa antar-4 penutur uji (`K2_S09`, `K2_S10`, `K9_S07`, `K9_S08`), kecepatan bicara, dan artikulasi.
  - [ ] **Kualitas Rekaman & Derau:** Dampak *noise* latar pada segmen berlabel `Acceptable` dibandingkan `Good`.
  - [ ] **Kata Langka (*Out-of-Vocabulary*) & Bahasa Lisan:** Kesalahan pada partikel percakapan Sunda (*mah, teh, atuh, da*), kata ulang, atau disfluensi tuturan spontan.

---

## 📝 Tahap 5: Integrasi Skrip Demo, Laporan Akhir, & Presentasi (Minggu ke-15)

### 5.1 Finalisasi Skrip Inferensi & Demo Kelas (`src/inference.py`)
- [ ] Buat skrip `src/inference.py` yang menerima input satu berkas audio `.wav` (misal: `py src/inference.py --audio sampel_demo.wav`) dan menampilkan hasil transkripsinya secara langsung.
- [ ] Uji coba skrip demo sebelum hari presentasi untuk memastikan waktu muat model dan proses inferensi berjalan lancar.

### 5.2 Penyusunan Laporan Akhir (12 Bab Wajib)
- [ ] Kompilasi dokumen `report/Laporan_Fase2_QwenAudio.pdf` yang mencakup seluruh struktur wajib:
  1. Pendahuluan dan tujuan
  2. Deskripsi korpus bahasa daerah (Kelompok 2 + Kelompok 9)
  3. Teknik pemodelan ASR yang dipilih (alasan pemilihan Qwen-Audio)
  4. Arsitektur dan konfigurasi model (detail *pretrained model*, versi library, dan konfigurasi LoRA)
  5. Implementasi dan *preprocessing* (normalisasi teks, *slicing* 16 kHz, dan *speaker-independent split*)
  6. Skenario eksperimen
  7. Hasil dan evaluasi (tabel WER/CER & contoh transkripsi)
  8. Analisis kesalahan
  9. Kesimpulan dan keterbatasan (termasuk kendala sumber daya komputasi)
  10. Saran perbaikan
  11. Referensi (paper Qwen-Audio, dokumentasi Hugging Face/PEFT, dan korpus Fase 1)
  12. Tautan repositori GitHub tugas besar

### 5.3 Audit Akhir Repositori & Pengumpulan via Edunex
- [ ] Pastikan seluruh tautan di `dataset/CORPUS_PHASE_1.md` dan `model/` dapat diakses oleh dosen tanpa kendala izin akses.
- [ ] Pastikan `README.md` sudah diperbarui dengan instruksi menjalankan `eval_zeroshot.py`, `train_lora.py`, `inference.py`, dan `evaluate.py`.
- [ ] Unggah berkas laporan dan tautan repositori melalui Edunex sebelum tenggat Minggu ke-15, serta siapkan salindia presentasi untuk seluruh anggota kelompok.