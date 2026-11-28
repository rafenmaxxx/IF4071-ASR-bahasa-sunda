# ASR Tuturan Spontan Bahasa Sunda dengan Qwen2-Audio

Repositori ini memuat pipeline Tugas Besar Fase 2 IF4071 Pemrosesan Ucapan. Sistem menguji model Qwen2-Audio untuk transkripsi tuturan spontan Bahasa Sunda menggunakan baseline zero-shot dan dua konfigurasi fine-tuning LoRA.

## Dataset

Korpus menggabungkan data Kelompok 2 dan Kelompok 9. Berkas split yang disediakan menerapkan pemisahan speaker-independent: 14 penutur untuk training, 2 untuk validation, dan 4 untuk testing. Split saat ini berisi 3.279 segmen (2.188 training, 358 validation, 733 testing). Segmen lebih dari 30 detik akan disaring, tetapi pada data ini tidak ada (terpanjang 29,0 detik).

Audio yang dipakai pipeline berada di `dataset/audio_segments/`. Jika audio sumber belum ada, ikuti struktur dan langkah preprocessing pada `dataset/CORPUS_PHASE_1.md` dan bagian persiapan data di bawah.

## Instalasi

Gunakan Python 3.10 atau lebih baru. Pelatihan 4-bit memerlukan GPU CUDA yang didukung bitsandbytes. Model 7B memerlukan memori GPU yang cukup; sesuaikan quantization dan batch size dengan perangkat.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Untuk Linux atau macOS, aktifkan environment dengan `source .venv/bin/activate`.

## Artefak Eksternal (Google Drive)

Seluruh artefak hasil eksperimen (arsip audio `audio_segments.zip`, adapter LoRA `exp1` & `exp2`, hasil evaluasi, dan draf laporan) tersedia pada folder Google Drive berikut:

- **Google Drive Artifacts:** https://drive.google.com/drive/folders/1fh-76TB5fVQcxt6ZsWV9Tyv_SYSOg1en?usp=drive_link

Untuk memakai adapter LoRA secara lokal, unduh folder `artifacts/model/lora_weights/` ke `model/lora_weights/` dan ekstrak `audio_segments.zip` ke `dataset/`.

## Menyiapkan data

Letakkan korpus sumber di `dataset/audio_raw/kelompok_2/` dan `dataset/audio_raw/kelompok_9/` dengan folder `audio`, `annotation`, dan `metadata` seperti dijelaskan dalam dokumentasi korpus.

```powershell
python src/preprocessing.py
python src/split_data.py
```

Untuk memindahkan data ke lingkungan GPU, buat arsip berisi audio dan manifest:

```powershell
python src/package_dataset.py --output audio_segments.zip
```

Unggah arsip secara manual ke Google Drive atau Kaggle, lalu ekstrak dengan mempertahankan folder `audio_segments/` dan `splits/`.

## Eksperimen

### Baseline zero-shot

Skrip menguji tiga prompt pada maksimal 60 sampel validation, memilih prompt dengan WER validation terendah, lalu membuat prediksi untuk test set.

```powershell
python src/eval_zeroshot.py --quantization 4bit
```

Gunakan `--quantization fp16` atau `--quantization bf16` jika konfigurasi GPU memerlukannya. Untuk menjalankan prompt tertentu tanpa pencarian validation, pilih `--prompt 1`, `--prompt 2`, atau `--prompt 3`.

Keluaran: `results/zeroshot_predictions.csv`, `results/zeroshot_metrics.json`, dan `results/prompt_selection.json`.

### Eksperimen tambahan (`feat/new-exp`, tanpa training ulang)

1. **Zero-shot Prompt 1** (menyamakan prompt baseline dengan prompt pelatihan LoRA tanpa menimpa hasil Prompt 3):

```powershell
python src/eval_zeroshot.py --prompt 1 --quantization 4bit --output results/zeroshot_prompt1_predictions.csv --metrics-output results/zeroshot_prompt1_metrics.json --experiment-name zeroshot_prompt1
```

2. **Variasi decoding Beam Search pada adapter Exp 2** (memuat bobot LoRA `exp2` tanpa training ulang):

```powershell
python src/eval_decoding.py --experiment exp2 --quantization 4bit --num-beams 5 --skip-existing
```

Keluaran tambahan: `results/zeroshot_prompt1_*` dan `results/exp2_beam5_*`, lalu jalankan `python src/analyze_errors.py` untuk menghasilkan `results/new_experiments_comparison.csv`, `results/new_experiments_by_speaker.csv`, dan `results/new_experiments_summary.json`.

### Fine-tuning LoRA

Perintah default menjalankan kedua eksperimen berurutan. Exp 1 memakai learning rate 1e-4 selama 3 epoch. Exp 2 memakai learning rate 2e-4 selama 4 epoch. Keduanya memakai rank 16 dan alpha 32. Checkpoint terbaik dipilih dari loss validation.

```powershell
python src/train_lora.py --experiment all --quantization 4bit
```

Untuk menjalankan satu konfigurasi, gunakan `--experiment exp1` atau `--experiment exp2`. Audio peak normalization tersedia sebagai opsi eksplisit dengan `--normalize-audio`, agar perubahan preprocessing bisa dicatat dalam konfigurasi eksperimen.

Keluaran mencakup adapter di `model/lora_weights/exp1/` dan `model/lora_weights/exp2/`, konfigurasi di `model/config.json`, metrik training di `results/`, dan prediksi test untuk masing-masing run.

Argumen `--max-train-samples`, `--max-validation-samples`, dan `--max-test-samples` tersedia untuk uji coba terbatas. Jangan gunakan batas sampel tersebut untuk hasil laporan final.

## Inferensi satu audio

```powershell
python src/inference.py --audio dataset/audio_segments/contoh.wav --experiment exp1 --quantization 4bit
```

Tanpa `--experiment`, skrip menjalankan model pretrained. Gunakan `--adapter-path` untuk memuat adapter dari lokasi lain.

## Evaluasi dan analisis kesalahan

Setelah prediksi zero-shot dan kedua run fine-tuning tersedia, hitung WER dan CER pada test set:

```powershell
python src/evaluate.py
```

Keluaran: `results/experiment_comparison.csv`, `results/error_analysis_samples.csv`, `results/error_analysis_summary.csv`, dan `results/evaluation_summary.json`. Sampel terbaik, moderat, dan terburuk disiapkan untuk ditinjau manual. Isi kolom `review_category` dan `review_notes` pada berkas sampel untuk analisis bias terjemahan atau code-switching, variasi penutur dan dialek, derau, kata langka, dan disfluensi.

## Analisis tambahan

Analisis berikut hanya membaca berkas prediksi yang sudah ada, sehingga tidak memerlukan GPU. Metrik resmi tidak diubah.

```powershell
python src/analyze_errors.py
```

Keluaran: `results/analysis_*.csv` (metrik setelah normalisasi, rincian per kelompok, kesalahan kata, kata langka, contoh) dan `results/training_log.json` (loss per epoch dan informasi perangkat).

## Laporan

Setelah eksperimen dan evaluasi selesai, buat PDF 12 bab:

```powershell
python src/build_report.py
```

Hasilnya adalah `report/Laporan_Fase2_QwenAudio.pdf`. Pembuat laporan menjalankan analisis tambahan secara otomatis. Untuk mengisi nama anggota, buat `report/anggota.csv` dengan kolom `Nama,NIM`. Jika kolom `review_category` dan `review_notes` pada `results/error_analysis_samples.csv` diisi, hasil review manual ikut dicantumkan. Catatan: `python src/evaluate.py` menulis ulang berkas sampel tersebut, jadi isi review setelah evaluasi terakhir.

Buat salindia dari hasil yang tersedia dengan:

```powershell
python src/build_presentation.py
```

Hasilnya adalah `report/Presentasi_Fase2_QwenAudio.pptx`. Periksa tata letak dan identitas kelompok sebelum presentasi.

## Struktur kode

- `src/preprocessing.py`: konsolidasi korpus, normalisasi teks, dan standardisasi audio.
- `src/split_data.py`: split berbasis penutur dan ringkasan distribusi.
- `src/asr_utils.py`: pemuatan audio/model, format prompt, dan utilitas inferensi bersama.
- `src/eval_zeroshot.py`: pencarian prompt validation dan baseline test.
- `src/eval_decoding.py`: evaluasi strategi decoding (greedy / beam search) pada adapter LoRA tersimpan.
- `src/train_lora.py`: eksperimen LoRA/QLoRA dan prediksi test.
- `src/inference.py`: demo transkripsi satu audio.
- `src/evaluate.py`: WER/CER, perbandingan, dan tabel error analysis.
- `src/package_dataset.py`: pengemasan dataset untuk lingkungan GPU.
- `src/analyze_errors.py`: analisis kesalahan tambahan dari prediksi yang ada.
- `src/report_data.py` dan `src/charts.py`: data, teks bersama, dan grafik untuk laporan serta salindia.
- `src/text_utils.py`: normalisasi teks.
- `src/build_report.py`: pembuatan laporan PDF.
- `src/build_presentation.py`: pembuatan salindia presentasi.
