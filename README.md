# ASR Tuturan Spontan Bahasa Sunda dengan Qwen2-Audio

Repositori ini memuat pipeline Tugas Besar Fase 2 IF4071 Pemrosesan Ucapan. Sistem menguji model Qwen2-Audio untuk transkripsi tuturan spontan Bahasa Sunda menggunakan baseline zero-shot dan dua konfigurasi fine-tuning LoRA.

## Dataset

Korpus menggabungkan data Kelompok 2 dan Kelompok 9. Berkas split yang disediakan menerapkan pemisahan speaker-independent. Pembagiannya 14 penutur untuk training, 2 untuk validation, dan 4 untuk testing. Split saat ini berisi 3.279 segmen (2.188 training, 358 validation, 733 testing). Segmen lebih dari 30 detik akan disaring, tetapi pada data ini tidak ada (terpanjang 29,0 detik).

Audio yang dipakai pipeline berada di `dataset/audio_segments/`. Jika audio sumber belum ada, ikuti struktur dan langkah preprocessing pada `dataset/CORPUS_PHASE_1.md` dan bagian persiapan data di bawah.

## Instalasi

Gunakan Python 3.10 atau lebih baru. Pelatihan 4-bit memerlukan GPU CUDA yang didukung bitsandbytes. Model 7B memerlukan memori GPU yang cukup, jadi sesuaikan quantization dan batch size dengan perangkat.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Untuk Linux atau macOS, aktifkan environment dengan `source .venv/bin/activate`.

## Artefak Eksternal (Google Drive)

Seluruh artefak hasil eksperimen (arsip audio `audio_segments.zip`, adapter LoRA `exp1` & `exp2`, hasil evaluasi, dan draf laporan) tersedia pada folder Google Drive berikut.

- **Google Drive** https://drive.google.com/drive/folders/1fh-76TB5fVQcxt6ZsWV9Tyv_SYSOg1en?usp=drive_link

Untuk memakai adapter LoRA secara lokal, unduh folder `artifacts/model/lora_weights/` ke `model/lora_weights/` dan ekstrak `audio_segments.zip` ke `dataset/`.

## Menyiapkan data

Letakkan korpus sumber di `dataset/audio_raw/kelompok_2/` dan `dataset/audio_raw/kelompok_9/` dengan folder `audio`, `annotation`, dan `metadata` seperti dijelaskan dalam dokumentasi korpus.

```powershell
python src/preprocessing.py
python src/split_data.py
```

Untuk memindahkan data ke lingkungan GPU, buat arsip berisi audio dan manifest.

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

Keluarannya `results/zeroshot_predictions.csv`, `results/zeroshot_metrics.json`, dan `results/prompt_selection.json`.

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

Setelah prediksi zero-shot dan kedua run fine-tuning tersedia, hitung WER dan CER pada test set.

```powershell
python src/evaluate.py
```

Keluarannya `results/experiment_comparison.csv`, `results/error_analysis_samples.csv`, `results/error_analysis_summary.csv`, dan `results/evaluation_summary.json`. Sampel terbaik, moderat, dan terburuk disiapkan untuk ditinjau manual. Isi kolom `review_category` dan `review_notes` pada berkas sampel untuk analisis bias terjemahan atau code-switching, variasi penutur dan dialek, derau, kata langka, dan disfluensi.

## Analisis tambahan

Analisis berikut hanya membaca berkas prediksi yang sudah ada, sehingga tidak memerlukan GPU. Metrik resmi tidak diubah.

```powershell
python src/analyze_errors.py
```

Keluarannya `results/analysis_*.csv` (metrik setelah normalisasi, rincian per kelompok, kesalahan kata, kata langka, contoh) dan `results/training_log.json` (loss per epoch dan informasi perangkat).

## Laporan

Setelah eksperimen dan evaluasi selesai, buat PDF laporan.

```powershell
python src/build_report.py
```

Hasilnya adalah `report/Laporan_Fase2_QwenAudio.pdf`. Pembuat laporan menjalankan analisis tambahan secara otomatis. Untuk mengisi identitas, buat `report/anggota.csv` dengan kolom `Nama`, `NIM`, dan `Tugas`. Beberapa tugas dalam satu kolom dipisahkan dengan tanda `|`. Lalu tulis nama kelompok di `report/kelompok.txt`. Berkas yang sama dipakai oleh salindia. Jika kolom `review_category` dan `review_notes` pada `results/error_analysis_samples.csv` diisi, hasil review manual ikut dicantumkan. Isi review setelah evaluasi terakhir karena `python src/evaluate.py` menulis ulang berkas sampel tersebut.

Buat salindia dari hasil yang tersedia dengan perintah berikut.

```powershell
python src/build_presentation.py
```

Hasilnya adalah `report/Presentasi_Fase2_QwenAudio.pptx`, dibangun di atas `report/assets/slide_template.pptx` dengan font Poppins. Periksa tata letak dan identitas kelompok sebelum presentasi.

## Struktur kode

- `src/preprocessing.py` untuk konsolidasi korpus, normalisasi teks, dan standardisasi audio.
- `src/split_data.py` untuk split berbasis penutur dan ringkasan distribusi.
- `src/asr_utils.py` untuk pemuatan audio/model, format prompt, dan utilitas inferensi bersama.
- `src/eval_zeroshot.py` untuk pencarian prompt validation dan baseline test.
- `src/train_lora.py` untuk eksperimen LoRA/QLoRA dan prediksi test.
- `src/inference.py` untuk demo transkripsi satu audio.
- `src/evaluate.py` untuk WER/CER, perbandingan, dan tabel error analysis.
- `src/package_dataset.py` untuk pengemasan dataset untuk lingkungan GPU.
- `src/analyze_errors.py` untuk analisis kesalahan tambahan dari prediksi yang ada.
- `src/report_data.py` dan `src/charts.py` untuk data, teks bersama, dan gambar laporan.
- `src/slide_kit.py` untuk bentuk salindia mengikuti templat kelompok.
- `src/text_utils.py` untuk normalisasi teks.
- `src/build_report.py` untuk pembuatan laporan PDF.
- `src/build_presentation.py` untuk pembuatan salindia presentasi.
