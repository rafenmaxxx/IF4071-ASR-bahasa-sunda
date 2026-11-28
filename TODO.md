# Status Pengerjaan Tugas Besar Fase 2

Eksperimen baseline, Exp 1, Exp 2, evaluasi, dan demo sudah dijalankan di Colab (`notebook/colab_pipeline.ipynb`). Laporan PDF dibangun dari hasil tersebut. Salindia sudah dibangun mengikuti templat. Review audio manual belum dilakukan, dan identitas anggota belum diisi.

## Tahap 3: Eksperimen Baseline dan Fine-Tuning

### Infrastruktur GPU

- [x] Tambahkan skrip untuk mengemas audio dan manifest split ke dalam arsip ZIP melalui `src/package_dataset.py`.
- [x] Rapikan dependensi proyek di `requirements.txt`.
- [x] Pasang dependensi pada lingkungan GPU.
- [x] Unggah arsip dataset ke Google Drive atau Kaggle dan pastikan struktur hasil ekstraksi sesuai.

### Baseline zero-shot

- [x] Implementasikan pemuatan Qwen2-Audio dengan opsi 4-bit, FP16, dan BF16 di `src/eval_zeroshot.py`.
- [x] Implementasikan pemilihan prompt menggunakan WER pada validation set.
- [x] Implementasikan prediksi test dan pencatatan WER/CER.
- [x] Jalankan eksperimen baseline pada GPU.

### Fine-tuning LoRA/QLoRA

- [x] Implementasikan data collator audio dan teks dengan masking token instruksi.
- [x] Implementasikan Exp 1 dengan rank 16, alpha 32, learning rate 1e-4, dan 3 epoch.
- [x] Implementasikan Exp 2 dengan rank 16, alpha 32, learning rate 2e-4, dan 4 epoch.
- [x] Implementasikan evaluasi validation, pemilihan checkpoint terbaik, penyimpanan adapter, dan prediksi test.
- [x] Jalankan kedua eksperimen dan tinjau loss validation.

## Tahap 4: Evaluasi dan Error Analysis

- [x] Implementasikan perhitungan WER dan CER serta tabel perbandingan di `src/evaluate.py`.
- [x] Implementasikan ringkasan metrik per penutur, kualitas, lingkungan, dan sumber korpus.
- [x] Implementasikan pemilihan sampel terbaik, moderat, dan terburuk untuk review manual.
- [x] Jalankan evaluasi setelah semua prediksi tersedia.
- [ ] Tinjau audio dan lengkapi kategori serta catatan penyebab kesalahan.

## Tahap 5: Demo, Laporan, dan Presentasi

- [x] Implementasikan inferensi satu audio melalui `src/inference.py`.
- [x] Implementasikan generator laporan PDF 12 bab melalui `src/build_report.py`.
- [x] Implementasikan generator salindia presentasi melalui `src/build_presentation.py`.
- [x] Perbarui README dengan setup dan instruksi pipeline.
- [x] Jalankan uji demo dan periksa kualitas transkripsi.
- [x] Jalankan generator laporan setelah hasil eksperimen tersedia.
- [x] Bangun ulang salindia dengan `src/build_presentation.py` yang baru dan periksa tata letaknya.
- [x] Tambahkan analisis kesalahan dari prediksi (`src/analyze_errors.py`) dan tautan repositori pada laporan.
- [ ] Lengkapi nama, NIM, dan tugas anggota (`report/anggota.csv`) serta nama kelompok (`report/kelompok.txt`).
- [x] Gabungkan `feat/notebook` ke `main` agar hasil terlihat di tautan repositori.
- [ ] Pastikan izin akses korpus dan adapter sesuai untuk dosen.
- [ ] Siapkan salindia presentasi dan kumpulkan laporan serta repositori melalui Edunex.
