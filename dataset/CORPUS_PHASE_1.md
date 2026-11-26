## Korpus Fase 1 

Korpus pada eksperimen ini bersumber dari dua repositori Fase 1 berikut:

| Kode Sumber | Identitas Kelompok | Tautan Repositori GitHub Fase 1 | Jumlah Penutur | Rentang ID Asli | Prefiks ID Gabungan |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **G1** | Kelompok 2 | `https://github.com/rafenmaxxx/Korpus_Bahasa_Sunda.git` | 10 (5L, 5P) | `S01` – `S10` | `G1_S01` – `G1_S10` |
| **G2** | Kelompok 9 | `https://github.com/BagasNoor/IF_4071_Repository_Corpus_Sunda.git` | 10 (5L, 5P) | `S01` – `S10` | `G2_S01` – `G2_S10` |

## Ringkasan Statistik Korpus Gabungan

*(Isi angka final di bawah ini setelah menjalankan skrip `src/preprocess.py`)*

| Metrik Korpus | Sumber K2 | Sumber K9 | Total Gabungan |
| :--- | :---: | :---: | :---: |
| **Jumlah Penutur** | 10 | 10 | **20** |
| **Jumlah Segmen Ujaran Valid** | 1.285 | 1.894 | 3.179 |
| **Total Durasi Audio (Menit)** | 97,25 | 126,77 | 224,02 |
| **Rata-rata Durasi per Segmen (Detik)** | 4,54 | 4,02 | 4,23 |

ada 8 segmen dari K2_S07 yang durasinya melebihi 30 detik -> kalau disaring, total segmen untuk K2 jadi 1.277 dan total 3.171