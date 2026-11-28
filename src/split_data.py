import os
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]

# Alokasi penutur seimbang antar-kelompok (K2 & K9) dan gender (M & F)
VAL_SPEAKERS = ['K2_S03', 'K9_S06']                         # 2 penutur (1M, 1F) ~11% segmen
TEST_SPEAKERS = ['K2_S09', 'K2_S10', 'K9_S07', 'K9_S08']   # 4 penutur (2M, 2F) ~23% segmen


def resolve_path(path):
    p = Path(str(path))
    return p if p.is_absolute() else ROOT_DIR / p


def create_speaker_independent_splits(input_csv: str, out_dir: str):
    out_path = resolve_path(out_dir)
    os.makedirs(out_path, exist_ok=True)
    df = pd.read_csv(resolve_path(input_csv))

    # Saring segmen > 30 detik agar tidak terpotong audio encoder
    df_filtered = df[df['Segment_Duration'] <= 30.0].copy()
    dropped = len(df) - len(df_filtered)

    val_df = df_filtered[df_filtered['Speaker'].isin(VAL_SPEAKERS)].copy()
    test_df = df_filtered[df_filtered['Speaker'].isin(TEST_SPEAKERS)].copy()
    train_df = df_filtered[~df_filtered['Speaker'].isin(VAL_SPEAKERS + TEST_SPEAKERS)].copy()

    # Validasi ketat anti-leakage antar-penutur
    train_spk = set(train_df['Speaker'])
    val_spk = set(val_df['Speaker'])
    test_spk = set(test_df['Speaker'])

    assert len(train_spk & test_spk) == 0, "LEAKAGE: Penutur train muncul di test!"
    assert len(val_spk & test_spk) == 0, "LEAKAGE: Penutur val muncul di test!"
    assert len(train_spk & val_spk) == 0, "LEAKAGE: Penutur train muncul di val!"

    train_df.to_csv(out_path / 'train.csv', index=False)
    val_df.to_csv(out_path / 'val.csv', index=False)
    test_df.to_csv(out_path / 'test.csv', index=False)

    # Tulis ringkasan distribusi split ke split_summary.md
    summary_lines = [
        "# Ringkasan Pembagian Data (Speaker-Independent Split)\n",
        f"- **Total Segmen Valid (<= 30 dtk):** {len(df_filtered)} segmen ({dropped} segmen > 30 dtk disaring)",
        "- **Metode Partisi:** *Strict Speaker-Independent Split* (0% tumpang tindih penutur antar-partisi)\n",
        "| Partisi | Jumlah Penutur | Daftar ID Penutur | Jumlah Segmen | Total Durasi (Menit) |",
        "| :--- | :---: | :--- | :---: | :---: |"
    ]

    for name, subset in [('Training', train_df), ('Validation', val_df), ('Testing', test_df)]:
        spks = sorted(subset['Speaker'].unique())
        dur_min = subset['Segment_Duration'].sum() / 60
        summary_lines.append(
            f"| **{name}** | {len(spks)} | `{', '.join(spks)}` | {len(subset)} | {dur_min:.2f} |"
        )

    summary_path = out_path / 'split_summary.md'
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary_lines))

    print(f"Split berhasil! Tersimpan di {out_path}/")
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

if __name__ == '__main__':
    create_speaker_independent_splits(
        input_csv='dataset/metadata_combined.csv',
        out_dir='dataset/splits'
    )