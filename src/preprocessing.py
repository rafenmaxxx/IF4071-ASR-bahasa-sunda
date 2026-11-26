import os
import re
import unicodedata
import pandas as pd
import soundfile as sf
import librosa

TOPIC_MAP = {
    'hobby': 'Daily_Activity',
    'rutinitas': 'Daily_Activity',
    'food': 'Food',
    'makanan': 'Food',
    'travel': 'Travel',
    'perjalanan': 'Travel',
    'kenangan': 'Memory',
    'keresahan': 'Concern',
    'budaya': 'Culture'
}

def normalize_sundanese_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    # Hapus tag bracket jika ada (misal [laughter], [noise])
    text = re.sub(r'\[.*?\]', ' ', text)
    # Hapus tanda kurung biasa tapi pertahankan kata di dalamnya (misal (bnh) -> bnh)
    text = re.sub(r'[()]', ' ', text)
    # Normalisasi karakter beraksen (é, è, ê -> e) agar ortografi K2 & K9 seragam
    text = unicodedata.normalize('NFD', text)
    text = ''.join(ch for ch in text if unicodedata.category(ch) != 'Mn')
    # Hapus tanda baca kecuali tanda hubung kata ulang (misal isuk-isuk)
    text = re.sub(r'[^\w\s-]', ' ', text)
    text = re.sub(r'(?<!\w)-|-(?!\w)', ' ', text)
    # Rapikan spasi berlebih
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_and_merge_k2(meta_path: str, annot_path: str) -> pd.DataFrame:
    meta = pd.read_csv(meta_path)
    annot = pd.read_csv(annot_path)

    meta['Quality'] = meta['Quality'].astype(str).str.strip().replace({'Acceptble': 'Acceptable'})
    meta = meta[meta['Quality'].isin(['Good', 'Acceptable'])].copy()

    df = pd.merge(
        annot,
        meta[['File', 'Speaker', 'Topic', 'Gender', 'Environment', 'Quality']],
        on=['File', 'Speaker', 'Topic'],
        how='inner'
    )

    df['Source_Group'] = 'Kelompok_2'
    df['Prefix'] = 'K2'
    df['Language'] = 'Sunda'
    df['Device'] = 'Unknown'
    df['Note'] = '-'
    df['Special_Event'] = df['Special_Event'].fillna('-').astype(str).str.strip()
    df['Segment_Duration'] = (df['End'] - df['Start']).round(3)
    df['Is_Presegmented'] = False
    return df

def load_and_merge_k9(meta_path: str, annot_path: str) -> pd.DataFrame:
    meta = pd.read_csv(meta_path)
    annot = pd.read_csv(annot_path)

    meta['Quality'] = meta['Quality'].astype(str).str.strip().replace({'Acceptble': 'Acceptable'})
    meta = meta[meta['Quality'].isin(['Good', 'Acceptable'])].copy()

    df = pd.merge(annot, meta, on='File', how='inner')
    df = df.rename(columns={'Annotation': 'Transcription'})

    df['Source_Group'] = 'Kelompok_9'
    df['Prefix'] = 'K9'
    df['Start'] = 0.0
    df['End'] = df['Duration'].round(3)
    df['Segment_Duration'] = df['Duration'].round(3)
    df['Special_Event'] = '-'
    df['Device'] = df['Device'].fillna('Unknown').astype(str).str.strip().str.capitalize()
    df['Note'] = df['Note'].fillna('-').astype(str).str.strip()
    df['Is_Presegmented'] = True
    return df

def process_all(base_raw_dir: str, out_audio_dir: str, out_csv_path: str):
    os.makedirs(out_audio_dir, exist_ok=True)

    df_k2 = load_and_merge_k2(
        os.path.join(base_raw_dir, 'kelompok_2', 'metadata', 'metadata.csv'),
        os.path.join(base_raw_dir, 'kelompok_2', 'annotation', 'annotation.csv')
    )
    df_k9 = load_and_merge_k9(
        os.path.join(base_raw_dir, 'kelompok_9', 'metadata', 'metadata.csv'),
        os.path.join(base_raw_dir, 'kelompok_9', 'annotation', 'annotation.csv')
    )

    df = pd.concat([df_k2, df_k9], ignore_index=True)

    # Standardisasi Topic, Speaker ID (K2_S01 / K9_S01), dan Normalisasi Teks
    df['Topic_Original'] = df['Topic'].astype(str).str.strip()
    df['Topic'] = df['Topic_Original'].str.lower().map(TOPIC_MAP).fillna(df['Topic_Original'])
    df['Speaker_Original'] = df['Speaker'].astype(str).str.strip()
    df['Speaker'] = df['Prefix'] + '_' + df['Speaker_Original']
    df['clean_text'] = df['Transcription'].apply(normalize_sundanese_text)

    # Pemotongan / standardisasi audio ke 16 kHz Mono WAV
    segment_paths = []
    for idx, row in df.iterrows():
        grp_folder = 'kelompok_2' if row['Prefix'] == 'K2' else 'kelompok_9'
        src_wav = os.path.join(base_raw_dir, grp_folder, 'audio', row['Speaker_Original'], row['File'])
        
        base_name = os.path.splitext(row['File'])[0]
        seg_filename = f"{row['Prefix']}_{base_name}_seg{idx:04d}.wav"
        dst_wav = os.path.join(out_audio_dir, seg_filename)

        if os.path.exists(src_wav):
            y, sr = librosa.load(src_wav, sr=16000, mono=True)
            if not row['Is_Presegmented']:
                start_sample = int(row['Start'] * 16000)
                end_sample = int(row['End'] * 16000)
                y = y[start_sample:end_sample]
            sf.write(dst_wav, y, 16000, subtype='PCM_16')
        
        segment_paths.append(os.path.join('dataset', 'audio_segments', seg_filename).replace('\\', '/'))

    df['Segment_Path'] = segment_paths

    # Buang baris jika teks bersih kosong atau durasi < 0.3 detik
    df = df[(df['clean_text'].str.len() > 0) & (df['Segment_Duration'] >= 0.3)].copy()

    final_cols = [
        'Source_Group', 'Segment_Path', 'File', 'Speaker', 'Gender', 'Language',
        'Topic', 'Topic_Original', 'Start', 'End', 'Segment_Duration',
        'Environment', 'Device', 'Quality', 'Transcription', 'clean_text',
        'Special_Event', 'Note'
    ]
    df[final_cols].to_csv(out_csv_path, index=False)
    print(f"Selesai! Total {len(df)} segmen tersimpan ke {out_csv_path}")

if __name__ == '__main__':
    process_all(
        base_raw_dir='dataset/audio_raw',
        out_audio_dir='dataset/audio_segments',
        out_csv_path='dataset/metadata_combined.csv'
    )