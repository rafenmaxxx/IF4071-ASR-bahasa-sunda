"""Build the presentation in the style of the group's slide template."""

import argparse
from pathlib import Path

from analyze_errors import EXPERIMENTS, ROOT_DIR
from report_data import (
    ARCHITECTURE_STEPS, CORPUS_REPOSITORIES, GROUP_STATEMENT, LABELS, PREPROCESSING_STEPS, Project, artifact_url, group_name, members,
    join_words, num, pct, repository_url, shorten, thousands, title_case,
)
from slide_kit import (
    CYAN, DARK, DASH, GRAY, GREEN, MAGENTA, PALE_PINK, PURPLE, RED, WHITE, Deck, run,
)


SCENARIO_COLORS = {"zeroshot": CYAN, "exp1": PURPLE, "exp2": MAGENTA}


def parse_args():
    parser = argparse.ArgumentParser(description="Build the presentation from the project results.")
    parser.add_argument("--output", default="report/Presentasi_Fase2_QwenAudio.pptx")
    return parser.parse_args()


def section(deck, title):
    slide = deck.add("section")
    slide.shape("Section title", 230, 160, 600, 220, [run(title, 46, PURPLE, True)], align="ctr")


def content(deck, main, accent="", subtitle=""):
    slide = deck.add()
    slide.title(main, accent)
    if subtitle:
        slide.subtitle(subtitle)
    slide.number()
    return slide


def cover(deck):
    slide = deck.add("cover")
    slide.shape("Title", 32.4, 150, 432, 210, [run("Sistem Pengenal Ucapan Bahasa Sunda", 34, DARK, True)], align="r", anchor="b", spacing=1.15)
    slide.text(32.4, 372, 432, 50, "Qwen2-Audio dan fine-tuning LoRA untuk IF4071 Pemrosesan Ucapan", 14, GRAY, align="r", anchor="t")
    slide.shape("Team", 61.2, 453.6, 417.6, 50.4, [[run("Oleh ", 28, PURPLE, True), run(group_name().strip("[]"), 28, MAGENTA, True)]])
    people = members()
    step = min(130, 450 / max(len(people), 1))
    top = 270 - step * len(people) / 2
    for index, person in enumerate(people):
        y = top + index * step
        slide.text(529.2, y + step / 2 - 32, 330, 30, person["name"].strip("[]"), 20, PURPLE, True)
        slide.text(529.2, y + step / 2, 330, 24, person["nim"].strip("[]"), 14, DARK)
        if index:
            slide.line(525.6, y - 4, 903.6, y - 4, DASH, 1.25, dashed=True)


def background(deck, project):
    zero, best = project.official["zeroshot"][0], project.official[project.best][0]
    slide = content(deck, "Latar", "Belakang")
    columns = [
        ("Kondisi", "Bahasa Sunda banyak dituturkan, tetapi data ucapan bertranskripnya masih sedikit."),
        ("Tantangan", "Tuturan spontan penuh partikel, pengulangan, bunyi pengisi, dan campur kode."),
        ("Tujuan", "Membangun sistem yang mengubah ucapan Bahasa Sunda menjadi teks."),
    ]
    for index, (heading, detail) in enumerate(columns):
        x = 64.8 + index * 291
        slide.badge(x + 74, 100, 100, index + 1, fill="F8E4F3", color=MAGENTA, text_size=40)
        slide.text(x, 224, 248, 36, heading, 18, MAGENTA, True, "ctr")
        slide.text(x + 7, 266, 234, 110, detail, 14, DARK, align="ctr", anchor="t")
    slide.callout(64.8, 400, 830, 76, f"Setelah fine-tuning, WER turun dari {pct(zero)} menjadi {pct(best)} pada data uji.", 17)


def corpus_slides(deck, project):
    metadata = project.metadata
    speakers = metadata.drop_duplicates("Speaker")
    slide = content(deck, "Korpus", "Gambaran Umum", "Gabungan korpus Fase 1 dari Kelompok 2 dan Kelompok 9")
    slide.stat(64.8, 130, 260, 220, thousands(len(metadata)), "segmen ujaran", f"durasi rata-rata {num(metadata.Segment_Duration.mean(), 2)} detik")
    slide.stat(350, 130, 260, 220, len(speakers), "penutur", f"{(speakers.Gender == 'M').sum()} laki-laki dan {(speakers.Gender == 'F').sum()} perempuan", MAGENTA)
    slide.stat(635, 130, 260, 220, num(project.total_minutes()), "menit rekaman", "tuturan spontan dengan beberapa topik", CYAN)
    slide.callout(64.8, 370, 830, 62, GROUP_STATEMENT, 14)
    slide.note(64.8, 442, 830, 44, "Semua audio berformat WAV mono 16 kHz, direkam di dalam ruangan, dan bermutu Good atau Acceptable", PURPLE, 13)

    slide = content(deck, "Korpus", "Pembagian Data", "Dibagi berdasarkan penutur sehingga penutur uji tidak pernah ikut dilatih")
    rows = [[r[0], r[3], f"{r[1]} laki-laki, {r[2]} perempuan", r[4]] for r in project.split_rows()[1:]]
    slide.table(["Bagian", "Segmen", "Penutur", "Menit"], rows, [230, 150, 270, 144], 130, row_height=60, size=13)
    total = len(metadata)
    for index, (key, label) in enumerate((("train", "porsi data latih"), ("val", "porsi data validasi"), ("test", "porsi data uji"))):
        slide.strip(64.8 + index * 285.2, 396, 260, pct(len(project.splits[key]) / total), label, [MAGENTA, PURPLE, CYAN][index])

    counts = metadata.Topic.value_counts()
    slide = content(deck, "Korpus", "Topik Percakapan", "Jumlah segmen untuk setiap topik pada korpus gabungan")
    slide.bar_chart(64.8, 130, 520, 350, "Segmen per topik", [title_case(t) for t in counts.index], list(counts.values), thousands)
    slide.note(610, 130, 285, 70, f"{title_case(counts.index[0])} paling banyak dengan {thousands(counts.iloc[0])} segmen", PURPLE, 13)
    only_train = [title_case(t) for t in counts.index if not (project.splits["test"].Topic == t).any()]
    if only_train:
        slide.note(610, 216, 285, 70, f"Topik {' dan '.join(only_train)} tidak muncul pada data uji", MAGENTA, 13)


def model_slides(deck, project):
    reasons = [
        ("Sudah dilatih awal", "Model sudah belajar dari audio berskala besar sehingga korpus kecil cukup untuk penyesuaian."),
        ("Bisa diarahkan lewat instruksi", "Instruksi teks meminta transkripsi apa adanya tanpa mengubah kosakata model."),
        ("Mudah dibandingkan", "Model asli menjadi baseline untuk hasil fine-tuning pada data uji yang sama."),
        ("Hemat memori", "LoRA dan quantization 4 bit membuat pelatihan muat pada satu GPU."),
    ]
    slide = content(deck, "Teknik", "Audio-Language Model")
    slide.numbered_cards(reasons, y=92, height=90, gap=12)

    slide = content(deck, "Arsitektur", "Alur Kerja Sistem")
    places = [(64.8, 100.8), (356, 100.8), (647, 100.8), (647, 306), (356, 306), (64.8, 306)]
    for index, ((heading, detail), (x, y)) in enumerate(zip(ARCHITECTURE_STEPS, places)):
        slide.card(x, y, 248, 160)
        slide.badge(x + 14, y + 14, 30, index + 1, text_size=14)
        slide.text(x + 52, y + 8, 188, 46, heading, 14, PURPLE, True, spacing=1.15)
        slide.text(x + 18, y + 72, 214, 76, detail, 13, GRAY, anchor="t")
    for x1, y1, x2, y2 in ((317, 180, 351, 180), (608, 180, 642, 180), (771, 265, 771, 301), (642, 386, 608, 386), (351, 386, 317, 386)):
        slide.line(x1, y1, x2, y2, MAGENTA, 2.5, arrow=True)

    slide = content(deck, "Preprocessing", "Tahapan Data")
    short = [
        ("Penggabungan", "Metadata dan anotasi disatukan, label dan topik dirapikan"),
        ("Segmentasi", "Rekaman Kelompok 2 dipotong menurut waktu anotasi"),
        ("Format audio", "WAV mono 16 kHz PCM 16 bit"),
        ("Normalisasi teks", "Huruf kecil tanpa tag, diakritik, dan tanda baca"),
        ("Penyaringan", "Durasi 0,3 sampai 30 detik dan teks tidak kosong"),
    ]
    rows = [[name, what, why] for (name, what), (_, _, why) in zip(short, PREPROCESSING_STEPS)]
    slide.table(["Tahap", "Yang dilakukan", "Alasan"], rows, [200, 370, 224], 96, row_height=62, size=12)


def experiment_slides(deck, project):
    experiments = project.config.get("experiments", {})
    one, two = experiments.get("exp1", {}), experiments.get("exp2", {})
    base_prompt, tuned_prompt = project.prompt_number(project.zeroshot_prompt), project.prompt_number(project.finetune_prompt)
    slide = content(deck, "Rancangan", "Eksperimen")
    slide.table(["Aspek", "Zero-shot", "Exp 1", "Exp 2"], [
        ["Model", "Asli", "Dengan LoRA", "Dengan LoRA"],
        ["Learning rate", "-", f"{one.get('learning_rate'):.0e}", f"{two.get('learning_rate'):.0e}"],
        ["Epoch", "-", one.get("epochs"), two.get("epochs")],
        ["Instruksi", f"Nomor {base_prompt}", f"Nomor {tuned_prompt}", f"Nomor {tuned_prompt}"],
        ["Pemilihan", "WER validasi", "Loss validasi", "Loss validasi"],
        ["Metrik uji", "WER dan CER", "WER dan CER", "WER dan CER"],
    ], [230, 188, 188, 188], 96, row_height=50, size=13, markers=False)

    trainable = project.trainable_parameters()
    gpu = project.log.get("environment", {}).get("gpu", "Google Colab")
    slide = content(deck, "Pengaturan", "Pelatihan")
    slide.table(["Parameter", "Nilai"], [
        ["LoRA", f"rank {two.get('lora_rank')}, alpha {two.get('lora_alpha')}, dropout {num(two.get('lora_dropout', 0), 2)}"],
        ["Modul target", ", ".join(two.get("target_modules", []))],
        ["Parameter dilatih", f"{thousands(trainable)} atau sekitar 0,25%" if trainable else "Hanya adapter"],
        ["Batch", "1 dengan gradient accumulation 8 langkah"],
        ["Optimizer", "AdamW 8 bit dengan learning rate menurun linear"],
        ["Presisi", "4 bit NF4, komputasi bfloat16, gradient checkpointing"],
        ["Decoding", "Greedy tanpa sampling, paling banyak 192 token baru"],
        ["Perangkat", gpu],
    ], [250, 544], 92, row_height=40, size=13, markers=False, gap=5)

    candidates = project.prompts.get("candidates", [])
    selected = project.prompts.get("selected", {}).get("prompt_number")
    slide = content(deck, "Pemilihan", "Instruksi", f"Diuji pada {project.prompts.get('validation_samples')} segmen validasi dengan model asli")
    slide.table(["Nomor", "Instruksi", "WER"], [
        [item["prompt_number"], item["prompt"], pct(item["wer"])] for item in candidates
    ], [100, 590, 104], 128, row_height=80, size=12, highlight=[i for i, c in enumerate(candidates) if c["prompt_number"] == selected])
    slide.note(64.8, 420, 830, 50, f"Baseline memakai instruksi nomor {selected} dan fine-tuning memakai instruksi nomor {tuned_prompt}", MAGENTA, 13)


def result_slides(deck, project):
    test = project.splits["test"]
    best = project.best
    slide = content(deck, "Hasil", "WER dan CER", f"Dihitung pada {len(test)} segmen uji dari {test.Speaker.nunique()} penutur")
    rows = []
    for name in EXPERIMENTS:
        item = project.metric(name)
        rows.append([LABELS[name], pct(item.wer), pct(item.cer), thousands(item.substitutions), thousands(item.deletions), thousands(item.insertions)])
    slide.table(["Skenario", "WER", "CER", "Tertukar", "Terhapus", "Tersisip"], rows, [214, 116, 116, 116, 116, 116], 130,
                row_height=60, size=14, highlight=[EXPERIMENTS.index(best)], marker_colors=[SCENARIO_COLORS[n] for n in EXPERIMENTS])
    zero = project.official["zeroshot"]
    slide.strip(64.8, 386, 260, pct(project.official[best][0]), f"WER {LABELS[best]}")
    slide.strip(350, 386, 260, pct(project.official[best][1]), f"CER {LABELS[best]}", PURPLE)
    slide.strip(635, 386, 260, num((zero[0] - project.official[best][0]) * 100), "poin WER lebih rendah", CYAN)

    slide = content(deck, "Hasil", "Perbandingan Skenario", "Tingkat kesalahan dalam persen, semakin rendah semakin baik")
    slide.column_chart(64.8, 130, 560, 350, ["WER", "CER"], [
        (LABELS[n], SCENARIO_COLORS[n], [project.official[n][0] * 100, project.official[n][1] * 100]) for n in EXPERIMENTS
    ], num, 12)
    one, two = project.official["exp1"], project.official["exp2"]
    raw, stripped = project.metric("zeroshot"), project.metric("zeroshot", "normalized_no_preamble")
    slide.note(648, 130, 247, 92, f"Fine-tuning memangkas WER sebesar {num((zero[0] - project.official[best][0]) * 100)} poin", PURPLE, 13)
    slide.note(648, 236, 247, 92, f"Selisih Exp 1 dan Exp 2 hanya {num((one[0] - two[0]) * 100)} poin WER", MAGENTA, 13)
    slide.note(648, 342, 247, 138, f"{raw.preamble_count} prediksi baseline diawali kalimat bahasa Inggris. Tanpa pengantar dan setelah dirapikan, WER menjadi {pct(stripped.wer)}", PURPLE, 12)

    slide = content(deck, "Proses", "Pelatihan", "Loss validasi pada setiap epoch")
    logs = {n: project.log["experiments"][n] for n in ("exp1", "exp2") if n in project.log["experiments"]}
    if logs:
        slide.column_chart(64.8, 130, 560, 350, [f"Epoch {i}" for i in range(1, 4 + 1)], [
            (LABELS[n], SCENARIO_COLORS[n], [r["eval_loss"] for r in log["epochs"]] + [0] * (4 - len(log["epochs"]))) for n, log in logs.items()
        ], lambda v: num(v, 3) if v else "", 11)
    for index, row in enumerate(project.training_rows()[1:]):
        slide.note(648, 130 + index * 108, 247, 94, f"{row[0]} terbaik pada epoch {row[3]} dengan loss {row[4]}. Lama pelatihan {row[5]}", [PURPLE, MAGENTA][index], 13)
    slide.note(648, 346, 247, 134, "Loss validasi naik setelah epoch terpilih. Ini tanda overfitting, sehingga checkpoint terbaik yang dipakai", PURPLE, 12)


def example_slides(deck, project):
    examples = project.examples()
    groups = list(examples.groupby("Segment_Path", sort=False))
    mine = examples[examples.experiment == project.best]
    slide = content(deck, "Contoh", "Transkripsi", f"Acuan dan prediksi {LABELS[project.best]} untuk enam ujaran uji")
    rows = [[f"Audio {i}", shorten(r.reference, 80), shorten(r.prediction, 80), pct(r.wer), pct(r.cer)]
            for i, r in enumerate(mine.itertuples(index=False), 1)]
    slide.table(["Audio", "Referensi", "Prediksi", "WER", "CER"], rows, [96, 286, 286, 63, 63], 126, row_height=50, size=10.5,
                marker_colors=[GREEN if r.wer == 0 else RED for r in mine.itertuples(index=False)])

    for title, position in (("Tiga Skenario", 2), ("Kasus Sulit", 4)):
        path, subset = groups[position]
        slide = content(deck, "Contoh", title, f"Berkas {Path(path).name}")
        slide.callout(64.8, 128, 830, 70, f"Acuan   {subset.reference.iloc[0]}", 16)
        table = [[LABELS[r.experiment], shorten(r.prediction, 170), pct(r.wer), pct(r.cer)] for r in subset.itertuples(index=False)]
        slide.table(["Skenario", "Prediksi", "WER", "CER"], table, [150, 484, 80, 80], 214, row_height=66, size=13,
                    marker_colors=[SCENARIO_COLORS[n] for n in EXPERIMENTS])


def analysis_slides(deck, project):
    best = LABELS[project.best]
    slide = content(deck, "Analisis", "Kata Sering Salah", f"Pasangan kata yang paling sering tertukar pada {best}")
    rows = [[r.reference, r.prediction, r.count] for r in project.confusions("substitution", 6).itertuples(index=False)]
    slide.table(["Kata acuan", "Prediksi", "Jumlah"], rows, [214, 214, 96], 130, row_height=44, size=13)
    deleted = project.confusions("deletion", 3)
    inserted = project.confusions("insertion", 3)
    slide.note(648, 130, 247, 28, "Paling sering terhapus", MAGENTA, 12)
    for index, row in enumerate(deleted.itertuples(index=False)):
        slide.strip(648, 166 + index * 56, 247, row.reference, f"{row.count} kali")
    slide.note(648, 336, 247, 28, "Paling sering tersisip", PURPLE, 12)
    for index, row in enumerate(inserted.itertuples(index=False)):
        if index < 2:
            slide.strip(648, 372 + index * 56, 247, row.prediction, f"{row.count} kali", PURPLE)

    mine = project.frequency(best_name := project.best)
    names = ["Tidak pernah", "1 sampai 2 kali", "3 sampai 10 kali", "Lebih dari 10 kali"]
    slide = content(deck, "Analisis", "Kata Langka", f"Persentase kata acuan yang salah pada {LABELS[best_name]}")
    slide.bar_chart(64.8, 130, 560, 350, "Menurut kemunculan di data latih", names, [v * 100 for v in mine.values],
                    lambda v: num(v) + "%", colors=[MAGENTA, PURPLE, PURPLE, CYAN], label_width=130)
    slide.note(648, 130, 247, 110, f"Kata yang tidak pernah dilatih salah pada {pct(mine.iloc[0])} kemunculan", MAGENTA, 14)
    slide.note(648, 256, 247, 110, f"Kata yang sering muncul hanya salah pada {pct(mine.iloc[-1])} kemunculan", PURPLE, 14)

    table = project.group_table("Speaker")
    gender = project.splits["test"].drop_duplicates("Speaker").set_index("Speaker").Gender
    slide = content(deck, "Analisis", "Pengaruh Penutur", "WER dalam persen untuk setiap penutur uji")
    slide.column_chart(64.8, 128, 560, 352, [f"{s} {'P' if gender[s] == 'F' else 'L'}" for s in table.group], [
        (LABELS[n], SCENARIO_COLORS[n], list(table[n] * 100)) for n in EXPERIMENTS
    ], num, 9.5)
    sentences = dict(project.speaker_sentences())
    for index, key in enumerate(("Penutur", "Mutu rekaman", "Durasi")):
        if key in sentences:
            slide.note(648, 128 + index * 120, 247, 108, sentences[key], [MAGENTA, PURPLE, MAGENTA][index], 11.5)

    quality = project.group_table("Quality").set_index("group")[project.best]
    habits = [f"{word} pada {speaker}" for word, speaker, _, _ in project.speaker_habits()]
    slide = content(deck, "Analisis", "Aksen dan Rekaman")
    slide.numbered_cards([
        ("Dialek dan aksen", "Seluruh penutur berlabel Sunda tanpa rincian dialek, sehingga aksen diamati per penutur."),
        ("Kebiasaan tutur", f"Beberapa bentuk kata terkumpul pada penutur tertentu, yaitu {join_words(habits)}."),
        ("Mutu rekaman", f"WER rekaman Good {pct(quality['Good'])}, sedangkan Acceptable {pct(quality['Acceptable'])}."),
        ("Lingkungan", "Seluruh rekaman uji dibuat di dalam ruangan sehingga kondisi deraunya relatif seragam."),
    ], y=92, height=90, gap=12)

    findings = project.orthography_findings()[:4]
    slide = content(deck, "Analisis", "Lisan dan Tulisan")
    slide.numbered_cards(findings, y=92, height=90, gap=12, text_size=12)


def closing_slides(deck, project):
    demo = project.demo()
    slide = content(deck, "Demonstrasi", "Sistem", "Masukkan audio Bahasa Sunda, lalu model menampilkan transkripsinya")
    slide.shape("Command", 64.8, 130, 830, 100, [run(demo["command"], 13, WHITE, False, "Consolas")], fill=DARK, radius=9, inset=18, spacing=1.4)
    slide.table(["Bagian", "Teks"], [["Acuan", demo["reference"]], ["Prediksi Exp 2", demo["prediction"]]], [210, 584], 256,
                row_height=70, size=15, marker_colors=[PURPLE, MAGENTA])

    zero, best = project.official["zeroshot"], project.official[project.best]
    mine = project.frequency(project.best)
    slide = content(deck, "Kesimpulan")
    slide.numbered_cards([
        ("Fine-tuning sangat berpengaruh", f"WER turun dari {pct(zero[0])} menjadi {pct(best[0])} dan CER dari {pct(zero[1])} menjadi {pct(best[1])}."),
        ("Konfigurasi terbaik", f"{LABELS[project.best]} unggul tipis dengan learning rate 2e-4. Checkpoint terpilih berasal dari epoch kedua."),
        ("Peran kosakata", f"Kata baru salah pada {pct(mine.iloc[0])} kemunculan, jauh di atas kata yang sering muncul."),
        ("Penutur berbeda, hasil berbeda", dict(project.speaker_sentences())["Penutur"]),
    ], y=92, height=90, gap=12)

    slide = content(deck, "Keterbatasan", "Pengerjaan")
    slide.numbered_cards(project.limitations()[:4], y=92, height=90, gap=12)

    slide = content(deck, "Pengembangan", "Selanjutnya")
    slide.numbered_cards(project.suggestions()[:4], y=92, height=90, gap=12)

    slide = content(deck, "Referensi", "dan Repositori")
    rows = [
        ["Qwen2-Audio", "https://arxiv.org/abs/2407.10759"],
        ["LoRA", "https://arxiv.org/abs/2106.09685"],
        ["QLoRA", "https://arxiv.org/abs/2305.14314"],
        ["Repositori", repository_url()],
    ]
    if artifact_url():
        rows.append(["Model", artifact_url().split("?")[0]])
    rows.extend([f"Korpus {title_case(name)}", url] for name, url in CORPUS_REPOSITORIES.items())
    slide.table(["Sumber", "Tautan"], rows, [220, 574], 92, row_height=43, size=11, gap=5)


def build_deck(project):
    deck = Deck(ROOT_DIR / "report" / "assets" / "slide_template.pptx")
    cover(deck)
    section(deck, "Latar Belakang dan Korpus")
    background(deck, project)
    corpus_slides(deck, project)
    section(deck, "Model dan Sistem")
    model_slides(deck, project)
    section(deck, "Eksperimen")
    experiment_slides(deck, project)
    section(deck, "Hasil dan Analisis")
    result_slides(deck, project)
    example_slides(deck, project)
    analysis_slides(deck, project)
    section(deck, "Demonstrasi dan Penutup")
    closing_slides(deck, project)
    section(deck, "Terima Kasih")
    return deck


def main():
    args = parse_args()
    output = Path(args.output)
    output = output if output.is_absolute() else ROOT_DIR / output
    output.parent.mkdir(parents=True, exist_ok=True)
    deck = build_deck(Project())
    deck.save(output)
    print(f"Presentation with {len(deck.slides)} slides generated at {output}")


if __name__ == "__main__":
    main()
