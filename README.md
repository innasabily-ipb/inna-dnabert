# 🧬 INNA-DNABERT Pipeline

## *Mycobacterium tuberculosis* – Multi-label Drug Resistance Prediction

> **README Version**: Preprocessing & Model Pipeline–Aligned — disusun berdasarkan kode dan artefak yang tersedia pada 13 Desember 2026.

Pipeline ini menyiapkan sekuens DNA dari hasil anotasi varian **snpEff** untuk riset prediksi resistensi obat *Mycobacterium tuberculosis*. Repository mencakup dua pendekatan: **baseline DNABERT berbasis window SNP** dan **INNA-DNABERT berbasis representasi gen dengan drug-conditioned attention**.

Setiap sampel memiliki empat label biner: **INH** (isoniazid), **RIF** (rifampicin), **EMB** (ethambutol), dan **PZA** (pyrazinamide). Nilai `1` menunjukkan resisten dan `0` menunjukkan sensitif. Prediksi bersifat **multi-label** karena satu sampel dapat resisten terhadap beberapa obat sekaligus.

Alur dimulai dari **TSV hasil snpEff, genom referensi H37Rv, dan metadata label**. Pengunduhan FASTQ, QC, alignment, variant calling, serta pembuatan anotasi snpEff dilakukan di luar kedua folder pipeline ini.

---

## 📌 Implementation Status

| Komponen | Status pada salinan repository yang ditinjau |
| --- | --- |
| Preprocessing window SNP dan dataset gene-level | Skrip tersedia |
| Encoder pretrained `DNA_bert_6/` | Tersedia secara lokal sebagai repository Git terpisah; perlu disiapkan pada instalasi baru |
| Baseline terlatih `dnabert_multilabel_output/best_model/` | **Tidak disertakan**; folder checkpoint dan hasil eksperimen telah dihapus |
| Embedding, evaluasi, ablasi baseline, ISM, dan statistik | Skrip tersedia |
| Arsitektur INNA-DNABERT | Tersedia dalam `inna_dnabert_core.py` |
| Training baseline `train_dnabert_multilabel.py` | **Belum tersedia**, tetapi dirujuk oleh catatan dan runner CPU |
| Training INNA `train_inna_dnabert.py` | **Belum tersedia**, tetapi dipanggil kedua runner |
| Input `dnabert_preprocess/8-snpEff-result/` | **Belum tersedia**; harus disiapkan dari pipeline WGS |
| Dataset hasil preprocessing dan checkpoint INNA | Belum tersedia pada salinan yang ditinjau |

**Pipeline training belum dapat dijalankan sampai selesai dari salinan ini.** Tambahkan kedua skrip training dan input snpEff terlebih dahulu. Evaluasi baseline memerlukan dataset preprocessing dan checkpoint multi-label yang disediakan terpisah atau dihasilkan melalui training ulang. Perintah INNA yang memerlukan `best_model.pt` berlaku setelah checkpoint tersebut dihasilkan atau disediakan.

---

## 📦 Prerequisites & Library Installation

Gunakan Python **3.10 atau lebih baru** sebagai titik awal environment. Perintah manual menggunakan Bash dan dapat diarahkan ke CPU, CUDA, atau Apple MPS sesuai dukungan PyTorch. Runner `run_inna_cpu.sh` menggunakan `nproc`, sehingga ditujukan untuk Linux/server; pada macOS gunakan perintah manual atau sediakan `nproc` yang kompatibel.

| Library / Komponen | Fungsi | Sumber konfigurasi |
| --- | --- | --- |
| PyTorch `>=2.2` | Encoder, model attention, dan inference | [`requirements.txt`](dnabert/requirements.txt) |
| Transformers `>=4.38` | Tokenizer dan pemuatan DNABERT/BERT | [`requirements.txt`](dnabert/requirements.txt) |
| pandas `>=2.0`, NumPy `>=1.24` | Pengolahan tabel dan embedding | [`requirements.txt`](dnabert/requirements.txt) |
| scikit-learn `>=1.3` | Split sampel dan metrik klasifikasi | [`requirements.txt`](dnabert/requirements.txt) |
| Matplotlib `>=3.7`, tqdm `>=4.66` | Grafik dan progress bar | [`requirements.txt`](dnabert/requirements.txt) |
| Biopython | Pembacaan FASTA pada preprocessing window | Import pada skrip preprocessing; belum tercantum di requirements |
| SciPy | Distribusi statistik, DeLong, dan uji binomial | Import pada `stats_dnabert.py`; belum tercantum di requirements |

Jalankan dari **root repository `inna-dnabert/`**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r dnabert/requirements.txt
python -m pip install biopython scipy
```

Versi pada `requirements.txt` merupakan batas minimum, bukan environment yang dikunci. Setelah environment berhasil divalidasi untuk eksperimen, simpan versi aktualnya:

```bash
python -m pip freeze > requirements-lock.txt
```

GPU disarankan untuk pembuatan embedding dalam jumlah besar. `--device auto` memilih backend yang tersedia; gunakan `--device cpu`, `--device cuda`, atau `--device mps` untuk pemilihan eksplisit. Opsi embedding `--fp16` hanya mengaktifkan autocast pada CUDA.

---

## 📁 Folder Structure

```text
inna-dnabert/
├── README.md
├── dnabert_preprocess/
│   ├── prepare_dnabert_multilabel_dataset.py
│   ├── prepare_inna_gene_dataset.py
│   ├── running.txt
│   ├── reference/
│   │   └── mtb-refseq-H37Rv.fasta
│   └── labels/
│       └── 11-meta_labels.csv
└── dnabert/
    ├── requirements.txt
    ├── embed_gene_chunks.py
    ├── inna_dnabert_core.py
    ├── evaluate_dnabert_multilabel.py
    ├── evaluate_inna_dnabert.py
    ├── ablation_dnabert_multilabel.py
    ├── ism_dnabert_multilabel.py
    ├── stats_dnabert.py
    ├── run_inna_pipeline.sh
    ├── run_inna_cpu.sh
    ├── running.txt
    ├── _running.txt
    └── DNA_bert_6/              # encoder lokal; repository Git terpisah
```

Folder `8-snpEff-result/`, `output/`, `output_gene/`, dan `inna_output/` yang digunakan pada perintah berikut merupakan **input yang harus ditambahkan atau output yang akan dihasilkan**. Folder tersebut belum tersedia pada salinan yang ditinjau, meskipun sudah dirujuk runner.

Folder hasil lama `dnabert_multilabel_output/`, `dnabert_multilabel_output_shap/`, `dnabert_ablation_output/`, dan `dnabert_ism_output/` tidak lagi disertakan. Nama folder hasil pada contoh perintah berikut tetap digunakan sebagai lokasi output atau checkpoint yang harus disediakan; folder tersebut bukan isi bawaan repository.

### Menyiapkan encoder pada instalasi baru

Folder lokal `dnabert/DNA_bert_6/` memiliki repository Git sendiri. Pada repository induk, folder ini tercatat sebagai gitlink dan belum memiliki konfigurasi `.gitmodules`; clone repository induk saja tidak menjamin encoder ikut tersedia. Untuk distribusi kode tanpa bobot model, abaikan folder ini pada repository induk dan siapkan encoder secara terpisah.

Model asal yang dicatat pada `dnabert/running.txt` adalah `zhihan1996/DNA_bert_6`. Gunakan Git LFS saat mengunduhnya. Jalankan hanya bila folder tujuan belum ada:

```bash
cd dnabert
git lfs install
git clone https://huggingface.co/zhihan1996/DNA_bert_6 DNA_bert_6
cd ..
```

Pastikan `git lfs` sudah terpasang, bobot berhasil diunduh sebagai file model lengkap, dan direktori encoder memiliki `config.json`, tokenizer, serta bobot. Encoder ini digunakan untuk embedding; evaluasi baseline tetap memerlukan checkpoint klasifikasi yang terpisah.

---

## 🧾 Input Dataset & Label Format

### 1. TSV anotasi varian per sampel

Tempatkan hasil ekspor snpEff sebagai berikut:

```text
dnabert_preprocess/8-snpEff-result/
├── <sample_id>.renamed.tsv
└── ...
```

Kolom minimum untuk membaca varian adalah `POS`, `REF`, dan `ALT`. Untuk preprocessing window dengan filter gen bawaan, sertakan anotasi gen, efek, dan HGVS; format yang digunakan pipeline adalah:

```text
CHROM  POS  REF  ALT  ANN[*].GENE  ANN[*].EFFECT  ANN[*].HGVS_C  ANN[*].HGVS_P
```

File harus dipisahkan dengan **tab**. `POS` menggunakan koordinat **1-based** dan `REF` harus cocok dengan referensi. Kolom `ANN[*].HGVS_P` digunakan sebagai informasi interpretasi bila tersedia. Pipeline gene-level menentukan lokasi varian berdasarkan koordinat panel, sedangkan pipeline window memakai anotasi untuk filter gen/promoter.

Gunakan nama file `<sample_id>.renamed.tsv` agar pengambilan ID konsisten pada kedua skrip. ID tersebut harus sama dengan `sample_id` di metadata.

### 2. Genom referensi

```text
dnabert_preprocess/reference/mtb-refseq-H37Rv.fasta
```

Panel gene-level menggunakan koordinat tetap H37Rv **NC_000962.3**. Gunakan referensi dengan assembly dan koordinat yang sesuai. Skrip gene-level membaca record FASTA pertama.

### 3. Metadata label

```csv
sample_id,lineage,label_INH,label_RIF,label_EMB,label_PZA
SAMPLE_001,L2,1,1,0,0
SAMPLE_002,L4,0,0,0,1
```

Contoh di atas hanya menunjukkan format. Empat kolom label harus lengkap dan berisi `0` atau `1`. Kolom `lineage` opsional untuk preprocessing, tetapi diperlukan agar evaluasi berdasarkan lineage dan eksperimen LOLO bermakna. Sampel dengan label yang hilang tidak digunakan. Pastikan setiap `sample_id` unik sebelum menjalankan pipeline.

### 4. Panel gen kandidat

| Obat | Gen dalam panel implementasi |
| --- | --- |
| INH | `katG`, `inhA`, `fabG1`, `ahpC`, `ndh`, `kasA`, `furA` |
| RIF | `rpoB`, `rpoA`, `rpoC` |
| EMB | `embA`, `embB`, `embC`, `embR`, `ubiA` |
| PZA | `pncA`, `rpsA`, `panD`, `clpC1` |

Panel berisi **19 gen kandidat**. Asosiasi obat pada tabel mengikuti konfigurasi kode dan digunakan untuk anotasi serta analisis attention; semua query obat pada model dapat memperhatikan seluruh gen.

---

## 🧠 Model Architecture & Data Flow

```mermaid
flowchart TD
    A[TSV snpEff + FASTA H37Rv + metadata label] --> B[Window SNP + 6-mer]
    A --> C[Panel 19 gen + promoter]
    B --> D[Baseline DNABERT multi-label]
    D --> E[Probabilitas window]
    E --> F[Max-pooling per sampel dan obat]
    C --> G[ALT diterapkan; lokus tanpa varian memakai referensi]
    G --> H[Chunk 500 bp, stride 450 bp]
    H --> I[Frozen DNABERT-6 + cache embedding]
    I --> J[Embedding chunk + selisih terhadap referensi]
    J --> K[Attention pooling chunk per gen + gene identity]
    K --> L[Drug-conditioned gene attention]
    L --> M[Empat MLP head + sigmoid]
    F --> N[Evaluasi, interpretasi, dan statistik]
    M --> N
```

**Baseline window** merepresentasikan setiap SNP sebagai window referensi yang satu basanya diganti dengan ALT. Window tersebut membawa label sampel; probabilitas antar-window kemudian diagregasikan dengan maksimum per obat untuk menghasilkan prediksi sampel.

**INNA-DNABERT** mempertahankan panel lokus yang sama untuk setiap sampel, termasuk lokus tanpa varian. Embedding DNABERT dibekukan dan disimpan, lalu dipakai oleh head hierarkis. Fitur chunk menggabungkan `LayerNorm(embedding)` dengan selisih embedding terhadap referensi yang diberi skala. Attention melakukan pooling chunk menjadi representasi gen; query yang dipelajari per obat kemudian menghasilkan konteks untuk empat head prediksi.

---

## 🚀 Pipeline Execution (Run Sequentially)

**Semua perintah pada bagian ini dijalankan dari root repository**, kecuali bagian runner CPU/HPC yang secara eksplisit masuk ke `dnabert/`. Aktifkan environment terlebih dahulu. Pilih satu rancangan split untuk eksperimen dan gunakan kembali pemetaan sampelnya.

### Step Preprocessing 1 – Build SNP Windows & Sample Split

* **Tujuan:** memfilter SNP pada lokus kandidat, membuat window ALT, mengubahnya menjadi overlapping 6-mer, dan membagi data berdasarkan sampel.
* **Parameter utama:** `--window_size 250` berarti 250 bp kiri + SNP + 250 bp kanan, sehingga panjang maksimum normal adalah **501 bp**, bukan 250 bp. `--promoter_window 100` mempertahankan anotasi upstream hingga 100 bp; downstream tidak dipertahankan oleh filter bawaan.
* **Running:**

```bash
python dnabert_preprocess/prepare_dnabert_multilabel_dataset.py \
  --snpeff_dir dnabert_preprocess/8-snpEff-result \
  --reference_fasta dnabert_preprocess/reference/mtb-refseq-H37Rv.fasta \
  --labels_csv dnabert_preprocess/labels/11-meta_labels.csv \
  --output_dir dnabert_preprocess/output \
  --window_size 250 --kmer 6 \
  --promoter_window 100 --max_n_fraction 0.10 \
  --train_ratio 0.70 --dev_ratio 0.15 --test_ratio 0.15 \
  --random_state 42
```

* **Output:**

```text
dnabert_preprocess/output/
├── all_dnabert_windows.tsv
├── train.tsv
├── dev.tsv
├── test.tsv
├── sample_split.csv
├── skipped_variants.csv
├── label_distribution.csv
└── preprocessing_summary.txt
```

Kolom split TSV: `sample_id`, `gene`, `sequence`, serta empat `label_<DRUG>`. `sequence` berisi 6-mer yang dipisahkan spasi. File lengkap `all_dnabert_windows.tsv` juga menyimpan koordinat, alel, anotasi gen mentah, dan efek varian untuk analisis ISM.

Seluruh window dari satu sampel masuk ke split yang sama. Stratifikasi kombinasi label dicoba jika jumlah sampel tiap kombinasi mencukupi. Hanya sampel yang menghasilkan window valid masuk ke `sample_split.csv`. Opsi `--genes_file <file>` mengganti daftar kandidat; `--no_gene_filter` menonaktifkan filter.

### Step Model 1 – Evaluate the Window Baseline

* **Tujuan:** mengevaluasi checkpoint baseline pada dev dan test, serta menghasilkan prediksi tingkat sampel untuk statistik.
* **Prasyarat:** dataset Step Preprocessing 1 dan checkpoint multi-label `dnabert/dnabert_multilabel_output/best_model/` yang harus disediakan terpisah. Folder ini tidak disertakan dalam repository; perintah berikut baru dapat dijalankan setelah checkpoint tersedia.
* **Running:**

```bash
for SPLIT in dev test; do
  python dnabert/evaluate_dnabert_multilabel.py \
    --data_dir dnabert_preprocess/output \
    --model_dir dnabert/dnabert_multilabel_output/best_model \
    --output_dir dnabert/baseline_eval_${SPLIT} \
    --split "$SPLIT" \
    --max_seq_length 512 --batch_size 8 \
    --threshold 0.5 --device auto
done
```

* **Output per folder evaluasi:** `prediction_probabilities.csv`, `prediction_labels.csv`, `metrics_per_drug.csv`, kurva ROC/PR per obat, dan `roc_pr_summary.png` untuk tingkat window. Dengan `sample_id`, skrip juga menghasilkan `prediction_per_sample.csv`, `metrics_per_drug_per_sample.csv`, dan `roc_pr_summary_per_sample.png`.

Gunakan output **per sampel** sebagai dasar perbandingan model. Pastikan checkpoint berasal dari training yang tidak pernah melihat sampel dev/test yang dievaluasi. Menghasilkan ulang split tidak membuktikan kesesuaian split dengan checkpoint lama.

**Training ulang baseline:** `train_dnabert_multilabel.py` belum tersedia. File `training_args.json` dan hasil training lama juga sudah dihapus, sehingga konfigurasi training tidak dapat direproduksi hanya dari salinan repository saat ini. Encoder pretrained `DNA_bert_6` bukan pengganti checkpoint klasifikasi empat label.

### Step Preprocessing 2 – Build the Gene-level Dataset

* **Tujuan:** membentuk panel lokus tetap, menerapkan SNP/MNP/indel ke sekuens, dan membagi lokus menjadi chunk pada koordinat referensi.
* **Parameter utama:** promoter 100 bp, chunk 500 bp, stride 450 bp, dan reuse `sample_split.csv` untuk menyelaraskan eksperimen dengan baseline.
* **Running:**

```bash
python dnabert_preprocess/prepare_inna_gene_dataset.py \
  --snpeff_dir dnabert_preprocess/8-snpEff-result \
  --reference_fasta dnabert_preprocess/reference/mtb-refseq-H37Rv.fasta \
  --labels_csv dnabert_preprocess/labels/11-meta_labels.csv \
  --output_dir dnabert_preprocess/output_gene \
  --sample_split_csv dnabert_preprocess/output/sample_split.csv \
  --promoter_bp 100 --chunk_bp 500 --chunk_stride 450 \
  --variant_types all
```

* **Output:**

```text
dnabert_preprocess/output_gene/
├── gene_panel.tsv
├── reference_chunks.tsv
├── sample_chunks.tsv
├── variants_panel.tsv
├── samples.tsv
├── skipped_variants.csv
├── config_used.json
└── preprocessing_summary.txt
```

`reference_chunks.tsv` menyimpan seluruh chunk referensi, sedangkan `sample_chunks.tsv` hanya menyimpan chunk yang memiliki varian terapan. Loader mengisi chunk lainnya dengan referensi. Karena itu, sampel tanpa varian panel tetap dapat direpresentasikan.

Varian tumpang tindih, `REF` yang tidak cocok, varian melintasi batas lokus, dan ALT multialelik/simbolik dapat dilewati serta dicatat. Chunk yang memanjang melampaui **515 bp** akibat insersi dipotong dan diberi penanda `truncated`.

**Ablasi SNP-only:** ulangi perintah dengan `--variant_types snp_only` dan `--output_dir dnabert_preprocess/output_gene_snponly`. Mode ini mengecualikan MNP serta indel. Buat embedding terpisah untuk dataset tersebut.

**Catatan split:** sampel gene-level yang tidak tercantum pada split baseline otomatis diberi split `train` dan memunculkan peringatan. Periksa `samples.tsv` dan kesamaan ID dev/test sebelum melakukan perbandingan berpasangan.

### Step Model 2 – Cache Frozen DNABERT Embeddings

* **Tujuan:** menghitung embedding sekali per sekuens chunk unik agar embedding referensi yang berulang tidak dihitung untuk setiap sampel.
* **Parameter utama:** DNABERT-6, overlapping 6-mer, maksimum 512 token, dan mean pooling yang mengecualikan `[CLS]`, `[SEP]`, serta padding.
* **Running:**

```bash
python dnabert/embed_gene_chunks.py \
  --data_dir dnabert_preprocess/output_gene \
  --encoder_dir dnabert/DNA_bert_6 \
  --output_dir dnabert_preprocess/output_gene/emb_dnabert6 \
  --kmer 6 --max_seq_length 512 \
  --batch_size 16 --pooling mean --device auto
```

* **Output:**

```text
dnabert_preprocess/output_gene/emb_dnabert6/
├── embeddings.npy
├── embedding_index.tsv
└── config.json
```

Embedding disimpan sebagai `float16` dengan dimensi hidden **768** untuk encoder yang tersedia. `embedding_index.tsv` memetakan hash sekuens ke baris embedding. `--pooling cls` tersedia sebagai alternatif. Untuk ablasi encoder, gunakan baseline yang telah di-fine-tune sebagai `--encoder_dir` dan simpan ke folder embedding lain; checkpoint tersebut harus dilatih dengan pemisahan sampel yang sesuai.

### Step Model 3 – Train INNA-DNABERT (Requires Missing Trainer)

* **Tujuan:** melatih head INNA di atas embedding yang dibekukan, menjalankan beberapa seed, ablasi arsitektur, dan leave-one-lineage-out (LOLO).
* **Status:** pemanggilan tersedia di runner, tetapi **`dnabert/train_inna_dnabert.py` belum ada**. Tambahkan trainer yang kompatibel dengan `inna_dnabert_core.py` sebelum menjalankan tahap ini.
* **Running setelah trainer tersedia**, menggunakan dataset HPC/manual dari tahap sebelumnya:

```bash
cd dnabert
bash run_inna_pipeline.sh C
cd ..
```

Runner C memanggil trainer dengan `--data_dir`, `--emb_dir`, `--output_dir`, `--seed`, dan `--device` untuk seed **42, 1, dan 2**. Dataset dan embedding default-nya adalah `output_gene/` serta `emb_dnabert6/`.

Runner dan evaluator mengharapkan checkpoint `inna_output/full_seed42/best_model.pt` serta prediksi dev/test pada folder tiap run. Isi training loop, loss, optimizer, early stopping, dan default hyperparameter trainer belum dapat diverifikasi tanpa file tersebut.

### Step Model 4 – Evaluate & Interpret an INNA Checkpoint

* **Tujuan:** menghasilkan probabilitas sampel, metrik, attention, LOGO, ISM berbasis reversion, dan jaringan asosiasi gen–obat.
* **Prasyarat:** checkpoint INNA yang kompatibel, dataset gene-level, dan embedding dari encoder yang sama.
* **Running:**

```bash
for SPLIT in dev test; do
  python dnabert/evaluate_inna_dnabert.py \
    --checkpoint dnabert/inna_output/full_seed42/best_model.pt \
    --data_dir dnabert_preprocess/output_gene \
    --emb_dir dnabert_preprocess/output_gene/emb_dnabert6 \
    --split "$SPLIT" \
    --output_dir dnabert/inna_output/full_seed42 \
    --device auto
done
```

* **Output untuk `--split test`:**

```text
prediction_per_sample_test.csv
metrics_per_drug_test.csv
test_attention_per_sample.csv
test_gene_drug_attention_all.csv
test_gene_drug_attention_resistant.csv
test_gene_drug_attention_heatmap.png
test_attention_concordance.csv
test_logo_summary.csv
test_logo_heatmap.png
test_ism_per_carrier.csv
test_ism_variant_effects.csv
test_ism_summary_all_drugs.png
test_gene_drug_network_edges.csv
test_gene_drug_network.png
```

Output ISM dihasilkan jika terdapat varian untuk dianalisis. Tambahkan `--no_interpret` untuk melewati analisis interpretasi. Metrik dan label prediksi evaluator memakai threshold **0.5**; threshold hasil optimasi dev dilaporkan terpisah oleh skrip statistik.

Pada INNA, ISM mengembalikan **seluruh chunk yang memuat varian** ke referensi. Jika chunk tersebut berisi beberapa varian, efek reversion mencerminkan gabungan varian dalam chunk. Gunakan penanda `clean` atau `clean_fraction` untuk membedakan efek yang dapat dikaitkan dengan satu varian. Attention, LOGO, dan ISM menjelaskan perilaku model; hasilnya tidak membuktikan hubungan kausal biologis.

### Step Analysis 1 – Window Baseline Ablation

* **Tujuan:** menghapus window milik satu gen (LOGO), lalu membandingkan agregasi max, mean, dan top-3 mean tanpa training ulang.
* **Running:**

```bash
python dnabert/ablation_dnabert_multilabel.py \
  --data_dir dnabert_preprocess/output \
  --model_dir dnabert/dnabert_multilabel_output/best_model \
  --output_dir dnabert/baseline_ablation \
  --split test --max_seq_length 512 \
  --batch_size 8 --top_k 3 --device auto
```

* **Output:** `window_predictions.csv`, `ablation_logo_summary.csv`, heatmap dan bar chart LOGO, `ablation_aggregation_summary.csv`, grafik agregasi, serta `config_used.json`.

Inference dilakukan sekali, lalu seluruh ablasi dihitung dari cache. Sampel yang kehilangan semua window setelah LOGO diberi probabilitas `0.0`. Delta AUROC/AUPRC dihitung sebagai **ablated − baseline**; nilai negatif berarti performa turun setelah gen dihapus.

Untuk mengulang analisis dari cache tanpa inference/PyTorch:

```bash
python dnabert/ablation_dnabert_multilabel.py \
  --output_dir dnabert/baseline_ablation_replot \
  --window_predictions_csv dnabert/baseline_ablation/window_predictions.csv
```

### Step Analysis 2 – Window In-Silico Mutagenesis (ISM)

* **Tujuan:** membandingkan prediksi window ALT dengan window yang satu basa variannya dikembalikan ke REF.
* **Definisi:** `delta_<DRUG> = P(resisten | ALT window) − P(resisten | REF window)`.
* **Running:**

```bash
python dnabert/ism_dnabert_multilabel.py \
  --windows_tsv dnabert_preprocess/output/all_dnabert_windows.tsv \
  --sample_split_csv dnabert_preprocess/output/sample_split.csv \
  --model_dir dnabert/dnabert_multilabel_output/best_model \
  --output_dir dnabert/window_ism \
  --split test --window_size 250 --max_seq_length 512 \
  --batch_size 8 --top_n 15 --device auto
```

* **Output:** `ism_variant_effects.csv`, `ism_summary_all_drugs.png`, `ism_beeswarm_all_drugs.png`, bar/beeswarm per obat, dan `config_used.json`.

`--window_size` harus sama dengan preprocessing agar posisi basa yang dikembalikan tepat. Delta positif berarti ALT meningkatkan probabilitas resistensi menurut model. Skrip menghitung efek per varian unik; pada beeswarm, efek yang sama diulang sesuai jumlah sampel pembawa, sehingga titik bukan estimasi efek individual yang berbeda.

Untuk membuat ulang grafik dari cache:

```bash
python dnabert/ism_dnabert_multilabel.py \
  --output_dir dnabert/window_ism_replot \
  --cached_effects_csv dnabert/window_ism/ism_variant_effects.csv
```

Evaluator baseline juga menyediakan `--run_shap --shap_max_samples 32 --shap_top_features 20`. Implementasinya adalah **gradient × input embeddings** dengan tampilan SHAP-like, bukan perhitungan nilai Shapley. Output disimpan di subfolder `dnabert_shap_output/`.

### Step Analysis 3 – Threshold Optimisation & Statistical Evaluation

* **Tujuan:** memilih threshold pada dev, menerapkannya ke test, menghitung interval kepercayaan, dan membandingkan model secara berpasangan.
* **Running untuk baseline**, setelah evaluasi dev/test:

```bash
python dnabert/stats_dnabert.py \
  --model_name window_baseline \
  --test_pred dnabert/baseline_eval_test/prediction_per_sample.csv \
  --dev_pred dnabert/baseline_eval_dev/prediction_per_sample.csv \
  --labels_csv dnabert_preprocess/labels/11-meta_labels.csv \
  --n_boot 2000 --output_dir dnabert/stats_baseline
```

* **Running untuk INNA vs baseline**, setelah prediksi INNA tersedia:

```bash
python dnabert/stats_dnabert.py \
  --model_name INNA-DNABERT \
  --test_pred dnabert/inna_output/full_seed42/prediction_per_sample_test.csv \
  --dev_pred dnabert/inna_output/full_seed42/prediction_per_sample_dev.csv \
  --labels_csv dnabert_preprocess/labels/11-meta_labels.csv \
  --compare "window_baseline=dnabert/baseline_eval_test/prediction_per_sample.csv,dnabert/baseline_eval_dev/prediction_per_sample.csv" \
  --n_boot 2000 --output_dir dnabert/stats_inna_full
```

* **Metode:** threshold tetap 0.5, Youden, F1, dan `sens90` (spesifisitas tertinggi dengan sensitivitas dev ≥0.90); bootstrap tingkat sampel untuk CI 95%; DeLong untuk AUROC; paired bootstrap untuk selisih AUPRC; McNemar exact untuk perbedaan ketepatan label; serta koreksi Holm antar empat obat pada setiap perbandingan/jenis uji.
* **Output utama:** `thresholds.csv`, `auc_ci.csv`, `thresholded_metrics_ci.csv`, `bootstrap_replicates.csv.gz`, `auroc_forest_plot.png`, dan `summary.txt`. `paired_comparisons.csv` muncul bila `--compare` digunakan; `lineage_stratified_metrics.csv` bila metadata lineage tersedia.

Untuk ringkasan beberapa seed, tambahkan `--seed_preds <prediction_seed1.csv> <prediction_seed2.csv>`; output tambahan berupa `seed_runs.csv` dan `seed_summary.csv`. Skrip statistik dapat dijalankan tanpa PyTorch.

**Threshold dipilih hanya dari dev.** Tanpa `--dev_pred`, seluruh metode kembali ke 0.5. Skrip membandingkan model pada irisan ID sampel test, sehingga periksa cakupan irisan dan konsistensi label. AUROC/AUPRC dapat bernilai `NaN` jika hanya satu kelas tersedia.

---

## 🖥️ CPU & HPC Pipeline Runners

Kedua runner harus dijalankan dari folder `dnabert/`. Runner merupakan orkestrasi perintah; keberadaannya tidak menjamin semua input dan trainer sudah tersedia.

### HPC / GPU: `run_inna_pipeline.sh`

| Step | Proses | Prasyarat tambahan |
| --- | --- | --- |
| `A` | Preprocess window 70/15/15, evaluasi dev/test, LOGO baseline | Input snpEff dan checkpoint baseline |
| `B` | Dataset gene-level all/SNP-only dan tiga cache embedding | Split A, encoder pretrained, dan baseline fine-tuned |
| `C` | INNA penuh dengan seed 42, 1, 2 | Trainer INNA yang belum tersedia |
| `D` | Ablasi gene-level, drug conditioning, presence-only, SNP-only, dan encoder fine-tuned | Trainer INNA dan embedding terkait |
| `E` | LOLO untuk L1, L2, L3, L4 | Trainer INNA dan sampel pada lineage terkait |
| `F` | Statistik INNA, baseline, ablasi, multi-seed, dan LOLO | Prediksi dari tahap sebelumnya |
| `G` | Validasi eksternal | Checkpoint INNA, `EXT_SNPEFF`, dan `EXT_LABELS` |
| `all` | Menjalankan A–F | Seluruh prasyarat A–F; **G tidak termasuk** |

Contoh menjalankan runner setelah input, checkpoint baseline, dan encoder lengkap. Step A membutuhkan checkpoint baseline; Step B juga membutuhkannya untuk embedding encoder fine-tuned:

```bash
cd dnabert
bash run_inna_pipeline.sh A
bash run_inna_pipeline.sh B
cd ..
```

Validasi eksternal dijalankan terpisah dari `dnabert/`:

```bash
EXT_SNPEFF=/path/to/external_snpeff \
EXT_LABELS=/path/to/external_labels.csv \
bash run_inna_pipeline.sh G
```

Path pada contoh eksternal harus diganti dengan data sebenarnya. Tahap G memakai `--split_mode none` saat preprocessing dan `--split all` saat evaluasi. Panel, promoter, chunk layout, dan encoder harus sesuai checkpoint training; threshold tetap berasal dari dev internal.

### Linux CPU: `run_inna_cpu.sh`

Runner CPU memisahkan data menjadi **70% train, 10% dev, dan 20% test**. Istilah 80/20 pada nama folder berarti 80% pengembangan (train + dev) dan 20% test.

| Tahap | Proses |
| --- | --- |
| `1` | Preprocessing window ke `output_8020/` dan split 70/10/20 |
| `2` | Gene-level all/SNP-only ke `output_gene_8020*` dan embedding CPU batch 16 |
| `3` | INNA tiga seed, empat ablasi, dan empat LOLO; memerlukan trainer yang belum tersedia |
| `4` | Statistik INNA dan LOLO; baseline disertakan jika hasil tahap 5 tersedia |
| `5` | Opsional: training ulang baseline pada split baru, evaluasi, dan LOGO; memerlukan trainer baseline yang belum tersedia |
| `all` | Tahap 1–4; **tahap 5 tidak termasuk** |

```bash
cd dnabert
bash run_inna_cpu.sh 1
bash run_inna_cpu.sh 2
cd ..
```

Runner menyimpan log di `dnabert/logs/` dan penanda selesai di `dnabert/.done/`. Langkah dengan penanda selesai dilewati saat diulang. Jika input atau konfigurasi berubah, hapus penanda langkah terkait beserta penanda langkah lanjutan yang perlu dihitung ulang.

**Jangan memakai baseline lama 70/15/15 untuk pembandingan pada test baru 70/10/20 tanpa training ulang yang sesuai.** Sebagian sampel test baru dapat pernah masuk training lama. Kedua runner juga memakai nama output `inna_output/` dan `stats_inna_full/` yang sama; gunakan checkout atau konfigurasi folder berbeda untuk eksperimen CPU dan HPC agar hasil tidak tertimpa.

---

## 🔧 Parameter Summary & Configuration Rationale

| Tahap | Parameter | Nilai bawaan / konfigurasi | Fungsi dan implikasi |
| --- | --- | --- | --- |
| Window | `window_size` | 250 | Jangkauan kiri/kanan; menghasilkan hingga 501 bp |
| Window | `kmer` | 6 | 501 bp menjadi 496 overlapping 6-mer, sebelum token khusus |
| Window | `promoter_window` | 100 bp | Batas anotasi upstream pada filter kandidat |
| Window | `max_n_fraction` | 0.10 | Melewati window dengan proporsi `N` >10% |
| Window / HPC | train/dev/test | 0.70 / 0.15 / 0.15 | Pemisahan tingkat sampel; seed split 42 |
| CPU runner | train/dev/test | 0.70 / 0.10 / 0.20 | Rancangan split alternatif, bukan split HPC |
| Gene-level | `promoter_bp` | 100 bp | Memperluas lokus ke arah upstream sesuai strand |
| Gene-level | `chunk_bp` / `chunk_stride` | 500 / 450 bp | Overlap 50 bp pada chunk penuh |
| Gene-level | `variant_types` | `all` | SNP, MNP, insersi, delesi, dan alel kompleks yang dapat diterapkan |
| Gene-level | Batas chunk ALT | 515 bp | 510 6-mer + dua token khusus; sekuens lebih panjang dipotong |
| Embedding | `max_seq_length` | 512 token | Sesuai batas posisi encoder yang tersedia |
| Embedding | `pooling` | `mean` | Merata-ratakan token biologis tanpa padding/token batas |
| Embedding | `batch_size` | 64 pada CLI; 16 pada contoh/CPU | Sesuaikan dengan memori perangkat |
| Encoder | hidden/layer/head | 768 / 12 / 12 | Nilai pada `DNA_bert_6/config.json` |
| INNA core | hidden / attention heads / dropout | 128 / 4 / 0.3 | Default constructor model; trainer/checkpoint dapat menggantinya |
| Evaluasi | threshold | 0.5 | Threshold label pada evaluator; optimasi dilakukan terpisah |
| Statistik | `n_boot` | 2000 | Jumlah replikasi bootstrap tingkat sampel |
| Statistik | `primary_method` | `youden` | Metode threshold utama untuk McNemar dan tabel lineage |
| Statistik | `min_lineage_n` | 20 | Jumlah minimum sampel untuk AUROC per lineage |

Nilai tersebut mendokumentasikan implementasi dan konfigurasi runner. Nilai bawaan belum menunjukkan bahwa hyperparameter tersebut optimal untuk semua dataset.

---

## 🔬 Reproducibility & Interpretation Notes

* **Unit evaluasi adalah sampel.** Jumlah window bukan jumlah isolat independen; gunakan prediksi per sampel untuk statistik dan pembandingan model.
* **Simpan split dan provenance checkpoint.** Catat `sample_split.csv`, konfigurasi preprocessing, identitas encoder, versi dependensi, seed, dan asal checkpoint. Metadata historis saja belum membuktikan bahwa bobot lama cocok dengan split yang dibuat ulang.
* **Jaga dev/test terpisah dari training.** LOLO dan validasi eksternal memerlukan rancangan split yang sesuai. Pada eksperimen LOLO, menggunakan encoder fine-tuned pada data yang mencakup lineage holdout dapat membocorkan informasi.
* **Periksa log preprocessing.** Tinjau varian terlewati, `REF` mismatch, chunk terpotong, distribusi label, dan penetapan sampel tambahan ke train. Gen tanpa varian terapan menggunakan referensi; pipeline tidak memakai mask coverage untuk membedakan lokus referensi dari lokus yang tidak teramati.
* **Baca AUPRC bersama prevalensi.** Distribusi kelas dapat sangat tidak seimbang; laporkan dukungan positif/negatif dan CI bersama skor.
* **Bedakan tanda delta.** LOGO menggunakan performa setelah ablasi dikurangi baseline, sedangkan ISM menggunakan probabilitas ALT/aktual dikurangi REF/reverted.
* **Hasil eksperimen tidak disertakan.** Folder checkpoint baseline, hasil evaluasi/SHAP-like, ablasi, dan ISM lama telah dihapus. Path output pada dokumentasi menunjukkan hasil yang akan dibuat setelah prasyaratnya dipenuhi.

---

## ✅ Final Output

| Kebutuhan riset | Output utama |
| --- | --- |
| Dataset baseline | `dnabert_preprocess/output/{train,dev,test}.tsv` dan `sample_split.csv` |
| Dataset INNA | `dnabert_preprocess/output_gene/` |
| Cache encoder | `dnabert_preprocess/output_gene/emb_dnabert6/` |
| Prediksi baseline per sampel | `dnabert/baseline_eval_test/prediction_per_sample.csv` |
| Prediksi INNA per sampel | `dnabert/inna_output/full_seed42/prediction_per_sample_test.csv` |
| Interpretasi INNA | Attention, LOGO, ISM, dan jaringan gen–obat pada folder evaluasi |
| Statistik | `dnabert/stats_baseline/` dan `dnabert/stats_inna_full/` |

Prediksi per sampel memuat `sample_id`, `probability_<DRUG>`, `predicted_label_<DRUG>`, dan `true_label_<DRUG>`. Struktur ini menjadi penghubung antara evaluasi baseline, evaluasi INNA, dan analisis statistik. Output INNA bergantung pada tersedianya trainer atau checkpoint yang kompatibel.
