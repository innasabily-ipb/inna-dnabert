#!/usr/bin/env bash
# =============================================================================
# INNA-DNABERT: urutan running lengkap (7 poin) untuk server HPC
# Jalankan dari folder dnabert/:   bash run_inna_pipeline.sh [STEP]
# STEP: A | B | C | D | E | F | G | all   (default: all)
# Untuk SLURM: bungkus tiap STEP dalam sbatch terpisah (STEP B butuh GPU paling lama).
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------- konfigurasi
PRE=../dnabert_preprocess                      # folder preprocessing
SNPEFF=$PRE/8-snpEff-result                    # input snpEff (di server)
FASTA=$PRE/reference/mtb-refseq-H37Rv.fasta
LABELS=$PRE/labels/11-meta_labels.csv
WIN_OUT=$PRE/output                            # dataset window (baseline)
BASE_MODEL=dnabert_multilabel_output/best_model # model window yang sudah ditrain
GENE_OUT=$PRE/output_gene                      # dataset gene level (SNP+indel)
GENE_SNP=$PRE/output_gene_snponly              # dataset gene level tanpa indel (ablasi)
ENCODER=DNA_bert_6                             # encoder pretrained
DEVICE=auto
SEEDS="42 1 2"
LINEAGES="L1 L2 L3 L4"
OUT=inna_output
STEP=${1:-all}

run() { echo -e "\n>>> $*"; "$@"; }

# ------------------------------------------------- A. baseline window (tanpa training ulang)
if [[ $STEP == A || $STEP == all ]]; then
  # A1. preprocess window ulang: baris window identik, kolom gene sekarang bersih (fix LOGO)
  run python $PRE/prepare_dnabert_multilabel_dataset.py \
    --snpeff_dir $SNPEFF --reference_fasta $FASTA --labels_csv $LABELS --output_dir $WIN_OUT \
    --window_size 250 --kmer 6 --train_ratio 0.70 --dev_ratio 0.15 --test_ratio 0.15 --random_state 42
  # A2. prediksi baseline di dev (untuk threshold) dan test
  run python evaluate_dnabert_multilabel.py --data_dir $WIN_OUT --model_dir $BASE_MODEL \
    --output_dir baseline_eval_dev --split dev --max_seq_length 512 --batch_size 32 --device $DEVICE
  run python evaluate_dnabert_multilabel.py --data_dir $WIN_OUT --model_dir $BASE_MODEL \
    --output_dir baseline_eval_test --split test --max_seq_length 512 --batch_size 32 --device $DEVICE
  # A3. LOGO baseline ulang (sekarang valid karena kolom gene bersih)
  run python ablation_dnabert_multilabel.py --data_dir $WIN_OUT --model_dir $BASE_MODEL \
    --output_dir baseline_ablation --split test --max_seq_length 512 --batch_size 32 --device $DEVICE
fi

# ------------------------------------------------- B. dataset gene level + embedding DNABERT
if [[ $STEP == B || $STEP == all ]]; then
  # B1. gene level, SNP+MNP+indel, split SAMA dengan baseline (supaya uji berpasangan sah)
  run python $PRE/prepare_inna_gene_dataset.py --snpeff_dir $SNPEFF --reference_fasta $FASTA \
    --labels_csv $LABELS --output_dir $GENE_OUT --sample_split_csv $WIN_OUT/sample_split.csv \
    --promoter_bp 100 --chunk_bp 500 --chunk_stride 450 --variant_types all
  # B2. versi tanpa indel (ablasi indel)
  run python $PRE/prepare_inna_gene_dataset.py --snpeff_dir $SNPEFF --reference_fasta $FASTA \
    --labels_csv $LABELS --output_dir $GENE_SNP --sample_split_csv $WIN_OUT/sample_split.csv \
    --promoter_bp 100 --chunk_bp 500 --chunk_stride 450 --variant_types snp_only
  # B3. embedding (GPU disarankan; --fp16 hanya untuk CUDA)
  run python embed_gene_chunks.py --data_dir $GENE_OUT --encoder_dir $ENCODER \
    --output_dir $GENE_OUT/emb_dnabert6 --batch_size 64 --device $DEVICE
  run python embed_gene_chunks.py --data_dir $GENE_SNP --encoder_dir $ENCODER \
    --output_dir $GENE_SNP/emb_dnabert6 --batch_size 64 --device $DEVICE
  # B4. encoder hasil fine tune window (ablasi encoder: pretrained vs domain adapted)
  run python embed_gene_chunks.py --data_dir $GENE_OUT --encoder_dir $BASE_MODEL \
    --output_dir $GENE_OUT/emb_finetuned --batch_size 64 --device $DEVICE
fi

# ------------------------------------------------- C. INNA-DNABERT full model (multi seed)
if [[ $STEP == C || $STEP == all ]]; then
  for s in $SEEDS; do
    run python train_inna_dnabert.py --data_dir $GENE_OUT --emb_dir $GENE_OUT/emb_dnabert6 \
      --output_dir $OUT/full_seed$s --seed $s --device $DEVICE
  done
fi

# ------------------------------------------------- D. ablasi khusus novelty (seed 42)
if [[ $STEP == D || $STEP == all ]]; then
  run python train_inna_dnabert.py --data_dir $GENE_OUT --emb_dir $GENE_OUT/emb_dnabert6 \
    --output_dir $OUT/abl_no_gene_level --no_gene_level --seed 42 --device $DEVICE
  run python train_inna_dnabert.py --data_dir $GENE_OUT --emb_dir $GENE_OUT/emb_dnabert6 \
    --output_dir $OUT/abl_no_drug_cond --no_drug_conditioning --seed 42 --device $DEVICE
  run python train_inna_dnabert.py --data_dir $GENE_OUT --emb_dir $GENE_OUT/emb_dnabert6 \
    --output_dir $OUT/abl_presence_only --presence_only --seed 42 --device $DEVICE
  run python train_inna_dnabert.py --data_dir $GENE_SNP --emb_dir $GENE_SNP/emb_dnabert6 \
    --output_dir $OUT/abl_snp_only --seed 42 --device $DEVICE
  run python train_inna_dnabert.py --data_dir $GENE_OUT --emb_dir $GENE_OUT/emb_finetuned \
    --output_dir $OUT/abl_encoder_finetuned --seed 42 --device $DEVICE
fi

# ------------------------------------------------- E. leave one lineage out
if [[ $STEP == E || $STEP == all ]]; then
  for L in $LINEAGES; do
    run python train_inna_dnabert.py --data_dir $GENE_OUT --emb_dir $GENE_OUT/emb_dnabert6 \
      --output_dir $OUT/lolo_$L --split_mode lolo --holdout_lineage $L --seed 42 --device $DEVICE
  done
fi

# ------------------------------------------------- F. statistik: threshold, CI, signifikansi
if [[ $STEP == F || $STEP == all ]]; then
  F=$OUT/full_seed42
  CMP=()
  for a in abl_no_gene_level abl_no_drug_cond abl_presence_only abl_snp_only abl_encoder_finetuned; do
    CMP+=(--compare "$a=$OUT/$a/prediction_per_sample_test.csv,$OUT/$a/prediction_per_sample_dev.csv")
  done
  SEED_FILES=()
  for s in $SEEDS; do [[ $s == 42 ]] || SEED_FILES+=("$OUT/full_seed$s/prediction_per_sample_test.csv"); done
  # F1. INNA full vs baseline window vs semua ablasi + multi seed + per lineage
  run python stats_dnabert.py --model_name INNA-DNABERT \
    --test_pred $F/prediction_per_sample_test.csv --dev_pred $F/prediction_per_sample_dev.csv \
    --labels_csv $LABELS \
    --compare "window_baseline=baseline_eval_test/prediction_per_sample.csv,baseline_eval_dev/prediction_per_sample.csv" \
    "${CMP[@]}" --seed_preds "${SEED_FILES[@]}" --n_boot 2000 --output_dir stats_inna_full
  # F2. baseline window sendiri (threshold + CI)
  run python stats_dnabert.py --model_name window_baseline \
    --test_pred baseline_eval_test/prediction_per_sample.csv --dev_pred baseline_eval_dev/prediction_per_sample.csv \
    --labels_csv $LABELS --n_boot 2000 --output_dir stats_baseline
  # F3. tiap fold LOLO (CI di lineage yang ditahan)
  for L in $LINEAGES; do
    run python stats_dnabert.py --model_name INNA_lolo_$L \
      --test_pred $OUT/lolo_$L/prediction_per_sample_test.csv --dev_pred $OUT/lolo_$L/prediction_per_sample_dev.csv \
      --n_boot 2000 --output_dir stats_lolo_$L
  done
fi

# ------------------------------------------------- G. (opsional) validasi eksternal
if [[ $STEP == G ]]; then
  EXT_SNPEFF=${EXT_SNPEFF:?set EXT_SNPEFF=/path/ke/snpeff_eksternal}
  EXT_LABELS=${EXT_LABELS:?set EXT_LABELS=/path/ke/labels_eksternal.csv}
  EXT_OUT=$PRE/output_gene_external
  run python $PRE/prepare_inna_gene_dataset.py --snpeff_dir $EXT_SNPEFF --reference_fasta $FASTA \
    --labels_csv $EXT_LABELS --output_dir $EXT_OUT --split_mode none \
    --promoter_bp 100 --chunk_bp 500 --chunk_stride 450 --variant_types all
  run python embed_gene_chunks.py --data_dir $EXT_OUT --encoder_dir $ENCODER \
    --output_dir $EXT_OUT/emb_dnabert6 --batch_size 64 --device $DEVICE
  run python evaluate_inna_dnabert.py --checkpoint $OUT/full_seed42/best_model.pt \
    --data_dir $EXT_OUT --emb_dir $EXT_OUT/emb_dnabert6 --split all --output_dir $OUT/external_eval
  run python stats_dnabert.py --model_name INNA_external \
    --test_pred $OUT/external_eval/prediction_per_sample_all.csv \
    --dev_pred $OUT/full_seed42/prediction_per_sample_dev.csv --labels_csv $EXT_LABELS \
    --n_boot 2000 --output_dir stats_external
fi

echo -e "\n[DONE] step $STEP selesai."
