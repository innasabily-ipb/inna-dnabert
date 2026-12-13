#!/usr/bin/env bash
# =============================================================================
# INNA-DNABERT: versi SEDERHANA untuk server CPU, split 80% training : 20% testing
#   (80% training = 70% train + 10% validasi untuk early stopping dan threshold)
#
#   bash run_inna_cpu.sh 1     tahap 1: buat split 70/10/20 (cepat)
#   bash run_inna_cpu.sh 2     tahap 2: dataset gene level + embedding DNABERT   (paling lama)
#   bash run_inna_cpu.sh 3     tahap 3: training INNA (3 seed, 4 ablasi, 4 LOLO)
#   bash run_inna_cpu.sh 4     tahap 4: statistik (threshold, CI, signifikansi)
#   bash run_inna_cpu.sh all   tahap 1 sampai 4 berurutan
#
#   bash run_inna_cpu.sh 5     OPSIONAL, SANGAT LAMA di CPU (bisa 1 sampai 3 hari):
#                              train ulang baseline window di split baru. setelah selesai,
#                              ulangi statistik:  rm .done/4a_stats_inna && bash run_inna_cpu.sh 4
#
# - langkah yang sudah selesai otomatis DILEWATI kalo script dijalankan ulang
#   (aman kalo job kepotong walltime). hapus folder .done/ untuk mengulang dari awal.
# - log tiap langkah ada di logs/<nama_langkah>.log
# =============================================================================
set -euo pipefail

# ------------------------------------------------------------------ path (sesuaikan kalo beda)
PRE=../dnabert_preprocess
SNPEFF=$PRE/8-snpEff-result
FASTA=$PRE/reference/mtb-refseq-H37Rv.fasta
LABELS=$PRE/labels/11-meta_labels.csv
ENCODER=DNA_bert_6
WIN_OUT=$PRE/output_8020                 # dataset window + sample_split.csv untuk split baru
BASE_MODEL_DIR=dnabert_window_8020       # baseline window yang ditrain ulang (tahap 5)

# ------------------------------------------------------------------ split
TRAIN_RATIO=0.70
DEV_RATIO=0.10
TEST_RATIO=0.20
SPLIT_SEED=42

# ------------------------------------------------------------------ setelan CPU
THREADS=${SLURM_CPUS_PER_TASK:-$(nproc)}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
export TOKENIZERS_PARALLELISM=false
DEV="--device cpu"
TAHAP=${1:-}

mkdir -p logs .done
step() {  # step <nama> <perintah...>
  local name=$1; shift
  if [[ -f .done/$name ]]; then echo "[SKIP] $name (sudah selesai)"; return; fi
  echo "[RUN ] $name  ($(date '+%H:%M:%S'), log: logs/$name.log)"
  if "$@" > "logs/$name.log" 2>&1; then
    touch ".done/$name"; echo "[OK  ] $name ($(date '+%H:%M:%S'))"
  else
    echo "[GAGAL] $name. lihat: tail -50 logs/$name.log"; exit 1
  fi
}
need() { for f in "$@"; do [[ -e $f ]] || { echo "[STOP] file belum ada: $f (jalankan tahap sebelumnya dulu)"; exit 1; }; done; }

if [[ -z $TAHAP ]]; then sed -n '2,20p' "$0"; exit 0; fi
echo "CPU threads: $THREADS | split train/dev/test = $TRAIN_RATIO/$DEV_RATIO/$TEST_RATIO"

# =============================================================================
# TAHAP 1. SPLIT BARU 70/10/20
# preprocess window dipakai sebagai sumber sample_split.csv, supaya INNA dan
# baseline window (kalo tahap 5 dijalankan) memakai sampel test yang sama.
# =============================================================================
if [[ $TAHAP == 1 || $TAHAP == all ]]; then
  need $SNPEFF $FASTA $LABELS
  step 1_split_window python $PRE/prepare_dnabert_multilabel_dataset.py \
    --snpeff_dir $SNPEFF --reference_fasta $FASTA --labels_csv $LABELS --output_dir $WIN_OUT \
    --window_size 250 --kmer 6 \
    --train_ratio $TRAIN_RATIO --dev_ratio $DEV_RATIO --test_ratio $TEST_RATIO --random_state $SPLIT_SEED
  echo "[CEK ] jumlah sampel per split:"; cut -d, -f2 $WIN_OUT/sample_split.csv | sort | uniq -c
fi

# =============================================================================
# TAHAP 2. DATASET GENE LEVEL + EMBEDDING (paling lama di CPU)
# =============================================================================
if [[ $TAHAP == 2 || $TAHAP == all ]]; then
  need $SNPEFF $FASTA $LABELS $ENCODER/config.json $WIN_OUT/sample_split.csv
  [[ -f $ENCODER/pytorch_model.bin || -f $ENCODER/model.safetensors ]] || \
    { echo "[STOP] bobot model tidak ada di $ENCODER (pytorch_model.bin atau model.safetensors)"; exit 1; }
  for VT in all snp_only; do
    OUTD=$PRE/output_gene_8020; [[ $VT == snp_only ]] && OUTD=$PRE/output_gene_8020_snponly
    step 2a_gene_dataset_$VT python $PRE/prepare_inna_gene_dataset.py \
      --snpeff_dir $SNPEFF --reference_fasta $FASTA --labels_csv $LABELS --output_dir $OUTD \
      --sample_split_csv $WIN_OUT/sample_split.csv \
      --promoter_bp 100 --chunk_bp 500 --chunk_stride 450 --variant_types $VT
  done
  echo "[CEK ] ringkasan dataset gene level:"; sed -n '1,30p' $PRE/output_gene_8020/preprocessing_summary.txt
  step 2b_embed_all python embed_gene_chunks.py --data_dir $PRE/output_gene_8020 --encoder_dir $ENCODER \
    --output_dir $PRE/output_gene_8020/emb_dnabert6 --batch_size 16 $DEV
  step 2c_embed_snp_only python embed_gene_chunks.py --data_dir $PRE/output_gene_8020_snponly --encoder_dir $ENCODER \
    --output_dir $PRE/output_gene_8020_snponly/emb_dnabert6 --batch_size 16 $DEV
fi

# =============================================================================
# TAHAP 3. TRAINING INNA-DNABERT (11 run, masing masing sekitar 10 sampai 30 menit)
# =============================================================================
if [[ $TAHAP == 3 || $TAHAP == all ]]; then
  need $PRE/output_gene_8020/emb_dnabert6/embeddings.npy $PRE/output_gene_8020_snponly/emb_dnabert6/embeddings.npy
  G="--data_dir $PRE/output_gene_8020 --emb_dir $PRE/output_gene_8020/emb_dnabert6"
  for s in 42 1 2; do
    step 3a_full_seed$s python train_inna_dnabert.py $G --output_dir inna_output/full_seed$s --seed $s $DEV
  done
  echo "[CEK ] attention vs gen yang dikenal (mass_on_expected harus > uniform_expectation):"
  cut -d, -f1,3,4,6 inna_output/full_seed42/test_attention_concordance.csv
  step 3b_abl_no_gene_level python train_inna_dnabert.py $G --output_dir inna_output/abl_no_gene_level --no_gene_level --seed 42 $DEV
  step 3c_abl_no_drug_cond python train_inna_dnabert.py $G --output_dir inna_output/abl_no_drug_cond --no_drug_conditioning --seed 42 $DEV
  step 3d_abl_presence_only python train_inna_dnabert.py $G --output_dir inna_output/abl_presence_only --presence_only --seed 42 $DEV
  step 3e_abl_snp_only python train_inna_dnabert.py --data_dir $PRE/output_gene_8020_snponly \
    --emb_dir $PRE/output_gene_8020_snponly/emb_dnabert6 --output_dir inna_output/abl_snp_only --seed 42 $DEV
  for L in L1 L2 L3 L4; do
    step 3f_lolo_$L python train_inna_dnabert.py $G --output_dir inna_output/lolo_$L \
      --split_mode lolo --holdout_lineage $L --seed 42 $DEV
  done
fi

# =============================================================================
# TAHAP 4. STATISTIK
# =============================================================================
if [[ $TAHAP == 4 || $TAHAP == all ]]; then
  O=inna_output
  need $O/full_seed42/prediction_per_sample_test.csv
  cmp() { echo "$1=$O/$1/prediction_per_sample_test.csv,$O/$1/prediction_per_sample_dev.csv"; }
  BASELINE_CMP=()
  if [[ -f $BASE_MODEL_DIR/eval_test/prediction_per_sample.csv && -f $BASE_MODEL_DIR/eval_dev/prediction_per_sample.csv ]]; then
    BASELINE_CMP=(--compare "window_baseline=$BASE_MODEL_DIR/eval_test/prediction_per_sample.csv,$BASE_MODEL_DIR/eval_dev/prediction_per_sample.csv")
    echo "[INFO] baseline window ditemukan, ikut dibandingkan."
  else
    echo "[INFO] baseline window belum ada (tahap 5 belum dijalankan), perbandingan baseline dilewati."
  fi
  step 4a_stats_inna python stats_dnabert.py --model_name INNA-DNABERT \
    --test_pred $O/full_seed42/prediction_per_sample_test.csv --dev_pred $O/full_seed42/prediction_per_sample_dev.csv \
    --labels_csv $LABELS ${BASELINE_CMP[@]+"${BASELINE_CMP[@]}"} \
    --compare "$(cmp abl_no_gene_level)" --compare "$(cmp abl_no_drug_cond)" \
    --compare "$(cmp abl_presence_only)" --compare "$(cmp abl_snp_only)" \
    --seed_preds $O/full_seed1/prediction_per_sample_test.csv $O/full_seed2/prediction_per_sample_test.csv \
    --n_boot 2000 --output_dir stats_inna_full
  for L in L1 L2 L3 L4; do
    step 4b_stats_lolo_$L python stats_dnabert.py --model_name INNA_lolo_$L \
      --test_pred $O/lolo_$L/prediction_per_sample_test.csv --dev_pred $O/lolo_$L/prediction_per_sample_dev.csv \
      --n_boot 2000 --output_dir stats_lolo_$L
  done
  echo; echo "=================== RINGKASAN ==================="; cat stats_inna_full/summary.txt
fi

# =============================================================================
# TAHAP 5 (OPSIONAL). TRAIN ULANG BASELINE WINDOW DI SPLIT 70/10/20
# model window lama ditrain di split 70/15/15, jadi sebagian test baru pernah ia lihat.
# =============================================================================
if [[ $TAHAP == 5 ]]; then
  need $WIN_OUT/train.tsv $ENCODER/config.json
  step 5a_train_window python train_dnabert_multilabel.py --data_dir $WIN_OUT --model_name_or_path $ENCODER \
    --output_dir $BASE_MODEL_DIR --max_seq_length 512 --batch_size 16 --epochs 3 --learning_rate 2e-5 $DEV
  step 5b_window_eval_dev python evaluate_dnabert_multilabel.py --data_dir $WIN_OUT --model_dir $BASE_MODEL_DIR/best_model \
    --output_dir $BASE_MODEL_DIR/eval_dev --split dev --max_seq_length 512 --batch_size 16 $DEV
  step 5c_window_eval_test python evaluate_dnabert_multilabel.py --data_dir $WIN_OUT --model_dir $BASE_MODEL_DIR/best_model \
    --output_dir $BASE_MODEL_DIR/eval_test --split test --max_seq_length 512 --batch_size 16 $DEV
  step 5d_window_logo python ablation_dnabert_multilabel.py --data_dir $WIN_OUT --model_dir $BASE_MODEL_DIR/best_model \
    --output_dir $BASE_MODEL_DIR/ablation --split test --max_seq_length 512 --batch_size 16 $DEV
  echo "[INFO] baseline selesai. ulangi statistik: rm .done/4a_stats_inna && bash run_inna_cpu.sh 4"
fi

echo -e "\n[SELESAI] tahap $TAHAP"
