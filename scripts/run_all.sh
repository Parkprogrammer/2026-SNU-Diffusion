#!/bin/bash
# Every measurement of the report, in order, on one GPU (about 7 GPU-hours on an H200; inference only).
#
#   prepare    the two image sets, the class prototypes, the FID reference              -> data/        (CPU, under 1 h)
#   probe      every-block probe, 8 training steps on Imagenette, 3 on the other set    -> OUT/probe/   (1.8 GPU-hours)
#   generate   5,000 samples per model at 4 steps, without label, 15,000 more samples,
#              5,000 with the SDE sampler; FID against sample count; Inception score    -> OUT/gen/     (3.5 GPU-hours)
#   erase      erasure grid, the two fine grids, the two repeats                        -> OUT/erase/   (1.7 GPU-hours)
#
# usage: [GPU=0] [PY=python] [OUT=rerun] bash scripts/run_all.sh [prepare] [probe] [generate] [erase]
#        (no stage named: all four, after `bash scripts/fetch.sh`)
#
# Results go to OUT (default rerun/), never to out/, which holds the stored results of the report. A step whose
# result exists is skipped, so the script can be started again. Logs: OUT/logs/. Figures of a rerun:
# `python -I scripts/plot.py --results rerun --out rerun/figs`.
# The probe keeps all token states in GPU memory and peaks at 94 GiB; use fewer images per class on a smaller GPU.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}
OUT=${OUT:-rerun}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
VAE=weights/vae_sdvae_ft_mse_f8d4.safetensors
STATS=weights/coeff0.5/0400000
DINO=dl/dinov2_base
INC=dl/fid_inception/pt_inception-2015-12-05-6726825d.pth
REF=data/ref_adm_train.npz
IMAGES=dl/imagenette/imagenette2-320/val
STEPS8="0400000 0050000 0200000 0100000 0300000 0150000 0250000 0350000"
stages=${*:-prepare probe generate erase}
mkdir -p data "$OUT/logs"

# One step: skipped when its result file exists, stopped with a message when the command fails.
step() {
    name=$1
    result=$2
    shift 2
    if [ -e "$result" ]; then echo "skip $name"; return 0; fi
    echo "run  $name  $(date '+%F %T')"
    if ! "$@" > "$OUT/logs/$name.log" 2>&1; then echo "FAILED $name, see $OUT/logs/$name.log"; exit 1; fi
}

for stage in $stages; do
    case $stage in

    # Image sets (seed 0), class prototypes of the teacher, FID reference statistics with the check of the network.
    prepare)
        step prepare_imagenette data/probe1000.pt $PY -I scripts/prepare.py imagenette --images $IMAGES --vae $VAE \
            --stats-from $STATS --dinov2 $DINO --per-class 100 --out data/probe1000.pt
        step prepare_bank data/proto_bank_1000.pt $PY -I scripts/prepare.py bank --images $IMAGES --dinov2 $DINO \
            --exclude data/probe1000.pt --out data/proto_bank_1000.pt
        step prepare_other data/proto_bank_inval100.pt $PY -I scripts/prepare.py other --parquet dl/inval_parquet \
            --vae $VAE --stats-from $STATS --dinov2 $DINO --out-probe data/probe_inval100.pt \
            --out-bank data/proto_bank_inval100.pt
        step prepare_ref $REF $PY -I scripts/prepare.py ref --inception $INC \
            --npz dl/fid_ref/VIRTUAL_imagenet256_labeled.npz --out $REF
        ;;

    # R2 and the noise / label ablation: Fig. 1d, Fig. 2, Table 2.
    probe)
        for s in $STEPS8; do
            step probe_imagenette_$s "$OUT/probe/imagenette/result_$s.json" $PY -I scripts/probe.py --weights weights \
                --step $s --data data/probe1000.pt --proto data/proto_bank_1000.pt --out "$OUT/probe/imagenette"
        done
        for s in 0400000 0200000 0050000; do
            step probe_other100_$s "$OUT/probe/other100/result_$s.json" $PY -I scripts/probe.py --weights weights \
                --step $s --data data/probe_inval100.pt --proto data/proto_bank_inval100.pt --out "$OUT/probe/other100"
        done
        ;;

    # R1: Fig. 1b, Table 1. The sampler skips runs that are already stored, so the first four lines have no marker.
    generate)
        G="--weights weights --vae $VAE --inception $INC --ref adm=$REF"
        $PY -I scripts/generate.py sample $G --steps 0400000 0200000 0100000 0050000 --out "$OUT/gen/steps" \
            >> "$OUT/logs/generate.log" 2>&1 || { echo "FAILED generate steps"; exit 1; }
        $PY -I scripts/generate.py sample $G --label none --out "$OUT/gen/nolabel" \
            >> "$OUT/logs/generate.log" 2>&1 || { echo "FAILED generate nolabel"; exit 1; }
        $PY -I scripts/generate.py sample $G --n 15000 --offset 5000 --out "$OUT/gen/more" \
            >> "$OUT/logs/generate.log" 2>&1 || { echo "FAILED generate more"; exit 1; }
        $PY -I scripts/generate.py sample $G --sampler sde --nfe 250 --out "$OUT/gen/sde" \
            >> "$OUT/logs/generate.log" 2>&1 || { echo "FAILED generate sde"; exit 1; }
        step fid_vs_n "$OUT/gen/fid_samples.json" $PY -I scripts/generate.py fid-vs-n $REF "$OUT/gen/steps" \
            "$OUT/gen/more" "$OUT/gen/fid_samples.json" "$OUT/gen/sde"
        step inception "$OUT/gen/inception_splits.json" $PY -I scripts/generate.py inception \
            "$OUT/gen/inception_splits.json" "$OUT"/gen/*/gen_*.safetensors
        ;;

    # Extension: Fig. 3. The grid, the fine grids at the two peak blocks, and the two repeats of the grid.
    erase)
        E="--weights weights --step 0400000 --data data/probe1000.pt"
        step erase_main "$OUT/erase/main/intervene_0400000.safetensors" $PY -I scripts/intervene.py $E \
            --ks 4 16 64 --out "$OUT/erase/main"
        step erase_fine_repa "$OUT/erase/fine_repa/intervene_0400000.safetensors" $PY -I scripts/intervene.py $E \
            --arms repa --sites 8 12 --ks 1 2 4 8 --out "$OUT/erase/fine_repa"
        step erase_fine_control "$OUT/erase/fine_control/intervene_0400000.safetensors" $PY -I scripts/intervene.py $E \
            --arms control --sites 20 --ks 1 2 4 8 --out "$OUT/erase/fine_control"
        step erase_swap "$OUT/erase/swap/intervene_0400000.safetensors" $PY -I scripts/intervene.py $E \
            --ks 4 16 --swap --out "$OUT/erase/swap"
        step erase_noise "$OUT/erase/noise/intervene_0400000.safetensors" $PY -I scripts/intervene.py $E \
            --ks 4 16 --noise-seed 1001 --out "$OUT/erase/noise"
        ;;

    *)
        echo "unknown stage: $stage (prepare, probe, generate, erase)"
        exit 1
        ;;
    esac
done
echo "RUN ALL OK: $stages"
