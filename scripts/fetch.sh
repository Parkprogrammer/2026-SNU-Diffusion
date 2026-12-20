#!/bin/bash
# All public downloads of the study (anonymous: no token, no cookies), into weights/ and dl/ of the repository.
#
#   weights/   the 16 SiT-XL/2 checkpoints (8 training steps of the run without REPA, coeff0.0, and of the REPA run,
#              coeff0.5), kept as weights only, and one copy of the SD-VAE
#   dl/        Imagenette, the ImageNet-1k validation split (256 px repack), DINOv2-B, the FID Inception weights,
#              the ADM reference batch for ImageNet 256
#
# usage: bash scripts/fetch.sh        (restartable: finished files are skipped; log: dl/fetch.log)
#        end marker: dl/FETCH_DONE or dl/FETCH_FAILED
set -u
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PY:-python}
LIST=$ROOT/checkpoints.tsv
LOG=$ROOT/dl/fetch.log
VAE=$ROOT/weights/vae_sdvae_ft_mse_f8d4.safetensors
mkdir -p "$ROOT/dl" "$ROOT/weights"
rm -f "$ROOT/dl/FETCH_DONE" "$ROOT/dl/FETCH_FAILED"
fail=0

# One file into its own folder under dl/; the sha256 of every finished file is appended to that folder's SHA256.
get() {
    dir=$ROOT/dl/$1
    url=$2
    name=$(basename "$url")
    mkdir -p "$dir"
    if [ -s "$dir/$name" ] && [ -e "$dir/$name.ok" ]; then echo "skip $name" >> "$LOG"; return 0; fi
    curl -fL --retry 5 --retry-delay 10 -sS -A curl -o "$dir/$name.part" "$url"
    rc=$?
    if [ $rc -eq 0 ]; then
        mv "$dir/$name.part" "$dir/$name"
        (cd "$dir" && sha256sum "$name" >> SHA256)
        touch "$dir/$name.ok"
    fi
    echo "$name rc=$rc $(date '+%H:%M:%S') $(du -h "$dir/$name" 2>/dev/null | cut -f1)" >> "$LOG"
    return $rc
}

# The checkpoints, one at a time. The 400K REPA file goes first: it writes the one stored VAE copy that the other
# REPA steps are compared with.
while IFS=$'\t' read -r arm step sha size; do
    out=$ROOT/weights/coeff$arm/$step
    src=$ROOT/dl/coeff${arm}_400k/$step.pt
    repo=https://huggingface.co/G-REPA/sit-xl-dinov2-b-enc8-sdvae-officialstats-coeff$arm-400k
    url=$repo/resolve/main/checkpoints/$step.pt
    if [ -f "$out/meta.json" ]; then echo "$(date -u +%FT%TZ) skip $arm $step (done)" >> "$LOG"; continue; fi

    # Download; a partial file is resumed.
    mkdir -p "$(dirname "$src")"
    have=$(stat -c %s "$src" 2>/dev/null || echo 0)
    if [ "$have" = "$size" ]; then
        echo "$(date -u +%FT%TZ) have $arm $step (complete on disk)" >> "$LOG"
    else
        echo "$(date -u +%FT%TZ) get $arm $step" >> "$LOG"
        curl -sS -L --fail --retry 8 --retry-delay 20 --retry-all-errors -C - -A curl -o "$src" "$url" >> "$LOG" 2>&1
        rc=$?
        have=$(stat -c %s "$src" 2>/dev/null || echo 0)
        if [ $rc -ne 0 ] || [ "$have" != "$size" ]; then
            echo "$(date -u +%FT%TZ) DOWNLOAD FAILED $arm $step rc=$rc bytes=$have" >> "$LOG"
            fail=1
            continue
        fi
    fi

    # The VAE option depends on the run and on whether the stored copy exists yet.
    vaeopt=()
    if [ "$arm" = "0.5" ]; then
        if [ -f "$VAE" ]; then vaeopt=(--vae-ref "$VAE"); else vaeopt=(--keep-vae "$VAE"); fi
    fi

    # Weights only: sha256, pickle scan, restricted load, bit-exact safetensors copy. The 11 GB download is removed
    # only when checkpoint.py printed 'SLIM OK'.
    if nice -n 19 "$PY" -I "$ROOT/scripts/checkpoint.py" slim "$src" "$out" --sha256 "$sha" --url "$url" \
        "${vaeopt[@]}" >> "$LOG" 2>&1 && tail -n 1 "$LOG" | grep -q '^SLIM OK'; then
        rm -f "$src"
        echo "$(date -u +%FT%TZ) removed download $arm $step" >> "$LOG"
    else
        echo "$(date -u +%FT%TZ) SLIM FAILED $arm $step (download kept)" >> "$LOG"
        fail=1
    fi
done < "$LIST"

# FID Inception weights (pytorch-fid port of the TensorFlow network) and the ADM reference batch (10,000 images and
# the Inception statistics of the full training set).
FIDW=https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights
ADM=https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256
get fid_inception $FIDW/pt_inception-2015-12-05-6726825d.pth || fail=1
get fid_ref $ADM/VIRTUAL_imagenet256_labeled.npz || fail=1

# ImageNet-1k validation split, 256 px repack (ungated): centre crop to square, Lanczos to 256.
VAL=https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256/resolve/main/data
get inval_parquet $VAL/validation-00000-of-00002.parquet || fail=1
get inval_parquet $VAL/validation-00001-of-00002.parquet || fail=1

# DINOv2-B, the teacher.
get dinov2_base https://huggingface.co/facebook/dinov2-base/resolve/main/config.json || fail=1
get dinov2_base https://huggingface.co/facebook/dinov2-base/resolve/main/model.safetensors || fail=1

# Imagenette (10 ImageNet classes, 320 px). The archive is unpacked only if every member stays inside its folder.
get imagenette https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz || fail=1
if [ -s "$ROOT/dl/imagenette/imagenette2-320.tgz" ] && [ ! -d "$ROOT/dl/imagenette/imagenette2-320/val" ]; then
    if tar -tzf "$ROOT/dl/imagenette/imagenette2-320.tgz" | grep -q -E '^/|(^|/)\.\.(/|$)'; then
        echo "imagenette: unsafe member names, not unpacked" >> "$LOG"
        fail=1
    else
        tar -xzf "$ROOT/dl/imagenette/imagenette2-320.tgz" -C "$ROOT/dl/imagenette" --no-same-owner || fail=1
    fi
fi

if [ $fail -eq 0 ]; then touch "$ROOT/dl/FETCH_DONE"; else touch "$ROOT/dl/FETCH_FAILED"; fi
echo "$(date -u +%FT%TZ) end fail=$fail" >> "$LOG"
