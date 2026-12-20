# What does representation alignment change inside a diffusion transformer?

Mini-project for 430.758 Generative Diffusion Models (Seoul National University, Fall 2026), Track G.

A training-free study of REPA (Yu et al., ICLR 2025) on a public pair of SiT-XL/2 runs, one trained without and one
with REPA, eight checkpoints each (50K to 400K steps). Nothing is trained here: every number comes from forward passes
of the public checkpoints.

- **R1 (reproduction):** FID of both runs against the training step.
- **R2 (reproduction):** DINOv2 content of the hidden state after every block.
- **Extension:** is the aligned subspace privileged for the later blocks? Tested by erasing directions from the hidden
  state.

## Layout

| path | content |
|---|---|
| `scripts/` | all code: nine files (table below) |
| `out/` | stored results of the report: small JSON files and per-image arrays, enough to redraw every figure without a GPU |
| `figs/` | the figures drawn from `out/` |
| `checkpoints.tsv` | sha256 and size of the 16 public checkpoints, read by `scripts/fetch.sh` |

## Figures and numbers from the stored results

Requirements: Python 3.11, `numpy`, `matplotlib`, `safetensors`. No GPU, a few seconds each.

| report | command |
|---|---|
| Fig. 1 (b), (d) | `python -I scripts/plot.py fig1` |
| Fig. 2 | `python -I scripts/plot.py fig2` |
| Fig. 3 | `python -I scripts/plot.py fig3` |
| Tables 1 and 2, numbers quoted in the text | `python -I scripts/plot.py numbers` |

The figure commands write to `figs/` and print every number they draw. Panels (a) and (c) of Fig. 1 are taken from the
REPA paper and are not made here.

## Everything from scratch

Requirements: `requirements.txt` (torch 2.6 with CUDA), one GPU. Set `PY` to the Python to use (default `python`).

```
bash scripts/fetch.sh        # public downloads: 16 checkpoints (11 GB each while downloading, 5.1 GB kept), images, teacher, FID files
bash scripts/run_all.sh      # all measurements, results in rerun/
python -I scripts/plot.py --results rerun --out rerun/figs
```

`run_all.sh` takes stage names (`prepare`, `probe`, `generate`, `erase`), skips finished steps and never writes to `out/`.

| stage | what it runs | report | GPU time (H200) |
|---|---|---|---|
| `prepare` | `prepare.py imagenette / bank / other / ref`: two sets of 1,000 real images, class prototypes, FID reference | inputs | CPU, under 1 h |
| `probe` | `probe.py` at 8 steps on Imagenette and at 3 steps on 100 other classes | Fig. 1d, Fig. 2, Table 2, Section 5 | 1.8 h |
| `generate` | `generate.py sample` (4 steps; no label; 15,000 more samples; SDE sampler), `fid-vs-n`, `inception` | Fig. 1b, Table 1 | 3.5 h |
| `erase` | `intervene.py`: the grid, two fine grids, two repeats | Fig. 3, Section 4 | 1.7 h |

About 7.5 GPU-hours in total with the smaller checks. The probe keeps all token states in GPU memory and peaks at
94 GiB; use fewer images per class (`--per-class`) on a smaller GPU.

## Where each reported number comes from

Every result file stores the settings of its run: `meta` in the probe and erasure files, the fields `n`, `nfe`,
`sampler`, `offset`, `precision`, `seed` of each run in `gen_results.json`.

| report | stored result | settings |
|---|---|---|
| Table 1 and Fig. 1b, FID by step | `out/gen/steps/gen_results.json`, field `fid_adm` | 5,000 images (5 per class), Euler ODE 50 steps, no guidance, EMA weights, TF32, seed 0, ADM reference statistics |
| Table 1, Inception score | `out/gen/inception_splits.json`, field `splits_of_1000` | the same images, splits of 1,000 consecutive images (every class once) |
| Table 1, extrapolated row; R1 sample count and sampler | `out/gen/fid_samples.json` (`nested`, `blocks_5000`, `line`, `sampler_effect`, `paper_protocol_estimate`) | images 5,000 to 19,999 of the same sequence (`out/gen/more`); 5,000 images with the 250-step SDE sampler from the same noise and labels (`out/gen/sde`) |
| R1, sampling without label | `out/gen/nolabel/gen_results.json` | as the first row, every label set to "no class" |
| Fig. 1d, Fig. 2a, 2b, Table 2, R2 | `out/probe/{imagenette,other100}/result_{step}.json`, `arms.*.cells[].teacher_partial` | 1,000 images, 64 tokens per image, t = 0.5, ridge readout with 5 folds over images, position and class regressed out, noise seed 1000 |
| Fig. 2c, Section 5, gain by noise level | `out/probe/imagenette/coeff{0.0,0.5}_0400000.safetensors`, array `verr` | nine noise levels, label true / removed / wrong, bootstrap over images (2,000 resamples, seed 0) |
| Section 5, projector cosines | `out/probe/imagenette/result_0400000.json`, `arms.repa.projector` | all 256 tokens, class averages from the 2,925 Imagenette images outside the probe set |
| Fig. 3, Section 4 | `out/erase/{main,fine_repa,fine_control,swap,noise}/intervene_0400000.json` | 500 images to fit, 500 to measure; `main`: blocks 4 to 24, k = 4, 16, 64; `fine_*`: k = 1, 2, 4, 8 at REPA blocks 8, 12 and baseline block 20; `swap`: halves exchanged; `noise`: noise seed 1001 |
| Section 2, FID 3.90 of real images | printed by `prepare.py ref` | 10,000 images of the ADM batch against its training-set statistics |
| Section 2, checks of the two public runs | printed by `checkpoint.py compare` and `generate.py check` | all training arguments of both runs; guided samples and velocity error with LayerNorm and with `--norm rms` |

`out/logs/` holds what the final runs printed. Sample features and images are not stored (too large); the per-image
arrays in `out/probe/*/*.safetensors` are the small ones only (velocity error and projector cosines).

One field is superseded: `inception_score` in `out/gen/steps` and `out/gen/nolabel` was computed with ten consecutive
chunks, which hold only 500 classes each at 5,000 images, and is too low. The report uses `out/gen/inception_splits.json`,
and `generate.py sample` now scores splits of 1,000 images.

## Seeds

- Image sets: `--seed 0` (which images, which classes).
- Probe and erasure: noise tensors from seeds 1000 and 1001, the same for both models, every checkpoint and every
  noise level; random erasure frames from `--frame-seed 0`.
- Sampling: images are made in batches of 250; the starting noise of the batch that begins at image `i` comes from a
  generator seeded with `seed * 1000003 + i` (`--seed 0`) and the label of image `i` is `i mod 1000`, so image `i` is
  the same in every run and a longer run contains the shorter one. The SDE sampler uses a second generator for the
  Brownian noise.
- Bootstrap intervals: 1,000 to 2,000 resamples over images, generator seed 0.

## Scripts

| script | role |
|---|---|
| `models.py` | SiT-XL/2 with the SD-VAE, DINOv2-B and the FID Inception network, written from the tensor names of the public weights |
| `checkpoint.py` | `inspect`, `compare`, `slim`: static scan of a downloaded checkpoint, comparison of the two runs, verified weights-only copy |
| `fetch.sh` | all public downloads |
| `prepare.py` | `imagenette`, `bank`, `other`, `ref`: image sets, class prototypes, FID reference statistics |
| `probe.py` | every-block probe (R2, noise-level and label ablation) |
| `generate.py` | `sample`, `fid-vs-n`, `inception`, `check`: sampling, FID and Inception score (R1), sampling check of a checkpoint |
| `intervene.py` | erasure experiment (extension) |
| `plot.py` | `fig1`, `fig2`, `fig3`, `numbers` |
| `run_all.sh` | the measurements in order |

Third-party files are treated as untrusted: checkpoints are checked against their published sha256, scanned without
being executed, loaded with `weights_only=True` and stored as safetensors; Python runs in isolated mode (`-I`).

## State of the code

The nine files are the project's working scripts, merged after the final runs without changing what they compute.
Checked after the merge:

- every merged function has the same syntax tree as its original (one import was moved into its function);
- `plot.py` redraws the four stored figures byte for byte, and `numbers` prints the values of the report;
- `generate.py inception` and `fid-vs-n` give the stored files again from the sample features of the final runs
  (kept outside the repository);
- `prepare.py imagenette` and `intervene.py` give the same output as the original scripts on a small input (CPU), and
  `prepare.py ref` writes the stored reference statistics;
- every command line of `run_all.sh` is accepted by its script.

Not run again after the merge: `probe.py` and `generate.py sample` on a GPU, `prepare.py ref` on all 10,000 images,
and `checkpoint.py` (the 11 GB downloads are no longer on disk).

## Generative AI

Claude Code (Anthropic) was used throughout: under the author's direction it proposed analyses, wrote and ran the
scripts, and drafted the text. The author set the questions, decided which experiments were run and reported, and is
responsible for the reported numbers.
