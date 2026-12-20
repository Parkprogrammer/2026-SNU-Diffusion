"""Generation quality of both models: sample images, decode them, score them with FID and the Inception score (R1).

sample --weights WEIGHTS_ROOT --vae VAE.safetensors --inception FILE.pth --ref NAME=FILE.npz --out DIR
       [--steps 0400000 ...] [--arms control repa] [--n 5000] [--nfe 50] [--batch 250] [--label true|none]
       [--precision tf32|fp32|bf16] [--seed 0] [--device cuda] [--sampler ode|sde] [--offset 0]
    Every run (model, training step) gets the same noise and the same class labels (N / 1000 images of each of the
    1,000 classes), so the runs are paired. Default sampler: Euler steps of the velocity ODE dx/dt = v from t = 1
    (noise) to t = 0, no guidance, EMA weights. `--sampler sde` is the paper's sampler (Euler-Maruyama as in the
    released REPA code; the paper uses 250 evaluations). Latents are un-normalised with the model's stored statistics
    and decoded with the SD-VAE. Scores: FID of the pool features against reference statistics (`--ref`, arrays mu,
    sigma; several allowed) and the Inception score in splits of 1,000 consecutive images, which hold every class once.
    `--label none` gives every image the 'no class' label. `--offset K` makes images K .. K + N - 1 of the same
    noise / label sequence, so that a later run extends an earlier one.
    Written per run: `gen_{tag}.safetensors` (pool features, logits, the first 64 images), `grid_{tag}.png` (the first
    32 images); all scores in `gen_results.json`.

fid-vs-n REF.npz ODE5K_DIR ODE_MORE_DIR OUT.json [SDE_DIR ...]
    FID of the 400K models against the number of samples and against the sampler, from the stored pool features:
    the 5,000-image ODE run, its continuation (`--offset 5000 --n 15000`) and the 5,000-image SDE runs. Per model:
      nested   FID of the first 5,000 / 10,000 / 15,000 / 20,000 images
      blocks   FID of the four disjoint 5,000-image blocks and of the two disjoint 10,000-image halves
      line     FID = a + b / N through the mean at N = 5,000, the mean at N = 10,000 and the value at N = 20,000
               (Chong and Forsyth, 2020); its value at N = 50,000 and a = N -> infinity
      sde      FID with the SDE sampler at N = 5,000 and the sampler effect FID(SDE, 5,000) - FID(ODE, first 5,000)
      paper_protocol_estimate   line at N = 50,000 + sampler effect (assumes the two effects add)

inception OUT.json GEN_FILE.safetensors [GEN_FILE.safetensors ...]
    Inception score of stored runs with three ways of splitting: 1,000 consecutive images (every class once, the
    one reported), 10 consecutive chunks, one split. With 5,000 images a 10-chunk split holds only 500 classes and
    gives a score that is too low: the `inception_score` field of the stored `gen_results.json` files of the first
    5,000-image runs was computed that way and is not used. A 5,000-image run and its continuation are also scored
    together.

check --out DIR --vae-from VAE [--norm layer|rms] NAME=WEIGHTS [NAME=WEIGHTS ...]
    Does a checkpoint produce images when run as the standard SiT-XL/2? Euler sampling with classifier-free
    guidance, the same noise for every checkpoint, one PNG row per checkpoint. Also printed: each checkpoint's
    velocity error on the re-noised samples of the FIRST checkpoint (a forward pass with the wrong architecture,
    e.g. `--norm rms`, gives an error near or above the 'predict nothing' level of 2.0).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from safetensors.numpy import load_file as load_numpy
from safetensors.torch import load_file, save_file

# Isolated mode (python -I) leaves the script folder off the import path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models

# The two models (REPA weight in the folder name).
ARMS = dict(control='0.0', repa='0.5')

# Classes of the sampling check: golden retriever, otter, red panda, geyser, macaw, valley, balloon, arctic fox.
CLASSES = [207, 360, 387, 974, 88, 979, 417, 279]


@torch.inference_mode()
def sample(model, noise, labels, nfe, autocast, edit=None):
    """Euler steps of the velocity ODE from t = 1 to t = 0 on a uniform grid."""
    x = noise.clone()
    ts = torch.linspace(1, 0, nfe + 1, device=noise.device)
    for i in range(nfe):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=autocast):
            v = model(x, ts[i].expand(len(x)), labels, edit=edit)
        x = x + (ts[i + 1] - ts[i]) * v.float()
    return x


@torch.inference_mode()
def sample_sde(model, noise, labels, nfe, autocast, gen):
    """Euler-Maruyama sampler of the released REPA code (samplers.py, linear path).

    NFE - 1 stochastic steps from t = 1 to t = 0.04 with diffusion w(t) = 2 t, then one mean step to t = 0; drift
    v - w s / 2 with the score s = -(x + (1 - t) v) / t; the state is kept in float64 as there."""
    x = noise.double()
    ts = torch.cat([torch.linspace(1.0, 0.04, nfe, dtype=torch.float64),
                    torch.zeros(1, dtype=torch.float64)]).to(noise.device)
    for i in range(nfe):
        t, dt = ts[i], ts[i + 1] - ts[i]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=autocast):
            v = model(x.float(), t.float().expand(len(x)), labels).double()
        x = x + (v + x + (1 - t) * v) * dt
        if i < nfe - 1:
            x = x + torch.sqrt(2 * t) * torch.sqrt(-dt) * torch.randn(
                x.shape, generator=gen, device=x.device, dtype=torch.float64)
    return x.float()


@torch.inference_mode()
def decode(vae, x, scale, bias, chunk=50):
    """Normalised latents -> uint8 images."""
    out = [((models.vae_decode(vae, x[i:i + chunk] / scale + bias).clamp(-1, 1) + 1) * 127.5).round().byte()
           for i in range(0, len(x), chunk)]
    return torch.cat(out)


def run(model, vae, inc, labels_all, a, dev, edit_for=None):
    """All samples of one model: pool features, logits and the first 64 images."""
    scale = model.bn.running_var.rsqrt().view(1, 4, 1, 1)
    bias = model.bn.running_mean.view(1, 4, 1, 1)
    pools, logits, first = [], [], []

    # The noise of a batch is seeded by the index of its first image, so image i is the same in every run.
    for i in range(a.offset, a.offset + a.n, a.batch):
        y = labels_all[i:i + a.batch].to(dev)
        noise = torch.randn(len(y), 4, 32, 32, generator=torch.Generator().manual_seed(a.seed * 1000003 + i)).to(dev)
        if a.sampler == 'sde':
            x = sample_sde(model, noise, y, a.nfe, a.precision == 'bf16',
                           torch.Generator(device=dev).manual_seed(a.seed * 1000003 + i + 500000007))
        else: x = sample(model, noise, y, a.nfe, a.precision == 'bf16', edit_for(y) if edit_for else None)
        img = decode(vae, x, scale, bias)
        p, l = models.inception(inc, img)
        pools.append(p.float().cpu())
        logits.append(l.float().cpu())
        if i - a.offset < 64: first.append(img[:64 - (i - a.offset)].cpu())
    return torch.cat(pools), torch.cat(logits), torch.cat(first)[:64]


def score(pool, logits, refs):
    """FID against every reference and the Inception score in splits of 1,000 images."""
    mu, sigma = models.statistics(pool.numpy())
    out = {f'fid_{name}': models.frechet(mu, sigma, rm, rs) for name, (rm, rs) in refs.items()}
    out['inception_score'], out['inception_score_std'] = models.inception_score(logits, max(1, len(logits) // 1000))
    return out


def save_run(a, tag, pool, logits, first, extra):
    """Features, an image grid and the scores of one run."""
    save_file(dict(pool=pool.contiguous(), logits=logits.half().contiguous(), images=first.contiguous()),
              os.path.join(a.out, f'gen_{tag}.safetensors'))
    grid = first[:32].permute(0, 2, 3, 1).reshape(4, 8, 256, 256, 3).permute(0, 2, 1, 3, 4).reshape(4 * 256, 8 * 256, 3)
    Image.fromarray(grid.numpy()).save(os.path.join(a.out, f'grid_{tag}.png'))

    # The scores of all runs of a folder share one file.
    path = os.path.join(a.out, 'gen_results.json')
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[tag] = extra
    json.dump(res, open(path + '.tmp', 'w'), indent=1)
    os.replace(path + '.tmp', path)


def samples(a):
    """Sample and score every requested (training step, model) pair; finished runs are skipped."""
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    assert a.n % 1000 == 0 and a.offset % 1000 == 0 and a.offset % a.batch == 0, (
        'N and the offset must be multiples of 1,000 (equal images per class)')
    if a.precision != 'fp32':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Scoring network, decoder, reference statistics, labels.
    inc = models.load_inception(a.inception, dev)
    vae = {k: v.to(dev) for k, v in models.load_vae(a.vae).items() if k.startswith(('decoder.', 'post_quant_conv.'))}
    refs = {}
    for item in a.ref:
        name, path = item.split('=', 1)
        z = np.load(path)
        refs[name] = (z['mu'].astype(np.float64), z['sigma'].astype(np.float64))
    labels_all = (torch.arange(1000).repeat((a.offset + a.n) // 1000) if a.label == 'true'
                  else torch.full((a.offset + a.n,), 1000))

    # One run per training step and model.
    for step in a.steps:
        for arm in a.arms:
            tag = (f'{a.label}_{arm}_{step}_n{a.n}_e{a.nfe}' + ('_sde' if a.sampler == 'sde' else '')
                   + (f'_o{a.offset}' if a.offset else ''))
            if os.path.exists(os.path.join(a.out, f'gen_{tag}.safetensors')):
                print('skip', tag, flush=True)
                continue
            model = models.build(models.load_weights(os.path.join(a.weights, f'coeff{ARMS[arm]}', step), 'ema')).to(dev)
            t0 = time.time()
            pool, logits, first = run(model, vae, inc, labels_all, a, dev)
            dt = time.time() - t0
            del model
            s = score(pool, logits, refs)
            s.update(arm=arm, step=step, label=a.label, n=a.n, nfe=a.nfe,
                     sampler='euler-ode' if a.sampler == 'ode' else 'euler-maruyama-sde',
                     offset=a.offset, precision=a.precision, seed=a.seed, seconds=round(dt, 1))
            save_run(a, tag, pool, logits, first, s)
            print(f'{tag}: '
                  + ' '.join(f'{k} {v:.2f}' for k, v in s.items() if k.startswith(('fid', 'inception_score')))
                  + f' | {dt:.0f} s', flush=True)
    print('GENERATE OK', flush=True)


def stored_pool(folder, arm, pattern):
    """Pool features of the one run of ARM in FOLDER whose file name matches PATTERN."""
    hits = sorted(glob.glob(os.path.join(folder, pattern.format(arm=arm))))
    assert len(hits) == 1, (folder, pattern, hits)
    return load_numpy(hits[0])['pool'].astype(np.float64)


def fid_vs_n(cli):
    """FID against the number of samples and against the sampler, 400K, from stored pool features."""
    ref, d5, dmore, out = cli.ref, cli.ode5k, cli.more, cli.out
    sde_dirs = cli.sde
    z = np.load(ref)
    rm, rs = z['mu'].astype(np.float64), z['sigma'].astype(np.float64)
    res = {}
    score = lambda f: models.frechet(*models.statistics(f), rm, rs)
    for arm in ARMS:
        f = np.concatenate([stored_pool(d5, arm, 'gen_true_{arm}_0400000_n5000_e50.safetensors'),
                            stored_pool(dmore, arm, 'gen_true_{arm}_0400000_n15000_e50_o5000.safetensors')])
        assert len(f) == 20000
        nested = {n: score(f[:n]) for n in (5000, 10000, 15000, 20000)}
        b5 = [score(f[i:i + 5000]) for i in range(0, 20000, 5000)]
        b10 = [score(f[i:i + 10000]) for i in range(0, 20000, 10000)]

        # FID = a + b / N through the three sample sizes.
        x = np.array([1 / 5000, 1 / 10000, 1 / 20000])
        y = np.array([np.mean(b5), np.mean(b10), nested[20000]])
        b, a = np.polyfit(x, y, 1)
        r = dict(nested=nested, blocks_5000=b5, blocks_10000=b10,
                 line=dict(a=float(a), b=float(b), at_50000=float(a + b / 50000),
                           residual=[float(v) for v in y - (a + b * x)]))
        print(f'{arm:8s} nested ' + ' '.join(f'{n}: {v:.2f}' for n, v in nested.items())
              + ' | 5,000-blocks ' + ' '.join(f'{v:.2f}' for v in b5)
              + f' (mean {np.mean(b5):.2f}, sd {np.std(b5, ddof=1):.2f})'
              + ' | 10,000-halves ' + ' '.join(f'{v:.2f}' for v in b10)
              + f' | line: N=50,000 {a + b / 50000:.2f}, N=inf {a:.2f}, residuals '
              + ' '.join(f'{v:+.2f}' for v in r['line']['residual']), flush=True)

        # Sampler effect at N = 5,000 (same start noise and labels).
        for d in sde_dirs:
            hits = glob.glob(os.path.join(d, f'gen_true_{arm}_0400000_n5000_e250_sde.safetensors'))
            if not hits: continue
            s = score(load_numpy(hits[0])['pool'].astype(np.float64))
            r['sde_5000'] = s
            r['sampler_effect'] = s - nested[5000]
            r['paper_protocol_estimate'] = r['line']['at_50000'] + r['sampler_effect']
            print(f'{arm:8s} SDE-250 at N=5,000: {s:.2f} (ODE-50: {nested[5000]:.2f}, '
                  f'sampler effect {r["sampler_effect"]:+.2f}) | estimate for 50,000 samples with the SDE sampler: '
                  f'{r["paper_protocol_estimate"]:.2f}', flush=True)
        res[arm] = r
    json.dump(res, open(out, 'w'), indent=1)
    print('FID SAMPLES OK', out)


def inception_splits(a):
    """Inception score of stored runs with class-balanced splits, next to the 10-chunk and the one-split value."""
    out, files = a.out, a.files
    res = {}
    logits = {os.path.basename(p)[4:-12]: load_file(p)['logits'].float() for p in files}

    # A 5,000-image run followed by its continuation gives one 20,000-image run.
    for tag in [t for t in logits if t.endswith('_n15000_e50_o5000')]:
        first = tag.replace('_n15000_e50_o5000', '_n5000_e50')
        if first in logits:
            logits[tag.replace('_n15000_e50_o5000', '_n20000_e50')] = torch.cat([logits[first], logits[tag]])

    # Image i has label i mod 1000, so 1,000 consecutive images hold every class once.
    for tag, l in logits.items():
        bal, old, one = (models.inception_score(l, len(l) // 1000), models.inception_score(l, 10),
                         models.inception_score(l, 1))
        res[tag] = dict(n=len(l), splits_of_1000=bal, chunks_10=old, one_split=one[0])
        print(f'{tag:42s} n={len(l):5d} | splits of 1,000: {bal[0]:6.2f} +- {bal[1]:5.2f} | '
              f'10 chunks: {old[0]:6.2f} +- {old[1]:5.2f} | one split: {one[0]:6.2f}')
    json.dump(res, open(out, 'w'), indent=1)
    print('INCEPTION SPLITS OK', out)


@torch.inference_mode()
def sample_guided(model, noise, labels, steps, cfg):
    """Euler steps of dx/dt = v from t = 1 to t = 0; guidance mixes the class and the no-class prediction."""
    x = noise.clone()
    null = torch.full_like(labels, 1000)
    ts = torch.linspace(1, 0, steps + 1)
    for i in range(steps):
        t = ts[i].expand(len(x))
        if cfg == 1.0: v = model(x, t, labels)
        else:
            vc, vu = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([labels, null])).chunk(2)
            v = vu + cfg * (vc - vu)
        x = x + (ts[i + 1] - ts[i]) * v
    return x


@torch.inference_mode()
def velocity_error(model, x0, labels, seed=1):
    """Mean squared error of the predicted velocity (target: noise - x0) on re-noised latents, per noise level."""
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(x0.shape, generator=g)
    out = {}
    for t in (0.2, 0.5, 0.8):
        tt = torch.full((len(x0),), t)
        v = model((1 - t) * x0 + t * eps, tt, labels)
        out[t] = float((v - (eps - x0)).pow(2).mean())
    return out


def check(a):
    """Guided samples of every given checkpoint from the same noise, as one PNG row each, with a numeric check."""
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    # The same noise and labels for every checkpoint.
    g = torch.Generator().manual_seed(a.seed)
    noise = torch.randn(a.n, 4, 32, 32, generator=g)
    labels = torch.tensor(CLASSES[:a.n])
    vae = {k: v for k, v in models.load_vae(a.vae_from).items() if k.startswith(('decoder.', 'post_quant_conv.'))}

    reference = None
    for pair in a.pairs:
        name, path = pair.split('=', 1)
        model = models.build(models.load_weights(path, 'ema'), norm=a.norm)
        scale = model.bn.running_var.rsqrt().view(1, 4, 1, 1)
        bias = model.bn.running_mean.view(1, 4, 1, 1)

        # Sample, then decode the un-normalised latents.
        t0 = time.time()
        x = sample_guided(model, noise, labels, a.steps, a.cfg)
        dt = time.time() - t0
        with torch.inference_mode():
            img = torch.cat([models.vae_decode(vae, x[i:i + 1] / scale + bias) for i in range(len(x))])
        row = ((img.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).reshape(len(x), 256, 256, 3)
        tag = f'{name}_norm-{a.norm}_cfg{a.cfg:g}_s{a.steps}'
        Image.fromarray(torch.cat(list(row), dim=1).numpy()).save(os.path.join(a.out, tag + '.png'))
        torch.save(x, os.path.join(a.out, tag + '_latents.pt'))

        # Numbers for the record.
        if reference is None: reference = x
        err = velocity_error(model, reference, labels)
        print(f'{tag}: {dt:.0f} s | latent mean {float(x.mean()):+.3f} std {float(x.std()):.3f} | '
              f'pixels outside [-1,1] {float((img.abs() > 1).float().mean()) * 100:.1f} % | '
              f'velocity error on the first checkpoint\'s samples '
              + ' '.join(f't={t}: {e:.3f}' for t, e in err.items()), flush=True)
        del model


def main():
    """Command line: sample, fid-vs-n, inception or check."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)

    # sample: images, features and scores of the requested runs.
    p = sub.add_parser('sample')
    p.add_argument('--weights', required=True)
    p.add_argument('--vae', required=True)
    p.add_argument('--inception', required=True)
    p.add_argument('--ref', action='append', default=[])
    p.add_argument('--out', required=True)
    p.add_argument('--steps', nargs='+', default=['0400000'])
    p.add_argument('--arms', nargs='+', default=['control', 'repa'])
    p.add_argument('--n', type=int, default=5000)
    p.add_argument('--nfe', type=int, default=50)
    p.add_argument('--batch', type=int, default=250)
    p.add_argument('--label', default='true', choices=['true', 'none'])
    p.add_argument('--precision', default='tf32', choices=['tf32', 'fp32', 'bf16'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--sampler', default='ode', choices=['ode', 'sde'])
    p.add_argument('--offset', type=int, default=0)
    p.set_defaults(run=samples)

    # fid-vs-n: FID against the number of samples and the sampler.
    p = sub.add_parser('fid-vs-n')
    p.add_argument('ref')
    p.add_argument('ode5k')
    p.add_argument('more')
    p.add_argument('out')
    p.add_argument('sde', nargs='*')
    p.set_defaults(run=fid_vs_n)

    # inception: Inception score with class-balanced splits.
    p = sub.add_parser('inception')
    p.add_argument('out')
    p.add_argument('files', nargs='+')
    p.set_defaults(run=inception_splits)

    # check: guided samples of given checkpoints run as the standard SiT-XL/2.
    p = sub.add_parser('check')
    p.add_argument('--out', required=True)
    p.add_argument('--vae-from', required=True)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--cfg', type=float, default=4.0)
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--norm', default='layer')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('pairs', nargs='+')
    p.set_defaults(run=check)

    a = ap.parse_args()
    a.run(a)


if __name__ == '__main__': main()
