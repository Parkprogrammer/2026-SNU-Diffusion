"""Fixed inputs of the measurements: two sets of real images, class prototypes of the teacher, FID reference statistics.

imagenette --images DIR/val --vae VAE.safetensors --stats-from WEIGHTS_DIR --dinov2 DIR --per-class 100 --out FILE.pt
    Probe set of the 10 Imagenette classes (ImageNet classes, public): PER_CLASS validation files per class drawn with
    a fixed seed, centre-cropped to 256 px with the ADM crop used by the trainers. Stored in one file: pixels, VAE
    latents, teacher features, labels, file names. Latent = posterior MEAN of the SD-VAE, normalised with the model's
    stored statistics (the trainers use a posterior sample; the SD-VAE posterior is narrow). Teacher = DINOv2-B patch
    tokens (models.patch_tokens).

bank --images DIR/val --dinov2 DIR --exclude PROBE.pt --out FILE.pt
    Class prototypes of the teacher feature from all Imagenette validation images that are NOT in the probe set. For
    every class and token position: the mean of the unit-normalised DINOv2-B patch token over that class's images.
    Stored: proto (classes, 256, 768), proto_all (256, 768) over all images, classes (ImageNet indices), count.

other --parquet DIR --vae VAE.safetensors --stats-from WEIGHTS_DIR --dinov2 DIR --out-probe FILE.pt --out-bank FILE.pt
    A second probe set with other classes: ImageNet-1k validation images of CLASSES classes that are not in
    Imagenette. Source: the public 256 px repack of the validation split (parquet; centre crop to square, Lanczos to
    256, JPEG). Every class has 50 validation images: PER_CLASS of them (fixed seed) go to the probe set, the other
    50 - PER_CLASS give the class prototype. Both files have the layout of `imagenette` and `bank`.

ref --inception FILE.pth --npz ADM_BATCH.npz --out FILE.npz
    FID reference: the Inception statistics of the full ImageNet training set stored in the ADM reference batch
    (arrays mu, sigma). As a check of models.inception, the 10,000 real images stored in the same file are scored
    against that reference: the FID should be a small number (3.90 here); a wrong network or a wrong preprocessing
    gives tens or hundreds.

All commands take --seed (default 0) where something is drawn, --device and --threads.
"""
import argparse
import glob
import io
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Isolated mode (python -I) leaves the script folder off the import path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models

# Imagenette folder name -> ImageNet-1k class index.
WNID = dict(n01440764=0, n02102040=217, n02979186=482, n03000684=491, n03028079=497, n03394916=566, n03417042=569,
            n03425413=571, n03445777=574, n03888257=701)


def center_crop(img, size=256):
    """The ADM centre crop: halve with a box filter while large, bicubic to the short side, cut the centre square."""
    while min(*img.size) >= 2 * size: img = img.resize(tuple(x // 2 for x in img.size), resample=Image.BOX)
    scale = size / min(*img.size)
    img = img.resize(tuple(round(x * scale) for x in img.size), resample=Image.BICUBIC)
    arr = np.array(img)
    y, x = (arr.shape[0] - size) // 2, (arr.shape[1] - size) // 2
    return arr[y:y + size, x:x + size]


def imagenette(a):
    """Probe set of the 10 Imagenette classes."""
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)

    # The file list is fixed by the seed.
    rng = random.Random(a.seed)
    files, labels = [], []
    for wnid, idx in sorted(WNID.items()):
        names = sorted(n for n in os.listdir(os.path.join(a.images, wnid))
                       if n.lower().endswith(('.jpeg', '.jpg', '.png')))
        for n in sorted(rng.sample(names, a.per_class)):
            files.append(f'{wnid}/{n}')
            labels.append(idx)
    images = torch.from_numpy(np.stack([center_crop(Image.open(os.path.join(a.images, f)).convert('RGB'))
                                        for f in files])).permute(0, 3, 1, 2).contiguous()

    # Latents, normalised as the model expects them.
    vae = {k: v.to(dev) for k, v in models.load_vae(a.vae).items()}
    ema = models.load_weights(a.stats_from, 'ema')
    scale = ema['bn.running_var'].rsqrt().view(1, 4, 1, 1)
    bias = ema['bn.running_mean'].view(1, 4, 1, 1)
    with torch.inference_mode():
        moments = [models.vae_encode(vae, images[i:i + 10].to(dev).float() / 127.5 - 1)
                   for i in range(0, len(images), 10)]
        mean = torch.cat([m.cpu() for m, _ in moments])
        logvar = torch.cat([v.cpu() for _, v in moments])
        latents = (mean - bias) * scale
        recon = torch.cat([models.vae_decode(vae, mean[i:i + 10].to(dev)).cpu() for i in range(0, 10, 10)])
    err = float((recon - (images[:10].float() / 127.5 - 1)).abs().mean())

    # Teacher features.
    model = models.load_teacher(a.dinov2).to(dev)
    z = torch.cat([models.patch_tokens(model, images[i:i + 20].to(dev)).cpu() for i in range(0, len(images), 20)])

    # One file with everything, and a line of sanity numbers.
    torch.save(dict(images=images, latents=latents.clone(), teacher=z.clone(), labels=torch.tensor(labels), files=files,
                    posterior_std_mean=float((0.5 * logvar).exp().mean())), a.out)
    print(f'{len(files)} images, {len(set(labels))} classes | latents {tuple(latents.shape)} '
          f'mean {float(latents.mean()):+.3f} std {float(latents.std()):.3f} '
          f'| posterior std (unnormalised) {float((0.5 * logvar).exp().mean()):.4f} '
          f'| VAE round-trip mean abs error on 10 images {err:.4f} (pixel range 2) '
          f'| teacher {tuple(z.shape)} token norm {float(z.norm(dim=-1).mean()):.2f}')


def bank(a):
    """Class prototypes of the teacher feature from the Imagenette images outside the probe set."""
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    skip = set(torch.load(a.exclude, weights_only=True)['files'])
    model = models.load_teacher(a.dinov2).to(dev)
    t0 = time.time()
    classes = [idx for _, idx in sorted(WNID.items())]
    sums = torch.zeros(len(classes), 256, 768, dtype=torch.float64)
    count = torch.zeros(len(classes))

    # Sum of unit-normalised teacher tokens per class and position.
    for ci, (wnid, idx) in enumerate(sorted(WNID.items())):
        names = [n for n in sorted(os.listdir(os.path.join(a.images, wnid)))
                 if n.lower().endswith(('.jpeg', '.jpg', '.png')) and f'{wnid}/{n}' not in skip]
        for i in range(0, len(names), a.batch):
            imgs = torch.from_numpy(np.stack([center_crop(Image.open(os.path.join(a.images, wnid, n)).convert('RGB'))
                                              for n in names[i:i + a.batch]])).permute(0, 3, 1, 2).contiguous()
            sums[ci] += F.normalize(models.patch_tokens(model, imgs.to(dev)), dim=-1).double().sum(0).cpu()
            count[ci] += len(imgs)
        print(f'{wnid}: {int(count[ci])} images | {time.time() - t0:.0f} s', flush=True)

    # Means per class and over all images.
    torch.save(dict(proto=(sums / count[:, None, None]).float(), proto_all=(sums.sum(0) / count.sum()).float(),
                    classes=torch.tensor(classes), count=count), a.out)
    print('BANK OK', a.out, int(count.sum()), 'images')


def other(a):
    """Probe set and class prototypes of classes outside Imagenette, from the ImageNet validation split."""
    import pyarrow.parquet as pq
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    rng = random.Random(a.seed)
    t0 = time.time()

    # Classes: a fixed random draw from the 990 classes outside Imagenette.
    chosen = sorted(rng.sample(sorted(set(range(1000)) - set(WNID.values())), a.classes))
    keep = set(chosen)
    rows = {c: [] for c in chosen}
    for path in sorted(glob.glob(os.path.join(a.parquet, 'validation-*.parquet'))):
        f = pq.ParquetFile(path)
        for g in range(f.metadata.num_row_groups):
            for r in f.read_row_group(g).to_pylist():
                if r['label'] in keep: rows[r['label']].append((r['image']['path'], r['image']['bytes']))
    assert all(len(v) == 50 for v in rows.values()), 'every class must have its 50 validation images'

    # Per class: PER_CLASS probe images, the rest for the prototype.
    probe, bank = [], []
    for c in chosen:
        items = sorted(rows[c])
        pick = set(rng.sample(range(50), a.per_class))
        for i, (name, raw) in enumerate(items): (probe if i in pick else bank).append((c, name, raw))
    pixels = lambda items: torch.from_numpy(np.stack([center_crop(Image.open(io.BytesIO(raw)).convert('RGB'))
                                                      for _, _, raw in items])).permute(0, 3, 1, 2).contiguous()
    images = pixels(probe)
    labels = [c for c, _, _ in probe]
    files = [n for _, n, _ in probe]
    print(f'{len(probe)} probe and {len(bank)} bank images of {len(chosen)} classes read | {time.time() - t0:.0f} s',
          flush=True)

    # Latents of the probe images, normalised as the model expects them.
    vae = {k: v.to(dev) for k, v in models.load_vae(a.vae).items()}
    ema = models.load_weights(a.stats_from, 'ema')
    scale = ema['bn.running_var'].rsqrt().view(1, 4, 1, 1)
    bias = ema['bn.running_mean'].view(1, 4, 1, 1)
    with torch.inference_mode():
        moments = [models.vae_encode(vae, images[i:i + 10].to(dev).float() / 127.5 - 1)
                   for i in range(0, len(images), 10)]
        mean = torch.cat([m.cpu() for m, _ in moments])
        logvar = torch.cat([v.cpu() for _, v in moments])
        latents = (mean - bias) * scale
        recon = models.vae_decode(vae, mean[:10].to(dev)).cpu()
    err = float((recon - (images[:10].float() / 127.5 - 1)).abs().mean())
    del vae
    print(f'latents done | {time.time() - t0:.0f} s', flush=True)

    # Teacher features of the probe images, and class prototypes from the bank images.
    model = models.load_teacher(a.dinov2).to(dev)
    z = torch.cat([models.patch_tokens(model, images[i:i + 20].to(dev)).cpu() for i in range(0, len(images), 20)])
    sums = torch.zeros(len(chosen), 256, 768, dtype=torch.float64)
    count = torch.zeros(len(chosen))
    for i in range(0, len(bank), 20):
        part = bank[i:i + 20]
        u = F.normalize(models.patch_tokens(model, pixels(part).to(dev)), dim=-1).double().cpu()
        for j, (c, _, _) in enumerate(part):
            sums[chosen.index(c)] += u[j]
            count[chosen.index(c)] += 1

    # The two files, and a line of sanity numbers.
    torch.save(dict(images=images, latents=latents.clone(), teacher=z.clone(), labels=torch.tensor(labels), files=files,
                    posterior_std_mean=float((0.5 * logvar).exp().mean())), a.out_probe)
    torch.save(dict(proto=(sums / count[:, None, None]).float(), proto_all=(sums.sum(0) / count.sum()).float(),
                    classes=torch.tensor(chosen), count=count), a.out_bank)
    print(f'{len(files)} images, {len(set(labels))} classes | latents {tuple(latents.shape)} '
          f'mean {float(latents.mean()):+.3f} std {float(latents.std()):.3f} '
          f'| posterior std (unnormalised) {float((0.5 * logvar).exp().mean()):.4f} '
          f'| VAE round-trip mean abs error on 10 images {err:.4f} (pixel range 2) '
          f'| teacher {tuple(z.shape)} token norm {float(z.norm(dim=-1).mean()):.2f} '
          f'| bank {int(count.sum())} images, per class {int(count.min())} - {int(count.max())}')
    print('PREP OK', a.out_probe, a.out_bank, f'| {time.time() - t0:.0f} s')


def batches_npz(path, limit, size=200):
    """The images of the ADM reference batch (array arr_0, uint8 NHWC) as NCHW batches."""
    arr = np.load(path)['arr_0']
    arr = arr[:limit] if limit else arr
    for i in range(0, len(arr), size): yield torch.from_numpy(arr[i:i + size]).permute(0, 3, 1, 2).contiguous()


def ref(a):
    """FID reference statistics from the ADM batch, and the check of our Inception network on its real images."""
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)

    # The reference: mean and covariance of the full ImageNet training set, as stored in the ADM file.
    adm = np.load(a.npz)
    rm, rs = adm['mu'].astype(np.float64), adm['sigma'].astype(np.float64)
    np.savez(a.out, mu=rm, sigma=rs)

    # The check: Inception features of the 10,000 real images stored in the same file.
    inc = models.load_inception(a.inception, dev)
    t0 = time.time()
    pools, logits = [], []
    for img in batches_npz(a.npz, a.limit):
        p, l = models.inception(inc, img.to(dev))
        pools.append(p.float().cpu())
        logits.append(l.float().cpu())
    pool, logits = torch.cat(pools), torch.cat(logits)

    # Their FID against the reference, and their Inception score.
    mu, sigma = models.statistics(pool.numpy())
    score, spread = models.inception_score(logits)
    print(f'REF OK {a.out} | check on {len(pool)} real images: FID {models.frechet(mu, sigma, rm, rs):.3f}, '
          f'Inception score {score:.1f} +- {spread:.1f} | {time.time() - t0:.0f} s', flush=True)


def main():
    """Command line: imagenette, bank, other or ref."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)

    # imagenette: probe set of the 10 Imagenette classes.
    p = sub.add_parser('imagenette')
    p.add_argument('--images', required=True)
    p.add_argument('--vae', required=True)
    p.add_argument('--stats-from', required=True)
    p.add_argument('--dinov2', required=True)
    p.add_argument('--per-class', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--device', default='cpu')
    p.set_defaults(run=imagenette)

    # bank: class prototypes from the Imagenette images outside the probe set.
    p = sub.add_parser('bank')
    p.add_argument('--images', required=True)
    p.add_argument('--dinov2', required=True)
    p.add_argument('--exclude', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--batch', type=int, default=25)
    p.add_argument('--device', default='cpu')
    p.set_defaults(run=bank)

    # other: probe set and prototypes of classes outside Imagenette.
    p = sub.add_parser('other')
    p.add_argument('--parquet', required=True)
    p.add_argument('--vae', required=True)
    p.add_argument('--stats-from', required=True)
    p.add_argument('--dinov2', required=True)
    p.add_argument('--out-probe', required=True)
    p.add_argument('--out-bank', required=True)
    p.add_argument('--classes', type=int, default=100)
    p.add_argument('--per-class', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--device', default='cpu')
    p.set_defaults(run=other)

    # ref: FID reference statistics and the check of the Inception network.
    p = sub.add_parser('ref')
    p.add_argument('--inception', required=True)
    p.add_argument('--npz', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--threads', type=int, default=8)
    p.set_defaults(run=ref)

    a = ap.parse_args()
    a.run(a)


if __name__ == '__main__': main()
