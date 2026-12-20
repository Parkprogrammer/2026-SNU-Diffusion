"""Erasure experiment (the extension): remove directions from the token state after one block, let the remaining blocks
run, and measure the velocity error.

Everything before this script is observation (what a linear readout finds in a state). Here the state itself is changed.

Images are split in two halves inside every class: one half to find the directions (fit), the other to measure (eval).
For one model, one block L ("site") and one noise level t, on the fit half (noise draw 0, true class, all 256 tokens):
  r      = state after block L, minus its token-position mean and its class mean (the image-specific part; position
           and class means are never touched)
  y      = unit-normalised teacher token, minus its position mean and class mean
  Sigma  = covariance of r, C = cross-covariance of r with y
  the teacher frame of size k = the top-k left singular vectors U_k of (Sigma + ridge)^(-1/2) C: the k whitened
  directions of the state that carry the most teacher covariance
Erasure (on the eval half, applied to the output of block L before block L + 1 reads it):
  state <- state - r A,   A = (Sigma + ridge)^(-1/2) U_k U_k^T (Sigma + ridge)^(1/2)
  variants per k:  teacher    the frame above
                   random0/1  a random k-frame inside the top-m principal directions of Sigma, m chosen so that the
                              removed variance matches the teacher frame's
                   pca        the top-k principal directions of Sigma (the largest removable variance with k directions)
Measured on the eval half: velocity error (true class) with and without the erasure, the REPA alignment score read
after block 8, the variance each erasure removes, and the teacher content left at the site (held-out R^2 of y from the
erased r; the readout is refitted for the erased state from the fit-half moments).

`--swap` exchanges the two halves, `--noise-seed` draws another noise tensor, `--frame-seed` other random frames.

usage: python -I scripts/intervene.py --weights WEIGHTS_ROOT --step 0400000 --data FILE.pt --out DIR [--device cuda]
                                      [--sites 4 8 12 16 20 24] [--ks 4 16 64] [--levels 0.1 0.3 0.5 0.7 0.9]
                                      [--arms control repa] [--batch 100] [--randoms 2] [--ridge 1e-2] [--limit N]
                                      [--swap] [--noise-seed 1000] [--frame-seed 0]
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

# Isolated mode (python -I) leaves the script folder off the import path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models

# The two models (REPA weight in the folder name) and the ridge strengths of the teacher readout.
ARMS = dict(control='0.0', repa='0.5')
READ_LAMS = (1e-3, 1e-2, 1e-1)


def mean_ci(x):
    """Mean over images with a normal 95 % interval."""
    m, s = float(x.mean()), float(x.std() / len(x) ** 0.5)
    return [m, m - 1.96 * s, m + 1.96 * s]


def split_halves(cls, limit):
    """Alternate the images of every class between the fit and the eval half; LIMIT keeps the first few per class."""
    fit, ev = [], []
    for c in cls.unique().tolist():
        idx = (cls == c).nonzero().squeeze(1).tolist()
        a, b = idx[0::2], idx[1::2]
        fit += a[:limit] if limit else a
        ev += b[:limit] if limit else b
    return torch.tensor(fit), torch.tensor(ev)


@torch.inference_mode()
def fit_moments(model, D, t, sites, batch, dev):
    """One pass over the fit half: per site the second moment of the state, its cross moment with y, class sums."""
    idx, d, C = D['fit'], 1152, D['n_cls']
    z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)
    M = {L: dict(hh=z(d, d), hy=z(d, 768), pos=z(256, d), cls=z(C, d)) for L in sites}
    for i in range(0, len(idx), batch):
        b = idx[i:i + batch]
        e = D['eps'][b]
        x0 = D['x0'][b]
        _, hidden = model((1 - t) * x0 + t * e, torch.full((len(b),), t, device=dev), D['y'][b], return_hidden=True)
        Y = D['yres'][b].reshape(-1, 768)

        # Sums per site: state x state, state x teacher, per position, per class.
        for L in sites:
            h = hidden[L - 1]
            H = h.reshape(-1, d)
            m = M[L]
            m['hh'] += (H.T @ H).double()
            m['hy'] += (H.T @ Y).double()
            m['pos'] += h.sum(0).double()
            m['cls'].index_add_(0, D['cls'][b], h.sum(1).double())
    return M


def directions(m, D, ks, randoms, ridge, gen):
    """Means, covariance and the erasure operators of one site (float64)."""
    n_img, C = len(D['fit']), D['n_cls']
    ntok = n_img * 256
    cnt = D['fit_count'] * 256
    mu = m['pos'].sum(0) / ntok
    m_pos = m['pos'] / n_img
    m_cls = m['cls'] / cnt[:, None]

    # Covariance of the state with the position and class means removed, and its whitening maps.
    Sigma = m['hh'] / ntok - m_pos.T @ m_pos / 256 - (m_cls * (cnt / ntok)[:, None]).T @ m_cls + torch.outer(mu, mu)
    Sigma = (Sigma + Sigma.T) / 2
    Cxy = m['hy'] / ntok
    ev, V = torch.linalg.eigh(Sigma)
    ev = ev.clamp(min=0).flip(0)
    V = V.flip(1)
    lam = ridge * ev.mean()
    Wm = (V * (ev + lam).rsqrt()) @ V.T
    Wp = (V * (ev + lam).sqrt()) @ V.T

    # The teacher frame: left singular vectors of the whitened cross-covariance.
    U, S, _ = torch.linalg.svd(Wm @ Cxy, full_matrices=False)
    total = ev.sum()
    removed = lambda A: float((A * (Sigma @ A)).sum() / total)
    ops, info = {}, {}
    cum_mean = ev.cumsum(0) / torch.arange(1, len(ev) + 1, device=ev.device)

    for k in ks:
        A = Wm @ U[:, :k] @ U[:, :k].T @ Wp
        ops[(k, 'teacher')] = A
        rk = removed(A)
        info[(k, 'teacher')] = dict(removed_variance=rk, teacher_cov_share=float(S[:k].pow(2).sum() / S.pow(2).sum()))

        # Random frames inside the top-m principal directions, m picked so that k times the mean of the top-m
        # eigenvalues equals the variance the teacher frame removes.
        m_top = int((k * cum_mean[k - 1:] / total - rk).abs().argmin()) + k
        for r in range(randoms):
            Q = torch.linalg.qr(torch.randn(m_top, k, dtype=torch.float64, device=ev.device, generator=gen))[0]
            G = V[:, :m_top] @ Q
            A = Wm @ G @ G.T @ Wp
            ops[(k, f'random{r}')] = A
            info[(k, f'random{r}')] = dict(removed_variance=removed(A), top_m=m_top)

        # The top-k principal directions.
        A = V[:, :k] @ V[:, :k].T
        ops[(k, 'pca')] = A
        info[(k, 'pca')] = dict(removed_variance=removed(A))

    # Teacher readouts for the manipulation check: no erasure, teacher frame, first random frame.
    eye = torch.eye(len(ev), dtype=torch.float64, device=ev.device)
    reads = {}
    for key in [None] + [(k, v) for k in ks for v in ('teacher', 'random0')]:
        R = eye if key is None else eye - ops[key]
        S2, C2 = R.T @ Sigma @ R, R.T @ Cxy
        reads[key] = torch.stack([torch.linalg.solve(S2 + l * ev.mean() * eye, C2) for l in READ_LAMS]).float()
    part = float(ev.sum() ** 2 / ev.pow(2).sum())
    return dict(mu=mu.float(), m_pos=m_pos.float(), m_cls=m_cls.float(), ops={k: v.float() for k, v in ops.items()},
                info=info, reads=reads, rank=part, spectrum=S[:128].tolist())


@torch.inference_mode()
def evaluate(model, D, t, sites, dirs, batch, dev):
    """Eval half: velocity error and alignment with and without every erasure; teacher content left at the site."""
    idx = D['eval']
    n = len(idx)
    keys = {L: list(dirs[L]['ops']) for L in sites}
    err0 = torch.zeros(n, device=dev)
    pc0 = torch.zeros(n, device=dev)
    err = {L: torch.zeros(len(keys[L]), n, device=dev) for L in sites}
    pc = {L: torch.zeros(len(keys[L]), n, device=dev) for L in sites}
    sse = {L: {k: torch.zeros(len(READ_LAMS), dtype=torch.float64, device=dev) for k in dirs[L]['reads']}
           for L in sites}
    sst = 0.0
    for i in range(0, n, batch):
        sl = slice(i, i + batch)
        b = idx[sl]
        e, x0, y, c = D['eps'][b], D['x0'][b], D['y'][b], D['cls'][b]
        xt = (1 - t) * x0 + t * e
        tt = torch.full((len(b),), t, device=dev)
        tgt = e - x0
        Zn = D['zn'][b]
        score = lambda hid: F.cosine_similarity(model.projectors[0](hid[model.encoder_depth - 1]), Zn, dim=-1).mean(1)

        # The untouched model.
        v, hidden = model(xt, tt, y, return_hidden=True)
        err0[sl] = (v - tgt).pow(2).flatten(1).mean(1)
        pc0[sl] = score(hidden)
        Y = D['yres'][b].reshape(-1, 768)
        sst += float(Y.double().pow(2).sum())
        for L in sites:
            d = dirs[L]
            centre = d['m_pos'][None] + d['m_cls'][c][:, None] - d['mu']
            r = (hidden[L - 1] - centre).reshape(-1, 1152)

            # Teacher content left at the site.
            for key, B in d['reads'].items():
                rr = r if key is None else r - r @ d['ops'][key]
                for j in range(len(READ_LAMS)): sse[L][key][j] += (Y - rr @ B[j]).double().pow(2).sum()

            # The rest of the network reads the erased state.
            for j, key in enumerate(keys[L]):
                A = d['ops'][key]
                v, hid = model(xt, tt, y, return_hidden=True, edit={L: lambda h: h - (h - centre) @ A})
                err[L][j, sl] = (v - tgt).pow(2).flatten(1).mean(1)
                pc[L][j, sl] = score(hid)
    r2 = {L: {k: float(1 - s.min() / sst) for k, s in sse[L].items()} for L in sites}
    return err0, pc0, err, pc, r2, keys


def main():
    """Both models: per noise level the fit-half moments, the erasure operators and the eval-half measurements."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--step', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--sites', type=int, nargs='+', default=[4, 8, 12, 16, 20, 24])
    ap.add_argument('--ks', type=int, nargs='+', default=[4, 16, 64])
    ap.add_argument('--levels', type=float, nargs='+', default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument('--arms', nargs='+', default=['control', 'repa'])
    ap.add_argument('--batch', type=int, default=100)
    ap.add_argument('--randoms', type=int, default=2)
    ap.add_argument('--ridge', type=float, default=1e-2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--swap', action='store_true', help='exchange the fit half and the eval half')
    ap.add_argument('--noise-seed', type=int, default=1000)
    ap.add_argument('--frame-seed', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    # The probe set and its two halves.
    d = torch.load(a.data, weights_only=True)
    y = d['labels']
    classes = sorted(set(y.tolist()))
    cls = torch.tensor([classes.index(c) for c in y.tolist()])
    fit, ev = split_halves(cls, a.limit)
    if a.swap: fit, ev = ev, fit
    fit_count = torch.bincount(cls[fit], minlength=len(classes)).double()
    assert len(set(fit_count.tolist())) == 1, 'the fit half must be balanced over classes'

    # Teacher direction with the position mean and the class mean of the fit half removed.
    zn = F.normalize(d['teacher'].float(), dim=-1)
    zf = zn[fit]
    mu_y = zf.mean((0, 1))
    pos_y = zf.mean(0)
    cls_y = torch.stack([zf[cls[fit] == c].mean((0, 1)) for c in range(len(classes))])
    yres = zn - pos_y[None] - cls_y[cls][:, None] + mu_y
    D = dict(x0=d['latents'].to(dev), y=y.to(dev), cls=cls.to(dev),
             eps=torch.randn(d['latents'].shape, generator=torch.Generator().manual_seed(a.noise_seed)).to(dev),
             zn=zn.to(dev), yres=yres.to(dev), fit=fit.to(dev), eval=ev.to(dev), n_cls=len(classes),
             fit_count=fit_count.to(dev))
    variants = ['teacher'] + [f'random{r}' for r in range(a.randoms)] + ['pca']
    meta = dict(step=a.step, data=a.data, sites=a.sites, ks=a.ks, levels=a.levels, arms=a.arms, variants=variants,
                ridge=a.ridge, fit_images=len(fit), eval_images=len(ev), noise_seed=a.noise_seed,
                frame_seed=a.frame_seed, swap=a.swap, eval_index=ev.tolist())
    result = dict(meta=meta, rows=[], base=[])
    small = {}

    for arm in a.arms:
        model = models.build(models.load_weights(os.path.join(a.weights, f'coeff{ARMS[arm]}', a.step), 'ema')).to(dev)
        gen = torch.Generator(device=dev).manual_seed(a.frame_seed)
        E0 = torch.zeros(len(a.levels), len(ev))
        P0 = torch.zeros(len(a.levels), len(ev))
        E = torch.zeros(len(a.sites), len(a.levels), len(a.ks), len(variants), len(ev))
        P = torch.zeros_like(E)
        for ti, t in enumerate(a.levels):
            M = fit_moments(model, D, t, a.sites, a.batch, dev)
            dirs = {L: directions(M[L], D, a.ks, a.randoms, a.ridge, gen) for L in a.sites}
            del M
            err0, pc0, err, pc, r2, keys = evaluate(model, D, t, a.sites, dirs, a.batch, dev)
            E0[ti] = err0.cpu()
            P0[ti] = pc0.cpu()
            result['base'].append(dict(arm=arm, t=t, err=mean_ci(err0.double()), align=mean_ci(pc0.double())))

            # One row per site, size and variant; one printed line per site.
            for si, L in enumerate(a.sites):
                for j, (k, var) in enumerate(keys[L]):
                    E[si, ti, a.ks.index(k), variants.index(var)] = err[L][j].cpu()
                    P[si, ti, a.ks.index(k), variants.index(var)] = pc[L][j].cpu()
                    info = dirs[L]['info'][(k, var)]
                    result['rows'].append(dict(arm=arm, t=t, site=L, k=k, variant=var,
                                               d_err=mean_ci((err[L][j] - err0).double()),
                                               align=mean_ci(pc[L][j].double()), teacher_r2_before=r2[L][None],
                                               teacher_r2_after=r2[L].get((k, var)), rank=dirs[L]['rank'], **info))
                tch = {k: next(r for r in result['rows'][::-1] if r['arm'] == arm and r['t'] == t and r['site'] == L
                               and r['k'] == k and r['variant'] == 'teacher') for k in a.ks}
                rnd = {k: next(r for r in result['rows'][::-1] if r['arm'] == arm and r['t'] == t and r['site'] == L
                               and r['k'] == k and r['variant'] == 'random0') for k in a.ks}
                print(f'{arm} t={t} block {L:2d}: teacher R2 {r2[L][None]:.3f} | '
                      + ' | '.join(f'k={k}: teacher {tch[k]["d_err"][0] * 1e3:+7.1f} '
                                   f'(var {tch[k]["removed_variance"] * 100:4.1f} %, '
                                   f'R2 {tch[k]["teacher_r2_after"]:.3f}) '
                                   f'random {rnd[k]["d_err"][0] * 1e3:+7.1f} '
                                   f'(var {rnd[k]["removed_variance"] * 100:4.1f} %)'
                                   for k in a.ks)
                      + f' | {time.time() - t0:.0f} s', flush=True)
            del dirs
        small.update({f'{arm}_err0': E0, f'{arm}_align0': P0, f'{arm}_err': E, f'{arm}_align': P})
        del model

        # The result file is rewritten after every model.
        json.dump(result, open(os.path.join(a.out, f'intervene_{a.step}.json.tmp'), 'w'))
        os.replace(os.path.join(a.out, f'intervene_{a.step}.json.tmp'), os.path.join(a.out, f'intervene_{a.step}.json'))

    # Per-image arrays of both models.
    path = os.path.join(a.out, f'intervene_{a.step}.safetensors')
    save_file({k: v.contiguous() for k, v in small.items()}, path + '.tmp', metadata=dict(meta=json.dumps(meta)))
    os.replace(path + '.tmp', path)
    print(f'INTERVENE OK {a.step} | {time.time() - t0:.0f} s '
          f'| peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0:.1f} GiB',
          flush=True)


if __name__ == '__main__': main()
