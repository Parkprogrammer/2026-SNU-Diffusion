"""Every-block probe of both models at one training step, in one GPU process (R2 and the noise / label ablation).

Token states stay in GPU memory; only small files are written.

Forward passes: every image at nine noise levels (0.1 .. 0.9) under four conditions (the same noise tensors are used
for every checkpoint and every level):
    s0_true   noise draw 0, true class          s1_true   noise draw 1, true class
    s0_null   noise draw 0, no class            s0_wrong  noise draw 0, the next class of the image set
Kept in memory for the five main levels (0.1, 0.3, 0.5, 0.7, 0.9): the states of 64 tokens (every second row and
column) after EVERY block (1 .. 28) for true / no / wrong class.

Per model, main level and block (all fits: ridge, 5 folds over images, strength picked from five values by pooled
held-out error; [value, low, high] = 95 % bootstrap over images):
  teacher_partial   held-out R^2 of the teacher token <- state, token position and class regressed out of both sides
                    (the image-specific DINOv2 content of the report)
  target_read       held-out R^2 of the token's velocity target (eps - x0, 16 numbers) <- state
  input_share       held-out R^2 of the state <- the token's own noisy input patch (16 numbers), position and class
                    removed
  rank              participation ratio of the state's covariance spectrum (position and class removed); rank_half:
                    the same on two halves of the images
  hidden_noise / hidden_null / hidden_wrong   half squared distance of the state to the state under another noise
                    draw / no class / a wrong class, over its variance
  read_*            the teacher token read from the state (raw readout fitted on true-class states), unit-normalised,
                    minus the all-image mean at that position: its cosine with the image's own teacher token (own) and
                    with class prototypes (cls), for the true / wrong / no class input ([mean, standard error])
Per model, main level and block, token-mean states: cka / cka_null (debiased linear CKA with the token-mean teacher
feature), class_acc / class_acc_null (leave-one-out nearest class mean).
Per model, condition and each of the nine levels (projector after block 8; meaningful for the REPA model only):
cos_teacher, cos_proto_true, cos_proto_given, cos_proto_all on all 256 tokens, specific / share_class on the 64 stored.
Across models, per main level: linear CKA between block i of the baseline and block j of the REPA model (28 x 28).

Written: `result_{step}.json` with all of the above, and one small file per model (`coeff{0.0,0.5}_{step}.safetensors`)
with the per-image arrays: velocity error, alignment score and prototype cosines, per-token maps, readout scores.

usage: python -I scripts/probe.py --weights WEIGHTS_ROOT --step 0400000 --data FILE.pt --proto BANK.pt --out DIR
                                  [--device cuda] [--batch 100]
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

# The four conditions of every forward pass and the 64 stored tokens (every second row and column of the 16 x 16 grid).
CONDITIONS = ['s0_true', 's1_true', 's0_null', 's0_wrong']
TOKENS = [r * 16 + c for r in range(1, 16, 2) for c in range(1, 16, 2)]

# Noise levels, ridge strengths, the two models (REPA weight in the folder name), conditions whose states are kept.
LEVELS9 = [round(0.1 * i, 1) for i in range(1, 10)]
MAIN = [0.1, 0.3, 0.5, 0.7, 0.9]
LAMS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
ARMS = dict(control='0.0', repa='0.5')
KEEP = ['s0_true', 's0_null', 's0_wrong']
FOLDS = 5


def patches(x):
    """(N, 4, 32, 32) -> (N, 256, 16): the 4 x 2 x 2 latent values of every token, token order row-major."""
    n = len(x)
    return x.reshape(n, 4, 16, 2, 16, 2).permute(0, 2, 4, 1, 3, 5).reshape(n, 256, 16)


def per_image(values, img, n):
    """Sum of per-token values over the tokens of each image."""
    return torch.zeros(n, dtype=torch.float64, device=values.device).index_add_(0, img, values)


def r2_ci(sse, sst, gen, reps=1000):
    """R^2 from per-image error sums, with a percentile bootstrap over images."""
    idx = torch.randint(0, len(sse), (reps, len(sse)), generator=gen, device=sse.device)
    r = 1 - sse[idx].sum(1) / sst[idx].sum(1)
    return [float(1 - sse.sum() / sst.sum()), float(r.quantile(0.025)), float(r.quantile(0.975))]


def mean_se(x):
    """Mean and standard error over images."""
    return [float(x.mean()), float(x.std() / len(x) ** 0.5)]


def held_out(evals, evecs, XtY, Xt, Ye, img_te, n, groups):
    """Per ridge strength and column group: squared held-out error summed per image, (strengths, groups, images)."""
    scale = evals.mean()
    out = []
    for lam in LAMS:
        R = (Ye - Xt @ (XtY / (evals + lam * scale)[:, None])).pow(2)
        out.append(torch.stack([per_image(R[:, g].sum(1), img_te, n) for g in groups]))
    return torch.stack(out)


def debiased_cka(X, Y):
    """Linear CKA with the unbiased HSIC estimator."""
    def gram(A):
        K = A @ A.T
        K.fill_diagonal_(0)
        return K

    def hsic(K, L):
        n = len(K)
        one = torch.ones(n, dtype=K.dtype, device=K.device)
        return ((K * L).sum() + (one @ K @ one) * (one @ L @ one) / ((n - 1) * (n - 2))
                - 2 * (one @ K @ L @ one) / (n - 2)) / (n * (n - 3))

    K, L = gram(X - X.mean(0)), gram(Y - Y.mean(0))
    return float(hsic(K, L) / (hsic(K, K) * hsic(L, L)).sqrt())


def class_accuracy(X, cls, onehot):
    """Leave-one-out nearest class mean (after centring and unit-normalising)."""
    X = X - X.mean(0)
    X = X / X.norm(dim=1, keepdim=True)
    sums, cnt = onehot.T @ X, onehot.sum(0)
    d2 = torch.cdist(X, sums / cnt[:, None]).pow(2)

    # The distance to the own class uses the class mean without the image itself.
    own = (sums[cls] - X) / (cnt[cls] - 1)[:, None]
    d2[torch.arange(len(X), device=X.device), cls] = (X - own).pow(2).sum(1)
    return float((d2.argmin(1) == cls).double().mean())


@torch.inference_mode()
def forward(model, D, batch, dev):
    """All forward passes of one model: per-image arrays, kept token states, sums for the condition distances."""
    x0, y, n, cls = D['x0'], D['y'], D['n'], D['cls']
    K, C, T9, T5 = len(TOKENS), len(CONDITIONS), len(LEVELS9), len(MAIN)
    z = lambda *s: torch.zeros(*s, device=dev)

    # Per-image and per-token outputs of every condition and level.
    S = dict(verr=z(C, T9, n), pcos=z(C, T9, n), cos_true=z(C, T9, n), cos_given=z(C, T9, n), cos_all=z(C, T9, n),
             verr_tok=z(2, T9, n, 256), pcos_tok=z(2, T9, n, 256))

    # Token states of the main levels (half precision), projector outputs, token means, running sums.
    tok = {c: torch.zeros(T5, n, 28, K, 1152, dtype=torch.float16, device=dev) for c in KEEP}
    O64 = torch.zeros(C, T9, n, K, 768, dtype=torch.float16, device=dev)
    pooled = torch.zeros(2, T5, n, 28, 1152, dtype=torch.float16, device=dev)
    sumh = torch.zeros(T5, 28, 1152, dtype=torch.float64, device=dev)
    sumsq = torch.zeros(T5, 28, dtype=torch.float64, device=dev)
    dist = torch.zeros(3, T5, 28, dtype=torch.float64, device=dev)
    labels = dict(s0_true=y, s1_true=y, s0_null=torch.full_like(y, 1000), s0_wrong=D['wrong_label'])
    t0 = time.time()

    for ti, t in enumerate(LEVELS9):
        mi = MAIN.index(t) if t in MAIN else None
        for i in range(0, n, batch):
            sl = slice(i, i + batch)
            base = None
            for ci, cond in enumerate(CONDITIONS):
                e = D['eps'][1 if cond == 's1_true' else 0][sl]
                v, hidden = model((1 - t) * x0[sl] + t * e, torch.full((len(e),), t, device=dev), labels[cond][sl],
                                  return_hidden=True)
                err = (v - (e - x0[sl])).pow(2)
                S['verr'][ci, ti, sl] = err.flatten(1).mean(1)

                # Projector output against the image's teacher tokens and the class prototypes.
                O = F.normalize(model.projectors[0](hidden[model.encoder_depth - 1]), dim=-1)
                pc = (O * D['Zn'][sl]).sum(-1)
                S['pcos'][ci, ti, sl] = pc.mean(1)
                given = (D['Pall'][None] if cond == 's0_null' else D['Pn'][D['wrong_cls'][sl]] if cond == 's0_wrong'
                         else D['Pn'][cls[sl]])
                S['cos_true'][ci, ti, sl] = (O * D['Pn'][cls[sl]]).sum(-1).mean(1)
                S['cos_given'][ci, ti, sl] = (O * given).sum(-1).mean(1)
                S['cos_all'][ci, ti, sl] = (O * D['Pall'][None]).sum(-1).mean(1)
                O64[ci, ti, sl] = O[:, TOKENS].half()
                if cond in ('s0_true', 's1_true'):
                    k = ('s0_true', 's1_true').index(cond)
                    S['verr_tok'][k, ti, sl] = F.avg_pool2d(err.mean(1, keepdim=True), 2).flatten(1)
                    S['pcos_tok'][k, ti, sl] = pc

                # Token states of the main levels.
                if mi is None: continue
                stack = torch.stack([h[:, TOKENS] for h in hidden], dim=1)
                if cond == 's0_true':
                    base = stack
                    sumh[mi] += stack.double().sum((0, 2))
                    sumsq[mi] += stack.double().pow(2).sum((0, 2, 3))
                else:
                    dist[('s1_true', 's0_null', 's0_wrong').index(cond), mi] += (
                        (stack - base).double().pow(2).sum((0, 2, 3)))
                if cond in tok: tok[cond][mi, sl] = stack.half()
                if cond in ('s0_true', 's0_null'):
                    pooled[('s0_true', 's0_null').index(cond), mi, sl] = torch.stack(
                        [h.mean(1) for h in hidden], dim=1).half()
        print(f'  t={t}: verr {float(S["verr"][0, ti].mean()):.4f} pcos {float(S["pcos"][0, ti].mean()):+.4f} '
              f'| {time.time() - t0:.0f} s', flush=True)
    return S, tok, O64, pooled, sumh, sumsq, dist


def analyse(S, tok, O64, pooled, sumh, sumsq, dist, D, dev):
    """All fits of one model: the block-level table, the token-mean table, the projector table, per-image arrays."""
    n, K, cls, onehot = D['n'], len(TOKENS), D['cls'], D['onehot']
    rows = n * K
    img = torch.arange(n, device=dev).repeat_interleave(K)
    fold = img % FOLDS
    pos = torch.arange(K, device=dev).repeat(n)
    gen = torch.Generator(device=dev).manual_seed(0)
    Z, Dm = D['Z64'], D['design']
    out = dict(cells=[], pooled=[], projector=[], baseline=[])
    small = {}
    t0 = time.time()

    # Fold pieces that do not depend on the block: design, its pseudo-inverse, the teacher with and without the
    # design part.
    folds = []
    for k in range(FOLDS):
        tr, te = (fold != k).nonzero().squeeze(1), (fold == k).nonzero().squeeze(1)
        md = Dm[tr].mean(0)
        Dt = Dm[tr] - md
        P = torch.linalg.pinv(Dt)
        De = Dm[te] - md
        mz = Z[tr].mean(0)
        Zc = Z[tr] - mz
        Cz = P @ Zc
        folds.append(dict(tr=tr, te=te, Dt=Dt, P=P, De=De, mz=mz, Zc=Zc, Ze=Z[te] - mz, Zcd=Zc - Dt @ Cz,
                          Zed=Z[te] - mz - De @ Cz))
    Dc = Dm - Dm.mean(0)
    Pc = torch.linalg.pinv(Dc)
    half = [(img % 2 == h).nonzero().squeeze(1) for h in (0, 1)]

    # Prototype directions for the readout cosines: unit-token means, minus the all-image mean at the position.
    A = D['Praw_all64'][pos]
    own_dir = D['Zn64'].reshape(rows, -1) - A
    proto_dir = lambda c: D['Praw64'][c[img], pos] - A
    true_dir, wrong_dir = proto_dir(cls), proto_dir(D['wrong_cls'])
    cosm = lambda p, q: per_image(F.cosine_similarity(p, q, dim=-1), img, n) / K
    keys = ['read_own_true', 'read_cls_true', 'read_own_wrong', 'read_given_wrong', 'read_true_wrong', 'read_own_null',
            'read_true_null']
    small.update({k: torch.zeros(len(MAIN), 28, n) for k in ['teacher_score', 'target_score', *keys]})

    for mi, t in enumerate(MAIN):
        inp = patches((1 - t) * D['x0'] + t * D['eps'][0])[:, TOKENS].reshape(rows, 16).double()
        tgt = patches(D['eps'][0] - D['x0'])[:, TOKENS].reshape(rows, 16).double()

        # Per fold: the input patch with the design part removed, and the target.
        for f in folds:
            ma = inp[f['tr']].mean(0)
            Ac = inp[f['tr']] - ma
            Ca = f['P'] @ Ac
            f['Acd'] = Ac - f['Dt'] @ Ca
            f['Aed'] = inp[f['te']] - ma - f['De'] @ Ca
            f['evA'], f['VA'] = torch.linalg.eigh(f['Acd'].T @ f['Acd'])
            mt = tgt[f['tr']].mean(0)
            f['Tc'] = tgt[f['tr']] - mt
            f['Te'] = tgt[f['te']] - mt
            f['Ac'] = Ac
            f['Ae'] = inp[f['te']] - ma

        # What the input patch alone gives for the target.
        sse = torch.zeros(len(LAMS), n, dtype=torch.float64, device=dev)
        sst = torch.zeros(n, dtype=torch.float64, device=dev)
        for f in folds:
            ev, V = torch.linalg.eigh(f['Ac'].T @ f['Ac'])
            sse += held_out(ev.clamp(min=0), V, V.T @ (f['Ac'].T @ f['Tc']), f['Ae'] @ V, f['Te'], img[f['te']], n,
                            [slice(None)])[:, 0]
            sst += per_image(f['Te'].pow(2).sum(1), img[f['te']], n)
        out['baseline'].append(dict(t=t, target_from_input=r2_ci(sse[sse.sum(1).argmin()], sst, gen)))

        ntok = rows
        var = (sumsq[mi] - sumh[mi].pow(2).sum(-1) / ntok) / ntok
        for L in range(28):
            X = tok['s0_true'][mi, :, L].reshape(rows, 1152).double()
            G = [slice(0, 768), slice(768, 784)]
            sse_raw = torch.zeros(len(LAMS), 2, n, dtype=torch.float64, device=dev)
            sse_part = torch.zeros(len(LAMS), n, dtype=torch.float64, device=dev)
            sse_inp = torch.zeros(len(LAMS), n, dtype=torch.float64, device=dev)
            sst_tgt, sst_part, sst_inp = (torch.zeros(n, dtype=torch.float64, device=dev) for _ in range(3))
            fits = []
            for f in folds:
                tr, te = f['tr'], f['te']
                mx = X[tr].mean(0)
                Xc, Xe = X[tr] - mx, X[te] - mx

                # Raw readout of the teacher and of the target (one eigen-decomposition for both).
                ev, V = torch.linalg.eigh(Xc.T @ Xc)
                ev = ev.clamp(min=0)
                XtY = V.T @ (Xc.T @ torch.cat([f['Zc'], f['Tc']], dim=1))
                sse_raw += held_out(ev, V, XtY, Xe @ V, torch.cat([f['Ze'], f['Te']], dim=1), img[te], n, G)
                sst_tgt += per_image(f['Te'].pow(2).sum(1), img[te], n)
                fits.append((mx, ev, V, XtY[:, :768]))

                # Position and class removed: teacher from state, and state from the input patch.
                Cx = f['P'] @ Xc
                Xcd, Xed = Xc - f['Dt'] @ Cx, Xe - f['De'] @ Cx
                ev2, V2 = torch.linalg.eigh(Xcd.T @ Xcd)
                ev2 = ev2.clamp(min=0)
                sse_part += held_out(ev2, V2, V2.T @ (Xcd.T @ f['Zcd']), Xed @ V2, f['Zed'], img[te], n,
                                     [slice(None)])[:, 0]
                sst_part += per_image(f['Zed'].pow(2).sum(1), img[te], n)
                sse_inp += held_out(f['evA'].clamp(min=0), f['VA'], f['VA'].T @ (f['Acd'].T @ Xcd), f['Aed'] @ f['VA'],
                                    Xed, img[te], n, [slice(None)])[:, 0]
                sst_inp += per_image(Xed.pow(2).sum(1), img[te], n)

            # The ridge strength with the smallest pooled held-out error, per quantity.
            bt, bg, bp, bi = (int(s.argmin()) for s in (sse_raw[:, 0].sum(1), sse_raw[:, 1].sum(1), sse_part.sum(1),
                                                        sse_inp.sum(1)))
            row = dict(t=t, layer=L + 1, teacher_partial=r2_ci(sse_part[bp], sst_part, gen),
                       target_read=r2_ci(sse_raw[bg, 1], sst_tgt, gen), input_share=r2_ci(sse_inp[bi], sst_inp, gen),
                       lam=[LAMS[b] for b in (bt, bg, bp, bi)])
            small['teacher_score'][mi, L] = (1 - sse_part[bp] / sst_part.mean()).float().cpu()
            small['target_score'][mi, L] = (1 - sse_raw[bg, 1] / sst_tgt.mean()).float().cpu()

            # The teacher token read from the state under the three label inputs.
            U = {c: torch.zeros(rows, 768, dtype=torch.float64, device=dev) for c in KEEP}
            Xo = {c: tok[c][mi, :, L].reshape(rows, 1152).double() for c in ('s0_null', 's0_wrong')}
            Xo['s0_true'] = X
            for f, (mx, ev, V, XtZ) in zip(folds, fits):
                B = V @ (XtZ / (ev + LAMS[bt] * ev.mean())[:, None])
                for c in KEEP: U[c][f['te']] = (Xo[c][f['te']] - mx) @ B + f['mz']
            U = {c: F.normalize(u, dim=-1) - A for c, u in U.items()}
            vals = dict(read_own_true=cosm(U['s0_true'], own_dir), read_cls_true=cosm(U['s0_true'], true_dir),
                        read_own_wrong=cosm(U['s0_wrong'], own_dir), read_given_wrong=cosm(U['s0_wrong'], wrong_dir),
                        read_true_wrong=cosm(U['s0_wrong'], true_dir), read_own_null=cosm(U['s0_null'], own_dir),
                        read_true_null=cosm(U['s0_null'], true_dir))
            for k, v in vals.items():
                row[k] = mean_se(v)
                small[k][mi, L] = v.float().cpu()
            del U, Xo

            # Effective dimensions, and how far the other conditions move the state.
            Xd = X - X.mean(0)
            Xd = Xd - Dc @ (Pc @ Xd)
            pr = lambda M: float((lambda e: e.sum() ** 2 / e.pow(2).sum())(torch.linalg.eigvalsh(M.T @ M).clamp(min=0)))
            row['rank'] = pr(Xd)
            row['rank_half'] = [pr(Xd[h] - Xd[h].mean(0)) for h in half]
            for k, name in enumerate(('hidden_noise', 'hidden_null', 'hidden_wrong')):
                row[name] = float(dist[k, mi, L] / (2 * ntok) / var[L])
            out['cells'].append(row)

            # Token-mean states.
            Pt, Pn_ = pooled[0, mi, :, L].double(), pooled[1, mi, :, L].double()
            out['pooled'].append(dict(t=t, layer=L + 1, cka=debiased_cka(Pt, D['zbar']),
                                      cka_null=debiased_cka(Pn_, D['zbar']), class_acc=class_accuracy(Pt, cls, onehot),
                                      class_acc_null=class_accuracy(Pn_, cls, onehot)))
        print(f'  analysis t={t} done | {time.time() - t0:.0f} s', flush=True)

    # Projector table: all nine levels, four conditions.
    Zn64 = D['Zn64'].float()
    zc = Zn64 - (torch.einsum('ic,ikd->ckd', onehot.float(), Zn64) / onehot.sum(0)[:, None, None])[cls]
    small['specific'] = torch.zeros(len(CONDITIONS), len(LEVELS9), n)
    for ci, cond in enumerate(CONDITIONS):
        for ti, t in enumerate(LEVELS9):
            O = O64[ci, ti].float()
            oc = O - (torch.einsum('ic,ikd->ckd', onehot.float(), O) / onehot.sum(0)[:, None, None])[cls]
            spec = F.cosine_similarity(oc, zc, dim=-1).mean(1)
            small['specific'][ci, ti] = spec.cpu()
            out['projector'].append(dict(
                cond=cond, t=t, cos_teacher=mean_se(S['pcos'][ci, ti].double()),
                cos_proto_true=mean_se(S['cos_true'][ci, ti].double()),
                cos_proto_given=mean_se(S['cos_given'][ci, ti].double()),
                cos_proto_all=mean_se(S['cos_all'][ci, ti].double()), specific=mean_se(spec.double()),
                share_class=float(1 - oc.pow(2).sum() / (O - O.mean((0, 1), keepdim=True)).pow(2).sum()),
                verr=mean_se(S['verr'][ci, ti].double())))
    small.update({k: v.cpu() for k, v in S.items()})
    return out, small


def cross_arm(tokA, tokB, D, dev):
    """Linear CKA between every block of model A and every block of model B (true class, noise draw 0)."""
    n, K = D['n'], len(TOKENS)
    rows = n * K
    Dc = D['design'] - D['design'].mean(0)
    Pc = torch.linalg.pinv(Dc)
    out = []

    def clean(tk, mi, L):
        X = tk[mi, :, L].reshape(rows, 1152).double()
        X = X - X.mean(0)
        return X - Dc @ (Pc @ X)

    # Position and class are removed from both sides before the comparison.
    for mi, t in enumerate(MAIN):
        XA = [clean(tokA, mi, L) for L in range(28)]
        nA = [(x.T @ x).pow(2).sum().sqrt() for x in XA]
        M = torch.zeros(28, 28)
        for j in range(28):
            y = clean(tokB, mi, j)
            ny = (y.T @ y).pow(2).sum().sqrt()
            for i in range(28): M[i, j] = float((XA[i].T @ y).pow(2).sum() / (nA[i] * ny))
        out.append(dict(t=t, cka=M.tolist()))
        del XA
    return out


def main():
    """Both models of one training step: forward passes, fits, the cross-model comparison, the two kinds of files."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--step', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--proto', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch', type=int, default=100)
    a = ap.parse_args()
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    # The probe set and the class prototypes; the wrong class of an image is the next class of the set.
    d = torch.load(a.data, weights_only=True)
    bank = torch.load(a.proto, weights_only=True)
    y = d['labels']
    n = len(y)
    classes = sorted(set(y.tolist()))
    assert bank['classes'].tolist() == classes
    cls = torch.tensor([classes.index(c) for c in y.tolist()])
    wrong_cls = (cls + 1) % len(classes)
    K = len(TOKENS)
    z = d['teacher'].float()

    # Everything the passes and the fits need, on the device.
    D = dict(n=n, x0=d['latents'].to(dev), y=y.to(dev), cls=cls.to(dev), wrong_cls=wrong_cls.to(dev),
             wrong_label=torch.tensor(classes)[wrong_cls].to(dev), onehot=F.one_hot(cls, len(classes)).double().to(dev),
             eps=[torch.randn(d['latents'].shape, generator=torch.Generator().manual_seed(1000 + s)).to(dev)
                  for s in (0, 1)],
             Zn=F.normalize(z, dim=-1).to(dev), Pn=F.normalize(bank['proto'], dim=-1).to(dev),
             Pall=F.normalize(bank['proto_all'], dim=-1).to(dev), Z64=z[:, TOKENS].reshape(n * K, -1).double().to(dev),
             Zn64=F.normalize(z[:, TOKENS], dim=-1).double().to(dev), Praw64=bank['proto'][:, TOKENS].double().to(dev),
             Praw_all64=bank['proto_all'][TOKENS].double().to(dev), zbar=z.mean(1).double().to(dev))
    D['design'] = torch.cat([torch.eye(K, dtype=torch.float64).repeat(n, 1),
                             F.one_hot(cls, len(classes)).double().repeat_interleave(K, dim=0)], dim=1).to(dev)
    meta = dict(step=a.step, data=a.data, proto=a.proto, images=n, levels=LEVELS9, main_levels=MAIN,
                conditions=CONDITIONS, token_index=TOKENS, noise_seeds=[1000, 1001], layers=list(range(1, 29)))
    result = dict(meta=meta, arms={})
    kept = {}

    # One model after the other; the small file is written as soon as a model is done.
    for arm, coeff in ARMS.items():
        print(f'{arm} {a.step}: forward passes', flush=True)
        model = models.build(models.load_weights(os.path.join(a.weights, f'coeff{coeff}', a.step), 'ema')).to(dev)
        S, tok, O64, pooled, sumh, sumsq, dist = forward(model, D, a.batch, dev)
        del model
        print(f'{arm} {a.step}: analysis | {time.time() - t0:.0f} s', flush=True)
        with torch.inference_mode():
            result['arms'][arm], small = analyse(S, tok, O64, pooled, sumh, sumsq, dist, D, dev)
        path = os.path.join(a.out, f'coeff{coeff}_{a.step}.safetensors')
        save_file({k: v.contiguous() for k, v in small.items()}, path + '.tmp', metadata=dict(meta=json.dumps(meta)))
        os.replace(path + '.tmp', path)
        kept[arm] = tok['s0_true']
        del tok, O64, pooled, S
        torch.cuda.empty_cache() if dev.type == 'cuda' else None

    # Block-by-block comparison of the two models, then the result file.
    with torch.inference_mode(): result['cross'] = cross_arm(kept['control'], kept['repa'], D, dev)
    json.dump(result, open(os.path.join(a.out, f'result_{a.step}.json.tmp'), 'w'))
    os.replace(os.path.join(a.out, f'result_{a.step}.json.tmp'), os.path.join(a.out, f'result_{a.step}.json'))
    print(f'BIG OK {a.step} | {time.time() - t0:.0f} s '
          f'| peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0:.1f} GiB',
          flush=True)


if __name__ == '__main__': main()
