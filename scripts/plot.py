"""Figures and numbers of the report, from the stored results only (no model is run; a few seconds on one CPU core).

  fig1      fig1b_fid.pdf         FID of 5,000 generated images against the training step, baseline vs REPA
            fig1d_layers.pdf      image-specific DINOv2 content after every block, 400K, t = 0.5, with 95 % bands
            (panels (a) and (c) of Figure 1 are taken from the REPA paper and are not made here)
  fig2      fig2_where_when.pdf   (a) image-specific DINOv2 content after every block, both image sets, 400K, t = 0.5
                                  (b) the same quantity over training at the two peak blocks
                                  (c) REPA's gain in velocity error by noise level, label true / removed / wrong
  fig3      fig3_erasure.pdf      (a) error increase against removed variance, directions erased after REPA block 8
                                  (b) damage of the teacher frame over damage of random directions of equal variance,
                                      by block, both models: median and range over the three runs and five noise levels
                                  (c) the same erasure at REPA block 8 and at the baseline's block 20
  numbers   Tables 1 and 2 and the numbers quoted in the text that no figure prints

fig2 and fig3 print every number they draw.

usage: python -I scripts/plot.py [fig1] [fig2] [fig3] [numbers] [--out figs] [--results out]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from safetensors import safe_open



def use_results(folder):
    """Point the figure functions at a results folder with the layout of out/."""
    global PROBE, OTHER, GEN, ERASE
    PROBE, OTHER = os.path.join(folder, 'probe/imagenette'), os.path.join(folder, 'probe/other100')
    GEN = os.path.join(folder, 'gen')
    ERASE = dict(main=os.path.join(folder, 'erase/main'), repa=os.path.join(folder, 'erase/fine_repa'),
                 control=os.path.join(folder, 'erase/fine_control'), swap=os.path.join(folder, 'erase/swap'),
                 noise=os.path.join(folder, 'erase/noise'))


# The stored results are in out/ of the repository; a rerun writes to another folder (run_all.sh).
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
use_results(os.path.join(ROOT, 'out'))
STEPS = ['0050000', '0100000', '0150000', '0200000', '0250000', '0300000', '0350000', '0400000']

# Colours and names; 'control' is the run without REPA.
INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
COLOR = dict(control='#2a78d6', repa='#eb6834')
NAME = dict(control='no REPA', repa='REPA')
COEFF = dict(control='0.0', repa='0.5')

# Matplotlib settings: the two small panels of Figure 1, and Figures 2 and 3.
STYLE = dict(
    fig1={'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
          'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.spines.top': False,
          'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'pdf.fonttype': 42},
    report={'font.family': 'DejaVu Sans', 'font.size': 6.5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
            'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.spines.top': False,
            'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
            'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
            'ytick.major.size': 2.5, 'legend.fontsize': 6, 'legend.frameon': False, 'pdf.fonttype': 42,
            'axes.titlesize': 6.5, 'axes.titlelocation': 'left', 'axes.titlepad': 3})

# Values of the REPA paper (Table 2 there: SiT-XL/2 at 400K, 50,000 samples, SDE sampler) for the comparison lines.
PAPER_FID = dict(control=17.2, repa=7.9)


def fig1(out):
    """Figure 1 (b) and (d): FID against the training step, and DINOv2 content by block, as in the paper's panels."""
    NAME = dict(control='SiT-XL/2', repa='SiT-XL/2 + REPA')
    big = os.path.join(PROBE, 'result_0400000.json')
    res = json.load(open(os.path.join(GEN, 'steps', 'gen_results.json')))
    runs = [r for r in res.values() if r['label'] == 'true']
    steps = sorted({int(r['step']) // 1000 for r in runs})

    # FID against training step.
    fig, ax = plt.subplots(figsize=(2.5, 1.9), constrained_layout=True)
    for arm in COLOR:
        v = [next(r['fid_adm'] for r in runs if r['arm'] == arm and int(r['step']) // 1000 == s) for s in steps]
        ax.plot(steps, v, color=COLOR[arm], lw=2, marker='o', ms=5.5, markeredgecolor='white', markeredgewidth=1)
        ax.annotate(f'{v[-1]:.1f}', (steps[-1], v[-1]), xytext=(5, 0), textcoords='offset points', va='center',
                    fontsize=7.5, color=INK2)
    ax.text(112, 56, NAME['control'], fontsize=7.5, color=COLOR['control'], fontweight='bold')
    ax.text(53, 14.4, NAME['repa'], fontsize=7.5, color=COLOR['repa'], fontweight='bold')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(steps)
    ax.set_xticklabels([f'{s}K' for s in steps])
    ax.set_yticks([15, 25, 50, 80])
    ax.set_yticklabels(['15', '25', '50', '80'])
    ax.minorticks_off()
    ax.set_xlim(steps[0] * 0.85, steps[-1] * 1.45)
    ax.set_ylim(12.5, 95)
    ax.set_xlabel('training iteration')
    ax.set_ylabel('FID-5K')
    fig.savefig(os.path.join(out, 'fig1b_fid.pdf'))
    plt.close(fig)

    # Teacher content by block.
    R = json.load(open(big))
    L = list(range(1, 29))
    fig, ax = plt.subplots(figsize=(2.5, 1.9), constrained_layout=True)
    for arm in COLOR:
        v = np.array([next(c['teacher_partial'] for c in R['arms'][arm]['cells'] if c['t'] == 0.5 and c['layer'] == l)
                      for l in L])
        ax.fill_between(L, v[:, 1], v[:, 2], color=COLOR[arm], alpha=0.25, lw=0)
        ax.plot(L, v[:, 0], color=COLOR[arm], lw=2, marker='o', ms=3, markeredgecolor='white', markeredgewidth=0.5)
    ax.text(10.2, 0.268, NAME['repa'], fontsize=7.5, color=COLOR['repa'], fontweight='bold')
    ax.text(9.5, 0.014, NAME['control'], fontsize=7.5, color=COLOR['control'], fontweight='bold')
    ax.set_xticks([4, 8, 12, 16, 20, 24, 28])
    ax.set_xlim(0, 29)
    ax.set_ylim(0, 0.30)
    ax.set_xlabel('layer index')
    ax.set_ylabel('DINOv2 content ($R^2$)')
    fig.savefig(os.path.join(out, 'fig1d_layers.pdf'))
    plt.close(fig)


def cell(R, arm, t, layer, key='teacher_partial'):
    """One block-level statistic [mean, low, high] of a probe result."""
    return next(c[key] for c in R['arms'][arm]['cells'] if c['t'] == t and c['layer'] == layer)


def verr(folder, arm, step):
    """Velocity error per image, array (condition, noise level, image), and the run's meta."""
    with safe_open(os.path.join(folder, f'coeff{COEFF[arm]}_{step}.safetensors'), 'np') as f:
        return f.get_tensor('verr').astype(np.float64), json.loads(f.metadata()['meta'])


def boot(x, reps=2000, seed=0):
    """Mean and 95 % bootstrap interval over images."""
    g = np.random.default_rng(seed)
    m = x[g.integers(0, len(x), (reps, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def tag(ax, letter):
    """Panel letter as the axes title."""
    ax.set_title(f'({letter})', fontweight='bold', color=INK)


def fig2(out):
    """Figure 2: where in depth, when in training and at which noise level the two models differ."""
    L = list(range(1, 29))
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.55), constrained_layout=True)

    # (a) Teacher content by block, both image sets.
    ax = axes[0]
    sets = (('Imagenette', PROBE, '-'), ('100 other classes', OTHER, (0, (2.2, 1.4))))
    for name, folder, ls in sets:
        R = json.load(open(os.path.join(folder, 'result_0400000.json')))
        for arm in COLOR:
            v = np.array([cell(R, arm, 0.5, l) for l in L])
            ax.plot(L, v[:, 0], color=COLOR[arm], lw=1.3, ls=ls)
            j = int(v[:, 0].argmax())
            print(f'fig2a {name:24s} {arm:8s} peak block {L[j]:2d} value {v[j, 0]:.3f} [{v[j, 1]:.3f}, {v[j, 2]:.3f}] '
                  f'| block 8 {v[7, 0]:.3f} block 21 {v[20, 0]:.3f} block 28 {v[27, 0]:.3f}')
    ax.axvline(8, color=MUTED, lw=0.6, ls=':')
    ax.set_xticks([4, 8, 12, 16, 20, 24, 28])
    ax.set_xlim(0, 29)
    ax.set_ylim(0, 0.37)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel('block')
    ax.set_ylabel('DINOv2 content ($R^2$)')
    handles = ([plt.Line2D([], [], color=COLOR[a], lw=1.3, label=NAME[a]) for a in ('repa', 'control')]
               + [plt.Line2D([], [], color=INK2, lw=1.1, ls=ls, label=name) for name, _, ls in sets])
    ax.legend(handles=handles, loc='upper center', ncol=2, handlelength=1.5, borderaxespad=0.1, labelspacing=0.25,
              columnspacing=0.9, handletextpad=0.5)
    tag(ax, 'a')

    # (b) Level over training at the peak blocks.
    ax = axes[1]
    x = [int(s) // 1000 for s in STEPS]
    R = {s: json.load(open(os.path.join(PROBE, f'result_{s}.json'))) for s in STEPS}
    lines = (('repa', 8, '-', 'REPA, block 8', 0.212), ('control', 21, '-', 'no REPA, block 21', 0.118),
             ('control', 8, (0, (2.2, 1.4)), 'no REPA, block 8', 0.024))
    for arm, layer, ls, name, ylab in lines:
        v = np.array([cell(R[s], arm, 0.5, layer) for s in STEPS])
        ax.fill_between(x, v[:, 1], v[:, 2], color=COLOR[arm], alpha=0.2, lw=0)
        ax.plot(x, v[:, 0], color=COLOR[arm], lw=1.3, ls=ls, marker='o', ms=2.6, markeredgecolor='white',
                markeredgewidth=0.4)
        ax.text(400, ylab, name, ha='right', va='center', fontsize=6, color=INK2)
        print(f'fig2b {name:18s} ' + ' '.join(f'{a:.3f}' for a in v[:, 0]))
    peaks = {arm: [int(np.argmax([cell(R[s], arm, 0.5, l)[0] for l in L])) + 1 for s in STEPS] for arm in COLOR}
    print('fig2b peak blocks', peaks)
    ax.set_xticks([50, 200, 400])
    ax.set_xticklabels(['50K', '200K', '400K'])
    ax.set_ylim(0, 0.37)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel('training iteration')
    ax.set_ylabel('DINOv2 content ($R^2$)')
    tag(ax, 'b')

    # (c) REPA's gain by noise level and label condition.
    ax = axes[2]
    ec, meta = verr(PROBE, 'control', '0400000')
    er, _ = verr(PROBE, 'repa', '0400000')
    t = meta['levels']
    conds = (('s0_true', 'true class', '-', INK), ('s0_null', 'no class', (0, (2.2, 1.4)), INK2),
             ('s0_wrong', 'wrong class', ':', MUTED))
    ax.axhline(0, color=AXIS, lw=0.8)
    for key, name, ls, col in conds:
        c = meta['conditions'].index(key)
        v = np.array([boot((ec[c, i] - er[c, i]) * 1e3) for i in range(len(t))])
        ax.fill_between(t, v[:, 1], v[:, 2], color=col, alpha=0.18, lw=0)
        ax.plot(t, v[:, 0], color=col, lw=1.3, ls=ls, label=name)
        print(f'fig2c {name:12s} ' + ' '.join(f'{a:+.1f}[{b:+.1f},{d:+.1f}]' for a, b, d in v))
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax.set_ylim(-3.5, 24.5)
    ax.set_xlabel('noise level $t$')
    ax.set_ylabel('gain of REPA ($\\times10^{-3}$)')
    ax.legend(loc='upper right', handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
    tag(ax, 'c')
    fig.savefig(os.path.join(out, 'fig2_where_when.pdf'))
    plt.close(fig)


def rows_of(name):
    """Rows, untouched-model errors and meta of one erasure run."""
    R = json.load(open(os.path.join(ERASE[name], 'intervene_0400000.json')))
    return R['rows'], R['base'], R['meta']


def pick(rows, arm, t, site, k, variant):
    """The row of one erasure."""
    return next(r for r in rows if r['arm'] == arm and r['t'] == t and r['site'] == site and r['k'] == k
                and r['variant'] == variant)


def random_curve(rows, arm, t, site):
    """Damage of random frames against removed variance: sorted points (variance, damage)."""
    return np.array(sorted((r['removed_variance'], r['d_err'][0]) for r in rows
                           if r['arm'] == arm and r['t'] == t and r['site'] == site
                           and r['variant'].startswith('random') and r['d_err'][0] > 0))


def at_equal_variance(curve, var):
    """Damage of random directions at removed variance VAR (log-log interpolation, clamped outside the range)."""
    return float(np.exp(np.interp(np.log(var), np.log(curve[:, 0]), np.log(curve[:, 1]))))


def fig3(out):
    """Figure 3: erasing teacher-related, random and principal directions from the hidden state."""
    main, base, meta = rows_of('main')
    fr, _, _ = rows_of('repa')
    fc, _, _ = rows_of('control')
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.62), constrained_layout=True)
    err0 = {(b['arm'], b['t']): b['err'][0] for b in base}
    gain = (err0[('control', 0.5)] - err0[('repa', 0.5)]) * 1e3
    print(f'fig3 gain of REPA on the evaluation half, t = 0.5: {gain:.1f}')

    # (a) Error increase against removed variance, REPA block 8, t = 0.5.
    ax = axes[0]
    teacher = ([pick(fr, 'repa', 0.5, 8, k, 'teacher') for k in (1, 2, 4, 8)]
               + [pick(main, 'repa', 0.5, 8, k, 'teacher') for k in (16, 64)])
    rand = np.array(sorted([(r['removed_variance'], r['d_err'][0]) for R in (fr, main) for r in R
                            if r['arm'] == 'repa' and r['t'] == 0.5 and r['site'] == 8
                            and r['variant'].startswith('random')]))
    pca = np.array(sorted({(r['removed_variance'], r['d_err'][0]) for R in (fr, main) for r in R
                           if r['arm'] == 'repa' and r['t'] == 0.5 and r['site'] == 8 and r['variant'] == 'pca'}))
    ax.axhline(gain, color=COLOR['repa'], lw=0.9, ls=(0, (4, 2)))
    ax.text(42, gain * 0.87, "REPA's gain", ha='right', va='top', fontsize=6, color=INK2)
    ax.plot(pca[:, 0] * 100, pca[:, 1] * 1e3, color=MUTED, lw=1.0, ls=':', marker='^', ms=2.6, label='top principal')
    ax.plot(rand[:, 0] * 100, rand[:, 1] * 1e3, color=MUTED, lw=1.0, ls=(0, (2.2, 1.4)), marker='s', ms=2.3,
            label='random')
    tx, ty = (np.array([r['removed_variance'] * 100 for r in teacher]),
              np.array([r['d_err'][0] * 1e3 for r in teacher]))
    ax.plot(tx, ty, color=INK, lw=1.4, marker='o', ms=3.2, markeredgecolor='white', markeredgewidth=0.4,
            label='teacher-related')
    for r, k in zip(teacher, (1, 2, 4, 8, 16, 64)):
        ax.annotate(f'$k$={k}' if k == 1 else f'{k}', (r['removed_variance'] * 100, r['d_err'][0] * 1e3),
                    xytext=(4, -1.5) if k == 1 else (3, -6.5), textcoords='offset points', fontsize=5.5, color=INK2)
        print(f'fig3a teacher k={k:2d} var {r["removed_variance"] * 100:5.2f} % d_err {r["d_err"][0] * 1e3:+7.1f} '
              f'[{r["d_err"][1] * 1e3:+.1f}, {r["d_err"][2] * 1e3:+.1f}] '
              f'random@same {at_equal_variance(rand, r["removed_variance"]) * 1e3:6.1f}')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks([2, 5, 10, 30])
    ax.set_xticklabels(['2', '5', '10', '30'])
    ax.set_yticks([3, 10, 30, 100, 300, 1000])
    ax.set_yticklabels(['3', '10', '30', '100', '300', '1000'])
    ax.minorticks_off()
    ax.set_xlim(1.3, 45)
    ax.set_ylim(2.4, 6000)
    ax.set_xlabel('removed variance (%)')
    ax.set_ylabel('error increase ($\\times10^{-3}$)')
    ax.legend(loc='upper left', handlelength=1.8, borderaxespad=0.1, labelspacing=0.25)
    tag(ax, 'a')

    # (b) Teacher / random ratio at equal variance, by block.
    ax = axes[1]
    sites, levels = meta['sites'], meta['levels']
    ax.axhline(1, color=INK2, lw=0.8)
    ax.axvline(8, color=MUTED, lw=0.6, ls=':')
    runs = [('first', main, base)] + [(name,) + rows_of(name)[:2] for name in ('swap', 'noise')
                                      if os.path.exists(os.path.join(ERASE[name], 'intervene_0400000.json'))]
    ratio = lambda rows, arm, t, s, k: pick(rows, arm, t, s, k, 'teacher')['d_err'][0] / at_equal_variance(
        random_curve(rows, arm, t, s), pick(rows, arm, t, s, k, 'teacher')['removed_variance'])
    for arm in ('control', 'repa'):
        q = np.array([[[ratio(rows, arm, t, s, 4) for t in levels] for _, rows, _ in runs] for s in sites])
        flat = q.reshape(len(sites), -1)
        med = np.median(flat, 1)
        ax.fill_between(sites, flat.min(1), flat.max(1), color=COLOR[arm], alpha=0.2, lw=0)
        ax.plot(sites, med, color=COLOR[arm], lw=1.3, marker='o', ms=3, markeredgecolor='white', markeredgewidth=0.4,
                label=NAME[arm])
        print(f'fig3b {arm:8s} k=4, {len(runs)} run(s) x {len(levels)} levels '
              + ' | '.join(f'block {s}: median {m:.2f} range {a:.2f}-{b:.2f}'
                           for s, m, a, b in zip(sites, med, flat.min(1), flat.max(1))))
        for ri, (name, rows, _) in enumerate(runs):
            print(f'fig3b   {arm:8s} run {name:6s} k=4  '
                  + ' | '.join(f'block {s}: median {np.median(q[si, ri]):.2f} '
                               f'range {q[si, ri].min():.2f}-{q[si, ri].max():.2f}' for si, s in enumerate(sites)))
            print(f'fig3b   {arm:8s} run {name:6s} k=16 '
                  + ' | '.join(f'block {s}: ' + '-'.join(f'{v:.2f}' for v in (min(z), max(z)))
                               for s in sites for z in [[ratio(rows, arm, t, s, 16) for t in levels]]))

    # Repeats of the two headline erasures (teacher frame, t = 0.5): REPA block 8 and control block 20.
    for name, rows, b in runs:
        e0 = {(x['arm'], x['t']): x['err'][0] for x in b}
        g = ((e0[('control', 0.5)] - e0[('repa', 0.5)]) * 1e3 if ('control', 0.5) in e0 and ('repa', 0.5) in e0
             else float('nan'))
        line = f'repeat {name:6s} gain {g:5.1f} |'
        for arm, site in (('repa', 8), ('control', 20), ('control', 8)):
            for k in (4, 16):
                r = pick(rows, arm, 0.5, site, k, 'teacher')
                line += (f' {arm} b{site} k={k}: {r["d_err"][0] * 1e3:+.1f} [{r["d_err"][1] * 1e3:+.1f}, '
                         f'{r["d_err"][2] * 1e3:+.1f}] var {r["removed_variance"] * 100:.1f} % '
                         f'rho {ratio(rows, arm, 0.5, site, k):.2f} |')
        print(line)
    ax.set_yscale('log')
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10])
    ax.set_yticklabels(['0.2', '0.5', '1', '2', '5', '10'])
    ax.minorticks_off()
    ax.set_xticks(sites)
    ax.set_xlabel('erased after block')
    ax.set_ylabel('teacher / random damage')
    ax.legend(loc='upper right', handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
    tag(ax, 'b')

    # (c) The same erasure at REPA block 8 and at control block 20.
    ax = axes[2]
    ks = (1, 2, 4, 8)
    for arm, rows, site, name in (('repa', fr, 8, 'REPA, block 8'), ('control', fc, 20, 'no REPA, block 20')):
        v = np.array([pick(rows, arm, 0.5, site, k, 'teacher')['d_err'] for k in ks]) * 1e3
        curve = random_curve(rows, arm, 0.5, site)
        rnd = np.array([at_equal_variance(curve, pick(rows, arm, 0.5, site, k, 'teacher')['removed_variance'])
                        for k in ks]) * 1e3
        ax.plot(ks, rnd, color=COLOR[arm], lw=1.0, ls=(0, (2.2, 1.4)), marker='s', ms=2.3)
        ax.fill_between(ks, v[:, 1], v[:, 2], color=COLOR[arm], alpha=0.2, lw=0)
        ax.plot(ks, v[:, 0], color=COLOR[arm], lw=1.3, marker='o', ms=3, markeredgecolor='white', markeredgewidth=0.4,
                label=name)
        print(f'fig3c {name:18s} teacher ' + ' '.join(f'{a:.1f}' for a in v[:, 0])
              + ' | random at equal variance ' + ' '.join(f'{a:.1f}' for a in rnd))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_yticks([3, 10, 30, 100, 300, 1000])
    ax.set_yticklabels(['3', '10', '30', '100', '300', '1000'])
    ax.minorticks_off()
    ax.set_ylim(2.4, 6000)
    ax.set_xlabel('erased directions $k$')
    ax.set_ylabel('error increase ($\\times10^{-3}$)')
    handles = ([plt.Line2D([], [], color=COLOR[a], lw=1.3, marker='o', ms=3, label=n)
                for a, n in (('repa', 'REPA, block 8'), ('control', 'no REPA, block 20'))]
               + [plt.Line2D([], [], color=INK2, lw=1.0, ls=(0, (2.2, 1.4)), marker='s', ms=2.3,
                             label='random, same variance')])
    ax.legend(handles=handles, loc='upper left', handlelength=1.8, borderaxespad=0.1, labelspacing=0.25)
    tag(ax, 'c')
    fig.savefig(os.path.join(out, 'fig3_erasure.pdf'))
    plt.close(fig)


def equal_step(steps, control, value, lower_better=True):
    """Step (thousands) at which the baseline reaches VALUE, interpolated in log step; None outside the range."""
    c = np.array(control, dtype=float) * (1 if lower_better else -1)
    v = value * (1 if lower_better else -1)
    ls = np.log(steps)
    if v < c.min() or v > c.max(): return None
    j = int(np.argmax(c <= v))
    return (float(steps[0]) if j == 0
            else float(np.exp(ls[j - 1] + (c[j - 1] - v) / (c[j - 1] - c[j]) * (ls[j] - ls[j - 1]))))


def rho(rows, arm, t, site, k):
    """Damage of the teacher frame over the damage of random directions at the same removed variance."""
    r = pick(rows, arm, t, site, k, 'teacher')
    return r['d_err'][0] / at_equal_variance(random_curve(rows, arm, t, site), r['removed_variance'])


def numbers(out):
    """Tables 1 and 2 and the numbers of the text that the figure commands do not print."""
    arms = ('control', 'repa')
    gen = json.load(open(os.path.join(GEN, 'steps', 'gen_results.json')))
    score = json.load(open(os.path.join(GEN, 'inception_splits.json')))
    more = json.load(open(os.path.join(GEN, 'fid_samples.json')))
    none = json.load(open(os.path.join(GEN, 'nolabel', 'gen_results.json')))

    # Table 1: FID and Inception score by training step; the extrapolated row; unconditional sampling.
    print('Table 1 (no REPA / REPA)')
    fid = {arm: [] for arm in arms}
    for step in ('0050000', '0100000', '0200000', '0400000'):
        tags = [f'true_{arm}_{step}_n5000_e50' for arm in arms]
        for arm, tg in zip(arms, tags): fid[arm].append(gen[tg]['fid_adm'])
        print(f'  {int(step) // 1000:3d}K  FID {gen[tags[0]]["fid_adm"]:5.1f} / {gen[tags[1]]["fid_adm"]:5.1f}   '
              f'IS {score[tags[0]]["splits_of_1000"][0]:5.1f} / {score[tags[1]]["splits_of_1000"][0]:5.1f}')
    print(f'  400K, extrapolated  FID {more["control"]["paper_protocol_estimate"]:.1f} / '
          f'{more["repa"]["paper_protocol_estimate"]:.1f}   (paper: {PAPER_FID["control"]} / {PAPER_FID["repa"]})')
    print(f'  400K, no label      FID {none["none_control_0400000_n5000_e50"]["fid_adm"]:.1f} / '
          f'{none["none_repa_0400000_n5000_e50"]["fid_adm"]:.1f}')

    # R1: the two parts of the offset to the paper, and the spread over disjoint sample sets.
    for arm in arms:
        m = more[arm]
        print(f'R1 {arm:8s} FID at 20,000 samples {m["nested"]["20000"]:.1f} | line a + b / N at 50,000: '
              f'{m["line"]["at_50000"]:.1f} (largest residual {max(abs(v) for v in m["line"]["residual"]):.3f}) '
              f'| SDE-250 minus ODE-50 at 5,000: {m["sampler_effect"]:+.1f} '
              f'| four 5,000-sample sets differ by {max(m["blocks_5000"]) - min(m["blocks_5000"]):.1f}')
    print(f'R1 difference between the models at 400K: {fid["control"][-1] - fid["repa"][-1]:.1f} '
          f'(paper {PAPER_FID["control"] - PAPER_FID["repa"]:.1f})')

    # R1: the baseline step that matches REPA at 100K, in FID (four steps) and in velocity error (eight steps).
    eq = equal_step([50, 100, 200, 400], fid['control'], fid['repa'][1])
    print(f'R1 the baseline reaches the FID of REPA at 100K at {eq:.0f}K ({eq / 100:.1f} x)')
    err = {arm: [verr(PROBE, arm, s) for s in STEPS] for arm in arms}
    meta = err['control'][0][1]
    c0, t5 = meta['conditions'].index('s0_true'), meta['levels'].index(0.5)
    mean = {arm: [float(e[c0, t5].mean()) for e, _ in err[arm]] for arm in arms}
    eq = equal_step([int(s) // 1000 for s in STEPS], mean['control'], mean['repa'][1])
    print(f'R1 the baseline reaches the velocity error of REPA at 100K (t = 0.5) at {eq:.0f}K ({eq / 100:.1f} x)')

    # Table 2 and R2: the block with the most image-specific DINOv2 content, both image sets.
    L = list(range(1, 29))
    print('Table 2: peak block / R^2 at t = 0.5 (no REPA | REPA)')
    for name, folder, steps in (('Imagenette', PROBE, STEPS), ('100 other', OTHER, ('0050000', '0200000', '0400000'))):
        for s in steps:
            R = json.load(open(os.path.join(folder, f'result_{s}.json')))
            line = f'  {name:10s} {int(s) // 1000:3d}K '
            for arm in arms:
                v = np.array([cell(R, arm, 0.5, l) for l in L])
                j = int(v[:, 0].argmax())
                line += f' | {L[j]:2d} / {v[j, 0]:.3f} [{v[j, 1]:.3f}, {v[j, 2]:.3f}]'
            print(line)
    R = json.load(open(os.path.join(PROBE, 'result_0400000.json')))
    v = {arm: np.array([cell(R, arm, 0.5, l)[0] for l in L]) for arm in arms}
    print('R2 400K: largest difference between the models from block 22 on '
          f'{np.abs(v["control"] - v["repa"])[21:].max():.3f}')
    b8 = [cell(json.load(open(os.path.join(PROBE, f'result_{s}.json'))), 'control', 0.5, 8)[0] for s in STEPS]
    r8 = cell(json.load(open(os.path.join(PROBE, 'result_0050000.json'))), 'repa', 0.5, 8)[0]
    print(f'R2 block 8: REPA at 50K {r8:.3f} | no REPA over the eight steps {min(b8):.3f} - {max(b8):.3f}')

    # Section 4, check of the erasure: teacher content left at REPA block 8 (t = 0.5).
    main, base, meta3 = rows_of('main')
    fine = rows_of('repa')[0]
    row = lambda k, variant: pick(main, 'repa', 0.5, 8, k, variant)
    print(f'Erasure check, REPA block 8: R^2 before {row(4, "teacher")["teacher_r2_before"]:.3f} | '
          'teacher frame k = 4 / 16 / 64: '
          + ' / '.join(f'{row(k, "teacher")["teacher_r2_after"]:.3f}' for k in (4, 16, 64)) + ' | random frame: '
          + ' / '.join(f'{row(k, "random0")["teacher_r2_after"]:.3f}' for k in (4, 16, 64)))

    # Result 1: with four directions erased the REPA model against the untouched baseline, all runs and levels.
    runs = [('first', main, base)] + [(name,) + rows_of(name)[:2] for name in ('swap', 'noise')]
    levels = meta3['levels']
    for name, rows, b in runs:
        e0 = {(x['arm'], x['t']): x['err'][0] for x in b}
        margin = [(e0[('repa', t)] + pick(rows, 'repa', t, 8, 4, 'teacher')['d_err'][0] - e0[('control', t)]) * 1e3
                  for t in levels]
        gain = (e0[('control', 0.5)] - e0[('repa', 0.5)]) * 1e3
        print(f'Result 1, run {name:6s}: erased REPA model minus untouched baseline, by noise level: '
              + ' '.join(f'{m:+.1f}' for m in margin)
              + ' | damage over gain at t = 0.5: '
              f'{pick(rows, "repa", 0.5, 8, 4, "teacher")["d_err"][0] * 1e3 / gain:.1f}')

    # Result 2: random over teacher damage at equal variance (REPA block 8), rho at blocks 8, 12 and 16, top principal.
    every = [(fine, (2, 4))] + [(rows, sorted({x['k'] for x in rows})) for _, rows, _ in runs]
    small = [1 / rho(rows, 'repa', t, 8, k) for rows, ks in every for k in ks if k in (2, 4) for t in levels]
    large = [1 / rho(rows, 'repa', t, 8, k) for rows, ks in every for k in ks if k in (16, 64) for t in levels]
    print(f'Result 2: random directions cost {min(small):.1f} - {max(small):.1f} times more at k = 2, 4 '
          f'and {min(large):.1f} - {max(large):.1f} times at k = 16, 64 (REPA block 8, all runs and noise levels)')
    for site in (8, 12, 16):
        r = [rho(rows, 'repa', t, site, k) for _, rows, _ in runs for t in levels
             for k in sorted({x['k'] for x in rows})]
        print(f'Result 2: rho at REPA block {site:2d}, all sizes and levels of the three runs: '
              f'{sum(v < 1 for v in r)} of {len(r)} below 1, largest {max(r):.2f}')
    p = pick(fine, 'repa', 0.5, 8, 4, 'pca')
    print(f'Result 2: top four principal directions: {p["removed_variance"] * 100:.1f} % of the variance, '
          f'error increase {p["d_err"][0] * 1e3:.0f}')

    # Result 3: the baseline at its own peak (block 20) and at blocks 8 and 4.
    r = [rho(rows, 'control', t, 20, 4) for _, rows, _ in runs for t in levels]
    r16 = [rho(rows, 'control', t, 20, 16) for _, rows, _ in runs for t in levels]
    print(f'Result 3: rho at baseline block 20, k = 4: {sum(v < 1 for v in r)} of {len(r)} below 1, '
          f'median {np.median(r):.2f} | k = 16: {min(r16):.2f} - {max(r16):.2f}')
    print('Result 3: baseline block 8, k = 4, t = 0.5: error increase '
          + ' / '.join(f'{pick(rows, "control", 0.5, 8, 4, "teacher")["d_err"][0] * 1e3:.0f}' for _, rows, _ in runs)
          + ' | rho ' + ' / '.join(f'{rho(rows, "control", 0.5, 8, 4):.1f}' for _, rows, _ in runs)
          + ' | rho at block 4 ' + ' / '.join(f'{rho(rows, "control", 0.5, 4, 4):.1f}' for _, rows, _ in runs))

    # Section 5: the gain by noise level, how much of it needs the label, and the projector output.
    ec, er = err['control'][-1][0], err['repa'][-1][0]
    cond = {k: meta['conditions'].index(k) for k in ('s0_true', 's0_null', 's0_wrong')}
    t = meta['levels']
    g = {k: (ec[c] - er[c]).mean(1) * 1e3 for k, c in cond.items()}
    i4, i9 = t.index(0.4), t.index(0.9)
    for i in (i4, i9):
        m, lo, hi = boot((ec[c0, i] - er[c0, i]) * 1e3)
        print(f'Section 5: gain at t = {t[i]}: {m:.1f} [{lo:.1f}, {hi:.1f}], '
              f'{m / (ec[c0, i].mean() * 1e3) * 100:.1f} % of the baseline error')
    print('Section 5: share of the gain that needs the label, by noise level: '
          + ' '.join(f'{x}: {(1 - g["s0_null"][i] / g["s0_true"][i]) * 100:.0f} %' for i, x in enumerate(t[:-1])))
    print('Section 5: gain with a wrong label, by noise level: ' + ' '.join(f'{v:+.1f}' for v in g['s0_wrong']))
    proj = {(p['cond'], p['t']): p for p in R['arms']['repa']['projector']}
    print('Section 5: projector cosine with the own DINOv2 token / with the class average, by noise level: '
          + ' '.join(f'{proj[("s0_true", x)]["cos_teacher"][0]:.2f}/{proj[("s0_true", x)]["cos_proto_true"][0]:.2f}'
                     for x in t))
    print('Section 5: wrong label: cosine with the given class / with the true class: '
          + ' '.join(f'{proj[("s0_wrong", x)]["cos_proto_given"][0]:.2f}/'
                     f'{proj[("s0_wrong", x)]["cos_proto_true"][0]:.2f}' for x in t))

    # Section 5: the noise level of the largest gain, every checkpoint and both image sets.
    for name, folder, steps in (('Imagenette', PROBE, STEPS), ('100 other', OTHER, ('0050000', '0200000', '0400000'))):
        best = [t[int((verr(folder, 'control', s)[0][c0] - verr(folder, 'repa', s)[0][c0]).mean(1).argmax())]
                for s in steps]
        print(f'Section 5: noise level of the largest gain, {name}, '
              f'steps {" ".join(str(int(s) // 1000) + "K" for s in steps)}: {best}')


def main():
    """Command line: any of fig1, fig2, fig3, numbers (all four when none is named)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', nargs='*', help='fig1, fig2, fig3, numbers')
    ap.add_argument('--out', default=os.path.join(ROOT, 'figs'))
    ap.add_argument('--results', default=os.path.join(ROOT, 'out'), help='results folder; out/ holds the stored ones')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    use_results(a.results)
    which = a.what or ['fig1', 'fig2', 'fig3', 'numbers']

    # Every figure starts from Matplotlib's defaults plus its own settings.
    for name in which:
        plt.rcdefaults()
        plt.rcParams.update(STYLE['fig1' if name == 'fig1' else 'report'])
        dict(fig1=fig1, fig2=fig2, fig3=fig3, numbers=numbers)[name](a.out)
    print('PLOT OK', a.out, which)


if __name__ == '__main__': main()
