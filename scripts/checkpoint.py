"""Safety scan, summary and weights-only copy of the downloaded .pt checkpoints (third-party uploads, no model card).

inspect CHECKPOINT [CHECKPOINT ...]
    1. Nothing is executed first. A torch checkpoint is a zip archive; its data.pkl is walked with pickletools and every
       import the pickle would perform (GLOBAL / STACK_GLOBAL) is listed.
    2. The file is loaded only if every import is on the allow-list below (tensor rebuild helpers, OrderedDict,
       argparse.Namespace), and then with torch.load(weights_only=True, mmap=True), which itself refuses anything else.
    3. Printed: top-level keys, step, the training arguments, parameter counts, the REPA projector (present or not,
       shapes), and how far the raw weights are from the EMA weights.

compare BASELINE.pt REPA.pt
    Every training argument that differs between the two runs, the stored extras (VAE, discriminator), and a few
    weight statistics. This is where the baseline's extra options (SwiGLU, RMSNorm, RoPE) show up.

slim SRC.pt OUT_DIR --sha256 HEX --url URL [--keep-vae FILE | --vae-ref FILE]
    Turns one training checkpoint (about 11 GB) into weights only (about 5 GB) and proves the copy is exact.
    Kept:    EMA weights, raw weights, the training arguments, the step
             -> OUT_DIR/ema.safetensors, OUT_DIR/model.safetensors, OUT_DIR/meta.json
    Dropped: optimizer states, and for the REPA run the discriminator and the VAE (the VAE is written once with
             --keep-vae and compared against that copy with --vae-ref on the other steps).
    Order of work, nothing is skipped silently:
      1. sha256 of the download against the hash published by Hugging Face (--sha256)
      2. static scan of the pickle and restricted load (weights_only)
      3. write safetensors, read them back, compare every tensor bit for bit with the source
      4. only after all of that prints 'SLIM OK'; fetch.sh removes the download on that line alone
"""
import argparse
import hashlib
import json
import os
import pickletools
import zipfile

import torch
from safetensors.torch import load_file, save_file

# Every import a checkpoint's pickle may perform.
ALLOWED = {
    ('collections', 'OrderedDict'), ('argparse', 'Namespace'),
    ('torch._utils', '_rebuild_tensor_v2'), ('torch._utils', '_rebuild_parameter'),
    ('torch._utils', '_rebuild_parameter_with_state'),
    ('torch', 'FloatStorage'), ('torch', 'HalfStorage'), ('torch', 'DoubleStorage'), ('torch', 'LongStorage'),
    ('torch', 'IntStorage'), ('torch', 'BoolStorage'), ('torch', 'BFloat16Storage'), ('torch', 'ByteStorage'),
}


def imports_of(pickle_bytes):
    """Every (module, name) the pickle would import, without running it; unresolved references give ('?', '?')."""
    found, memo, last, recent = set(), {}, None, []

    # Follow the string constants through the memo, as STACK_GLOBAL takes its two names from the stack.
    for op, arg, _ in pickletools.genops(pickle_bytes):
        name = op.name
        if name in ('GLOBAL', 'INST'):
            module, attr = arg.split(' ', 1)
            found.add((module, attr))
            last = None
        elif name in ('SHORT_BINUNICODE', 'BINUNICODE', 'BINUNICODE8', 'UNICODE'):
            last = arg
            recent.append(arg)
        elif name == 'MEMOIZE':
            memo[len(memo)] = last
        elif name in ('BINPUT', 'LONG_BINPUT', 'PUT'):
            memo[arg] = last
        elif name in ('BINGET', 'LONG_BINGET', 'GET'):
            last = memo.get(arg)
            if isinstance(last, str): recent.append(last)
        elif name == 'STACK_GLOBAL':
            found.add((recent[-2], recent[-1]) if len(recent) >= 2 else ('?', '?'))
            last = None
        else:
            last = None
    return found


def sha256_of(path):
    """sha256 of a file, read in 16 MB pieces."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''): h.update(chunk)
    return h.hexdigest()


def inspect(cli):
    """Scan, restricted load and summary of every given checkpoint; two checkpoints are also compared."""
    summary = {}
    for path in cli.checkpoints:
        print('==', path)

        # 1. Static scan of the pickle inside the archive.
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            pkl = [n for n in names if n.endswith('data.pkl')]
            assert len(pkl) == 1, pkl
            found = imports_of(z.read(pkl[0]))
            records = len(names)
        bad = sorted(found - ALLOWED)
        print('  archive records', records, '| imports in the pickle:', sorted(found))
        if bad:
            print('  NOT LOADED: imports outside the allow-list:', bad)
            continue

        # 2. Load with the restricted unpickler.
        torch.serialization.add_safe_globals([argparse.Namespace])
        ck = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        print('  top-level keys', list(ck))
        args = ck.get('args')
        args = vars(args) if isinstance(args, argparse.Namespace) else args
        keep = ('model', 'encoder_depth', 'enc_type', 'proj_coeff', 'repa_loss', 'projection_loss_type', 'batch_size',
                'learning_rate', 'seed', 'max_train_steps', 'resolution', 'vae', 'path_type', 'prediction', 'weighting',
                'cfg_prob', 'ema_decay', 'mixed_precision', 'num_classes', 'resume_step', 'exp_name')
        print('  steps', ck.get('steps'), '| args:', json.dumps({k: args.get(k) for k in keep if args and k in args}))

        # 3. What is inside the weights.
        out = dict(steps=ck.get('steps'), args={k: args.get(k) for k in keep if args and k in args})
        for part in ('model', 'ema'):
            sd = ck.get(part)
            if sd is None: continue
            n = sum(v.numel() for v in sd.values())
            proj = {k: tuple(v.shape) for k, v in sd.items() if 'projector' in k}
            blocks = sorted({int(k.split('.')[1]) for k in sd if k.startswith('blocks.')})
            print(f'  {part}: {len(sd)} tensors, {n / 1e6:.1f} M parameters, blocks {blocks[0]}..{blocks[-1]}, '
                  f'dtype {next(iter(sd.values())).dtype}, projector tensors {len(proj)}')
            for k, s in list(proj.items())[:8]: print('      ', k, s)
            out[part] = dict(tensors=len(sd), parameters=n, projector={k: list(s) for k, s in proj.items()},
                             keys=sorted(sd))

        # Distance between the raw and the EMA weights.
        if 'model' in ck and 'ema' in ck:
            a, b = ck['model'], ck['ema']
            same = sorted(set(a) & set(b))
            num = sum(float((a[k].float() - b[k].float()).pow(2).sum()) for k in same)
            den = sum(float(b[k].float().pow(2).sum()) for k in same)
            print(f'  raw vs EMA weights: keys only in model {len(set(a) - set(b))}, '
                  f'only in ema {len(set(b) - set(a))}, relative distance {(num / den) ** 0.5:.4f}')
            finite = all(bool(torch.isfinite(v.float()).all()) for v in b.values())
            print('  all EMA weights finite:', finite)
        summary[path] = out

    # Two checkpoints: tensor names and training arguments that differ.
    if len(summary) == 2:
        (pa, a), (pb, b) = summary.items()
        for part in ('model', 'ema'):
            if part in a and part in b:
                ka, kb = set(a[part]['keys']), set(b[part]['keys'])
                print(f'== {part}: keys only in the first {sorted(ka - kb)[:12]} '
                      f'| only in the second {sorted(kb - ka)[:12]}')
        diff = {k: (a['args'].get(k), b['args'].get(k)) for k in set(a['args']) | set(b['args'])
                if a['args'].get(k) != b['args'].get(k)}
        print('== training arguments that differ between the two:', diff)


def compare(a):
    """All training arguments of the pair, the stored extras, and whether both runs share one VAE (one latent space)."""
    paths = [a.baseline, a.repa]
    torch.serialization.add_safe_globals([argparse.Namespace])
    cks = [torch.load(p, map_location='cpu', weights_only=True, mmap=True) for p in paths]
    args = [vars(c['args']) if isinstance(c['args'], argparse.Namespace) else c['args'] for c in cks]

    # Top-level contents and the arguments that differ.
    for p, c in zip(paths, cks):
        print(p.split('/')[-2], 'top-level:',
              {k: (len(v) if hasattr(v, '__len__') else v) for k, v in c.items() if k != 'args'})
    print('ALL ARGS of the first:', json.dumps(args[0], default=str))
    diff = {k: (args[0].get(k), args[1].get(k)) for k in sorted(set(args[0]) | set(args[1]))
            if args[0].get(k) != args[1].get(k)}
    print('DIFFERENT:', json.dumps(diff, default=str))

    # Extras stored in both checkpoints.
    for part in ('vae', 'discriminator'):
        if all(part in c for c in cks):
            x, y = cks[0][part], cks[1][part]
            same = sorted(set(x) & set(y))
            num = sum(float((x[k].float() - y[k].float()).pow(2).sum()) for k in same)
            den = sum(float(x[k].float().pow(2).sum()) for k in same)
            print(part, 'tensors', len(x), len(y), '| common', len(same),
                  '| relative distance between the two checkpoints %.6g' % ((num / max(den, 1e-30)) ** 0.5),
                  '| max abs diff %.3g' % max(float((x[k].float() - y[k].float()).abs().max()) for k in same))

    # A few weights of both EMA models, and whether the baseline's unused projector ever moved.
    x, y = cks[0]['ema'], cks[1]['ema']
    for name in ('projectors.0.0.weight', 'projectors.0.4.weight', 'blocks.0.attn.qkv.weight',
                 'blocks.7.mlp.fc1.weight', 'blocks.27.mlp.fc1.weight', 'x_embedder.proj.weight'):
        print(name, 'std baseline %.4f REPA %.4f | relative distance %.3f'
              % (float(x[name].std()), float(y[name].std()), float((x[name] - y[name]).norm() / x[name].norm())))
    m = cks[0]['model']
    print('baseline projector raw vs EMA distance %.4g (0 would mean it never moved after initialisation)'
          % float((m['projectors.0.0.weight'] - x['projectors.0.0.weight']).norm() / x['projectors.0.0.weight'].norm()))


def slim(a):
    """Weights-only safetensors copy of one checkpoint, verified bit for bit."""
    torch.set_num_threads(2)

    # 1. The download is the published file.
    digest = sha256_of(a.src)
    assert digest == a.sha256, f'sha256 mismatch: {digest} != {a.sha256}'

    # 2. Scan, then restricted load.
    with zipfile.ZipFile(a.src) as z:
        pkl = [n for n in z.namelist() if n.endswith('data.pkl')]
        assert len(pkl) == 1, pkl
        bad = sorted(imports_of(z.read(pkl[0])) - ALLOWED)
    assert not bad, f'imports outside the allow-list: {bad}'
    torch.serialization.add_safe_globals([argparse.Namespace])
    ck = torch.load(a.src, map_location='cpu', weights_only=True, mmap=True)

    # 3. Write, read back, compare.
    os.makedirs(a.out, exist_ok=True)
    sizes = {}
    for part in ('ema', 'model'):
        sd = {k: v.contiguous() for k, v in ck[part].items()}
        dst = os.path.join(a.out, part + '.safetensors')
        save_file(sd, dst + '.tmp')
        back = load_file(dst + '.tmp')
        assert set(back) == set(sd), 'key sets differ'
        for k, v in sd.items():
            assert back[k].dtype == v.dtype and torch.equal(back[k], v), f'{part}.{k} differs after the round trip'
        os.replace(dst + '.tmp', dst)
        sizes[part] = os.path.getsize(dst)
        del back, sd

    # The VAE: stored once, compared on every other step.
    vae_note = None
    if 'vae' in ck:
        if a.keep_vae:
            save_file({k: v.contiguous() for k, v in ck['vae'].items()}, a.keep_vae)
            vae_note = 'written to ' + os.path.basename(a.keep_vae)
        elif a.vae_ref:
            ref = load_file(a.vae_ref)
            same = set(ref) == set(ck['vae']) and all(torch.equal(ref[k], ck['vae'][k]) for k in ref)
            assert same, 'the VAE in this checkpoint differs from the stored copy: keep the download and look'
            vae_note = 'identical to ' + os.path.basename(a.vae_ref)
        else:
            raise SystemExit('checkpoint holds a VAE: pass --keep-vae or --vae-ref')

    # Record of what was kept and where it came from.
    args = ck.get('args')
    args = vars(args) if isinstance(args, argparse.Namespace) else args
    meta = dict(source_url=a.url, source_sha256=digest, source_bytes=os.path.getsize(a.src), steps=int(ck['steps']),
                top_level_keys=list(ck), dropped=[k for k in ck if k not in ('ema', 'model', 'args', 'steps')],
                vae=vae_note, bytes=sizes, tensors=len(ck['ema']),
                parameters=sum(v.numel() for v in ck['ema'].values()), args=args)
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1, default=str)
    print(f"SLIM OK {a.out} steps {meta['steps']} ema {sizes['ema'] / 1e9:.2f} GB model {sizes['model'] / 1e9:.2f} GB "
          f"vae: {vae_note}", flush=True)


def main():
    """Command line: inspect, compare or slim."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)

    # inspect: scan and summary.
    p = sub.add_parser('inspect')
    p.add_argument('checkpoints', nargs='+')
    p.set_defaults(run=inspect)

    # compare: the baseline against the REPA run.
    p = sub.add_parser('compare')
    p.add_argument('baseline')
    p.add_argument('repa')
    p.set_defaults(run=compare)

    # slim: verified weights-only copy.
    p = sub.add_parser('slim')
    p.add_argument('src')
    p.add_argument('out')
    p.add_argument('--sha256', required=True)
    p.add_argument('--url', required=True)
    p.add_argument('--keep-vae')
    p.add_argument('--vae-ref')
    p.set_defaults(run=slim)

    a = ap.parse_args()
    a.run(a)


if __name__ == '__main__': main()
