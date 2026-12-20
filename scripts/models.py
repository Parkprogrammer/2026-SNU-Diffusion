"""The three networks of the study, written from the tensor names of the public weights.

SiT-XL/2 and the SD-VAE (f8d4). The layer layout follows the public REPA / REPA-E `models/sit.py`: adaLN-Zero blocks,
a fixed sin-cos position embedding and a projector MLP after block `encoder_depth`. `norm='rms'` swaps the
parameter-free LayerNorm for a parameter-free RMSNorm, to test the `use_rmsnorm` flag in the baseline's argument list.

DINOv2 ViT-B/14 teacher. Patch features are computed the way the REPA / REPA-E trainer computes its alignment targets
(REPA-E `train_repae.py::preprocess_raw_image`, `utils.py::load_encoders`): image 256 px, / 255, ImageNet mean / std,
bicubic resize to 224 px, position embedding resampled from 37 x 37 to 16 x 16 (bicubic, antialias). The output is the
normalised patch tokens (16 x 16 = 256 tokens of 768), one per SiT token. Weights: `facebook/dinov2-base`, local folder.

FID Inception network and Frechet distance. The weights (`pt_inception-2015-12-05-6726825d.pth`) are the PyTorch port
of the TensorFlow Inception graph that the standard FID uses. Layout as in torchvision's Inception3 with the three FID
changes of pytorch-fid: average pooling without the padded border in the A / C / E blocks, max pooling in the pool
branch of the last block (Mixed_7c), batch-norm epsilon 1e-3. Input: images in [0, 1], resized to 299 px (bilinear),
scaled to [-1, 1]. Outputs: the 2048 pool features (FID) and the 1008 class logits (Inception score).

Only `transformers` (for DINOv2) is needed besides torch: no timm, diffusers or torchvision.
"""
import argparse
import math
import os

# The teacher is read from a local folder, never from the network.
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ImageNet mean and standard deviation of the teacher's preprocessing.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_checkpoint(path):
    """Restricted load (weights_only) of a checkpoint that checkpoint.py has already scanned."""
    torch.serialization.add_safe_globals([argparse.Namespace])
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def load_weights(path, part='ema'):
    """State dict of one SiT: PATH is a slimmed folder (ema.safetensors / model.safetensors) or an original .pt."""
    if os.path.isdir(path):
        from safetensors.torch import load_file
        return load_file(os.path.join(path, part + '.safetensors'))
    return load_checkpoint(path)[part]


def load_vae(path):
    """SD-VAE state dict: the stored safetensors copy, or the 'vae' entry of an original REPA checkpoint."""
    if path.endswith('.safetensors'):
        from safetensors.torch import load_file
        return load_file(path)
    return load_checkpoint(path)['vae']


class Attention(nn.Module):
    """Multi-head self-attention with one joint query / key / value projection."""
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    """Two linear layers with a tanh-approximated GELU."""
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate='tanh'))


class Block(nn.Module):
    """Transformer block whose two normalisations are modulated by the time and class embedding (adaLN-Zero)."""
    def __init__(self, dim, heads, norm):
        super().__init__()
        self.attn = Attention(dim, heads)
        self.mlp = Mlp(dim, dim * 4)
        self.norm = norm
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c):
        s1, g1, a1, s2, g2, a2 = self.adaLN_modulation(c).unsqueeze(1).chunk(6, dim=-1)
        x = x + a1 * self.attn(self.norm(x) * (1 + g1) + s1)
        return x + a2 * self.mlp(self.norm(x) * (1 + g2) + s2)


class FinalLayer(nn.Module):
    """Modulated normalisation and the linear map from a token to its 2 x 2 x 4 latent patch."""
    def __init__(self, dim, out, norm):
        super().__init__()
        self.linear = nn.Linear(dim, out)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.norm = norm

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).unsqueeze(1).chunk(2, dim=-1)
        return self.linear(self.norm(x) * (1 + scale) + shift)


class SiT(nn.Module):
    """Inputs: normalised latents (N, 4, 32, 32), time t in [0, 1] (1 = pure noise), labels 0..999 (1000 = none)."""
    def __init__(self, dim=1152, depth=28, heads=16, patch=2, channels=4, tokens=256, classes=1000, proj_dim=2048,
                 z_dim=768, encoder_depth=8, norm='layer'):
        super().__init__()

        # Parameter-free normalisation: LayerNorm in the standard model, RMSNorm only for the architecture test.
        layer = lambda x: F.layer_norm(x, (dim,), eps=1e-6)
        rms = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        fn = dict(layer=layer, rms=rms)[norm]
        self.patch, self.channels, self.encoder_depth = patch, channels, encoder_depth

        # Embedders, named as in the public checkpoints so that the state dict loads strictly.
        self.x_embedder = nn.Module()
        self.x_embedder.proj = nn.Conv2d(channels, dim, patch, patch)
        self.t_embedder = nn.Module()
        self.t_embedder.mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.y_embedder = nn.Module()
        self.y_embedder.embedding_table = nn.Embedding(classes + 1, dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, tokens, dim), requires_grad=False)

        # The 28 blocks, the REPA projector (read after block `encoder_depth`) and the output layer.
        self.blocks = nn.ModuleList([Block(dim, heads, fn) for _ in range(depth)])
        self.projectors = nn.ModuleList([nn.Sequential(nn.Linear(dim, proj_dim), nn.SiLU(),
                                                       nn.Linear(proj_dim, proj_dim), nn.SiLU(),
                                                       nn.Linear(proj_dim, z_dim))])
        self.final_layer = FinalLayer(dim, patch * patch * channels, fn)
        self.bn = nn.BatchNorm2d(channels, eps=1e-4, affine=False)

    def condition(self, t, y):
        """Sum of the sinusoidal time embedding and the class embedding."""
        half = 128
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        a = t[:, None].float() * freqs[None]
        return self.t_embedder.mlp(torch.cat([torch.cos(a), torch.sin(a)], dim=-1)) + self.y_embedder.embedding_table(y)

    def forward(self, x, t, y, return_hidden=False, edit=None):
        """Velocity prediction; with return_hidden also the token states after every block (28 x (N, 256, 1152)).

        edit: {block number (1 .. 28): function(state) -> state}, applied to that block's output before the next
        block reads it (intervene.py)."""
        h = self.x_embedder.proj(x).flatten(2).transpose(1, 2) + self.pos_embed
        c = self.condition(t, y)
        hidden = []

        # The blocks; an edit replaces a block's output for everything that follows.
        for i, block in enumerate(self.blocks):
            h = block(h, c)
            if edit is not None and i + 1 in edit: h = edit[i + 1](h)
            if return_hidden: hidden.append(h)

        # Tokens back to the latent grid.
        o = self.final_layer(h, c)
        n, p, ch = o.shape[0], self.patch, self.channels
        g = int(o.shape[1] ** 0.5)
        v = torch.einsum('nhwpqc->nchpwq', o.reshape(n, g, g, p, p, ch)).reshape(n, ch, g * p, g * p)
        return (v, hidden) if return_hidden else v


def build(state, norm='layer'):
    """SiT-XL/2 with the given weights; strict loading, so any missing or extra tensor is an error."""
    m = SiT(norm=norm)
    m.load_state_dict(state, strict=True)
    return m.eval()


def _vae_ops(sd):
    """The building blocks of the LDM-style autoencoder, reading weights straight from the state dict."""
    conv = lambda x, k, pad, stride=1: F.conv2d(x, sd[k + '.weight'].float(), sd[k + '.bias'].float(), padding=pad,
                                                stride=stride)
    gn = lambda x, k: F.group_norm(x, 32, sd[k + '.weight'].float(), sd[k + '.bias'].float(), eps=1e-6)

    def res(x, k):
        h = conv(F.silu(gn(x, k + '.norm1')), k + '.conv1', 1)
        h = conv(F.silu(gn(h, k + '.norm2')), k + '.conv2', 1)
        return (conv(x, k + '.nin_shortcut', 0) if k + '.nin_shortcut.weight' in sd else x) + h

    def attn(x, k):
        n, c, hh, ww = x.shape
        h = gn(x, k + '.norm')
        q, kk, v = (conv(h, k + '.' + s, 0).reshape(n, 1, c, hh * ww).transpose(2, 3) for s in 'qkv')
        return x + conv(F.scaled_dot_product_attention(q, kk, v).transpose(2, 3).reshape(n, c, hh, ww),
                        k + '.proj_out', 0)

    return conv, gn, res, attn


def vae_decode(sd, z):
    """Decoder (ch 128, multipliers 1-2-4-4, 3 blocks per level); z is the UNnormalised latent, output in [-1, 1]."""
    conv, gn, res, attn = _vae_ops(sd)
    h = conv(conv(z, 'post_quant_conv', 0), 'decoder.conv_in', 1)
    h = res(attn(res(h, 'decoder.mid.block_1'), 'decoder.mid.attn_1'), 'decoder.mid.block_2')

    # Four resolution levels, nearest-neighbour upsampling between them.
    for level in (3, 2, 1, 0):
        for b in range(3): h = res(h, f'decoder.up.{level}.block.{b}')
        if level: h = conv(F.interpolate(h, scale_factor=2.0, mode='nearest'), f'decoder.up.{level}.upsample.conv', 1)
    return conv(F.silu(gn(h, 'decoder.norm_out')), 'decoder.conv_out', 1)


def vae_encode(sd, x):
    """Encoder (2 blocks per level); x in [-1, 1]; returns the posterior mean and log-variance, UNnormalised."""
    conv, gn, res, attn = _vae_ops(sd)
    h = conv(x, 'encoder.conv_in', 1)

    # Four resolution levels, stride-2 convolution with right / bottom padding between them.
    for level in range(4):
        for b in range(2): h = res(h, f'encoder.down.{level}.block.{b}')
        if level < 3: h = conv(F.pad(h, (0, 1, 0, 1)), f'encoder.down.{level}.downsample.conv', 0, stride=2)
    h = res(attn(res(h, 'encoder.mid.block_1'), 'encoder.mid.attn_1'), 'encoder.mid.block_2')
    return conv(conv(F.silu(gn(h, 'encoder.norm_out')), 'encoder.conv_out', 1), 'quant_conv', 0).chunk(2, dim=1)


def load_teacher(folder, grid=16):
    """DINOv2-B from a local folder, with its position embedding resampled to the 16 x 16 token grid."""
    from transformers import Dinov2Model
    m = Dinov2Model.from_pretrained(folder, local_files_only=True).eval()

    # The position embedding at the token grid used in training, so the model adds it as is (no second
    # interpolation inside the model).
    pe = m.embeddings.position_embeddings.data
    old = int((pe.shape[1] - 1) ** 0.5)
    g = F.interpolate(pe[:, 1:].reshape(1, old, old, -1).permute(0, 3, 1, 2), size=(grid, grid), mode='bicubic',
                      antialias=True)
    m.embeddings.position_embeddings = torch.nn.Parameter(
        torch.cat([pe[:, :1], g.permute(0, 2, 3, 1).reshape(1, grid * grid, -1)], dim=1), requires_grad=False)
    return m


@torch.inference_mode()
def patch_tokens(model, images_uint8):
    """Images (N, 3, 256, 256) uint8 -> (N, 256, 768) normalised patch tokens of the teacher."""
    dev = images_uint8.device
    x = F.interpolate((images_uint8.float() / 255. - MEAN.to(dev)) / STD.to(dev), 224, mode='bicubic')
    return model(pixel_values=x).last_hidden_state[:, 1:]


def load_inception(path, device='cpu'):
    """Restricted load of the FID Inception weights; the file was scanned first (only tensor storages inside)."""
    return {k: v.to(device) for k, v in torch.load(path, map_location='cpu', weights_only=True).items()
            if not k.endswith('num_batches_tracked')}


def _unit(sd, x, k, stride=1, pad=None):
    """Convolution (no bias) + batch norm + ReLU; the padding keeps the size unless given."""
    w = sd[k + '.conv.weight']
    pad = ((w.shape[2] - 1) // 2, (w.shape[3] - 1) // 2) if pad is None else pad
    x = F.conv2d(x, w, None, stride, pad)
    return F.relu(F.batch_norm(x, sd[k + '.bn.running_mean'], sd[k + '.bn.running_var'], sd[k + '.bn.weight'],
                               sd[k + '.bn.bias'], False, 0.0, 1e-3))


def _chain(sd, x, k, names):
    """Several units of one branch, one after the other."""
    for n in names: x = _unit(sd, x, f'{k}.{n}')
    return x


def _avg(x):
    """3 x 3 average pooling that does not count the padded border (the FID variant)."""
    return F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)


def _block_a(sd, x, k):
    """Inception block A (Mixed_5b - 5d)."""
    return torch.cat([_unit(sd, x, k + '.branch1x1'),
                      _chain(sd, x, k, ['branch5x5_1', 'branch5x5_2']),
                      _chain(sd, x, k, ['branch3x3dbl_1', 'branch3x3dbl_2', 'branch3x3dbl_3']),
                      _unit(sd, _avg(x), k + '.branch_pool')], 1)


def _block_b(sd, x, k):
    """Inception block B, the first reduction (Mixed_6a)."""
    return torch.cat([_unit(sd, x, k + '.branch3x3', 2, 0),
                      _unit(sd, _chain(sd, x, k, ['branch3x3dbl_1', 'branch3x3dbl_2']), k + '.branch3x3dbl_3', 2, 0),
                      F.max_pool2d(x, 3, 2)], 1)


def _block_c(sd, x, k):
    """Inception block C (Mixed_6b - 6e)."""
    return torch.cat([_unit(sd, x, k + '.branch1x1'),
                      _chain(sd, x, k, ['branch7x7_1', 'branch7x7_2', 'branch7x7_3']),
                      _chain(sd, x, k, [f'branch7x7dbl_{i}' for i in range(1, 6)]),
                      _unit(sd, _avg(x), k + '.branch_pool')], 1)


def _block_d(sd, x, k):
    """Inception block D, the second reduction (Mixed_7a)."""
    return torch.cat([_unit(sd, _unit(sd, x, k + '.branch3x3_1'), k + '.branch3x3_2', 2, 0),
                      _unit(sd, _chain(sd, x, k, ['branch7x7x3_1', 'branch7x7x3_2', 'branch7x7x3_3']),
                            k + '.branch7x7x3_4', 2, 0),
                      F.max_pool2d(x, 3, 2)], 1)


def _block_e(sd, x, k, pool):
    """Inception block E (Mixed_7b, 7c); POOL is the pooling of the pool branch."""
    a = _unit(sd, x, k + '.branch3x3_1')
    b = _chain(sd, x, k, ['branch3x3dbl_1', 'branch3x3dbl_2'])
    return torch.cat([_unit(sd, x, k + '.branch1x1'),
                      _unit(sd, a, k + '.branch3x3_2a'),
                      _unit(sd, a, k + '.branch3x3_2b'),
                      _unit(sd, b, k + '.branch3x3dbl_3a'),
                      _unit(sd, b, k + '.branch3x3dbl_3b'),
                      _unit(sd, pool(x), k + '.branch_pool')], 1)


@torch.inference_mode()
def inception(sd, images_uint8):
    """(N, 3, H, W) uint8 -> pool features (N, 2048), logits (N, 1008)."""
    x = F.interpolate(images_uint8.float() / 255., size=(299, 299), mode='bilinear', align_corners=False) * 2 - 1

    # Stem.
    x = _unit(sd, _unit(sd, _unit(sd, x, 'Conv2d_1a_3x3', 2, 0), 'Conv2d_2a_3x3', 1, 0), 'Conv2d_2b_3x3')
    x = F.max_pool2d(x, 3, 2)
    x = _unit(sd, _unit(sd, x, 'Conv2d_3b_1x1'), 'Conv2d_4a_3x3', 1, 0)
    x = F.max_pool2d(x, 3, 2)

    # Inception blocks; the last one pools with a maximum, as the TensorFlow FID graph does.
    for k in ('Mixed_5b', 'Mixed_5c', 'Mixed_5d'): x = _block_a(sd, x, k)
    x = _block_b(sd, x, 'Mixed_6a')
    for k in ('Mixed_6b', 'Mixed_6c', 'Mixed_6d', 'Mixed_6e'): x = _block_c(sd, x, k)
    x = _block_e(sd, _block_e(sd, _block_d(sd, x, 'Mixed_7a'), 'Mixed_7b', _avg), 'Mixed_7c',
                 lambda v: F.max_pool2d(v, 3, 1, 1))

    # Pool features and class logits.
    pool = x.mean((2, 3))
    return pool, pool @ sd['fc.weight'].T + sd['fc.bias']


def statistics(feats):
    """Mean and covariance of pool features (float64 numpy)."""
    f = np.asarray(feats, dtype=np.float64)
    return f.mean(0), np.cov(f, rowvar=False)


def frechet(mu1, s1, mu2, s2):
    """Squared Frechet distance between two Gaussians."""
    from scipy import linalg
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)

    # A singular product gets a small ridge, as in pytorch-fid.
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    covmean = covmean.real if np.iscomplexobj(covmean) else covmean
    d = mu1 - mu2
    return float(d.dot(d) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def inception_score(logits, splits=10):
    """Exp of the mean KL between p(y | x) and p(y); mean and spread over SPLITS consecutive parts."""
    p = torch.softmax(torch.as_tensor(logits).double(), dim=1)
    out = []
    for part in p.chunk(splits):
        q = part.mean(0, keepdim=True)
        out.append(float(torch.exp((part * (part.clamp(min=1e-30).log() - q.clamp(min=1e-30).log())).sum(1).mean())))
    return float(np.mean(out)), float(np.std(out))
