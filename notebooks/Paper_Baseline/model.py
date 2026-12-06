"""Paper-shaped baseline. See README for unspecified architecture choices."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.ops import deform_conv2d


class Conv(nn.Sequential):
    def __init__(self, a, b, k=3):
        super().__init__(nn.Conv2d(a, b, k, padding=k // 2, bias=False),
                         nn.GroupNorm(8, b), nn.GELU())


class MRB(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        c = b // 2
        self.paths = nn.ModuleList([nn.Sequential(Conv(a, c, k), Conv(c, c, 1)) for k in (3, 5)])
        self.pool = nn.Sequential(nn.MaxPool2d(3, 1, 1), Conv(a, c, 1))
        self.fuse = Conv(3 * c, b, 1)
        self.res = nn.Conv2d(a, b, 1)

    def forward(self, x):
        return self.fuse(torch.cat([p(x) for p in self.paths] + [self.pool(x)], 1)) + self.res(x)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = Conv(c, c)
        self.res = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return self.conv(x) + self.res(x)


class DeformDW(nn.Module):
    def __init__(self, c, dilation):
        super().__init__()
        self.dilation = dilation
        self.offset = nn.Conv2d(c, 18, 3, padding=1)
        self.weight = nn.Parameter(torch.empty(c, 1, 3, 3))
        nn.init.kaiming_uniform_(self.weight, a=5 ** .5)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, x):
        return deform_conv2d(x, self.offset(x), self.weight,
                             padding=self.dilation, dilation=self.dilation)


class DLKA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn = nn.Sequential(DeformDW(c, 1), DeformDW(c, 2), nn.Conv2d(c, c, 1))

    def forward(self, x):
        return x * self.attn(x)


class Decoder(nn.Module):
    def __init__(self, incoming, skip, outgoing):
        super().__init__()
        self.attn = DLKA(incoming + skip)
        self.conv = Conv(incoming + skip, outgoing)

    def forward(self, x, skip):
        x = nn.functional.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(self.attn(torch.cat((x, skip), 1)))


class HybridFasc(nn.Module):
    """512px input; 3-stage MRB, 16x16 feature patches, 12-layer Transformer."""
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([
            nn.Sequential(*([MRB(a, b)] + [MRB(b, b) for _ in range(n - 1)]))
            for a, b, n in [(3, 64, 1), (64, 256, 2), (256, 512, 3)]])
        self.skip_input = Conv(3, 64, 1)
        self.paths = nn.ModuleList([
            nn.Sequential(*[ResBlock(c) for _ in range(n)])
            for c, n in [(64, 3), (64, 2), (256, 1)]])
        self.patch = nn.Conv2d(512, 512, 16, stride=16)
        self.pos = nn.Parameter(torch.zeros(1, 16, 512))
        nn.init.trunc_normal_(self.pos, std=.02)
        self.transformer = nn.ModuleList([
            nn.TransformerEncoderLayer(512, 8, 2048, .1, activation='gelu',
                                       batch_first=True, norm_first=True)
            for _ in range(12)])
        self.norm = nn.LayerNorm(512)
        self.unpatch = nn.Linear(512, 512 * 16 * 16)
        self.dec = nn.ModuleList([Decoder(512, 256, 256), Decoder(256, 64, 64), Decoder(64, 64, 64)])
        self.head = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        if x.shape[-2:] != (512, 512):
            raise ValueError('This baseline expects 512×512 input')
        x = x.repeat(1, 3, 1, 1)
        skips = [self.skip_input(x)]
        for i, encoder in enumerate(self.enc):
            x = nn.functional.max_pool2d(x, 2)
            x = checkpoint(encoder, x, use_reentrant=False) if self.training else encoder(x)
            if i < 2:
                skips.append(x)
        tokens = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for layer in self.transformer:
            tokens = checkpoint(layer, tokens, use_reentrant=False) if self.training else layer(tokens)
        x = self.unpatch(self.norm(tokens)).reshape(-1, 4, 4, 512, 16, 16)
        x = x.permute(0, 3, 1, 4, 2, 5).reshape(-1, 512, 64, 64)
        for decoder, path, skip in zip(self.dec, reversed(self.paths), reversed(skips)):
            skip = checkpoint(path, skip, use_reentrant=False) if self.training else path(skip)
            x = checkpoint(decoder, x, skip, use_reentrant=False) if self.training else decoder(x, skip)
        return self.head(x)


def fasc_normalize(x):
    return (x - .5) / .5


CONFIG = dict(seed=42, max_epochs=100, batch_size=2, accumulation=2, lr=3e-4,
              min_lr=1e-6, weight_decay=.01, warmup=5, patience=20, min_delta=.001)
CACHE_ID = 'v2_512_box_nonzero_cedf12eaf39860cfb8670f20b5b383c2d4422b0a34b90584984806bb8d8392b5'
