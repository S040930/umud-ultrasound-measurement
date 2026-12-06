"""Prompt-free FASC models. Constructors never download weights."""
import torch
from torch import nn
from torch.nn import functional as F


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False),
                         nn.GroupNorm(8, b), nn.GELU())


class UltraFasc(nn.Module):
    def __init__(self):
        super().__init__()
        from mmpretrain.models import ViTSAM
        self.encoder = ViTSAM(arch='base', img_size=1024, patch_size=16,
                              out_channels=0, out_indices=(2, 5, 8, 11),
                              use_abs_pos=True, use_rel_pos=True, window_size=14,
                              out_type='featmap')
        self.projections = nn.ModuleList([nn.Sequential(nn.Conv2d(768, 64, 1),
                                         nn.GroupNorm(8, 64), nn.GELU()) for _ in range(4)])
        self.fuse = block(256, 128)
        self.shallow2 = block(1, 32, 2)
        self.shallow4 = block(32, 64, 2)
        self.decode4, self.decode2, self.decode1 = block(192, 64), block(96, 32), block(32, 16)
        self.head = nn.Conv2d(16, 1, 1)
        self.register_buffer('mean', torch.tensor([123.675,116.28,103.53])[None,:,None,None])
        self.register_buffer('std', torch.tensor([58.395,57.12,57.375])[None,:,None,None])

    def forward(self, x):
        features = self.encoder((x.expand(-1,3,-1,-1)*255-self.mean)/self.std)
        assert len(features) == 4 and all(f.shape[1:] == (768,32,48) for f in features)
        z = self.fuse(torch.cat([p(f) for p,f in zip(self.projections,features)],1))
        s2 = self.shallow2(x); s4 = self.shallow4(s2)
        up = lambda t, size: F.interpolate(t, size=size, mode='bilinear', align_corners=False)
        z = self.decode4(torch.cat([up(z,s4.shape[-2:]),s4],1))
        z = self.decode2(torch.cat([up(z,s2.shape[-2:]),s2],1))
        return self.head(self.decode1(up(z,x.shape[-2:])))


class ResidualBlock(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.body = nn.Sequential(block(a, b, stride),
                                  nn.Conv2d(b, b, 3, padding=1, bias=False),
                                  nn.GroupNorm(8, b))
        self.skip = nn.Conv2d(a, b, 1, stride, bias=False) if a != b or stride != 1 else nn.Identity()

    def forward(self, x):
        return F.gelu(self.body(x) + self.skip(x))


class UltraFascU1(nn.Module):
    """Task-adapted decoder; U0 remains available for historical checkpoints."""
    def __init__(self):
        super().__init__()
        from mmpretrain.models import ViTSAM
        self.encoder = ViTSAM(arch='base', img_size=1024, patch_size=16,
                              out_channels=0, out_indices=(2, 5, 8, 11),
                              use_abs_pos=True, use_rel_pos=True, window_size=14,
                              out_type='featmap')
        self.projections = nn.ModuleList([nn.Sequential(nn.Conv2d(768, 128, 1),
                                         nn.GroupNorm(8, 128), nn.GELU()) for _ in range(4)])
        self.fuse = ResidualBlock(512, 256)
        self.shallow2 = ResidualBlock(1, 32, 2)
        self.shallow4 = ResidualBlock(32, 64, 2)
        self.shallow8 = ResidualBlock(64, 128, 2)
        self.decode8 = ResidualBlock(256 + 128, 128)
        self.decode4 = ResidualBlock(128 + 64, 64)
        self.decode2 = ResidualBlock(64 + 32, 32)
        self.decode1 = ResidualBlock(32, 16)
        self.head = nn.Conv2d(16, 1, 1)
        self.register_buffer('mean', torch.tensor([123.675,116.28,103.53])[None,:,None,None])
        self.register_buffer('std', torch.tensor([58.395,57.12,57.375])[None,:,None,None])

    def forward(self, x):
        features = self.encoder((x.expand(-1,3,-1,-1)*255-self.mean)/self.std)
        if len(features) != 4 or any(f.shape[1:] != (768, 32, 48) for f in features):
            raise ValueError('U1 requires four stride-16 features for 512x768 input')
        z = self.fuse(torch.cat([p(f) for p, f in zip(self.projections, features)], 1))
        s2 = self.shallow2(x); s4 = self.shallow4(s2); s8 = self.shallow8(s4)
        for decoder, skip in ((self.decode8, s8), (self.decode4, s4), (self.decode2, s2)):
            z = F.interpolate(z, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            z = decoder(torch.cat([z, skip], 1))
        z = F.interpolate(z, size=x.shape[-2:], mode='bilinear', align_corners=False)
        return self.head(self.decode1(z))


def build(arm):
    if arm == 'U0': return UltraFasc()
    if arm == 'U1': return UltraFascU1()
    import segmentation_models_pytorch as smp
    return smp.Unet('efficientnet-b3', encoder_weights=None, in_channels=1, classes=1)


def initialize(model, arm, path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if arm == 'B0':
        # Local SMP encoder state only; no network-backed initialization.
        state = state.get('state_dict', state)
        state = {k:v for k,v in state.items() if not k.startswith(('_fc.', 'classifier.'))}
        if '_conv_stem.weight' in state and state['_conv_stem.weight'].shape[1] == 3:
            state['_conv_stem.weight'] = state['_conv_stem.weight'].sum(1, keepdim=True)
        model.encoder.load_state_dict(state, strict=True)
        return {'loaded':sorted(state), 'discarded':[], 'pretraining_overlap':'not excluded'}
    state = state.get('state_dict', state)
    allowed = ('prompt_encoder.', 'bbox_head.', 'decoder.', 'backbone.channel_reduction.')
    unknown = [k for k in state if not k.startswith(('backbone.',)+allowed)]
    if unknown: raise ValueError(f'Unexpected checkpoint keys: {unknown[:10]}')
    enc = {k[len('backbone.'):]:v for k,v in state.items()
           if k.startswith('backbone.') and not k.startswith('backbone.channel_reduction.')}
    model.encoder.load_state_dict(enc, strict=True)
    return {'loaded':sorted(enc), 'discarded':[k for k in state if not k.startswith('backbone.')
            or k.startswith('backbone.channel_reduction.')], 'pretraining_overlap':'not excluded'}


def set_stage(model, arm, epoch):
    model.train()
    for p in model.encoder.parameters(): p.requires_grad_(False)
    if epoch <= 3:
        model.encoder.eval()
    elif arm == 'B0':
        for p in model.encoder.parameters(): p.requires_grad_(True)
    else:
        for layer in model.encoder.layers[4 if arm == 'U1' else 8:]:
            for p in layer.parameters(): p.requires_grad_(True)


def groups(model, arm):
    if arm == 'U1':
        result = []
        for section, prefix, peak in [('middle', tuple(f'encoder.layers.{i}.' for i in range(4,8)), 5e-6),
                                      ('late', tuple(f'encoder.layers.{i}.' for i in range(8,12)), 1e-5),
                                      ('decoder', None, 2e-4)]:
            selected = [(n,p) for n,p in model.named_parameters()
                        if (n.startswith(prefix) if prefix else not n.startswith('encoder.'))]
            for decay in (True, False):
                params = [p for n,p in selected if (p.ndim > 1 and not n.endswith('bias')) == decay]
                if params:
                    result.append(dict(params=params, weight_decay=1e-4 if decay else 0.,
                                       lr=0., peak=peak, encoder=section != 'decoder', section=section))
        return result
    result = []
    enc_ids = {id(p) for p in model.encoder.parameters()}
    for enc in (True,False):
        for decay in (True,False):
            params = [p for n,p in model.named_parameters() if (id(p) in enc_ids)==enc
                      and (p.ndim>1 and not n.endswith('bias'))==decay]
            if params: result.append(dict(params=params, weight_decay=1e-4 if decay else 0.,
                                    lr=0., peak=(1e-4 if arm=='B0' else 1e-5) if enc else 3e-4,
                                    encoder=enc))
    return result
