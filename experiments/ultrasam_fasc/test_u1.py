"""CPU-only U1 regression checks; no data, pretrained weights or CUDA needed."""
import _bootstrap  # noqa: F401
import unittest
from unittest.mock import patch
import sys
import types
import torch
from torch import nn
from models import UltraFascU1, groups, set_stage
from evaluation import development_candidate


class TinyEncoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.patch_embed = nn.Linear(1, 1)
        self.pos_embed = nn.Parameter(torch.zeros(1))
        self.layers = nn.ModuleList(nn.Linear(1, 1) for _ in range(12))

    def forward(self, x):
        # Shape fixture only; these are not simulated pretrained features.
        return tuple(torch.zeros(x.shape[0], 768, 32, 48) for _ in range(4))


def fixture_model():
    package = types.ModuleType('mmpretrain.models')
    package.ViTSAM = TinyEncoder
    parent = types.ModuleType('mmpretrain')
    parent.models = package
    with patch.dict(sys.modules, {'mmpretrain':parent, 'mmpretrain.models':package}):
        return UltraFascU1()


def paired_rows():
    baseline = [dict(image_id=str(i), component_id=str(i//3), apo_sha256='shared',
                     gt_ok=i>=17, pred_ok=True, angle_error=1.2, detection=.4,
                     extra=2., no_segments=0, pa_error=2.3, fl_error=5.2, dice=.27)
                for i in range(418)]
    candidate = [dict(r, pa_error=2.1, fl_error=5., angle_error=1.1, detection=.45)
                 for r in baseline]
    return baseline,candidate


class U1Tests(unittest.TestCase):
    def test_full_resolution_decoder(self):
        model=fixture_model().eval()
        torch.set_num_threads(4)
        with torch.inference_mode():
            logits=model(torch.rand(1,1,512,768))
        self.assertEqual(tuple(logits.shape),(1,1,512,768))
        self.assertTrue(torch.isfinite(logits).all())

    def test_frozen_layers_and_optimizer_coverage(self):
        model=fixture_model()
        set_stage(model,'U1',1)
        self.assertTrue(all(not p.requires_grad for p in model.encoder.parameters()))
        set_stage(model,'U1',4)
        for i,layer in enumerate(model.encoder.layers):
            self.assertTrue(all(p.requires_grad == (i>=4) for p in layer.parameters()))
        self.assertFalse(model.encoder.pos_embed.requires_grad)
        self.assertTrue(all(not p.requires_grad for p in model.encoder.patch_embed.parameters()))
        optimizer_groups=groups(model,'U1')
        params=[p for g in optimizer_groups for p in g['params']]
        self.assertEqual(len(params),len({id(p) for p in params}))
        self.assertEqual({id(p) for p in params},{id(p) for p in model.parameters() if p.requires_grad})
        self.assertEqual({(g['section'],g['peak']) for g in optimizer_groups},
                         {('middle',5e-6),('late',1e-5),('decoder',2e-4)})
        z=model.encoder.patch_embed(torch.ones(1,1))+model.encoder.pos_embed
        for layer in model.encoder.layers: z=layer(z)
        z.sum().backward()
        self.assertTrue(all(p.grad is None for layer in model.encoder.layers[:4] for p in layer.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for layer in model.encoder.layers[4:] for p in layer.parameters()))

    def test_gt_failures_do_not_automatically_reject_candidate(self):
        result=development_candidate(*paired_rows())
        self.assertTrue(result['eligible'])
        self.assertEqual(result['gt_failures'],17)
        self.assertEqual(result['structure_count'],401)

    def test_missing_angles_and_failures_cannot_improve_selection(self):
        b,c=paired_rows()
        c[20].update(angle_error=None, pred_ok=False)
        self.assertFalse(development_candidate(b,c)['eligible'])

    def test_mismatched_apo_is_rejected(self):
        b,c=paired_rows();c[0]['apo_sha256']='different'
        with self.assertRaises(ValueError): development_candidate(b,c)


if __name__ == '__main__':
    unittest.main()
