import unittest
from types import SimpleNamespace
import numpy as np
import torch
import train
from foreground_sampling import resample_foreground


class ProtocolTest(unittest.TestCase):
    def test_foreground_sampling_and_empty(self):
        points=torch.zeros((3,8,2))
        masks=torch.zeros((3,1,8,8)); masks[0,0,4,4]=1; masks[1,0,:,:]=1
        result=resample_foreground(points,masks,torch.tensor([True,False,True]))
        self.assertTrue(torch.equal(result[1:],points[1:]))
        expected=torch.tensor([4.5/8,4.5/8])
        changed=result[0][result[0].ne(0).any(1)]
        self.assertEqual(len(changed),4)
        self.assertGreaterEqual(int(torch.isclose(changed,expected).all(1).sum()),2)
        self.assertTrue(bool(((changed*8-0.5-4).abs()<=2).all()))
    def test_empty_and_two_class_masks(self):
        empty = np.zeros((5, 7), dtype=np.uint8)
        masks, labels = train.masks_and_labels(empty)
        self.assertEqual(labels.tolist(), [0])
        self.assertEqual(int(masks.sum()), 35)
        empty[2, 3] = 1
        masks, labels = train.masks_and_labels(empty)
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual(int(masks[1].sum()), 1)

    def test_box_keeps_downsampled_thin_line(self):
        mask = np.zeros((1024, 1536), dtype=np.uint8)
        mask[400, :] = 255
        self.assertTrue(train.target(mask, (512, 768)).any())
        self.assertTrue(train.canonical_target(mask).any())

    def test_semantic_score_and_dice(self):
        output = SimpleNamespace(class_queries_logits=torch.tensor([[[0., 5., -5.]]]),
                                 masks_queries_logits=torch.full((1, 1, 2, 2), 5.))
        scores = train.semantic_scores(output, (4, 4))
        self.assertEqual(tuple(scores.shape), (1, 2, 4, 4))
        self.assertTrue(bool((scores.argmax(1) == 1).all()))
        self.assertEqual(train.dice(torch.ones((4, 4), dtype=torch.bool), torch.ones((4, 4), dtype=torch.bool)), 1)


if __name__ == '__main__':
    unittest.main()
