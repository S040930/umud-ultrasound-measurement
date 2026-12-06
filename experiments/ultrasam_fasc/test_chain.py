"""CPU checks for diagnostic trace parity and actual intersection recomputation."""
import _bootstrap  # noqa: F401
import unittest
from unittest.mock import patch
import numpy as np
from audit_chain import G, trace


def curves():
    def band(y):
        return dict(lo=0.,hi=46.,fit={k:np.array([0.,0.,v])
                    for k,v in [('c',y),('top',y-.5),('bot',y+.5)]})
    return band(10.),band(20.)


class ChainTests(unittest.TestCase):
    def test_rejection_partition(self):
        p=np.zeros((512,512),np.float32)
        p[100,20:200]=1;p[200,10:20]=1;p[300:360,300:360]=1;p[400,400:403]=1
        r=trace(p,None)['counts']
        self.assertEqual([r[k] for k in ['components','small','short','nonlinear','raw_segments']],
                         [4,1,1,1,1])
        self.assertEqual(r['raw_segments'],len(G.fascicle_segments(p,.09,.09)))

    def test_trace_matches_real_measure(self):
        p=np.zeros((512,512),np.float32)
        x=np.arange(100,300);y=(200-.3*(x-100)).astype(int);p[y,x]=1
        bands=curves();r=trace(p,bands)
        with patch.object(G,'aponeuroses',return_value=bands):
            actual=G.measure(np.zeros((1,1)),p,.09,.09,pa_at=.9,
                             fl_mode='extend_centre',fl_factor=.9)
        np.testing.assert_allclose([r['pa'],r['fl']],[actual['pa_deg'],actual['fl_mm']],rtol=0,atol=1e-10)
        self.assertEqual(r['selected_fl_index'],0)

    def test_empty_is_explicit_constant_fallback(self):
        r=trace(np.zeros((512,512),np.float32),curves())
        self.assertFalse(r['ok'])
        self.assertEqual((r['pa'],r['fl']),(15.,70.))
        self.assertFalse(r['counts']['fl_sine_fallback'])

    def test_angle_intervention_recomputes_fl(self):
        values=[]
        for angle in (-15.,-30.):
            with patch.object(G,'aponeuroses',return_value=curves()), \
                 patch.object(G,'fascicle_segments',return_value=[(20.,15.,angle,5.)]):
                result=G.measure(np.zeros((1,1)),np.zeros((1,1)),.09,.09,
                                 fl_mode='extend_centre',fl_factor=.9)
            values.append(result['fl_mm'])
        np.testing.assert_allclose(values,[9/np.sin(np.radians(15)),18.],rtol=0,atol=1e-10)
        self.assertNotEqual(*values)


if __name__=='__main__':unittest.main()
