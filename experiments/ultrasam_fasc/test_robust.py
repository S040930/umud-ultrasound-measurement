"""Boundary and integration tests for the fixed complete robust_v1 policy."""
import _bootstrap  # noqa: F401
import json
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from audit_chain import G
from robust_pipeline import clean, csv_values, export, select_candidate, ARMS


def bands():
    def band(y):
        return dict(lo=0., hi=46., fit={k:np.array([0., 0., v])
                    for k,v in [('c',y),('top',y-.5),('bot',y+.5)]})
    return band(10.), band(20.)


def measurement(segments, intersections=True, mt=None):
    with patch.object(G, 'aponeuroses', return_value=bands()), \
         patch.object(G, 'fascicle_segments', return_value=segments) as extraction:
        if not intersections:
            with patch.object(G, '_intersect', return_value=None):
                result = G.measure_robust(np.zeros((8,8)), np.zeros((8,8)), .09, .09)
        elif mt is not None:
            with patch.object(G, 'muscle_thickness', return_value=mt):
                result = G.measure_robust(np.zeros((8,8)), np.zeros((8,8)), .09, .09)
        else: result = G.measure_robust(np.zeros((8,8)), np.zeros((8,8)), .09, .09)
    assert extraction.call_count == 1
    return result


class RobustTests(unittest.TestCase):
    def test_legacy_unchanged_on_normal_intersection(self):
        raw = [(20.,15.,-20.,5.)]
        new = measurement(raw)
        with patch.object(G,'aponeuroses',return_value=bands()), \
             patch.object(G,'fascicle_segments',return_value=raw):
            old = G.measure(np.zeros((8,8)),np.zeros((8,8)),.09,.09,
                            pa_at=.9,fl_mode='extend_centre',fl_factor=.9)
        for key in ('pa_deg','fl_mm','mt_mm','ok'):self.assertEqual(new[key],old[key])
        self.assertEqual(new['quality']['fl_source'],'intersection')

    def test_no_apo(self):
        with patch.object(G,'aponeuroses',return_value=None):
            r=G.measure_robust(np.zeros((8,8)),np.zeros((8,8)),.09,.09)
        self.assertFalse(r['ok']);self.assertEqual(r['quality']['reason'],'no_apo')

    def test_no_direction(self):
        r=measurement([])
        self.assertEqual((r['pa_deg'],r['fl_mm']),(15.,70.))
        self.assertEqual(r['quality']['reason'],'no_reliable_direction')

    def test_zero_one_four_long_segments(self):
        for n in (0,1,4):
            S=np.array([[.5,20.,4.,30.]]*n).reshape(-1,4)
            value,info=G._supported_pa(S)
            self.assertIsNone(value)
            self.assertEqual(info['reject_reason'],'min_segments' if n else 'no_long_segments')

    def test_five_supported_segments(self):
        x=np.array([.65,.7,.75,.8,.85]);S=np.column_stack([x,10+2*x,np.ones(5)*4,np.ones(5)*30])
        value,info=G._supported_pa(S)
        self.assertAlmostEqual(value,11.8);self.assertIsNone(info['reject_reason'])

    def test_depth_span_boundary(self):
        for start,reason in ((.65,None),(.6501,'depth_span')):
            x=np.linspace(start,.85,5);S=np.column_stack([x,10+2*x,np.ones(5)*4,np.ones(5)*30])
            self.assertEqual(G._supported_pa(S)[1]['reject_reason'],reason)

    def test_extrapolation_boundary(self):
        for maximum,reason in ((.75,None),(.749,'extrapolation')):
            x=np.linspace(.2,maximum,5);S=np.column_stack([x,10+2*x,np.ones(5)*4,np.ones(5)*30])
            self.assertEqual(G._supported_pa(S)[1]['reject_reason'],reason)

    def test_residual_and_angle_range(self):
        x=np.linspace(.6,.9,5)
        for y,reason in (([5,30,5,30,5],'residual'),([60]*5,'angle_range'),([2]*5,'angle_range')):
            S=np.column_stack([x,y,np.ones(5)*4,np.ones(5)*30])
            self.assertEqual(G._supported_pa(S)[1]['reject_reason'],reason)

    def test_short_support_boundary(self):
        S=np.array([[.4,20.,2.],[.5,20.,2.],[.6,20.,2.]])
        self.assertEqual(G._short_direction(S)[0],20.)
        S[:,2]=1.999
        self.assertIn('support_length',G._short_direction(S)[1]['reject_reasons'])

    def test_short_count_and_conflicts(self):
        for S,reason in (([[.4,20,3],[.5,20,3]],'min_count'),
                         ([[.5,x,2] for x in [5,15,25,35,45,55]],'support_fraction'),
                         ([[.5,x,2] for x in [12.5,20,27.5]],'angle_mad')):
            value,info=G._short_direction(np.array(S,dtype=float))
            self.assertIsNone(value);self.assertIn(reason,info['reject_reasons'])

    def test_short_rescue_has_no_long_segments(self):
        r=measurement([(10.,15.,-20.,2.),(20.,15.,-20.,2.),(30.,15.,-20.,2.)])
        self.assertTrue(r['ok']);self.assertEqual(len(r['segs']),0)
        self.assertEqual(r['quality']['pa_source'],'short_consensus')
        self.assertEqual(r['quality']['fl_source'],'short_median_sine')

    def test_short_segments_do_not_alter_existing_longs(self):
        a=measurement([(20.,15.,-20.,5.)])
        b=measurement([(20.,15.,-20.,5.)]+[(10.,15.,-40.,2.)]*3)
        for k in ('pa_deg','fl_mm','mt_mm'):self.assertEqual(a[k],b[k])

    def test_unsupported_fit_never_enters_sine_denominator(self):
        # Depths .2-.6, local angles decrease toward an unsupported near-zero extrapolation.
        raw=[(20.,10+10*x,-(30-30*x),5.) for x in np.linspace(.2,.6,5)]
        r=measurement(raw,intersections=False)
        self.assertEqual(r['quality']['pa_fit']['reject_reason'],'extrapolation')
        self.assertEqual(r['quality']['pa_source'],'long_median')
        self.assertEqual(r['quality']['fl_source'],'long_median_sine')
        self.assertLess(r['fl_mm'],100.)

    def test_invalid_sine_length_is_rejected_not_clipped(self):
        raw=[(20.,15.,-20.,5.)]
        with patch.object(G,'aponeuroses',return_value=bands()), \
             patch.object(G,'fascicle_segments',return_value=raw), \
             patch.object(G,'_intersect',return_value=None), \
             patch.object(G,'muscle_thickness',return_value=1000.):
            r=G.measure_robust(np.zeros((8,8)),np.zeros((8,8)),.09,.09)
        self.assertEqual(r['fl_mm'],70.)
        self.assertEqual(r['quality']['reason'],'invalid_sine_length')

    def test_negative_mt_is_explicit(self):
        with patch.object(G,'aponeuroses',return_value=bands()), \
             patch.object(G,'fascicle_segments',return_value=[(20.,15.,-20.,5.)]), \
             patch.object(G,'_intersect',return_value=None), \
             patch.object(G,'muscle_thickness',return_value=-1.):
            r=G.measure_robust(np.zeros((8,8)),np.zeros((8,8)),.09,.09)
        self.assertEqual(r['mt_mm'],-1.)
        self.assertEqual(r['quality']['reason'],'invalid_mt')

    def test_serialization_of_failed_intersections(self):
        r=measurement([(20.,15.,-20.,5.)],intersections=False)
        value=json.loads(json.dumps(clean(r),allow_nan=False))
        self.assertIsNone(value['segs'][0][3])
        self.assertEqual(value['quality']['invalid_intersections'],1)

    def test_input_validation(self):
        for p,mx in ((np.full((8,8),np.nan),.09),(np.zeros((8,8)),-1)):
            with self.assertRaises(ValueError):G.measure_robust(p,np.zeros((8,8)),mx,.09)

    def test_submission_rounding_and_preclip_flags(self):
        result,fields=csv_values(dict(pa_deg=1.,fl_mm=436.6375,mt_mm=20.12345))
        self.assertEqual(result,dict(pa_deg='5.000',fl_mm='200.000',mt_mm='20.123'))
        self.assertEqual(fields,['pa_deg','fl_mm'])

    def test_single_frame_export_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'cache';cache.mkdir();out=root/'out';out.mkdir()
            selection=dict(status='exploratory_gain',checkpoint_sha256='fasc',apo_checkpoint_sha256='apo')
            (root/'selection.json').write_text(json.dumps(selection))
            (cache/'export.json').write_text(json.dumps(dict(fasc_sha256='fasc',apo_sha256='apo',count=309)))
            with (root/'scale.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=['image_id','sx','sy']);writer.writeheader()
                for i in range(309):
                    name=f'IMG_{i:05}.tif'
                    writer.writerow(dict(image_id=name,sx=10,sy=10))
                    np.savez(cache/(name+'.npz'),apo=np.zeros((8,8)),fasc=np.zeros((8,8)),
                             shape=np.array([800,1200]),source_sha256=np.array('apo'))
            export(SimpleNamespace(selection=root/'selection.json',cache_dir=cache,scale_table=root/'scale.csv',out=out))
            with (out/'submission.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),309)
            self.assertEqual(rows[0]['pa_deg'],'15.000')
            self.assertFalse(json.loads((out/'export.json').read_text())['temporal_pooling'])
            self.assertEqual(len((out/'preclip.jsonl').read_text().splitlines()),309)

    def test_candidate_statuses_and_pairing(self):
        for expected in ('worth_replication','no_development_gain','exploratory_gain'):
            records=[]
            delta=np.where(np.arange(418)%2,4.,-4.);delta-=delta.mean()+.01
            for arm in ARMS:
                for policy in ('legacy','robust_v1'):
                    for i in range(418):
                        fl=5.
                        if arm!='B0_e40':
                            if expected=='worth_replication':fl=3. if arm=='U1_e14' else 4.
                            elif expected=='no_development_gain':fl=7.
                            else:fl=5.+delta[i] if arm=='U1_e14' else 9.
                        records.append(dict(image_id=str(i),component_id=str(i%179),arm=arm,policy=policy,
                            pa_error=2.,fl_error=float(fl),fl_mm=float(fl),gt_ok=True,
                            quality=dict(fl_source='intersection',pa_source='long_median',long_count=1),
                            angle_error=1.,detection=.5,extra=1))
            metadata=dict(assets={a:dict(checkpoint='path',checkpoint_sha256='hash') for a in ARMS},
                          apo_checkpoint_sha256='apo')
            result=select_candidate(records,metadata)
            self.assertEqual(result['status'],expected)


if __name__=='__main__':unittest.main()
