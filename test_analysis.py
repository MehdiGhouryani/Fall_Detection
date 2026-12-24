import unittest
from itertools import product
import pandas as pd
import numpy as np
import analyze as a
from pathlib import Path


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(product(a.MODELS,a.METHODS,a.K,range(3),range(7)),columns=a.KEY)
        d = self.data
        d['TP'] = 15-(d.fold==0).astype(int)
        d['TN'], d['FN'], d['FP'] = 35,0,0
        d['threshold'] = -1.
        d[a.METRICS] = 1.

    def test_validation(self):
        a.validate(self.data)
        with self.assertRaises(ValueError):
            a.validate(self.data.iloc[1:])
        with self.assertRaises(ValueError):
            a.validate(pd.concat([self.data,self.data.iloc[:1]]))
        self.data.loc[1,'f1'] = .5
        with self.assertRaises(AssertionError):
            a.validate(self.data)

    def test_exact_signs(self):
        self.data.loc[self.data.model=='AE','f1'] = .8
        result = a.contrasts(self.data)
        row = result[result.candidate=='SVC/stft'].iloc[0]
        self.assertAlmostEqual(row.delta_pp,20)
        self.assertEqual(row.p,2/128)
        self.assertEqual(row.p_holm,8*2/128)
        self.assertEqual(result.iloc[0].p,1.)

    @unittest.skipUnless(Path('expanded.csv').exists(),'requires full output')
    def test_recorded_outputs(self):
        d = pd.read_csv('expanded.csv')
        a.validate(d)
        pilot = pd.read_csv('results.csv').set_index(a.KEY)
        match = d.set_index(a.KEY).loc[pilot.index,pilot.columns]
        np.testing.assert_allclose(match,pilot,atol=1e-6,rtol=0)
        s = pd.read_csv('sensitivity.csv')
        from sensitivity import METHODS
        expected = pd.MultiIndex.from_product([a.MODELS[1:],METHODS,[21],range(3),range(7)],names=a.KEY)
        self.assertTrue(expected.sort_values().equals(s.set_index(a.KEY).index.sort_values()))
        self.assertFalse(s.isna().any().any())
