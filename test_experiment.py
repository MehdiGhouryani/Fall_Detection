import unittest
import numpy as np
import experiment as e


class ExperimentTests(unittest.TestCase):
    def test_partitions(self):
        subjects = np.repeat(np.arange(21), 10)
        records = [dict(subject=i) for i in subjects]
        y = np.tile([1, 0], 105)
        visited = np.zeros(len(y))
        for f, people in enumerate(e.h.subject_folds(records)):
            test = np.isin(subjects, people)
            visited += test
            tr, cal = e.split(y, test, f, 21, 0)
            ids = np.r_[tr, cal]
            self.assertEqual((len(tr), len(cal), len(set(ids))), (21, 20, 41))
            self.assertTrue(y[ids].all())
            self.assertFalse(test[ids].any())
        np.testing.assert_equal(visited, np.ones(len(y)))

    def test_held_out_values_do_not_change_training(self):
        x = np.random.default_rng(1).random((4, 200))
        for method in e.METHODS:
            a = e.features(x, x, [0, 1], method)
            altered = x.copy()
            altered[2:] *= 1000
            b = e.features(altered, altered, [0, 1], method)
            np.testing.assert_array_equal(a[:2], b[:2])
            self.assertEqual(a.shape, (4, 2, 28, 28))
            self.assertTrue(0 <= a.min() <= a.max() <= 1)

    def test_morlet_frequency(self):
        sine = np.sin(2*np.pi*5*np.arange(200)/50)
        power = e.magnitude(sine, 'cmor1.5-1.0')[:, 50:150].mean(axis=1)
        self.assertAlmostEqual(np.geomspace(1,12,26)[power.argmax()], 5, delta=.6)

    def test_score_direction(self):
        result = e.h.lf_metrics(np.array([0.,1.,2.,3.]), np.array([1,1,0,0]), 1)
        self.assertEqual((result['auroc'], result['f1']), (1.,1.))
