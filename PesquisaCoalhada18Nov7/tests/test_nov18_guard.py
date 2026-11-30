import unittest
import numpy as np
from coalhada.analysis.nov18_candidate import predict_cut
from coalhada.analysis.nov18_evaluation import load_november, simulate
from coalhada.analysis.oct30_evaluation import load_trials

class Guard(unittest.TestCase):
    def test_causal_stream(self):
        november, training = load_november(), load_trials()
        self.assertEqual({row['name'] for row in november},
                         {f'Rodada {i}' for i in (2, 3, 4, 5, 7, 8, 9)})
        self.assertEqual(len(training), 8)
        for row in november:
            self.assertLessEqual(row['trace'].time_min.max(), row['cut_min'])
            prefix = row['trace'].loc[row['trace'].time_min <= 4].copy()
            self.assertTrue(np.isfinite(predict_cut(training, prefix, float('nan'))))
            result = simulate(training, row)
            if not result['miss']:
                self.assertLessEqual(result['alarm_min'], row['cut_min'])

if __name__ == '__main__':
    unittest.main()
