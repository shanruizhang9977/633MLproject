import unittest

from gamma_schedule import gamma_for_epoch


class GammaScheduleTest(unittest.TestCase):
    def test_fixed_schedule_preserves_initial_gamma(self):
        self.assertEqual(gamma_for_epoch(0.8, 0.2, 0, 30, 'fixed'), 0.8)
        self.assertEqual(gamma_for_epoch(0.8, 0.2, 29, 30, 'fixed'), 0.8)

    def test_cosine_schedule_hits_both_endpoints(self):
        self.assertAlmostEqual(gamma_for_epoch(0.8, 0.2, 0, 30, 'cosine'), 0.8)
        self.assertAlmostEqual(gamma_for_epoch(0.8, 0.2, 29, 30, 'cosine'), 0.2)

    def test_cosine_schedule_midpoint_is_halfway(self):
        self.assertAlmostEqual(gamma_for_epoch(0.8, 0.2, 1, 3, 'cosine'), 0.5)

    def test_invalid_schedule_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            gamma_for_epoch(0.0, 0.2, 0, 30, 'cosine')
        with self.assertRaises(ValueError):
            gamma_for_epoch(0.8, 0.2, 30, 30, 'cosine')
        with self.assertRaises(ValueError):
            gamma_for_epoch(0.8, 0.2, 0, 30, 'unknown')


if __name__ == '__main__':
    unittest.main()
