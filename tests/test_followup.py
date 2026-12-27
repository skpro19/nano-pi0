"""Offline checks for candidate integrity and the sustained comparison selection."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.benchmark_followup import candidate, choose_width


class FollowupTest(unittest.TestCase):
    def test_selects_behavior_over_time(self):
        """A faster but divergent width must not displace a matched alternative."""
        comparison = {'success_disagreement_ids': [], 'first_action_compared_trials': 40,
                      'first_action_max_abs_delta': 0, 'termination_step_changed_count': 0}
        scaling = {
            'selection': {'widths': [{'complete': True, 'width': w, 'median_elapsed_s': 100 / w}
                                      for w in (2, 4)]},
            'sequential_repeat_drift': {'available': True, **comparison},
            'zero_successes_detail': {'sequential_zero': False},
            'cases': [{'width': w, 'comparison': {**comparison, 'first_action_max_abs_delta': int(w == 4)}}
                      for w in (2, 4, 2, 4)],
        }
        self.assertEqual(choose_width(scaling)['width'], 2)
        scaling['sequential_repeat_drift']['available'] = False
        self.assertTrue(choose_width(scaling)['timing_only'])

    def test_bad_policy(self):
        """Fail before using a missing or changed local file."""
        with TemporaryDirectory() as root:
            path = Path(root) / 'input.pt'
            with self.assertRaises(ValueError):
                candidate.check_policy(path)
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                candidate.check_policy(path)
