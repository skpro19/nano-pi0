"""Exercise benchmark restoration without a LIBERO installation, GPU, or camera."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import h5py
import numpy as np

from nano_pi0.libero_states import load_initial_states, verify_initial_states
from nano_pi0.rollout import open_benchmark_episode
from nano_pi0.training.rollout import _rollout_jobs


class BenchmarkStateTests(unittest.TestCase):
    def setUp(self):
        """Provide task metadata but no demonstration states or model XML."""
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.checkout = Path(temp.name)
        root = self.checkout / 'libero/libero'
        (root / 'assets').mkdir(parents=True)
        bddl = root / 'bddl_files/libero_spatial/pick.bddl'
        bddl.parent.mkdir(parents=True)
        bddl.touch()
        self.path = root / 'init_files/libero_spatial/pick.pruned_init'
        self.demo = self.checkout / 'pick_demo.hdf5'
        with h5py.File(self.demo, 'w') as file:
            file.create_group('data').attrs['env_args'] = json.dumps({
                'bddl_file': str(bddl), 'env_kwargs': {}, 'problem_name': 'tabletop',
            })
        self.states = np.arange(50 * 4, dtype=float).reshape(50, 4)

    def test_official_start_and_warmup(self):
        """Use the indexed start and return only the tenth open-gripper observation."""
        wrapper = Mock()
        wrapper.get_sim_state.return_value = np.zeros(4)
        wrapper.step.side_effect = [(i, 0, False, {}) for i in range(1, 11)]
        wrapper.language_instruction = 'internal BDDL wording'
        modules = {
            'libero.libero.benchmark': SimpleNamespace(
                task_maps={'libero_spatial': {'pick': SimpleNamespace(language='pick')}}),
            'libero.libero.envs': SimpleNamespace(OffScreenRenderEnv=Mock(return_value=wrapper)),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, LIBERO_CONFIG_PATH='original'),
            patch('nano_pi0.libero_states.torch.load', return_value=self.states) as load,
        ):
            with open_benchmark_episode(
                demo_file=self.demo, state_index=9, libero_checkout=self.checkout,
            ) as (env, instruction, observation):
                self.assertIs(env, wrapper.env)
                self.assertEqual((instruction, observation), ('pick', 10))
                self.assertNotEqual(os.environ['LIBERO_CONFIG_PATH'], 'original')
                wrapper.close.assert_not_called()
            self.assertEqual(os.environ['LIBERO_CONFIG_PATH'], 'original')
            load.assert_called_once_with(self.path, map_location='cpu', weights_only=True)
        self.assertEqual([item[0] for item in wrapper.method_calls[:3]],
                         ['reset', 'get_sim_state', 'set_init_state'])
        np.testing.assert_array_equal(wrapper.set_init_state.call_args.args[0], self.states[9])
        self.assertEqual(wrapper.step.call_args_list, [call([0, 0, 0, 0, 0, 0, -1])] * 10)
        wrapper.close.assert_called_once()

    def test_invalid_official_starts(self):
        """Reject incomplete matrices, nonfinite values, and duplicate start banks."""
        for bad in (self.states[:-1], self.states.ravel(), np.full_like(self.states, np.nan)):
            with patch('nano_pi0.libero_states.torch.load', return_value=bad):
                with self.assertRaisesRegex(ValueError, '50 finite'):
                    load_initial_states(self.path)
        with patch('nano_pi0.libero_states.torch.load', return_value=np.zeros_like(self.states)):
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                verify_initial_states(task_files={'pick': self.demo}, libero_checkout=self.checkout)

    def test_trial_count_bounds(self):
        """The suite CLI and training share a bounded, non-cycling schedule."""
        for count in (0, -1, 51, True):
            with self.assertRaisesRegex(ValueError, 'official starts'):
                _rollout_jobs(task_files={'pick': self.demo}, settings={'trials_per_task': count, 'seed': 7})
