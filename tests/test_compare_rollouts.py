"""Check overlap and the same-instance comparison release gate without a rental."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest

from scripts.compare_rollouts import CASES, timing

PATH = Path(__file__).resolve().parents[1] / '.agents/commands/vast-benchmark/verify.py'
spec = spec_from_file_location('verify_comparison', PATH)
verify = module_from_spec(spec)
spec.loader.exec_module(verify)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.proof = {'global_step': 800, 'run_name': 'test', 'sha256': 'frozen'}
        self.cases = {}
        training = {'train_start': 1, 'train_end': 9, 'train_s': 8, 'steps': 200, 'validations': [0.5]}
        for name, (width, batch, concurrent) in CASES.items():
            begin = 2 if concurrent else 9
            self.cases[name] = {
                'case': name, 'width': width, 'batch_size': batch, 'concurrent': concurrent,
                'training': training, 'checkpoint_sha256': 'frozen', 'samples': [{}],
                'trials': [{'task': str(i // 10), 'episode': i, 'repeat': 0, 'env_seed': i,
                            'policy_seed': i, 'steps': 300, 'success': False} for i in range(40)],
                **timing(training=training, begin=begin, end=begin + 20, concurrent=concurrent),
            }

    def test_includes_drain_and_baseline_repeat(self):
        result = verify.validate(cases=self.cases, proof=self.proof, run='test')
        self.assertEqual(result['E1']['elapsed_s'], 28)
        self.assertEqual(result['E1'], result['E6'])
        self.assertEqual(result['E4']['elapsed_s'], 21)
        self.assertEqual(result['E5']['overlap_s'], 7)

    def test_rejects_different_seeds(self):
        self.cases['E5']['trials'][0]['policy_seed'] += 1
        with self.assertRaises(ValueError):
            verify.validate(cases=self.cases, proof=self.proof, run='test')

    def test_requires_full_case_set(self):
        del self.cases['E6']
        with self.assertRaises(ValueError):
            verify.validate(cases=self.cases, proof=self.proof, run='test')

    def test_rejects_missing_concurrency(self):
        with self.assertRaises(RuntimeError):
            timing(training=self.cases['E4']['training'], begin=10, end=20, concurrent=True)
