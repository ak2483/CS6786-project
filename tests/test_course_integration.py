"""Course adapter/config checks against the actual frozen data versions."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts/training'))
from data.interface import Benchmark
from _experiment import load_config


class CourseIntegrationTests(unittest.TestCase):
    def test_versions_and_provenance(self):
        for name, expected in [('altan_dataset_original',(1747,375,374)),
                               ('altan_dataset_screened',(1745,374,367))]:
            benchmark = Benchmark(ROOT, dataset_name=name)
            self.assertEqual(tuple(len(benchmark.splits['splits'][s])
                             for s in ['acquisition_pool','validation','test']), expected)
            oracle = benchmark.make_oracle('run_0')
            self.assertEqual(len(oracle.training_records()),200)
            self.assertEqual(len({r['structure_id'] for r in oracle.training_records()}),100)
            restored = benchmark.make_oracle('run_0',initialize_seed=False)
            restored.restore_state(oracle.state_dict())
            self.assertEqual(restored.training_records(),oracle.training_records())

    def test_cannot_replay_state_across_dataset_versions(self):
        before = Benchmark(ROOT,dataset_name='altan_dataset_original').make_oracle('run_0')
        after = Benchmark(ROOT,dataset_name='altan_dataset_screened').make_oracle('run_0',initialize_seed=False)
        with self.assertRaises(ValueError):
            after.restore_state(before.state_dict())

    def test_matched_schedules_and_training_settings(self):
        settings=load_config()
        self.assertEqual(len(settings.experiments)*len(settings.schedules),22)
        self.assertEqual({s.k*s.rounds for s in settings.schedules.values()},{1000})
        self.assertEqual(settings.dataset_name,'altan_dataset_screened')
        self.assertEqual(settings.data_root,ROOT)
        self.assertEqual(settings.training_config.loss_type,'huber')
        self.assertEqual(settings.training_config.gradient_clip_norm,1.)
        self.assertEqual(settings.training_config.member_seeds,(6786,2473,9105))

if __name__ == '__main__': unittest.main()
