"""Execution configuration forwards only arguments supported by each API."""
import inspect
import unittest
from dataclasses import replace
from unittest.mock import patch

from mfip import TrainingConfig, InferenceConfig, train_member, train_ensemble


class ExecutionConfigTest(unittest.TestCase):
    def test_member_and_ensemble_forwarding(self):
        cfg = TrainingConfig(member_seeds=[17, 29], parallel=False, log_every=3,
                             epochs=1, device="cpu")
        self.assertEqual(cfg.member_seeds, (17, 29))
        member = cfg.to_member_kwargs()
        inspect.signature(train_member).bind([], **member)
        self.assertEqual(member['seed'], 17)
        self.assertEqual(cfg.to_member_kwargs(seed=29)['seed'], 29)
        self.assertEqual(member['log_every'], 3)
        self.assertNotIn('parallel', member)
        self.assertNotIn('member_seeds', member)
        ensemble = cfg.to_ensemble_kwargs()
        self.assertEqual(ensemble['seeds'], (17, 29))
        self.assertEqual(ensemble['parallel'], False)
        with patch('mfip.training.trainer.train_member', return_value=(object(), {})) as mock, \
             patch('mfip.models.ensemble.Ensemble'):
            train_ensemble([], **ensemble)
        self.assertEqual([c.kwargs['seed'] for c in mock.call_args_list], [17, 29])
        for c in mock.call_args_list:
            inspect.signature(train_member).bind(*c.args, **c.kwargs)
            self.assertEqual(c.kwargs['log_every'], 3)
        # Legacy API still permits callers to provide seeds/logging separately.
        self.assertTrue({'member_seeds','parallel','log_every'}.isdisjoint(cfg.to_kwargs()))
        inspect.signature(train_member).bind([], seed=2, log_every=4, **cfg.to_kwargs())

    def test_one_member_and_validation(self):
        cfg = TrainingConfig(member_seeds=(3,))
        self.assertEqual(cfg.to_member_kwargs()['seed'], 3)
        with self.assertRaises(ValueError): cfg.to_ensemble_kwargs()
        for kw in [dict(member_seeds=()),dict(member_seeds=(1,1)),dict(member_seeds=(True,)),
                   dict(member_seeds=(-1,)),dict(member_seeds=(2**32,)),
                   dict(parallel=1),dict(log_every=-1),dict(log_every=True)]:
            with self.assertRaises(ValueError): TrainingConfig(**kw)

    def test_inference_independent_device_and_sizes(self):
        cfg = InferenceConfig(prediction_batch_size=16,embedding_batch_size=32,device='cpu')
        self.assertEqual(cfg.resolved_device(),'cpu')
        self.assertEqual(cfg.prediction_batch_size,16)
        self.assertEqual(cfg.embedding_batch_size,32)
        for kw in [dict(prediction_batch_size=0),dict(embedding_batch_size=True),dict(device=None)]:
            with self.assertRaises(ValueError): InferenceConfig(**kw)
        with patch('torch.cuda.is_available',return_value=False):
            self.assertEqual(replace(cfg,device='auto').resolved_device(),'cpu')
            with self.assertRaises(RuntimeError): replace(cfg,device='cuda').resolved_device()


if __name__ == '__main__': unittest.main()
