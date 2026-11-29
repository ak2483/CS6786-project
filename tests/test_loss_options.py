"""Loss values, gradients, masks and aggregation, independent of a NequIP fit."""
import inspect
import math
import unittest

import torch
from torch.nn import functional as F
from nequip.data import AtomicDataDict as K
from mfip.training import TrainingConfig, train_member
from mfip.training.losses import loss_and_metrics
from mfip.training.evaluation import evaluate


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))

    def forward(self, graph, fidelity, **kwargs):
        return dict(energy=graph['test_energy'] * self.weight,
                    forces=graph['test_forces'] * self.weight)


def batch(indices=(0,1), energy=True, force=True):
    sizes = [2,3]
    pred_energy = [.1, 1.8]
    pred_force = [torch.tensor([[.01,.02,-.3],[.7,-.05,.1]],dtype=torch.float64),
                  torch.tensor([[.4,.01,-.02],[-.6,.8,.05],[.1,.2,.3]],dtype=torch.float64)]
    n = torch.tensor([sizes[i] for i in indices])
    f = torch.cat([pred_force[i] for i in indices])
    return dict(structure_ids=[str(i) for i in indices],
        graph={K.NUM_NODES_KEY:n,'test_energy':torch.tensor([pred_energy[i] for i in indices],dtype=torch.float64),
               'test_forces':f},
        labels=dict(fidelity=torch.tensor(list(indices)), atom_batch=torch.repeat_interleave(torch.arange(len(n)),n),
                    energy=torch.zeros(len(n),dtype=torch.float64), forces=torch.zeros_like(f),
                    energy_mask=torch.full((len(n),),energy,dtype=torch.bool),
                    force_mask=torch.full((len(f),),force,dtype=torch.bool)))


class LossOptionsTest(unittest.TestCase):
    def test_defaults_and_forwarding(self):
        cfg=TrainingConfig(loss_type='huber',huber_delta_energy=.2,huber_delta_force=.3)
        self.assertEqual(cfg.learning_rate,.01)
        self.assertEqual(inspect.signature(train_member).parameters['learning_rate'].default,.01)
        inspect.signature(train_member).bind([],**cfg.to_member_kwargs())
        for kw in [dict(loss_type='mae'),dict(huber_delta_energy=0),dict(huber_delta_force=-1),
                   dict(huber_delta_force=float('nan')),dict(huber_delta_energy=True)]:
            with self.assertRaises(ValueError):TrainingConfig(**kw)

    def test_values_gradients_and_masks(self):
        for kind in ['mse','huber']:
            for use_e,use_f in [(True,True),(True,False),(False,True)]:
                with self.subTest(kind=kind,energy=use_e,force=use_f):
                    model=Toy(); b=batch(energy=use_e,force=use_f)
                    loss,metrics=loss_and_metrics(model,b,training=True,energy_weight=1,force_weight=5,
                        loss_type=kind,huber_delta_energy=.1,huber_delta_force=.2)
                    w=model.weight.detach().clone().requires_grad_()
                    e=b['graph']['test_energy']*w/b['graph'][K.NUM_NODES_KEY]
                    f=b['graph']['test_forces']*w
                    energy_loss=e.square().mean() if kind=='mse' else F.huber_loss(e,torch.zeros_like(e),delta=.1)
                    force_loss=f.square().mean() if kind=='mse' else F.huber_loss(f,torch.zeros_like(f),delta=.2)
                    expected=((energy_loss if use_e else 0)+5*(force_loss if use_f else 0))/6
                    torch.testing.assert_close(loss,expected)
                    torch.testing.assert_close(torch.autograd.grad(loss,model.weight)[0],torch.autograd.grad(expected,w)[0])
                    self.assertAlmostEqual(metrics['energy_loss'],float(energy_loss.detach()) if use_e else 0)
                    self.assertAlmostEqual(metrics['force_loss'],float(force_loss.detach()) if use_f else 0)

    def test_evaluation_batch_independence_and_mae(self):
        for kind in ['mse','huber']:
            opts=dict(loss_type=kind,huber_delta_energy=.1,huber_delta_force=.2)
            whole=evaluate(Toy(),[batch()],1.,5.,**opts)
            split=evaluate(Toy(),[batch((0,)),batch((1,))],1.,5.,**opts)
            for key in whole:self.assertAlmostEqual(whole[key],split[key],places=10,msg=key)
        mse=evaluate(Toy(),[batch()],1.,5.)
        huber=evaluate(Toy(),[batch()],1.,5.,loss_type='huber')
        for key in mse:
            if 'mae' in key or key.endswith('_mse'):self.assertEqual(mse[key],huber[key])


if __name__=='__main__':unittest.main()
