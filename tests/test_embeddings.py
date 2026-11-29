"""Real NequIP backbone pooling and invariance, without training or force evaluation."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
from mfip import ModelConfig, MultiFidelityNequIP, Ensemble
from mfip.data import prepare_batch


class EmbeddingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = ModelConfig(species=(1, 8), num_features=4, num_layers=1,
                        invariant_neurons=8, cutoff=3., dtype="float64", avg_num_neighbors=2.)
        cls.ensemble = Ensemble([MultiFidelityNequIP(c, seed=i) for i in (1, 2)])
        cls.row = dict(structure_id="water", nsites=3, atomic_numbers=[8, 1, 1],
                       positions=[[0, 0, 0], [.95, 0, 0], [-.24, .92, 0]],
                       cell=(np.eye(3)*12).tolist(), pbc=[False]*3)

    def test_exact_pooling_no_labels_heads_or_parameter_changes(self):
        row = dict(self.row, energy="not a label", forces="not a label")
        manual = []
        for model in self.ensemble.members:
            graph = prepare_batch([dict(self.row, fidelity="pbe")], model.config)["graph"]
            atomic = model.atomic_embeddings(graph)
            self.assertFalse(atomic.requires_grad)
            self.assertNotIn("node_features", graph)
            manual.append(atomic.mean(dim=0).numpy())
        with patch.object(self.ensemble.members[0].heads[0], "forward", side_effect=AssertionError("head called")):
            got = self.ensemble.extract_embeddings([row])
        np.testing.assert_allclose(got["embeddings"][0], np.concatenate(manual)/np.sqrt(2))
        self.assertEqual(got["embeddings"].shape, (1, 8))
        self.assertTrue(all(m.training for m in self.ensemble.members))
        self.assertTrue(all(p.grad is None for m in self.ensemble.members for p in m.parameters()))

    def test_rotation_translation_permutation_and_batching(self):
        row = copy.deepcopy(self.row); row["structure_id"] = "transformed"
        perm = [2, 0, 1]
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        row["positions"] = (np.asarray(row["positions"])[perm] @ rotation.T + [1, 2, 3]).tolist()
        row["atomic_numbers"] = np.asarray(row["atomic_numbers"])[perm].tolist()
        rows = [self.row, row]
        a = self.ensemble.extract_embeddings(rows, batch_size=1)
        b = self.ensemble.extract_embeddings(rows, batch_size=2)
        np.testing.assert_allclose(a["embeddings"], b["embeddings"], rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(a["embeddings"][0], a["embeddings"][1], rtol=1e-9, atol=1e-10)

    def test_empty_and_invalid_ids(self):
        self.assertEqual(self.ensemble.extract_embeddings([])["embeddings"].shape, (0, 8))
        with self.assertRaises(ValueError): self.ensemble.extract_embeddings([self.row]*2)
        with self.assertRaises(ValueError): self.ensemble.extract_embeddings([self.row], batch_size=0)


if __name__ == "__main__": unittest.main()
