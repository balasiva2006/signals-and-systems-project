"""Numerical checks: python -m unittest extensions.test_extensions -v."""
import unittest
import numpy as np
import torch
from .graph_rna import PathwayGraphFilter, GraphRNA
from .noise_aware import perturb_inputs, noise_aware_loss
from .spatial_filter import spatial_neighbors, SpatialSurvPath
from survpath.model import SurvPath


class ExtensionTests(unittest.TestCase):
    def test_graph_known_neighbors_and_isolated_gene(self):
        graph = PathwayGraphFilter(3, [[0, 1], [2]], strength=0.2)
        x = torch.tensor([[10., 0., 7.]], requires_grad=True)
        smooth, residual = graph(x)
        torch.testing.assert_close(smooth, torch.tensor([[8., 2., 7.]]))
        torch.testing.assert_close(smooth + residual, x)
        smooth.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_graph_constant_preservation(self):
        smooth, residual = PathwayGraphFilter(4, [[0, 1], [1, 2]])(torch.ones(2, 4))
        torch.testing.assert_close(smooth, torch.ones(2, 4))
        torch.testing.assert_close(residual, torch.zeros(2, 4))
        model = GraphRNA(4, [[0, 1]], dim=8)
        self.assertEqual(model(torch.ones(2, 4))['survival'].shape, (2, 4))

    def test_noise_identity_and_gradients(self):
        torch.manual_seed(9)
        x, h = torch.randn(2, 3), torch.randn(2, 4, 6)
        xn, hn, mask = perturb_inputs(x, h, 0, 0, 0)
        torch.testing.assert_close(x, xn)
        torch.testing.assert_close(h, hn)
        self.assertTrue(mask.all())
        model = SurvPath([[0, 1], [2]], feature_dim=6, dim=8, dropout=0, pathway_dropout=0)
        _, report = noise_aware_loss(model, x, h, torch.tensor([0, 2]), torch.tensor([0., 1.]),
                                   rna_std=0, image_std=0, patch_drop=0)
        torch.testing.assert_close(report['consistency'], torch.tensor(0.))
        loss, _ = noise_aware_loss(model, x, h, torch.tensor([0, 2]), torch.tensor([0., 1.]), patch_drop=0.999)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(model.training)
        for branch in (model.tokenizer, model.histology_projection):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters()))

    def test_spatial_no_cross_slide_or_far_edges(self):
        xy = np.array([[0, 0], [1, 0], [0, 0], [100, 100]])
        neighbors = spatial_neighbors(xy, [0, 0, 1, 0], k=2, radius=2)
        np.testing.assert_array_equal(neighbors, [[1, -1], [0, -1], [-1, -1], [-1, -1]])

    def test_spatial_initial_identity_and_learning(self):
        options = dict(feature_dim=6, dim=8, dropout=0, pathway_dropout=0)
        base = SurvPath([[0, 1]], **options).eval()
        model = SpatialSurvPath([[0, 1]], **options).eval()
        model.load_state_dict(base.state_dict(), strict=False)
        x, h = torch.randn(1, 2), torch.randn(1, 3, 6)
        neighbors = np.array([[1], [0], [-1]])
        torch.testing.assert_close(model(x, h, neighbors)['logits'], base(x, h)['logits'])
        model(x, h, neighbors)['logits'].sum().backward()
        self.assertGreater(model.spatial_update.weight.grad.abs().sum(), 0)


if __name__ == '__main__':
    unittest.main()
