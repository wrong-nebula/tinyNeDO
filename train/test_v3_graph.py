"""Run with python -m unittest discover -s train -p test_v3_graph.py."""

import unittest
from types import SimpleNamespace

import torch

from train_tiny_nedo_v3 import upgrade_pool_graph_to_v3, v2


class SuperGridTest(unittest.TestCase):
    def check_grid(self, kind, nx, ny, nz_or_layers):
        cloth = kind == "cloth"
        make = v2.make_cloth_topology if cloth else v2.make_tet_topology
        *_, graph = make(nx, ny, nz_or_layers, device="cpu")
        pool = SimpleNamespace(kind=kind, nx=nx, ny=ny, graph=graph)
        g = upgrade_pool_graph_to_v3(pool, nz_or_layers).graph

        # Derive the containing block directly from each fine vertex.
        shape = (nz_or_layers, nx, ny) if cloth else (nx, ny, nz_or_layers)
        block = (1, 16, 16) if cloth else (4, 4, 4)
        expected = torch.zeros(shape, dtype=torch.long)
        axes = torch.meshgrid(*(torch.arange(n) for n in shape), indexing="ij")
        for size, step, axis in zip(shape, block, axes):
            expected = expected * ((size + step - 1) // step) + axis // step
        self.assertEqual(g.num_supers, expected.max().item() + 1)
        torch.testing.assert_close(g.super_id[g.cluster_id].view(shape), expected)

    def test_cloth(self):
        for shape in [(17, 9, 2), (9, 17, 1), (20, 20, 1)]:
            with self.subTest(shape=shape):
                self.check_grid("cloth", *shape)

    def test_tets(self):
        for shape in [(5, 6, 9), (9, 5, 4), (6, 6, 6)]:
            with self.subTest(shape=shape):
                self.check_grid("tet", *shape)
