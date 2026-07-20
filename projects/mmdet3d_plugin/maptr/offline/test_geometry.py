import importlib.util
import pathlib
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

GEOMETRY_PATH = pathlib.Path(__file__).with_name('geometry.py')
SPEC = importlib.util.spec_from_file_location('offline_geometry', GEOMETRY_PATH)
geometry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(geometry)

DeterministicSceneFusion = geometry.DeterministicSceneFusion
GlobalVector = geometry.GlobalVector
denormalize_ego_points = geometry.denormalize_ego_points
ego_points_to_global = geometry.ego_points_to_global
global_points_to_ego = geometry.global_points_to_ego
resample_polyline = geometry.resample_polyline
symmetric_chamfer_distance = geometry.symmetric_chamfer_distance


class OfflineGeometryTest(unittest.TestCase):

    def setUp(self):
        angle = np.pi / 2
        self.ego2global = np.array([
            [np.cos(angle), -np.sin(angle), 0.0, 10.0],
            [np.sin(angle), np.cos(angle), 0.0, -2.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float32)

    def test_numpy_global_round_trip(self):
        points = np.array([[0.0, 0.0], [2.0, 3.0]], dtype=np.float32)
        global_points = ego_points_to_global(points, self.ego2global)
        np.testing.assert_allclose(global_points, [[10.0, -2.0], [7.0, 0.0]], atol=1e-6)
        np.testing.assert_allclose(
            global_points_to_ego(global_points, self.ego2global), points, atol=1e-6)

    def test_normalized_points_are_denormalized_before_global_conversion(self):
        normalized = np.array([[[0.0, 0.0], [1.0, 1.0]]], dtype=np.float32)
        pc_range = [-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]
        ego_points = denormalize_ego_points(normalized, pc_range)
        np.testing.assert_allclose(ego_points, [[[-15.0, -30.0], [15.0, 30.0]]])
        global_points = ego_points_to_global(ego_points, self.ego2global)
        np.testing.assert_allclose(global_points, [[[40.0, -17.0], [-20.0, 13.0]]])

    @unittest.skipIf(torch is None, 'PyTorch is not installed in this environment.')
    def test_tensor_global_round_trip(self):
        points = torch.tensor([[[0.0, 0.0], [2.0, 3.0]]])
        global_points = ego_points_to_global(points, torch.from_numpy(self.ego2global))
        self.assertTrue(torch.allclose(
            global_points_to_ego(global_points, torch.from_numpy(self.ego2global)), points, atol=1e-6))

    def test_resample_and_reversed_chamfer(self):
        line = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
        sampled = resample_polyline(line, 5)
        np.testing.assert_allclose(sampled[0], line[0])
        np.testing.assert_allclose(sampled[-1], line[-1])
        self.assertAlmostEqual(symmetric_chamfer_distance(line, line[::-1]), 0.0, places=6)

    def test_fusion_merges_duplicate_but_not_parallel_dividers(self):
        first = GlobalVector(np.array([[0.0, 0.0], [10.0, 0.0]]), 0, 0.9, ('a',))
        duplicate = GlobalVector(np.array([[0.1, 0.0], [10.1, 0.0]]), 0, 0.8, ('b',))
        parallel = GlobalVector(np.array([[0.0, 1.5], [10.0, 1.5]]), 0, 0.9, ('c',))
        fused = DeterministicSceneFusion(chamfer_threshold=0.5, bbox_margin=2.0).fuse(
            [parallel, duplicate, first])
        self.assertEqual(len(fused), 2)
        self.assertEqual(sorted(feature.observation_count for feature in fused), [1, 2])
        merged = next(feature for feature in fused if feature.observation_count == 2)
        self.assertEqual(merged.source_frames, ('a', 'b'))


if __name__ == '__main__':
    unittest.main()
