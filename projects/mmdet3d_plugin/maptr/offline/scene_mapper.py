"""Offline, scene-local bidirectional MapTR inference and fusion runner."""

from collections import defaultdict
from typing import Callable, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import torch

from .geometry import (
    DeterministicSceneFusion,
    GlobalVector,
    denormalize_ego_points,
    ego_points_to_global,
    frame_predictions_to_global,
)


class OfflineSceneMapper:
    """Build one global map from an ordered sequence of single-frame inputs.

    The runner owns all temporal state.  This prevents query memory from
    crossing unrelated scenes or DataLoader iterations.  A frame callback must
    run the detector/head for exactly one frame and return the head output
    dictionary containing ``all_cls_scores`` and ``all_pts_preds``.
    """

    def __init__(self, head, max_track_vectors=20, fusion=None,
                 score_threshold=0.05, detach_track_memory=True):
        self.head = head
        self.max_track_vectors = int(max_track_vectors)
        self.fusion = fusion or DeterministicSceneFusion(min_score=score_threshold)
        self.score_threshold = float(score_threshold)
        self.detach_track_memory = bool(detach_track_memory)

    @staticmethod
    def _require_frame_contract(frame):
        required = {'scene_token', 'frame_idx', 'ego2global'}
        missing = required - set(frame)
        if missing:
            raise KeyError('Offline frame is missing: {}'.format(', '.join(sorted(missing))))
        transform = np.asarray(frame['ego2global'])
        if transform.shape != (4, 4):
            raise ValueError('frame ego2global must have shape [4, 4].')

    @classmethod
    def validate_scene(cls, frames):
        """Return frames in strict temporal order after validating one scene."""
        if not frames:
            return []
        for frame in frames:
            cls._require_frame_contract(frame)
        scene_tokens = {frame['scene_token'] for frame in frames}
        if len(scene_tokens) != 1:
            raise ValueError('OfflineSceneMapper accepts exactly one scene at a time.')
        ordered = sorted(frames, key=lambda frame: (frame['frame_idx'], frame.get('timestamp', 0)))
        indices = [frame['frame_idx'] for frame in ordered]
        if len(set(indices)) != len(indices):
            raise ValueError('frame_idx values must be unique within a scene.')
        return ordered

    def _propagate_memory(self, memory, source_ego2global, target_ego2global):
        if memory is None:
            return None
        references = memory['reference_points']
        pc_range = self.head.pc_range
        width = pc_range[3] - pc_range[0]
        height = pc_range[4] - pc_range[1]
        local = references.detach().clone()
        local[..., 0] = local[..., 0] * width + pc_range[0]
        local[..., 1] = local[..., 1] * height + pc_range[1]
        source_transform = torch.as_tensor(
            source_ego2global, device=local.device, dtype=local.dtype)
        target_transform = torch.as_tensor(
            target_ego2global, device=local.device, dtype=local.dtype)
        zeros = torch.zeros_like(local[..., :1])
        ones = torch.ones_like(local[..., :1])
        homogeneous = torch.cat([local, zeros, ones], dim=-1)
        global_points = homogeneous @ source_transform.transpose(0, 1)
        target_points = global_points @ torch.linalg.inv(target_transform).transpose(0, 1)
        propagated = target_points[..., :2]
        propagated[..., 0] = (propagated[..., 0] - pc_range[0]) / width
        propagated[..., 1] = (propagated[..., 1] - pc_range[1]) / height
        result = dict(memory)
        result['reference_points'] = propagated.clamp(0.0, 1.0)
        return result

    def _vectors_from_outputs(self, outputs, frame):
        logits = outputs['all_cls_scores'][-1][0]
        normalized_points = outputs['all_pts_preds'][-1][0]
        scores, labels = logits.sigmoid().max(dim=-1)
        keep = scores >= self.score_threshold
        if not keep.any():
            return []
        points = denormalize_ego_points(normalized_points[keep], self.head.pc_range)
        return frame_predictions_to_global(
            points.detach().cpu().numpy(),
            labels[keep].detach().cpu().numpy(),
            scores[keep].detach().cpu().numpy(),
            frame['ego2global'],
            frame['sample_idx'])

    def _run_direction(self, frames, infer_frame, direction):
        observations = []
        memory = None
        source_pose = None
        for frame in frames:
            if memory is not None:
                memory = self._propagate_memory(memory, source_pose, frame['ego2global'])
            outputs = infer_frame(frame, memory)
            if not isinstance(outputs, Mapping):
                raise TypeError('infer_frame must return a MapTR head output mapping.')
            observations.extend(self._vectors_from_outputs(outputs, frame))
            memory = self.head.build_track_memory(
                outputs, self.max_track_vectors, detach=self.detach_track_memory)
            source_pose = frame['ego2global']
        return observations

    def reconstruct_scene(self, frames, infer_frame):
        """Run forward/backward temporal propagation and deterministic fusion."""
        frames = self.validate_scene(frames)
        if not frames:
            return []
        forward = self._run_direction(frames, infer_frame, direction='forward')
        backward = self._run_direction(list(reversed(frames)), infer_frame, direction='backward')
        return self.fusion.fuse(forward + backward)


def scene_features_to_json(scene_token, features):
    """Serialize deterministic fused vectors without framework-specific types."""
    return {
        'scene_token': scene_token,
        'features': [
            {
                'label': feature.label,
                'coordinates': feature.points.tolist(),
                'confidence': feature.score,
                'source_frames': list(feature.source_frames),
                'observation_count': feature.observation_count,
            }
            for feature in features
        ],
    }
