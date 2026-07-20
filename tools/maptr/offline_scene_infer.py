#!/usr/bin/env python3
"""Run MapTR offline, bidirectional scene-level reconstruction.

This entrypoint deliberately runs one scene on one process/GPU.  A scene owns
its query memory, so distributing frames from the same scene across workers is
not supported.
"""

import argparse
import copy
import importlib
import json
import os
import os.path as osp

import torch
from mmcv import Config, DictAction
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint, wrap_fp16_model
from mmdet.datasets import replace_ImageToTensor
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

from projects.mmdet3d_plugin.maptr.offline import (
    DeterministicSceneFusion,
    scene_features_to_json,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Build one global vector map JSON artifact per NuScenes scene.')
    parser.add_argument('config', help='MapTR config file path')
    parser.add_argument('checkpoint', help='Model checkpoint path')
    parser.add_argument('out_dir', help='Directory for per-scene JSON artifacts')
    parser.add_argument('--scene-token', action='append', dest='scene_tokens',
                        help='Scene token to process. Repeat to select multiple scenes.')
    parser.add_argument('--max-scenes', type=int,
                        help='Process at most this many deterministic scenes.')
    parser.add_argument('--device', default='cuda:0',
                        help='Torch device; defaults to cuda:0.')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction,
                        help='Override config values using key=value pairs.')
    return parser.parse_args()


def import_plugin(config_path, cfg):
    """Import the configured plugin package so MapTR registries are populated."""
    if not cfg.get('plugin', False):
        return
    plugin_dir = cfg.get('plugin_dir', osp.dirname(config_path))
    module_path = osp.normpath(plugin_dir).replace(os.sep, '.').strip('.')
    importlib.import_module(module_path)


def configure_test_dataset(cfg):
    """Use the unaugmented test dataset with a single sample per model call."""
    test_cfg = cfg.data.test.copy()
    if not isinstance(test_cfg, dict):
        raise TypeError('Offline scene reconstruction requires one test dataset.')
    test_cfg.test_mode = True
    samples_per_gpu = test_cfg.pop('samples_per_gpu', 1)
    if samples_per_gpu != 1:
        test_cfg.pipeline = replace_ImageToTensor(test_cfg.pipeline)
    return build_dataset(test_cfg)


def build_loaded_model(cfg, checkpoint_path, device, dataset):
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    if cfg.get('fp16', None) is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, checkpoint_path, map_location='cpu')
    model.CLASSES = checkpoint.get('meta', {}).get('CLASSES', dataset.CLASSES)
    model.to(device)
    model.eval()
    return model


def unwrap_single(value):
    """Unwrap one MMDataContainer/scatter value without altering tensors."""
    while hasattr(value, 'data') and not torch.is_tensor(value):
        value = value.data
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
        while hasattr(value, 'data') and not torch.is_tensor(value):
            value = value.data
    return value


def unwrap_img_metas(value):
    """Convert MMDataContainer/scatter nesting into ``list[dict]`` for MapTR."""
    value = unwrap_single(value)
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], dict):
        return list(value)
    raise TypeError('Could not unpack one frame img_metas from the test pipeline.')


def prepare_frame_data(dataset, dataset_index, device):
    """Run the configured test pipeline and scatter exactly one frame to device."""
    sample = dataset[dataset_index]
    batch = collate([sample], samples_per_gpu=1)
    data = scatter(batch, [device])[0]
    return data


def make_infer_frame(model, dataset, device):
    """Build the OfflineSceneMapper callback with explicit one-frame batching."""
    def infer_frame(frame, track_memory):
        data = prepare_frame_data(dataset, frame['dataset_index'], device)
        img_metas = unwrap_img_metas(data.pop('img_metas'))
        # The offline runner propagates decoder queries, not BEV memory. Match
        # MapTR's first-frame BEV semantics by zeroing ego-motion inputs.
        img_metas = copy.deepcopy(img_metas)
        img_metas[0]['prev_bev_exists'] = False
        if 'can_bus' in img_metas[0]:
            img_metas[0]['can_bus'][:3] = 0
            img_metas[0]['can_bus'][-1] = 0
        image = unwrap_single(data.pop('img'))
        points = data.pop('points', None)
        if points is not None:
            points = unwrap_single(points)
        return model.offline_forward_frame(
            img=image,
            img_metas=img_metas,
            points=points,
            track_memory=track_memory)
    return infer_frame


def fusion_from_config(cfg):
    options = cfg.get('offline_scene_mapping', {}).get('fusion', {})
    return DeterministicSceneFusion(
        chamfer_threshold=options.get('chamfer_threshold', 1.0),
        bbox_margin=options.get('bbox_margin', 2.0),
        num_resample_points=options.get('num_resample_points', 64),
        min_score=options.get('min_score', 0.05))


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    import_plugin(args.config, cfg)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; select an available CUDA device.')

    dataset = configure_test_dataset(cfg)
    if not hasattr(dataset, 'iter_scene_frames'):
        raise TypeError('Test dataset must implement iter_scene_frames() for offline mapping.')
    model = build_loaded_model(cfg, args.checkpoint, args.device, dataset)
    options = cfg.get('offline_scene_mapping', {})
    mapper = model.build_offline_scene_mapper(
        max_track_vectors=options.get('max_track_vectors', 20),
        fusion=fusion_from_config(cfg),
        score_threshold=options.get('score_threshold', 0.05))
    infer_frame = make_infer_frame(model, dataset, args.device)

    os.makedirs(args.out_dir, exist_ok=True)
    scene_count = 0
    for frames in dataset.iter_scene_frames():
        if not frames:
            continue
        scene_token = frames[0]['scene_token']
        if args.scene_tokens and scene_token not in args.scene_tokens:
            continue
        features = mapper.reconstruct_scene(frames, infer_frame)
        output_path = osp.join(args.out_dir, '{}.json'.format(scene_token))
        with open(output_path, 'w', encoding='utf-8') as output_file:
            json.dump(scene_features_to_json(scene_token, features), output_file,
                      ensure_ascii=False, indent=2)
        print('Wrote {} fused vectors to {}'.format(len(features), output_path))
        scene_count += 1
        if args.max_scenes is not None and scene_count >= args.max_scenes:
            break
    if scene_count == 0:
        raise ValueError('No scenes matched the requested selection.')


if __name__ == '__main__':
    main()
