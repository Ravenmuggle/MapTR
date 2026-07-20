# 离线 Scene 级全局建图（第一阶段）

本阶段将 MapTR 的局部帧预测组织成每个 NuScenes scene 一份全局坐标矢量地图。保留 `divider`、`ped_crossing`、`boundary` 三类，目标是离线精度而不是实时性。

## 数据合同

`CustomNuScenesLocalMapDataset.get_scene_frames(scene_token)` 返回严格按 `frame_idx`、`timestamp` 排序的帧合同。每帧至少包括：

- `sample_idx`、`scene_token`、`frame_idx`、`timestamp`
- `prev_idx`、`next_idx`
- 显式 ego→global 齐次变换 `ego2global`（4×4）

不要将普通训练 DataLoader 的迭代顺序作为时序顺序。普通训练仍使用其原有的随机队列策略；离线运行器独立拥有 scene-local 状态，因此不会跨 batch 或跨 scene 泄漏查询记忆。

## 查询传播

`MapTRHead.build_track_memory()` 只选择完整的矢量组：状态形状为 `[K, num_pts_per_vec, ...]`。在 `instance_pts` 模式中，每个保留 vector 会连同全部 point queries 一起传播，始终保持：

```python
num_decoder_queries == num_vec * num_pts_per_vec
num_reference_points == num_decoder_queries
```

`OfflineSceneMapper` 以前后两个方向各遍历一次 scene。传播 anchor 使用：

```text
source ego -> global -> target ego
```

然后由当前 anchor 的归一化参考点生成确定性的、无参数的 Fourier query positional embedding；不会复用历史帧的位置 embedding，也不会依赖训练路径未覆盖的随机参数。默认 `detach_track_memory=True`，用于控制离线序列训练/推理的计算图与显存边界。

## 全局融合

`DeterministicSceneFusion` 将每帧预测的归一化 MapTR 点先按 `pc_range` 反归一化为米制 ego XY，再转成 global XY，并按类别、包围盒邻近和对称 Chamfer 距离进行稳定聚类。融合结果包含：

- 类别与置信度
- 重采样后的全局坐标
- `source_frames`
- `observation_count`

当前第一阶段仅做保守的几何去重与加权融合；不会把仅相邻的平行 divider 合并。拓扑端点连接、类别特定 polygon/闭环规则以及 scene-global 指标将在后续阶段实现。

## 可执行离线推理

[`tools/maptr/offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py) 将配置、checkpoint、测试集和场景 runner 串联为单进程单 GPU 的离线重建流程：每个 scene 以严格时间顺序执行前向和反向 pass，并在输出目录写入一份 JSON。

```bash
python tools/maptr/offline_scene_infer.py \
  projects/configs/maptr/maptr_tiny_r50_24e.py \
  work_dirs/maptr/latest.pth \
  work_dirs/offline_scene_maps
```

仅重建一个 scene（建议先做冒烟验证）：

```bash
python tools/maptr/offline_scene_infer.py \
  projects/configs/maptr/maptr_tiny_r50_24e.py \
  work_dirs/maptr/latest.pth \
  work_dirs/offline_scene_maps \
  --scene-token SCENE_TOKEN --max-scenes 1
```

输出文件名为 `<scene_token>.json`，格式包含每个 fused vector 的全局 XY `coordinates`、类别 `label`、置信度、`source_frames` 与 `observation_count`。该脚本不支持把同一个 scene 分发到多进程：query memory 必须始终属于一个前向/反向 scene pass。

推理参数由 [`offline_scene_mapping`](../projects/configs/maptr/maptr_tiny_r50_24e.py) 控制；正常训练与既有逐帧评估会忽略该配置块。可通过 `--cfg-options` 覆盖，例如：

```bash
--cfg-options offline_scene_mapping.max_track_vectors=30 \
  offline_scene_mapping.fusion.chamfer_threshold=0.8
```

脚本经 [`MapTR.offline_forward_frame()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py:375) 调用 raw head output，而不是 [`MapTR.forward_test()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py:296)，因此不会修改模型的 `prev_frame_info`。所有时序 query state 仅由 `OfflineSceneMapper` 管理。

## 验证

NumPy 几何和融合单测：

```bash
python projects/mmdet3d_plugin/maptr/offline/test_geometry.py
```

该测试覆盖 ego/global 往返、归一化 MapTR 点的反归一化尺度、重采样、反向 polyline Chamfer 不变性、重复观测融合，以及平行 divider 不误合并。
