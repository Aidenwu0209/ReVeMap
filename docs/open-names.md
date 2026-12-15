# 开放名称与精修地图

[文档目录](README.md) · [默认建图](run-rgbd.md) · [离场记忆](temporal-object-query.md)

基础流程把 VLM 名称和证据写入 `fused/instance_names.json`。本页演示另一种需求，即在已有的原生结果和精修地图上发布带名称的展示层。使用 `tools/` 中的独立命令前请切换到源码仓库根目录。

## 输入与输出

精修导出的 `map_labeled.ply` 以原始 RGB 着色，`semantic_id`、`instance_id`、`classes.json` 和 `panoptic.npz` 记录同一版实际展示结果。原生主点按顶点顺序保留身份。精修表面的不同分支使用各自的相机轨迹核对 RGB-D 观测。归档运行可通过 `--semantic-masks`、`--primary-trajectory` 和 `--secondary-trajectory` 指定对应证据，轨迹和掩膜均与原运行收据核对。

```bash
python tools/refine_rgb_conflicts.py --native /data/main/results --refined /data/tight \
    --sensor /data/scene.sens --semantic-masks /data/native/semantic --output /data/named
python tools/export_semantic_view.py --map /data/named --view objects --output /data/objects.ply
python tools/export_semantic_view.py --map /data/named --view native --output /data/original_names.ply
python tools/query_observed_names.py --map /data/named --name monitor --output /data/monitors.ply
python tools/query_observed_names.py --map /data/named --name monitor --include-related --output /data/display_candidates.ply
```

`tools/refine_rgb_conflicts.py` 的开放地图模式支持两个可选参数。使用 `--complete-boundaries` 时，已有子实例可从经过深度与遮挡检查的多个视角补齐表面。使用 `--observed-gap-terms` 时，未命名点可采用多个视角一致的自由文本名称，已有具体名称和刚分配给子实例的点受到保护。两个参数均需在原有 RGB-D 观察和物体掩膜的基础上使用。

## 根据新短语定位

如果要找的物体没有出现在原始提名中，也可以直接用英文短语在原始 RGB-D 观测上重新定位。下面的命令用 SAM3 逐帧查询该短语，要求至少三个视角支持同一测量点，并核对深度、颜色和视角位移。输出目录含匹配点云 `query_points.ply`、原地图行号与逐点票数，以及各帧掩膜。普通地图仍可同时用于其他查询。

```bash
python tools/locate_text_in_map.py --name "flat panel monitor" --native /data/main/results \
    --map /data/named --sensor /data/scene.sens --runtime /data/runtime.json --output /data/query_monitor
```

在点云查看器中以顶点颜色打开 `objects.ply`。每个点的颜色对应其可见类别。`benchmark_semantic_id` 与 `benchmark_instance_id` 保存同一点的 ScanNet20 精修结果。`native_source_instance_id` 在原始点前缀上连接到 `native_names.json` 中的命名记录。查询工具可同时找到当前可见类别和有多帧定位证据的自由名称，并报告两者各自的点数以及去重后点数。

`--view native` 在精修后的主图坐标上重现每个原始点的类别和实例。根 PLY 中的 `native_source_semantic_id` 保存原始类别编号，按 `native_classes.json` 解释。仅来自第二张重融地图的点以 -1 标出，原始 unknown 类仍用 0。这样可以直接找出某个原本正确的名称在哪些点被保留、覆盖或找回。

## 发现更多名称

对新场景，普通精修命令从原生运行中定位 `runtime.json`，也可通过 `--discovery-runtime /data/runtime.json` 显式指定。Qwen 从实拍 RGB 提名物体，SAM3 在相应帧定位名称，跨视角融合后写入普通 PLY 和全景数组。原图搬迁后可用 `--discovery-capture-root` 指定颜色图目录。已归档的首轮发现和补充观测分别通过 `--scene-objects` 与 `--supporting-scene-objects` 复用。实际使用的观测文件、模型调用和来源记在结果收据里。

对同一物体，两个相关名称必须在同一图像上给出高度重合的掩膜，才能合为一票，再由多个视角确认。例如 `screen` 和 `television` 可共同确认 `display`；查询工具也能按该物体实际观测到的词找到它。对于已在地图中定位的任意名称，只在至少三个视角支持、距同名同编号的两个原有点均不超过 6 cm 时补上表面，沿用原实例编号。门、窗和窗帘继续由原生观测保护。

要单独生成首轮发现档，可分别在 Qwen 和 SAM3 的环境中运行下列命令。逐实例自由名称的独立复核仍可由 `tools/ground_native_names.py` 生成，并通过 `--grounded-names` 载入。

```bash
python tools/discover_scene_objects.py --stage propose --native /data/main/results \
    --runtime /data/runtime.json --output /data/discovery
python tools/discover_scene_objects.py --stage segment --native /data/main/results \
    --runtime /data/runtime.json --output /data/discovery
```

## 对照记录

在 8 段 Orbbec 中，显示器与纸箱等物体在 172 个既定检查区共新增 2,370 个正确像素观测。原 142 场 ScanNet 的可见地图项目 PQ 从 46.574% 变为 46.552%，同期按登记同义词核对的原始名称净增 1,997 个正确点。完整屏面和部分小物体仍有漏识别。[分组结果与实测查询](../verification/panoptic-native/open-object-recall/validation.json) · [逐场得分](../verification/panoptic-native/open-object-recall/per_scene.csv)
