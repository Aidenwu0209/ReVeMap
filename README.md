# ReVeMap

**简体中文** | [English](README.en.md)

ReVeMap 把 RGB-D 录制转换为可查询的三维语义地图。它先估计相机轨迹、重建几何，再将多个视角的 SAM3 掩膜关联为物体实例。视觉语言模型（VLM）根据物体裁图补充开放词汇名称。你可以在地图中查找物体、查询空间关系，或按时间回查已保存的观测。

**[模块与数据流](docs/pipeline.md) · [全部文档与命令](docs/README.md) · [R18 多视角复核](docs/rgbd-observation-review.md)**

## 完整建图流程

同一段 RGB-D 录制提供两组几何观测。主图精修调整物体边界与位姿，辅助轨迹重建主图漏掉的表面。两组结果按实例对应关系合并，经过筛选后，R18 回到原始彩色与深度观测复核类别和实例归属。

[![从 RGB-D 观测到复核地图和查询的完整流程](figures/revemap-pipeline.png)](figures/revemap-pipeline.md)

| 模块 | 处理结果 | 实现 |
| --- | --- | --- |
| 01–20 · A | 多视角融合后，以已有实例为锚点补面。命令行默认发布此图并构建场景图。设备页还可开启未知区域补标。 | [建图调度](src/pose_pipeline/semantic_runtime/pipeline.py) · [补面](src/pose_pipeline/semantic_runtime/completion.py) |
| 21–26 · B | OneFormer3D 和 PTv3 精修主图标签与边界，MASt3R 闭环约束参与联合位姿优化。 | [投票与边界](verification/panoptic-native/ptv3-surface.md) · [联合位姿](verification/panoptic-native/joint-geometry.md) |
| 27–31 · C | 对齐 ORB-SLAM3 与原始估计轨迹，按半幅位姿重建辅助表面，匹配实例并筛选新增实测点。 | [辅助重建](tools/build_orb_half_surface.py) · [补点](tools/fuse_complementary_surfaces.py) · [筛选](tools/guard_added_instances.py) |
| 32–36 · D | 配准两路观测，复核类别与实例归属。发布后用这份图重建场景图并查询。 | [R18](tools/run_track_binding.py) · [场景图](src/pose_pipeline/scene_graph.py) |

B 至 D 的源码工具需要额外模型、原始观测和配准清单，见[模块与运行说明](docs/pipeline.md#scannet-离线精修)。单独执行 `revemap run-sam3` 默认发布 A，并为这份地图构建场景图。

## 选择入口

| 你要做什么 | 入口 | 输出 |
|---|---|---|
| 验证安装和查询 | `revemap demo` | 合成地图与场景图 |
| 连接 Orbbec 或 iPad | [`revemap gui`](docs/capture-and-query.md) | 录制、建图和可回看的扫描记录 |
| 只重建几何 | [`revemap run-rgbd`](docs/run-rgbd.md#只重建几何) | 估计轨迹与几何点云 |
| 从已有录制建立语义地图 | [`revemap run-sam3`](docs/run-rgbd.md) | 带物体编号的点云、名称证据和清单 |
| 查看独立发布的开放地图 | [`revemap review`](docs/capture-and-query.md#windows-与-ipad-地图回看) | 浏览器中的 RGB、语义和实例视图 |
| 回查离场物体 | [`revemap query-memory`](docs/temporal-object-query.md) | 指定帧或时刻以前的观察记录 |

## 快速验证

使用 Python 3.11 或 3.12。在仓库根目录创建环境，以下安装示例适用于 Linux 或 macOS。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
revemap --help
revemap demo --output outputs/synthetic-demo
revemap query-scene --graph outputs/synthetic-demo/scene_graph.json --label 椅子
revemap query-scene --graph outputs/synthetic-demo/scene_graph.json --label cup --relation supported_by --reference-id 1
```

Windows PowerShell 可用 `py -3.12 -m venv .venv` 创建环境，再用 `.\.venv\Scripts\Activate.ps1` 激活，从上面的安装命令继续。

示例中桌子为实例 1，杯子为实例 2，椅子为实例 3。第二次查询应找到桌上的杯子。示例只验证安装、文件读取和查询，不运行真实模型。再次运行请换用新的输出目录。

## 原始 RGB-D 建图

将[运行配置示例](configs/semantic_runtime.example.json)复制为 `configs/semantic_runtime.local.json`，按[运行指南](docs/run-rgbd.md)配置外部模型、解释器与 RGB-D 清单。基础安装不含模型权重。

```bash
revemap run-sam3 --manifest /absolute/path/to/manifest.json \
  --runtime configs/semantic_runtime.local.json --output outputs/run-stride
revemap query-scene --graph outputs/run-stride/scene_graph.json --question '有几把椅子'
```

命令行默认开启 VLM 命名和锚定几何补面。建图完成后，按 `COMPLETE.json` 的 `artifacts` 字段找到[最终地图清单](docs/pipeline.md#如何找到最终地图)。涉及物体身份时，请同时保留类别表和名称证据。

### CPU 并行与阶段调度

| 设置 | 控制范围 |
| --- | --- |
| [实例匹配](src/pose_pipeline/instance_association.py)和[锚定补面](src/pose_pipeline/semantic_runtime/completion.py) | 两种调度模式都用 SciPy `workers=-1` 并行执行批量最近邻查询。实例候选顺序不变，双向覆盖率只统计距离严格小于 5 cm 的点。 |
| [阶段调度](src/pose_pipeline/semantic_runtime/pipeline.py) | `run-sam3` 默认 `--schedule parallel`，允许几何融合与分割、实例融合与命名分别重叠执行。图形界面默认 `serial`，依次运行各阶段。 |
| 位姿图 | `run-rgbd --graph-threads` 只设置位姿图阶段的线程数。融合进程沿用启动环境中的 OpenMP、MKL 和 OpenBLAS 设置。 |

在安装了开发依赖的环境下运行 `python -m pytest -q tests/test_fusion_threads.py`，可以检查线程设置的传递和 5 cm 边界条件。实际耗时还取决于点云规模、硬件和同时运行的任务。

## 场景图与查询

[设备采集、空间查询和 HTTP 接口](docs/capture-and-query.md)说明如何查看实例、处理重名物体和导出结果。静态场景图描述地图中物体的关系。离场记忆依赖按时间保存的实际观测，需另外生成[查询时间线](docs/temporal-object-query.md)。

## 可选复核与评价

* [R18 观测复核](docs/rgbd-observation-review.md)需要已配准的开放地图、原始传感器文件和遮罩索引。它独立执行相机纠偏、原始遮罩细分和多视角关联。
* [开放名称与精修](docs/open-names.md)说明如何保留原有类别和自由名称，按新短语重新定位物体。
* [结果与评价](docs/evaluation.md)说明如何导出 ScanNet CD/PQ 输入。评测词表只用于导出和计分。
* [历史性能与实验记录](docs/experiments.md)保留历次测试条件、结果和限制。验证当前源码可运行 `python -m pytest -q` 和 `python -m build`。
