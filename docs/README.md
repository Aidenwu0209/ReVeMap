# ReVeMap 文档目录

[返回项目首页](../README.md) · [查看流程图](../figures/revemap-pipeline.md) · [查模块与文件](pipeline.md) · [按现象排查](pipeline.md#遇到异常时先查哪一层)

## 按输入选入口

| 现在手里有什么 | 第一步 | 下一步 |
|---|---|---|
| Python 环境，还没有相机 | [运行合成示例](../README.md#快速验证) | 用 `query-scene` 查询已知物体 |
| 相机、iPad 或可回放的录制 | [开启采集服务](capture-and-query.md) | [切换命名模型](live-naming-models.md) |
| 一份 RGB-D 清单 | [运行建图](run-rgbd.md) | [定位最终清单](pipeline.md#如何找到最终地图) |
| 一份完成的原生运行 | [生成场景图](capture-and-query.md#场景图与查询) | [评价与导出](evaluation.md) |
| 一个已发布的开放地图包 | [浏览与查询](capture-and-query.md#windows-与-ipad-地图回看) | [定位新名称](open-names.md) |
| 地图、相机配准、原始深度和遮罩 | [R18 联合复核](rgbd-observation-review.md) | [检查物体关系](observed-relations.md) |
| 历史查询或掩膜档案 | [回看时间线](temporal-object-query.md) | [查键盘定位来源](keyboard-evidence-query.md) |

## 按任务查找可选模块

下表按目标分组。同一行中的工具可以有不同的清单格式，运行前应查看对应的输入要求。

| 目标 | 参考文档 |
|---|---|
| 复核开放语义 | [多视角投票](cpu-view-consensus.md) · [双模型复核](heavy-rgbd-review.md) · [新增相机视角](additional-camera-review.md) |
| 改善实例归属 | [融合与补全策略](quality-optimization.md) · [开放地图融合](open-map-fusion.md) · [物体分离](../verification/observed-instance-separation/README.md) |
| 检查几何与补点 | [独立视角几何检查](geometric-addition-review.md) · [局部三维重建](object-depth-fusion.md) · [前景表面](observed-foreground.md) |
| 复核笔记本与承载面 | [铰接设备](hinged-device.md) · [键盘历史查询](keyboard-evidence-query.md) |
| 处理书架、门和窗帘 | [书架边界](shelf-boundary-review.md) · [OWLv2 证据](shelf-owl-review.md) · [帘布与物理门](curtain_support.md) |
| 结合场景结构 | [场景图融合](scenegraph-fusion-review.md) · [联合复核](joint-map-review.md) · [关系查询](observed-relations.md) |

## 命令行速查

每个子命令都可追加 `--help`。这些是 `revemap` 的公开入口。独立研究工具从仓库根目录通过 `python tools/…` 运行。

| 任务 | 子命令 |
|---|---|
| 安装与自检 | `demo`、`list-vlm-models`、`test-vlm` |
| 采集与建图 | `gui`、`run-rgbd`、`run-sam3` |
| 后处理 | `enhance-semantic`、`refine-semantic`、`split-observed-instances`、`filter-rgbd-surface`、`clean-pointcloud` |
| 回看与查询 | `review`、`build-scene-graph`、`query-scene`、`query-memory` |
| 评价 | `evaluate-semantic`、`export-scannet-evaluation` |

## 历史实验与复核记录

* [实验结果汇总](experiments.md) · [验证范围](validation.md) · [2026 年 9 月验收](acceptance-20260922.md)
* [SAM3 加载](performance-20260924.md) · [多场景耗时](performance-multiscene-20260924.md) · [服务部署](performance-deployment-20260924.md) · [CPU 线程](thread-benchmark-20260928.md) · [云端命名](cloud-vlm-20260924.md)
* [建图参数对照](../verification/develop-20261128/README.md) · [Orbbec 可见表面](../verification/orbbec-surface-visibility.md) · [空间关系首轮](../verification/scene-relations/README.md) · [关系复核](../verification/scene-relations/round2/README.md)
* [三维全景实验](../verification/panoptic-native/README.md) · [箱体边界](../verification/panoptic-native/box-boundaries.md) · [深度自由空间](../verification/panoptic-native/depth-free-space.md) · [补点与表面保护](../verification/panoptic-native/surface-guards/README.md)
