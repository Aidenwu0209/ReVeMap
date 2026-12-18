# ReVeMap 流程与模块接口

[项目首页](../README.md) · [文档目录](README.md) · [完整建图流程图](../figures/revemap-pipeline.md) · [ScanNet 离线精修](#scannet-离线精修)

总图从同一段 RGB-D 录制开始，依次展示全帧几何、语义融合、两路表面重建、实例复核与查询。A、B、C、D 是同一流程中可以保存和核对的四份地图。箭头表示主要数据依赖。各入口执行到哪一步，取决于所选命令和提供的模型、观测与标定。

[![从 RGB-D 观测到 R18 复核地图与查询的 36 个模块](../figures/revemap-pipeline.png)](../figures/revemap-pipeline.md)

## 入口与默认值

| 选择 | 命令行建图 | 统一设备页 |
|---|---|---|
| 启动 | `revemap run-sam3` | `revemap gui` 或 `revemap-gui` |
| 输入 | 已有 RGB-D 清单 | USB、无线 Orbbec、iPad 或回放 |
| 调度 | `parallel` | 初始为 `serial` |
| 名称模型 | `qwen3vl_2b_bf16` | 初始为 `qwen3vl_2b_nf4`，可切换 |
| 未知区域补标 | 不在此命令中执行 | 页面默认勾选，可关闭 |
| 锚定几何补面 | `anchored`，可传 `--map-completion off` | 由设备处理进程在补标之后统一执行 |
| 场景图 | 发布后自动写入 `<output>/scene_graph.json` | 处理完成后自动写入 `pipeline/scene_graph.json` |
| 阶段复用 | 显式开启检查点 | 重新处理时尝试复用已校验阶段 |

未设置预算时，默认从首帧起每 5 帧选一个语义视角，并保留末帧。`view_selection/VIEW_PLAN.json` 记录实际选择。几何融合使用全帧。实例策略默认 `legacy`。设备页的初始配置、用户当次选择和独立调用 `live_semantic` 的参数分开管理。直接调用后者时需要显式传入 `--refine` 才会补标。运行记录比示例命令更能说明某一轮实际使用的选项。

## 主流程

表中相对路径以本次运行的输出目录为基准。设备模式使用本次处理尝试的 `pipeline/` 目录。35 的场景图随基础建图生成，查询和评估导出按需执行。

| 编号 | 模块 | 读取 | 处理 | 交付 | 源码入口 |
|---|---|---|---|---|---|
| 01–04 | 采集与校验 | 彩色图、深度、内参、时间戳 | 组织同步观测，校验帧和输入来源 | `rgbd_sequence_manifest.v1` 清单 | [contracts.py](../src/pose_pipeline/contracts.py) |
| 05–07 | 相机位姿 | RGB-D 清单 | DROID-W 跟踪，优化位姿图，回填非关键帧 | `mapping/refill/trajectory.json` | [rgbd_mapping.py](../src/pose_pipeline/rgbd_mapping.py) |
| 08 | 几何重建 | 全帧 RGB-D 和估计位姿 | TSDF 融合，记录点云和可用网格 | `mapping/mapping_result.json` 的 `final_cloud` | [rgbd_refusion.py](../src/reconstruction/rgbd_refusion.py) |
| 09–10 | 物体分割 | 选定视角、SAM3 提示词 | 分割掩膜，保存置信度和命名裁图 | `semantic/FRAMES.json`、`semantic/frames/*.npz`、`semantic/CROP_TASKS.json` | [worker.py](../src/pose_pipeline/semantic_runtime/worker.py) |
| 11 | 实例关联与融合 | 几何点云、位姿、深度和掩膜 | 核对可见性，跨视角合并实例与语义投票 | `fused/export/map_labeled.ply`、`fused/classes.json`、`fused/map_labels.npz`、`fused/projection_*.npz` | [fusion.py](../src/pose_pipeline/semantic_runtime/fusion.py) |
| 12 | 开放命名 | 10 的裁图任务 | 由所选 VLM 提供自由文本名称 | `semantic/vlm/response_*.json` 与汇总 `semantic/vlm/RECORDS.json` | [vlm.py](../src/pose_pipeline/semantic_runtime/vlm.py) |
| 13 | 名称回填 | 11 的实例投影、12 的命名证据 | 聚合不同帧的支持，保留拒绝记录 | `fused/instance_names.json`、`fused/NAME_REJECTIONS.json` | [backfill.py](../src/pose_pipeline/semantic_runtime/backfill.py) |
| 14–20 | 未知区域补标与锚定补面 | 11 的基图或补标图、10 的掩膜、位姿与深度、13 的名称证据 | 按设置补面，检查输入与输出，登记最终地图 | 最终 PLY 和 `ARTIFACTS.json` | [pipeline.py](../src/pose_pipeline/semantic_runtime/pipeline.py) |
| 35–36 | 物体关系 | 完成的地图、类别、名称和可用的方向依据 | 自动构建实例节点与空间边，按条件查询 | `scene_graph.json` 和查询答案 | [命令行](../src/pose_pipeline/semantic_runtime/__main__.py) · [设备页](../src/pose_pipeline/device_gui.py) · [场景图](../src/pose_pipeline/scene_graph.py) |
| 评估 | 评估导出 | 绑定观测和轨迹的 ScanNet 结果 | 转到首帧相机坐标，按评价词表导出同序数组 | `frame0_prediction.ply`、`semantic.npy`、`instance.npy` | [evaluation_export.py](../src/pose_pipeline/evaluation_export.py) |

**阶段调度**　使用 `parallel` 时，07 的回填完成后，08 的几何融合可与 09–10 的选帧和分割重叠。几何与分割都完成后，11 的实例融合可以与 12 的命名重叠。`serial` 先执行 12，再执行 11。13 汇总两者。使用 `--vlm none` 可跳过 VLM。

**从名称回填到补面**　设备页开启未知区域补标时，14–19 依次[对齐输入](../src/pose_pipeline/live_semantic.py)、准备候选、命名、决策、定位和写回标签。20 读取基图或补标图、观测深度、位姿与掩膜，将已有实例扩展到有多视角支持的表面。默认入口在此发布地图。完整精修继续执行 21–33，随后在 34–36 使用复核结果发布和查询。

## ScanNet 离线精修

图中 B 至 D 使用源码仓库中的工具。运行时需要原始传感器文件、配套模型、相机轨迹与观测索引。`run-sam3` 单独执行时不会自动启动这些工具。

[三维模型与环境](../verification/panoptic-native/README.md) · [双表面重建步骤](../verification/panoptic-native/complementary-surfaces.md#复现流程)

| 阶段 | 输入与处理 | 交给下游的结果 |
| --- | --- | --- |
| A　锚定补面 | 使用 20 的[补面模块](../src/pose_pipeline/semantic_runtime/completion.py)，将已有实例的编号扩展到多视角深度支持的表面。若开启未知区域补标，先完成补标。 | 从[最终地图清单](#如何找到最终地图)读取点云及对应类别表。保留估计轨迹、原始 RGB-D 和 SAM3 掩膜索引。 |
| B　21–26 主图精修 | 用同一次采集的 `.sens`、估计轨迹和 A 的点云[重融彩色网格](../tools/reintegrate_scannet_rgbd.py)。经 [OneFormer3D 四视角投票、PTv3 表面扩展和边界重分配](../verification/panoptic-native/ptv3-surface.md#三维语义扩展和争议边界重分配)后，将 MASt3R 闭环测量用于[联合位姿图优化](../verification/panoptic-native/joint-geometry.md)。 | 联合优化的 `map_labeled.ply` 沿用边界精修的 `classes.json`。继续执行 C 时，在 `apply` 步骤加 [`--save-trajectory`](../tools/refine_scannet_loop_geometry.py) 保存校正后的主轨迹。 |
| C　27–31 双表面筛选 | 将同一录制的 ORB-SLAM3 轨迹与 A 的估计轨迹对齐，用两者之间的[半幅位姿重融辅助表面](../verification/panoptic-native/orb-half-surface.md)，单独运行 OneFormer3D。根据对应点[匹配 B 与辅助表面的实例并补点](../tools/fuse_complementary_surfaces.py)，再结合两条轨迹与实测深度，用 [`--surface-policy tight` 筛选新增实例和几何](../verification/panoptic-native/surface-guards/README.md#从已完成的-revemap-重建运行)。 | 筛选目录中的 `map_labeled.ply`、`classes.json` 和 `result.json`。保留主图和辅助表面的顶点范围及各自的观测轨迹。 |
| D　32–33 多视角复核 | 按 [R18 输入约定](rgbd-observation-review.md#输入清单)准备点云字段、地图与原始掩膜的类别表、原始传感器文件、掩膜索引和配准数据。单独运行[完整复核工具](../tools/run_track_binding.py)，核验主相机位姿，细分掩膜并重新判断跨视角实例归属。 | [复核目录](rgbd-observation-review.md#复核和发布)保留点的坐标与次序，更新语义和实例编号。`primary_poses.npz` 另存主相机纠偏结果，`changes.npz` 记录标签变化。 |

**网格与配准**　B 的重融网格与 C 的[辅助网格](../tools/orb_rgbd/geometry.py)都使用 2 cm 体素。两者的分辨率与 A 的原生 TSDF 设置分开。D 需要把主图点对应回原始观测坐标，并为辅助点提供对应轨迹。C 的 PLY 本身无法提供完整配准信息。已有符合要求的配准地图也可直接进入 D。准备好独立的复核清单后，从仓库根目录执行下列命令，输出目录须为新目录。

```bash
python tools/run_track_binding.py /path/to/registration/manifest.json reviewed/ROOM --review-rgbd
```

**查询与评价**　为每份地图保留独立输出目录和匹配的类别表。查看 D 的结果或重建其场景图时，按[复核后的回看与查询](rgbd-observation-review.md#回看关系与历史记录)指定新目录。比较各阶段时，统一评价词表、对齐轨迹和距离采样方法。区分[原生结果的评估导出](evaluation.md)与 [ScanNet20 全分辨率评分](../verification/panoptic-native/full-domain-scoring.md)。

## 如何找到最终地图

| 当前产物 | 应传给下游的内容 | 容易混淆的位置 |
|---|---|---|
| 命令行，开启补面 | `COMPLETE.json` 中的 `artifacts`，通常为根目录的 `ARTIFACTS.json` | `fused/` 里仍保留补面前的地图 |
| 命令行，关闭补面 | `COMPLETE.json` 中的 `artifacts`，指向 `fused/ARTIFACTS.json` | 根目录未必有第二份清单 |
| 设备处理完成 | 本次 `pipeline/GUI_RESULT.json` 与 `pipeline/ARTIFACTS.json` | 内层 `COMPLETE.json` 先于设备补标和补面完成 |
| 独立发布的开放地图 | 包含 `map_labeled.ply`、`classes.json` 与已完成 `result.json` 的场景目录 | 只有一份 PLY 无法核对名称、观测和地图版本 |
| 查询某时刻的记录 | 与对应地图哈希、场景名匹配的 `memory.json` | 更换地图后需要核验或重放旧观测 |

查看[命令行调度](../src/pose_pipeline/semantic_runtime/pipeline.py)、[设备发布](../src/pose_pipeline/live_semantic.py)、[清单解析](../src/pose_pipeline/artifacts.py)和[地图回看](../src/pose_pipeline/review_gui.py)。手动移动单个文件可能导致哈希或关联路径不匹配。

## 名称和编号各表示什么

| 字段或文件 | 表达的内容 | 使用边界 |
|---|---|---|
| `semantic_id` 和 `classes.json` | 点在当前地图上的类别 | 按这张地图自己的类别表解释 |
| `instance_id` | 同一张地图中的物理实例 | 不同地图的同号实例不能直接视为同一物体 |
| `instance_names.json` | 基础流程为具体实例找到的自由名称、帧和证据 | VLM 名称不会直接改写基础地图的 `semantic_id` |
| `grounded_name_id` 和 `grounded_names.json` | 部分开放地图中已定位到点的名称 | 仅在发布包携带可核验名称表时解析 |
| `track_id` | 某条历史查询中的观测轨迹 | 回查时同时指定场景、地图版本和查询时间 |
| `semantic.npy` 和 `instance.npy` | 为外部评价脚本重编码的数组 | 仅供评测，不覆盖展示地图或自由名称 |

基础 SAM3 使用[提示词配置](../configs/sam3_indoor_v1.json)。VLM 给实例补充开放名称。若物体尚未被定位，可在含原始观测的开放地图上进行[新短语定位](open-names.md#根据新短语定位)。空间查询仍受[查询语法](capture-and-query.md#场景图与查询)约束。

## 按需要加入的分支

| 分支 | 从哪里接入 | 写到哪里 | 下游如何使用 |
|---|---|---|---|
| [未知区域补标](../src/pose_pipeline/semantic_runtime/refinement/) | 07 后，设备页开启补标 | 独立精修目录 | 设备进程用精修结果进入 08 |
| [锚定几何补面](../src/pose_pipeline/semantic_runtime/completion.py) | 08 的既有实例和深度观测 | `completion/map_labeled.ply` | 由最终清单引用，设备模式只执行一次 |
| [R18 观测复核](rgbd-observation-review.md) | 已按复核清单配准的地图、掩膜索引和传感器文件 | 新的复核目录与独立的主相机位姿文件 | 凭 `result.json` 回看，重建场景图并按需重放记忆 |
| [观测关系](observed-relations.md) | 已发布的开放地图与注册视角 | 独立的观测关系图 | 用 `query-scene` 查询 |
| [离场记忆](temporal-object-query.md) | 物体查询的逐帧观测和场景版本 | `memory.json` | 用 `query-memory` 或 `review --memory` 回查 |
| [三维精修与原生对照](open-names.md) | 已有原生和精修结果 | 新的展示地图 | 分开保存开放名称与评估编号 |

R18、物体关系复核和离场记忆各有独立输入。仅运行 `run-sam3` 不会自动生成这三套实验结果。现有 CPU 研究工具按任务归类在[文档目录](README.md)，无需按照文件名或实验轮次逐一运行。

## 遇到异常时先查哪一层

| 现象 | 先查文件 | 判断和下一步 |
|---|---|---|
| 看得到物体，三维地图里却没有 | `view_selection/VIEW_PLAN.json` 和 `semantic/FRAMES.json` | 先看相关帧是否入选并产出掩膜，再检查 `fused/PROJECTIONS.json` 的深度一致点数 |
| 笔记本和桌子共用一个编号 | 对应帧的 `semantic/frames/*.npz` 和 `fused/projection_*.npz` | 检查二维掩膜是否已粘连。若二维分开，沿点索引查 `fused/MULTIVIEW.json` 和三维编号，改名无法拆分实例 |
| 有实例，名称却是 `unknown` | `semantic/vlm/response_*.json`、`fused/NAME_REJECTIONS.json` | 先确认启用了命名。单次裁图需有至少 30 个投影点归属同一实例，占比至少 65%。同一有效名称需至少两帧支持且票数独占第一 |
| 设备页和手动回看的点数不同 | `pipeline/GUI_RESULT.json` 和最终 `ARTIFACTS.json` | 比较两处引用的地图哈希，排查是否读到了补标或补面之前的版本 |
| 能查到物体，查不到上下关系 | `scene_graph.json` 的 `world_up` | 检查地面与轨迹证据，只在方向已知时手动指定向上向量 |
| 复核后历史查询失效 | 原始查询收据和新旧地图的 `result.json` | 核对场景名、传感器和顶点一致性，再按[重放步骤](rgbd-observation-review.md#回看关系与历史记录)生成匹配新地图的记忆 |

## 维护模块时如何同步

* 新增命令时，在[命令行入口](../src/revemap/cli.py)注册，并更新[命令速查表](README.md#命令行速查)。独立解析参数的工具通过同一张注册表提供帮助和分发。
* 新增处理阶段时，按主流程表说明读取、处理、交付和源码入口。依赖关系有变化时，同步更新[可编辑图](../figures/revemap-pipeline.mmd)、[内嵌图](../figures/revemap-pipeline.md)和静态图。
* 改变地图内容时，写入独立输出并更新对应的清单。对依赖点序或实例编号的产物逐项核验。旧图和旧记忆需要重新匹配。
* 在完整源码目录运行 `python -m pytest -q tests/test_documentation_links.py tests/test_command_routes.py tests/test_name_backfill_contract.py tests/test_review_publication.py` 可检查文档导航、命令分发、名称投票及复核地图与下游的连接。
