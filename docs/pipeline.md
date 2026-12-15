# ReVeMap 流程与模块接口

[项目首页](../README.md) · [文档目录](README.md) · [流程图源文件](../figures/revemap-pipeline.md)

先选入口，再沿产物找到下一个模块。下图以启用 VLM 和锚定补面的建图路径为例。两个并行分支在名称回填时汇合。地图发布后，空间查询和评估导出可各自运行。

![从 RGB-D 录制到场景图与评估导出](../figures/revemap-pipeline.png)

## 入口与默认值

| 选择 | 命令行建图 | 统一设备页 |
|---|---|---|
| 启动 | `revemap run-sam3` | `revemap gui` 或 `revemap-gui` |
| 输入 | 已有 RGB-D 清单 | USB、无线 Orbbec、iPad 或回放 |
| 调度 | `parallel` | 初始为 `serial` |
| 名称模型 | `qwen3vl_2b_bf16` | 初始为 `qwen3vl_2b_nf4`，可切换 |
| 未知区域补标 | 不在此命令中执行 | 页面默认勾选，可关闭 |
| 锚定几何补面 | `anchored`，可传 `--map-completion off` | 由设备处理进程在补标之后统一执行 |
| 场景图 | 发布后手动构建 | 设备后台处理结束时自动构建 |
| 阶段复用 | 显式开启检查点 | 重新处理时尝试复用已校验阶段 |

未设置预算时，默认从首帧起每 5 帧选一个语义视角，并保留末帧。`view_selection/VIEW_PLAN.json` 记录实际选择。几何融合使用全帧。实例策略默认 `legacy`。设备页的初始配置、用户当次选择和独立调用 `live_semantic` 的参数分开管理。直接调用后者时需要显式传入 `--refine` 才会补标。运行记录比示例命令更能说明某一轮实际使用的选项。

## 主流程

表中的相对路径以本次建图运行根目录为基准。09 和 10 是发布后的独立任务，写入各自指定的位置。设备模式的根目录在本次处理尝试的 `pipeline/` 内。编号和图中一致，表示职责与数据依赖。

| 编号 | 模块 | 读取 | 处理 | 交付 | 源码入口 |
|---|---|---|---|---|---|
| 01 | 采集与校验 | 彩色图、深度、内参、时间戳 | 组织同步观测，校验帧和输入来源 | `rgbd_sequence_manifest.v1` 清单 | [contracts.py](../src/pose_pipeline/contracts.py) |
| 02 | 相机位姿 | RGB-D 清单 | DROID-W 跟踪，优化位姿图，回填非关键帧 | `mapping/refill/trajectory.json` | [rgbd_mapping.py](../src/pose_pipeline/rgbd_mapping.py) |
| 03 | 几何重建 | 全帧 RGB-D 和估计位姿 | TSDF 融合，记录点云和可用网格 | `mapping/mapping_result.json` 的 `final_cloud` | [rgbd_refusion.py](../src/reconstruction/rgbd_refusion.py) |
| 04 | 物体分割 | 选定视角、SAM3 提示词 | 分割掩膜，保存置信度和命名裁图 | `semantic/FRAMES.json`、`semantic/frames/*.npz`、`semantic/CROP_TASKS.json` | [worker.py](../src/pose_pipeline/semantic_runtime/worker.py) |
| 05 | 实例关联与融合 | 几何点云、位姿、深度和掩膜 | 核对可见性，跨视角合并实例与语义投票 | `fused/export/map_labeled.ply`、`fused/classes.json`、`fused/map_labels.npz`、`fused/projection_*.npz` | [fusion.py](../src/pose_pipeline/semantic_runtime/fusion.py) |
| 06 | 开放命名 | 04 的裁图任务 | 由所选 VLM 提供自由文本名称 | `semantic/vlm/response_*.json` 与汇总 `semantic/vlm/RECORDS.json` | [vlm.py](../src/pose_pipeline/semantic_runtime/vlm.py) |
| 07 | 名称回填 | 05 的实例投影、06 的命名证据 | 聚合不同帧的支持，保留拒绝记录 | `fused/instance_names.json`、`fused/NAME_REJECTIONS.json` | [backfill.py](../src/pose_pipeline/semantic_runtime/backfill.py) |
| 08 | 地图发布 | 05 的基图或补标图、04 的掩膜、位姿与深度、07 的名称证据 | 按设置补面，检查输入与输出，登记最终地图 | 最终 PLY 和 `ARTIFACTS.json` | [pipeline.py](../src/pose_pipeline/semantic_runtime/pipeline.py) |
| 09 | 物体关系 | 完成的地图、类别、名称和可用的方向依据 | 构建实例节点与空间边，按条件查询 | `scene_graph.json` 和查询答案 | [scene_graph.py](../src/pose_pipeline/scene_graph.py) |
| 10 | 评估导出 | 绑定观测和轨迹的 ScanNet 结果 | 转到首帧相机坐标，按评价词表导出同序数组 | `frame0_prediction.ply`、`semantic.npy`、`instance.npy` | [evaluation_export.py](../src/pose_pipeline/evaluation_export.py) |

**什么时候可以并行**　02 的回填进程完成后，03 的 CPU 融合可以与 04 的选帧、分割重叠。SAM3 退出后，05 的 CPU 投票与 06 的命名可以重叠。07 需要等待两边完成。08 从 05 取基图、从 07 取名称，开启补面时还会读取 04 的掩膜和原始深度。使用 `--vlm none` 会跳过 VLM 推理，失去这一路自由命名证据。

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
| [R18 观测复核](rgbd-observation-review.md) | 具备配准、掩膜索引和传感器文件的开放地图 | 新的复核目录与独立的主相机位姿文件 | 凭 `result.json` 回看，重建场景图并按需重放记忆 |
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
