# ReVeMap

RGB-D 多视角语义建图、实例恢复与可解释对象查询。原始 RGB-D 用于轨迹估计和几何重建，SAM3 观察经过深度检查、多视角融合及实例关联后写入地图。VLM 名称默认作为观察元数据；可选 refinement 和离线 P2 有独立入口。

扫描设置支持在原版 Qwen3-VL-2B NF4 与全 34 层 GPU 的 Empero 4B Q8 之间切换。配置步骤和接口见[运行中切换对象命名模型](docs/live-naming-models.md)。

## Windows 与 iPad 地图回看

已发布的开放语义地图可在 CPU 工作站直接打开。解压地图包，选择包含各场景子目录的目录或某个单独场景。在项目环境运行以下命令。

```shell
revemap review "/path/to/extracted/maps"
```

浏览器可切换 RGB、语义和实例，搜索物体名称或编号，查询空间关系，导出完整点云或单个物体。预览每场最多 16 万点，导出保留原始分辨率。加载按帧封存的物体查询后，在“查看历史观测”输入帧号，可查看截至当时最后一次观察的帧与图像框。

```shell
revemap review "/path/to/extracted/maps" --memory "/path/to/query/memory.json"
```

自由文本查询可按录制帧号或采集时间回看对象的最后一次观测、原始图像和定位依据。接口见[按时间查询对象](docs/temporal-object-query.md)。

观察历史按最近实测帧排序；可填写轨迹编号，回看指定物体离开视野前的原图。空间查询区分“在正上方”“比它高”和“由它支撑”，例如 `find laptops supported by #27`。

`tools/refine_rgb_conflicts.py` 的开放地图模式支持两个可选参数。使用 `--complete-boundaries` 时，已有子实例可从经过深度与遮挡检查的多个视角补齐表面。使用 `--observed-gap-terms` 时，未命名点可采用多个视角一致的自由文本名称，已有具体名称和刚分配给子实例的点受到保护。两个参数均需在原有 RGB-D 观察和物体掩膜的基础上使用。

## 性能验证

SAM3 worker 复用固定文本特征，并以 mmap/assign 降低权重加载的 CPU 内存。[首轮 352 帧对照](docs/performance-20260924.md)后，新增 3 个 ScanNet 的 120 帧窗口和一段完整 1005 帧录制：SAM3 阶段耗时减少 6.28%–6.89%、进程峰值 RSS 降低约 41%，掩码、裁图和固定几何上的融合地图一致。VLM 批处理离线试验虽有提速，但出现名称变化，未启用。验证范围和瓶颈分析见 [多场景与 VLM 报告](docs/performance-multiscene-20260924.md)。

[云端 VLM 对照](docs/cloud-vlm-20260924.md)覆盖同一批 24 张裁图：DeepSeek Flash 非思考、4 并发为 6.60 s，本地 Qwen 热模型为 2.26 s（含初始化 7.10 s）；用户提供的 GPT-6 Sol 中转六组存在 26/144 次传输失败，且请求 `none` 回传为 `medium`。这轮只测试命名接口，未切换生产模型，也未建立 GT 精度结论。

[性能优化已发布](docs/performance-deployment-20260924.md)：PR #9 已合并并部署到 8765/8766 扫描服务。同一段 961 帧录制完整处理从 739.54 s 降至 709.41 s（本次重跑减少 4.1%），全部 SAM3 裁图、主 VLM 回答及补全前后最终地图保持一致。原始数据和旧 attempt 保留。

[融合与补全优化](docs/quality-optimization.md)提供显式 `--instance-policy verified`：保守碎片合并、纯 mask 候选扩展及补全判定修复。十场固定输入的平均 PQ 从 25.7143% 到 26.2599%；合并步骤精确加速 57.10%，不代表全流程提速。默认仍为 `legacy`，轨迹与 TSDF 保持原实现。

在已有开放地图上执行较重的 CPU 复核，可使用 [双模型 RGB-D 表面导出](docs/heavy-rgbd-review.md)。它用原始相机图核对开放标签，并把有几何支持的无编号点接到已观测实例。

新增的 CPU 场景图复核把几何表面、多机位掩膜和 SceneGraphFusion 的节点概率结合起来，对已有词和实例归属做第二次判断。物体关系查询和离场记忆可独立启用。[运行场景图复核](docs/scenegraph-fusion-review.md) · [查询受支持的关系](docs/observed-relations.md) · [回查离场物体](docs/temporal-object-query.md)

额外的 CPU 复核会从录制中选取之前没用过的机位，分别检查书架边缘与门上的织物，并将验证通过的语义修改合入同一张开放地图。键盘查询可返回当时的定位和更早的来源照片。[新增相机与地图合并](docs/additional-camera-review.md) · [书架边缘](docs/shelf-owl-review.md) · [窗帘与物理门](docs/curtain_support.md) · [键盘来源回查](docs/keyboard-evidence-query.md)

## CPU 安装与最小示例

需要 Python 3.11 或 3.12。以下示例不需要相机、GPU、模型权重或数据集。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
revemap --help
revemap demo --output outputs/synthetic-demo
revemap query-scene --graph outputs/synthetic-demo/scene_graph.json --label 椅子
revemap query-scene --graph outputs/synthetic-demo/scene_graph.json --label cup --relation supported_by --reference-id 1
```

示例生成三个人工几何对象：桌子 `1`、杯子 `2`、椅子 `3`。第二个查询应返回实例 `2`。`result.json` 明确标注 synthetic，`ARTIFACTS.json` 标注未绑定真实 RGB-D 来源。**示例只验证安装、产物读取及查询功能，不是模型推理结果或精度证据。** 输出目录必须不存在，避免覆盖已有结果。

## 原始 RGB-D 建图

`revemap run-sam3` 和 GUI 默认在融合、可选的 GUI 补标完成后执行 `--map-completion anchored`。多个视角的深度观测补充表面，SAM3 掩码把已有实例编号扩展到获得支持的点。运行目录的 `ARTIFACTS.json` 指向最终地图，基础融合结果保存在 `fused/`。使用 `--map-completion off` 可以运行基础流程。

开发分支可分别试用回填位姿验收、等预算深度选帧和历史掩码归属复核。[入口参数、实采验证与 ScanNet 逐房对照](verification/develop-20261128/README.md)

复制 `configs/semantic_runtime.example.json` 为被 Git 忽略的 `configs/semantic_runtime.local.json`，填写本机的 CPU/GPU/SAM3/VLM 解释器、DROID-W 源码、模型权重路径。外部 provider、权重和相机 SDK 不包含在本仓库，也不会由普通安装自动下载。CPU 几何运行环境另需安装 `.[geometry]`；其他模型环境按对应模型/provider 的安装要求独立准备。

图构建/位姿优化的 CPU 原生线程独立由 runtime 的 `"graph_threads": 2` 控制（旧配置缺省也为 2），或在 `revemap run-rgbd` 中使用 `--graph-threads 2`。该限制在图阶段内部对已加载的 BLAS/OpenMP 线程池生效，即使解释器启动脚本清除了线程环境变量也会应用；阶段结束后恢复原线程池设置。实际库线程数写入 `graph/result.json` 的 `native_thread_pools`，固定为单线程的库可能仍为 1。它不修改 DROID、SAM3 或 VLM 的 Torch 线程数。现有独立 CPU 环境也需安装 `threadpoolctl>=3.5,<4`。基于 [256 帧线程测试](docs/thread-benchmark-20260928.md)，默认保留 2，可按更大图的实测显式调整。

输入格式为 `rgbd_sequence_manifest.v1`，轨迹使用米制 `T_world_camera_m`。相机采集会生成清单；已有数据需通过 `pose_pipeline.contracts` 构建和验证，不能把数据集 GT 轨迹传入推理路径。

```bash
revemap run-sam3 \
  --manifest /absolute/path/to/manifest.json \
  --runtime configs/semantic_runtime.local.json \
  --output outputs/run-stride \
  --schedule serial --vlm none --stride 5
```

默认采用固定步长选帧。历史三场字节一致性验证覆盖基础融合 PLY；当前默认发布的点云还包含多视角深度补全结果。

下面的实验模式在最终回填轨迹可用后，用图像清晰度、有效深度比例和位姿差异选取语义帧；**几何重建仍使用全部原始帧**。

```bash
revemap run-sam3 \
  --manifest /absolute/path/to/manifest.json \
  --runtime configs/semantic_runtime.local.json \
  --output outputs/run-diverse \
  --schedule serial --vlm none \
  --view-policy quality-diverse --view-budget 60
```

预算不得超过输入帧数。公平比较时，`stride`、`quality` 和 `quality-diverse` 使用相同的显式 `--view-budget`。视角多样性不足时会按质量补足预算，降级帧记录在 `view_selection/VIEW_PLAN.json` 中；位姿差异不等于统计独立，本轮三个场景的同预算对照均未支持默认启用：`quality` 与 `quality-diverse` 的平均 unknown-as-error 准确率分别下降约 0.945 和 0.471 个百分点。

置信度和冲突策略也分开选择：默认 `--semantic-confidence-policy legacy --semantic-conflict-policy consensus` 保留原判定。`track` 修复跨类别共享最高分的分数归属问题，但单独重放仍出现平均约 0.027 个百分点的准确率下降；`abstain` 会额外撤回冲突标签，可能包括正确标签。两者目前只适合显式对照实验。保留 legacy 意味着其已知的共享分数局限仍然存在。

### 已完成阶段复用

```bash
revemap run-sam3 --manifest /absolute/path/to/manifest.json \
  --runtime configs/semantic_runtime.local.json --output outputs/attempt-1 \
  --schedule parallel --vlm none --checkpoint-stages
# 中断后，保持输入、代码、环境和算法选项相同，输出必须使用新目录。
revemap run-sam3 --manifest /absolute/path/to/manifest.json \
  --runtime configs/semantic_runtime.local.json --output outputs/attempt-2 \
  --schedule parallel --vlm none --resume-from outputs/attempt-1
```

只复用已封存的完整建图和 SAM3 阶段，校验原始帧、选项、源码、外部模型代码/权重、解释器包版本及输出 SHA256。部分阶段、旧版无检查点、文件变化或选项变化会重新计算；原尝试不会被修改。VLM、融合、命名和可选 refinement 会重新运行。`RESUME.json` 记录实际复用情况，复用运行的 `raw_fps` 为 null，避免与完整建图吞吐混用。

## 结果与评价

### 用户 CD/PQ 脚本的输入导出

```bash
revemap export-scannet-evaluation \
  --result /absolute/path/to/completed/pipeline/ARTIFACTS.json \
  --output outputs/scannet-evaluator-inputs
```

这是面向 `sgaligner_modified_CD_voxel_setto_0_1.py` 和 `compute_pq_test.py` 的显式导出命令，要求已完成、绑定输入与轨迹哈希的 ScanNet 结果，输出目录必须不存在。它用估计轨迹的 `inv(T_world_camera[0])` 将原地图转到第 0 帧相机坐标系；评测脚本随后应用 ScanNet 的 `pose/0.txt`。不能把该副本用于要求估计世界坐标的消费者，也不能重复应用首帧逆变换。缺少第 0 帧时直接报错。

将脚本的预测点云路径指向 `frame0_prediction.ply`，PQ 的预测类别、实例路径分别指向 `semantic.npy`、`instance.npy`。数组与 PLY 顶点逐点同序：类别按名称转成脚本规定的 ScanNet20 编号（未知及词表外为 20），实例未分配值从 0 转为 -1，正实例编号保持不变。PLY 内原有 `semantic_id` / `instance_id` 字段仍为原生编号，PQ 应读取上述独立数组。实例编号必须小于 65535，以适配该脚本的 `id_offset=65536`。

导出不读取 GT，不更改原地图、默认建图流程或用户评测脚本，不降采样、合并实例或补标签。`EXPORT.json` 最后写入，记录坐标约定、类别映射、适配代码及输入输出 SHA256；缺少该文件的导出不完整。CD 的 0.1 m 体素化仍由原评测脚本执行。修正输入约定带来的分数变化不代表模型能力提升，原脚本的指标也不应标为官方 ScanNet PQ。

### 内置语义诊断

`ARTIFACTS.json` 统一记录地图、类别表、结果、输入清单、轨迹等文件的位置和 SHA256。原始流程命名完成后的清单位于 `fused/ARTIFACTS.json`；GUI 的最终清单位于当前处理尝试的 `pipeline/ARTIFACTS.json`。消费者应读取清单，不要手动移动 PLY 或拼接不同运行的文件。

```bash
revemap evaluate-semantic \
  --result outputs/run-stride \
  --reference-dir /absolute/path/to/scannet-or-3rscan-reference \
  --output outputs/evaluation-stride
```

输入清单中的序列目录应保留数据集评价所需 GT pose；这些文件只在已完成预测后的评价阶段读取。旧结果未绑定输入来源时，必须显式使用 `--allow-unbound-legacy` 并提供 `--manifest`、`--trajectory`；报告会保留未绑定标记。

评价包括预测点语义诊断、GT 表面覆盖、类别一致的一对一实例 IoU 匹配、实例 precision/recall、碎裂/误合并，以及指定 `--before` 后的新增点正确率和原有点退化。`--before` 必须是同一几何、同一点序的补全前结果。**这些是明确采样与类别范围的诊断指标，不是官方 ScanNet/3RScan AP。** 报告保留距离阈值、词表范围和输入哈希。

完成建图后，设备页面支持“点云 / 表面”切换。表面是同一 RGB-D 和轨迹的 TSDF 三角网格，使用 RGB 顶点色；预览最多约 15 万个三角面，“导出表面”保存完整 PLY，iPad 使用系统分享。对象语义、实例选择及查询高亮使用点云视图。表面只覆盖实际观测到的区域，不自动补全遮挡或孔洞。

旧的完成记录可在已配置 Open3D 的处理环境补生成表面：`python -m pose_pipeline.surface --session /absolute/path/to/scan_record`。命令校验原输入与轨迹，新增独立表面产物及 `SURFACE.json`，保留原地图和清单；没有表面的旧记录仍可查看点云。新处理记录会自动导出表面。

## 场景图与查询

```bash
revemap build-scene-graph --result outputs/run-stride --output outputs/scene_graph.json
revemap query-scene --graph outputs/scene_graph.json --label chair
revemap query-scene --graph outputs/scene_graph.json --label chair --nearest-to 1
revemap query-scene --graph outputs/scene_graph.json --question '有几把椅子'
revemap query-scene --graph outputs/scene_graph.json --question '桌子附近有哪些椅子'
```

节点包含实例 ID、类别、中心、包围盒及可用的命名支持帧。未知对象和没有匹配项的查询会明确返回 `unknown`。最近对象按中心距离排序，等距时保留并列结果。名称证据是模型观察，不是人工确认标签。

默认建立 `near` 和有向的包围盒 `contains` 关系，查询支持反向的 `inside`。只有已经知道地图坐标系的重力方向时，才可传入 `--world-up X Y Z` 生成 `above` 和 `supported_by`，并查询反向的 `below`。例如仅在确认世界 Z 轴向上时使用 `--world-up 0 0 1`。关系来自包围盒、水平投影重叠和高度间隙，是几何假设；包围盒包含不代表物体真实装载，支撑候选不代表已验证接触。

自然语言入口采用确定的有限语法：查找、当前地图实例计数、附近、上下方、包围盒包含、最近对象以及“且”组合。中英文类别可以匹配已记录的类别或名称。例如 `找出桌子附近且位于显示器下方的物体`。多个参考对象返回 `ambiguous` 和候选实例，选择实例后执行原查询；不自动猜选。未找到参考对象或未确定向上方向时返回 `unknown`，不当作零个。颜色、否定、或条件等未支持语法返回 `unsupported`。计数只表示当前地图中检测到的实例数量。

也可用 `--query-json plan.json` 提交结构化查询。条件均按“候选对象 relation 参考对象”解释，多个条件取交集，最多八个；`nearest` 在其他筛选完成后排序并保留并列结果。

```json
{"schema":"revemap.scene_query.v1","operation":"find","label":"chair","conditions":[{"relation":"near","reference":{"instance_id":1}},{"relation":"below","reference":{"instance_id":2}}]}
```

## 采集界面与恢复

`revemap gui`、`revemap-gui` 现在使用同一设备后端，支持 USB、iPad TCP/可恢复上传、无线 Orbbec 和 RGB-D 回放。iOS 源码在 `ios/`，通过同一后端的内嵌网页查看和查询地图。原 `pose_pipeline.live_gui` 核心处理接口保留兼容；传入设备参数时转到统一入口。用 `revemap gui --help` 查看全部参数。

```bash
revemap gui --runtime configs/semantic_runtime.local.json \
  --provider-root /absolute/path/to/DROID-W \
  --gpu-python /absolute/path/to/gpu-env/bin/python \
  --cpu-python /absolute/path/to/geometry-env/bin/python \
  --capture-python /absolute/path/to/capture-env/bin/python \
  --output /absolute/path/to/scans \
  --library-root /absolute/path/to/previous-scans \
  --replay /absolute/path/to/manifest.json --no-browser
```

实际设备改用 `--ipad-port 7001` 或 `--wireless-host <采集主机IP> --wireless-port 1024`，每个服务只选择一种输入。默认只监听本机；iPad 访问工作站时按已有可信网络配置指定 `--host`。`--library-root` 可重复添加两个设备原来的扫描目录，页面从 `/api/sessions` 统一列出，`/?session=<扫描ID>` 重开记录。原始采集和失败记录保留，每次重新处理写入新的 `session/attempts/<attempt>/pipeline/`。

完成后在“场景查询”中输入问题，命中实例会在同一地图中高亮，支持逐个选择歧义参考物体、查看命名观察裁图、导出物体 PLY 和场景图 JSON。iPad 内嵌视图右上角有“查询”按钮。裁图缺失或内容变化时明确提示不可用。查询与证据绑定扫描和当前处理结果，重跑后拒绝旧 context；历史记录的查询不切换正在采集的会话。计数、类别冲突和未知关系都保留在结果中。小对象的代表点会保留在预览预算内。

HTTP 调用先读 `/s/<扫描ID>/api/status` 的 `scene_context`，再向同一路径的 `/api/query` 提交 `{"question":"有几把椅子","context":"..."}`，或用 `query` 提交上述结构化对象。POST 沿用页面提供的 `X-Scan-Token`；未知向上方向保持 `world_up: null`。`/scene_graph.json` 导出带地图哈希的图，`/api/evidence` 按实例、观察索引和 context 读取验证后的裁图。新结果遵循 `ARTIFACTS.json`；旧记录可读取，但图中保留未绑定来源标记。

GUI 自动记录已完成阶段的检查点，“重新处理”创建新 attempt，并尝试复用上一次通过完整校验的建图和 SAM3 阶段；旧版结果没有检查点时会全量重跑。停止/失败时已保存的完整帧会尽可能封存。缺少彩色帧、深度帧或同步超限都会受到有效帧超时约束。

### 可选的三维全景精修

在彩色 TSDF 网格上运行 ScanNet20 三维模型，用 ReVeMap 已跟踪的物体补全实例边界。开发分支可进一步加入同次 RGB-D 的第二张重融地图。在既定 142 条 ScanNet 验证扫描上，平均 PQ 从精修主图的 47.59% 提高到 50.55%，物体命中从 1,094 增至 1,176，误检从 1,136 增至 1,330。[完整命令、逐场评分与几何精度](verification/panoptic-native/complementary-surfaces.md)

补点后可继续复核新实例与表面几何。在同样的 142 场上，误检从 1,330 降至 1,082，地图点 5 cm 几何精确率从 47.84% 提高至 50.89%，平均 PQ 为 50.40%。[运行方法与宽松阈值对照](verification/panoptic-native/surface-guards/README.md)

### 在精修地图中查看自然物体名

精修导出的 `map_labeled.ply` 以原始 RGB 着色，`semantic_id`、`instance_id`、`classes.json` 和 `panoptic.npz` 记录同一版实际展示结果。原生主点按顶点顺序保留身份。精修表面的不同分支使用各自的相机轨迹核对 RGB-D 观测。归档运行可通过 `--semantic-masks`、`--primary-trajectory` 和 `--secondary-trajectory` 指定对应证据，轨迹和掩膜均与原运行收据核对。

```bash
python tools/refine_rgb_conflicts.py --native /data/main/results --refined /data/tight \
    --sensor /data/scene.sens --semantic-masks /data/native/semantic --output /data/named
python tools/export_semantic_view.py --map /data/named --view objects --output /data/objects.ply
python tools/export_semantic_view.py --map /data/named --view native --output /data/original_names.ply
python tools/query_observed_names.py --map /data/named --name monitor --output /data/monitors.ply
python tools/query_observed_names.py --map /data/named --name monitor --include-related --output /data/display_candidates.ply
```

如果要找的物体没有出现在原始提名中，也可以直接用英文短语在原始 RGB-D 观测上重新定位。下面的命令用 SAM3 逐帧查询该短语，要求至少三个视角支持同一测量点，并核对深度、颜色和视角位移。输出目录含匹配点云 `query_points.ply`、原地图行号与逐点票数，以及各帧掩膜。普通地图仍可同时用于其他查询。

```bash
python tools/locate_text_in_map.py --name "flat panel monitor" --native /data/main/results \
    --map /data/named --sensor /data/scene.sens --runtime /data/runtime.json --output /data/query_monitor
```

在点云查看器中以顶点颜色打开 `objects.ply`。每个点的颜色对应其可见类别。`benchmark_semantic_id` 与 `benchmark_instance_id` 保存同一点的 ScanNet20 精修结果。`native_source_instance_id` 在原始点前缀上连接到 `native_names.json` 中的命名记录。查询工具可同时找到当前可见类别和有多帧定位证据的自由名称，并报告两者各自的点数以及去重后点数。

`--view native` 在精修后的主图坐标上重现每个原始点的类别和实例。根 PLY 中的 `native_source_semantic_id` 保存原始类别编号，按 `native_classes.json` 解释。仅来自第二张重融地图的点以 -1 标出，原始 unknown 类仍用 0。这样可以直接找出某个原本正确的名称在哪些点被保留、覆盖或找回。

对新场景，普通精修命令从原生运行中定位 `runtime.json`，也可通过 `--discovery-runtime /data/runtime.json` 显式指定。Qwen 从实拍 RGB 提名物体，SAM3 在相应帧定位名称，跨视角融合后写入普通 PLY 和全景数组。原图搬迁后可用 `--discovery-capture-root` 指定颜色图目录。已归档的首轮发现和补充观测分别通过 `--scene-objects` 与 `--supporting-scene-objects` 复用。实际使用的观测文件、模型调用和来源记在结果收据里。

对同一物体，两个相关名称必须在同一图像上给出高度重合的掩膜，才能合为一票，再由多个视角确认。例如 `screen` 和 `television` 可共同确认 `display`；查询工具也能按该物体实际观测到的词找到它。对于已在地图中定位的任意名称，只在至少三个视角支持、距同名同编号的两个原有点均不超过 6 cm 时补上表面，沿用原实例编号。门、窗和窗帘继续由原生观测保护。

要单独生成首轮发现档，可分别在 Qwen 和 SAM3 的环境中运行下列命令。逐实例自由名称的独立复核仍可由 `tools/ground_native_names.py` 生成，并通过 `--grounded-names` 载入。

```bash
python tools/discover_scene_objects.py --stage propose --native /data/main/results \
    --runtime /data/runtime.json --output /data/discovery
python tools/discover_scene_objects.py --stage segment --native /data/main/results \
    --runtime /data/runtime.json --output /data/discovery
```

在 8 段 Orbbec 中，显示器与纸箱等物体在 172 个既定检查区共新增 2,370 个正确像素观测。原 142 场 ScanNet 的可见地图项目 PQ 从 46.574% 变为 46.552%，同期按登记同义词核对的原始名称净增 1,997 个正确点。完整屏面和部分小物体仍有漏识别。[分组结果与实测查询](verification/panoptic-native/open-object-recall/validation.json) · [逐场得分](verification/panoptic-native/open-object-recall/per_scene.csv)

## 验证与下一步实验

```bash
python -m pytest -q
python -m build
```

CI 覆盖 Python 3.11/3.12 CPU 测试，并在 checkout 外安装 wheel、运行 CLI 和合成查询示例。实测范围、负结果和设备限制见 [本轮验收记录](docs/acceptance-20260922.md)。相机实际拔插、长时间扫描和更广泛的真实数据效果仍需在配置好的设备上继续验收；研究接受条件见 [验证计划](docs/validation.md)。
