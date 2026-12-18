# 从 RGB-D 录制生成语义地图

[模块与文件](pipeline.md) · [文档目录](README.md) · [设备采集](capture-and-query.md)

## 准备环境

复制 `configs/semantic_runtime.example.json` 为被 Git 忽略的 `configs/semantic_runtime.local.json`，填写本机的 CPU/GPU/SAM3/VLM 解释器、DROID-W 源码、模型权重路径。外部 provider、权重和相机 SDK 不包含在本仓库，也不会由普通安装自动下载。CPU 几何运行环境另需安装 `.[geometry]`；其他模型环境按对应模型/provider 的安装要求独立准备。

输入格式为 `rgbd_sequence_manifest.v1`，轨迹使用米制 `T_world_camera_m`。相机采集会生成清单；已有数据需通过 `pose_pipeline.contracts` 构建和验证，不能把数据集 GT 轨迹传入推理路径。

## 默认路径

```bash
revemap run-sam3 \
  --manifest /absolute/path/to/manifest.json \
  --runtime configs/semantic_runtime.local.json \
  --output outputs/run-stride
```

该命令默认使用 `parallel`、`qwen3vl_2b_bf16`、`stride 5` 和 `--instance-policy legacy`。SAM3 提供掩膜及类别，VLM 通过裁图补充自由名称。运行完成后查看 `COMPLETE.json` 的 `map`、`artifacts` 和 `names`。没有完整结束记录时不要把阶段性文件当作正式结果。

`revemap run-sam3` 和 GUI 默认在融合、可选的 GUI 补标完成后执行 `--map-completion anchored`。多个视角的深度观测补充表面，SAM3 掩码把已有实例编号扩展到获得支持的点。开启补面时，运行目录的 `ARTIFACTS.json` 指向最终地图，基础融合结果保存在 `fused/`。使用 `--map-completion off` 可关闭补面，此时命令行采用 `fused/ARTIFACTS.json`。

图构建/位姿优化的 CPU 原生线程独立由 runtime 的 `"graph_threads": 2` 控制（旧配置缺省也为 2），或在 `revemap run-rgbd` 中使用 `--graph-threads 2`。该限制在图阶段内部对已加载的 BLAS/OpenMP 线程池生效，即使解释器启动脚本清除了线程环境变量也会应用；阶段结束后恢复原线程池设置。实际库线程数写入 `graph/result.json` 的 `native_thread_pools`，固定为单线程的库可能仍为 1。它不修改 DROID、SAM3 或 VLM 的 Torch 线程数。现有独立 CPU 环境也需安装 `threadpoolctl>=3.5,<4`。基于 [256 帧线程测试](thread-benchmark-20260928.md)，默认保留 2，可按更大图的实测显式调整。

命令行和 GUI 的语义融合与锚定补面默认使用全部可用 CPU 线程执行批量最近邻查询（SciPy `workers=-1`）。融合进程沿用启动环境的 OpenMP、MKL 和 OpenBLAS 线程设置。实例匹配仍按原顺序处理候选对，双向覆盖率仍统计距离严格小于 5 cm 的点。`--graph-threads` 只控制位姿图阶段。

## 只重建几何

```bash
revemap run-rgbd --manifest /absolute/path/to/manifest.json \
  --provider-root /absolute/path/to/DROID-W \
  --gpu-python /absolute/path/to/gpu/bin/python \
  --cpu-python /absolute/path/to/cpu/bin/python \
  --output outputs/geometry
```

这个入口运行位姿估计与全帧融合。查看 `outputs/geometry/mapping_result.json` 中的 `final_cloud`。它不执行分割、命名或关系查询。

## 无命名对照

以下示例关闭 VLM 并切换到串行模式，适合单独核对几何和 SAM3 融合。与默认运行比对时，分别改变一个参数才能判断差异来源。

```bash
revemap run-sam3 \
  --manifest /absolute/path/to/manifest.json \
  --runtime configs/semantic_runtime.local.json \
  --output outputs/run-no-vlm \
  --schedule serial --vlm none --stride 5
```

默认采用固定步长选帧。历史三场字节一致性验证覆盖基础融合 PLY；当前默认发布的点云还包含多视角深度补全结果。

## 选帧与冲突策略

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

可单独测试回填位姿验收、等预算深度选帧和历史掩码归属复核。[入口参数、实采验证与 ScanNet 逐房对照](../verification/develop-20261128/README.md)

## 已完成阶段复用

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

## 结果交接

* 在命令行构建场景图时向 `revemap build-scene-graph --result` 传入本次完成的运行目录或清单，见[场景图与查询](capture-and-query.md#场景图与查询)。
* 对照补面前后结果时，分别使用 `fused/ARTIFACTS.json` 和本次运行最终清单，见[评估导出](evaluation.md)。
