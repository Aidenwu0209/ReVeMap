# 结果与评价

[文档目录](README.md) · [读取正确的地图版本](pipeline.md#如何找到最终地图) · [实验记录](experiments.md)

先按[清单定位规则](pipeline.md#如何找到最终地图)选择需要评价的地图。对应的 `ARTIFACTS.json` 记录地图、类别表、结果、输入清单和轨迹的路径及 SHA-256。命令行从 `COMPLETE.json` 读取 `artifacts`，设备页使用本次处理目录的 `pipeline/ARTIFACTS.json`。基础融合产物保留在 `fused/`，可用于对照。

## 用户 CD/PQ 脚本的输入导出

```bash
revemap export-scannet-evaluation \
  --result /absolute/path/to/completed/pipeline/ARTIFACTS.json \
  --output outputs/scannet-evaluator-inputs
```

这是面向 `sgaligner_modified_CD_voxel_setto_0_1.py` 和 `compute_pq_test.py` 的显式导出命令，要求已完成、绑定输入与轨迹哈希的 ScanNet 结果，输出目录必须不存在。它用估计轨迹的 `inv(T_world_camera[0])` 将原地图转到第 0 帧相机坐标系。评测脚本随后应用 ScanNet 的 `pose/0.txt`。不能把该副本用于要求估计世界坐标的消费者，也不能重复应用首帧逆变换。缺少第 0 帧时直接报错。

将脚本的预测点云路径指向 `frame0_prediction.ply`，PQ 的预测类别、实例路径分别指向 `semantic.npy`、`instance.npy`。数组与 PLY 顶点逐点同序。类别按名称转成脚本规定的 ScanNet20 编号（未知及词表外为 20），实例未分配值从 0 转为 -1，正实例编号保持不变。PLY 内原有 `semantic_id` / `instance_id` 字段仍为原生编号，PQ 应读取上述独立数组。实例编号必须小于 65535，以适配该脚本的 `id_offset=65536`。

导出不读取 GT，不更改原地图、默认建图流程或用户评测脚本，不降采样、合并实例或补标签。`EXPORT.json` 最后写入，记录坐标约定、类别映射、适配代码及输入输出 SHA256。缺少该文件的导出不完整。CD 的 0.1 m 体素化仍由原评测脚本执行。修正输入约定带来的分数变化不代表模型能力提升，原脚本的指标也不应标为官方 ScanNet PQ。

## 内置语义诊断

```bash
revemap evaluate-semantic \
  --result outputs/run-stride \
  --reference-dir /absolute/path/to/scannet-or-3rscan-reference \
  --output outputs/evaluation-stride
```

输入清单中的序列目录应保留数据集评价所需 GT pose。这些文件只在已完成预测后的评价阶段读取。旧结果未绑定输入来源时，必须显式使用 `--allow-unbound-legacy` 并提供 `--manifest`、`--trajectory`。报告会保留未绑定标记。

评价包括预测点语义诊断、GT 表面覆盖、类别一致的一对一实例 IoU 匹配、实例 precision/recall、碎裂/误合并，以及指定 `--before` 后的新增点正确率和原有点退化。`--before` 必须是同一几何、同一点序的补全前结果。这些诊断指标仅适用于报告注明的采样与类别范围。 报告保留距离阈值、词表范围和输入哈希。
