# 历史实验与验证范围

[文档目录](README.md) · [当前流程](pipeline.md) · [评估导出](evaluation.md)

以下数字来自不同日期、样本和处理分支。默认运行参数请以[当前入口](pipeline.md#入口与默认值)为准。交叉比较时需要核实输入地图、命名口径、位姿和评价脚本。

## 性能验证

SAM3 worker 复用固定文本特征，并以 mmap/assign 降低权重加载的 CPU 内存。[首轮 352 帧对照](performance-20260924.md)后，新增 3 个 ScanNet 的 120 帧窗口和一段完整 1005 帧录制：SAM3 阶段耗时减少 6.28%–6.89%、进程峰值 RSS 降低约 41%，掩码、裁图和固定几何上的融合地图一致。VLM 批处理离线试验虽有提速，但出现名称变化，未启用。验证范围和瓶颈分析见 [多场景与 VLM 报告](performance-multiscene-20260924.md)。

[云端 VLM 对照](cloud-vlm-20260924.md)覆盖同一批 24 张裁图：DeepSeek Flash 非思考、4 并发为 6.60 s，本地 Qwen 热模型为 2.26 s（含初始化 7.10 s）；用户提供的 GPT-6 Sol 中转六组存在 26/144 次传输失败，且请求 `none` 回传为 `medium`。这轮只测试命名接口，未切换生产模型，也未建立 GT 精度结论。

[性能优化已发布](performance-deployment-20260924.md)：PR #9 已合并并部署到 8765/8766 扫描服务。同一段 961 帧录制完整处理从 739.54 s 降至 709.41 s（本次重跑减少 4.1%），全部 SAM3 裁图、主 VLM 回答及补全前后最终地图保持一致。原始数据和旧 attempt 保留。

[融合与补全优化](quality-optimization.md)提供显式 `--instance-policy verified`：保守碎片合并、纯 mask 候选扩展及补全判定修复。十场固定输入的平均 PQ 从 25.7143% 到 26.2599%；合并步骤精确加速 57.10%，不代表全流程提速。默认仍为 `legacy`，轨迹与 TSDF 保持原实现。

## 可选的三维全景精修

在彩色 TSDF 网格上运行 ScanNet20 三维模型，用 ReVeMap 已跟踪的物体补全实例边界。可进一步加入同次 RGB-D 的第二张重融地图。在既定 142 条 ScanNet 验证扫描上，平均 PQ 从精修主图的 47.59% 提高到 50.55%，物体命中从 1,094 增至 1,176，误检从 1,136 增至 1,330。[完整命令、逐场评分与几何精度](../verification/panoptic-native/complementary-surfaces.md)

补点后可继续复核新实例与表面几何。在同样的 142 场上，误检从 1,330 降至 1,082，地图点 5 cm 几何精确率从 47.84% 提高至 50.89%，平均 PQ 为 50.40%。[运行方法与宽松阈值对照](../verification/panoptic-native/surface-guards/README.md)

## 开放地图与查询

在已有开放地图上执行较重的 CPU 复核，可使用 [双模型 RGB-D 表面导出](heavy-rgbd-review.md)。它用原始相机图核对开放标签，并把有几何支持的无编号点接到已观测实例。

新增的 CPU 场景图复核把几何表面、多机位掩膜和 SceneGraphFusion 的节点概率结合起来，对已有词和实例归属做第二次判断。物体关系查询和离场记忆可独立启用。[运行场景图复核](scenegraph-fusion-review.md) · [查询受支持的关系](observed-relations.md) · [回查离场物体](temporal-object-query.md)

额外的 CPU 复核会从录制中选取之前没用过的机位，分别检查书架边缘与门上的织物，并将验证通过的语义修改合入同一张开放地图。键盘查询可返回当时的定位和更早的来源照片。[新增相机与地图合并](additional-camera-review.md) · [书架边缘](shelf-owl-review.md) · [窗帘与物理门](curtain_support.md) · [键盘来源回查](keyboard-evidence-query.md)

## 测试与验收

```bash
python -m pytest -q
python -m build
```

CI 覆盖 Python 3.11/3.12 CPU 测试，并在 checkout 外安装 wheel、运行 CLI 和合成查询示例。实测范围、负结果和设备限制见 [2026 年 9 月验收记录](acceptance-20260922.md)。相机实际拔插、长时间扫描和更广泛的真实数据效果仍需在配置好的设备上继续验收；研究接受条件见 [验证计划](validation.md)。
