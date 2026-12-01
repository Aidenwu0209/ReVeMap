# 物品关系图的实拍验证

在 35 个 ScanNet 验证房间的普通开放地图上，近邻错连从 271 条降至 62 条，真实近邻从 296 条降至 295 条。另在 35 个 3RScan 房间固定物体实例和坐标，支撑关系的人工标注命中从 11 条增至 307 条。Orbbec 跨楼层检查还发现，上游漏物和两个物体共用一个编号会直接限制关系查询。[ScanNet 逐对结果](scannet/pairs.csv) · [3DSSG 逐场结果](3dssg-holdout/per-scene.csv) · [Orbbec 逐问题结果](orbbec/confirmation/per-query.csv)

## 使用

`revemap run-sam3` 会在新运行目录写入 `scene_graph.json`。也可以从已有普通 observed 产品、完成的运行目录或 ARTIFACTS.json 生成同一格式的图，再使用中文名称、实例编号或结构化关系查询。

```bash
revemap build-scene-graph --result /data/observed --output /data/scene_graph.json
revemap query-scene --graph /data/scene_graph.json --question '桌子附近有哪些椅子'
revemap query-scene --graph /data/scene_graph.json --relation supported_by --reference-id 36
```

机器接口为 `pose_pipeline.scene_graph.build_from_artifacts(path, world_up=None)`。节点的 `instance_id` 对应输出 PLY 的最终编号。observed 地图的附加名称须来自经哈希核验的多帧命名记录，并覆盖最终实例超过一半的点。每条关系记录源节点、目标节点和测量依据。近邻为对称边，`supported_by` 的方向为上层物品指向承重对象。对于至少各有 32 个点的两个实例，近邻需在实测表面找到落入 50 cm 范围的多个网格，而包围盒负责筛选候选。对于稀疏对象沿用包围盒依据。地面承重面使用该地面实例的平均高度；上层表面边缘和承重层的间隔容差随物体高度最多额外放宽 5 cm。

用户可传 `--world-up X Y Z`。缺少显式方向时，对于有可核验轨迹的地图，会用地面平面、摄像机姿态和相机相对地面的高度检查向上方向。检测依据在 `gravity_evidence`；证据不足时，竖直关系查询返回 `world_up_required`。`--relation-policy boxes` 可在相同向上方向复算原先基于包围盒的判据。

公开的 `Orbbec8_published_maps.zip` 精简包省略了轨迹。在实际解压目录用上述默认入口逐场构图和查询，8 场均成功，共 705 个实例、2,019 条近邻。轨迹缺失时保留几何近邻和包围关系，额外命名旁证缺失时仍可查询可见类名。存在且哈希错误的旁证会被拒绝。[八场实际地图哈希和查询](portable-eight.json)

## 普通 ScanNet 开放地图的近邻

在项目既有 142 条验证扫描中，每个房间家族保留扫描编号最小者，再按固定哈希顺序取 35 个房间。两种构图均读取已发布的同一份 observed 彩色带标签点图。先封存两套边和各地图哈希，再读取独立官方参考网格。以两端真实表面为依据，3 个参考顶点在 40 cm 以内记作正例，最近表面超过 60 cm 记作负例，中间带留空。候选图使用固定的 50 cm 阈值。沿用首对相机对齐及 5 cm 投影，以严格大于 0.5 的全域实例 IoU 唯一对应对象，匹配时允许物体名字变化。[封存预测](scannet/sealed.json) · [逐场匹配物体](scannet/overlap.csv) · [汇总](scannet/summary.json)

| 在两端均对应的对象上 | 原包围盒 | 实测表面 |
|---|---:|---:|
| 真连 / 漏连 | 296 / 0 | 295 / 1 |
| 错连 / 真负 | 271 / 1,150 | 62 / 1,359 |
| 查准率 | 52.20% | 82.63% |
| 88 对包围盒靠近但表面实际相隔超过 60 cm 的物体中错连 | 73 | 18 |

35 场中有 28 场错连减少，7 场持平。真连 34 场持平，1 场少 1 条。536 个参考物体中 323 个能匹配至地图实例。将丢失任一端的近邻也计为漏连，627 个正例的命中为 296 和 295，漏连为 331 和 332。另有 3,036 个负例缺少可匹配的端点，单独记为未解析。这项评分验证实测表面近邻，地图中无法配到参考物体的额外预测节点仍需人工核实。

## 3DSSG 人工标注的上下和支撑

使用现有 47 条官方 validation 参考扫描，按参考扫描 ID 的 SHA-256 排序，前 12 房开发，后 35 房确认。3DSSG 人工关系文件 SHA-256 为 `70e13fa2291688ac18973f44731172618502830b76955feccc207e0967c70982`。两种方法共用从实拍参考网格留存的实例标签、边界、质心和 +Z 朝向。47 房的原包围盒边集合均与当时归档逐条相同。此项检验固定已知物体，对近邻只可重放归档的包围盒。[开发集](3dssg-dev/summary.json) · [封存输入规则](freeze.json) · [确认集汇总](3dssg-holdout/summary.json)

| 35 房确认集 | 人工支持的正例 | 原命中 / 漏连 | 新命中 / 漏连 | 方向矛盾的错连，原→新 | 其余未标注预测，原→新 |
|---|---:|---:|---:|---:|---:|
| 上下 | 763 | 41 / 722 | 343 / 420 | 0 → 0 | 1,696 → 1,954 |
| 支撑 | 583 | 11 / 572 | 307 / 276 | 0 → 0 | 128 → 371 |

两项的标注命中在 35 房逐场均有增加。支撑包含 standing on、lying on、supported by。上下包括 higher than、lower than 及已标注支撑所蕴含的方向，原图和新图均要求水平投影重叠。与已知正例反向的边作为显式方向反例，未列入标注的其他预测单列。未标注的新增预测仍需实拍复核。

## Orbbec 开放地图的正负物体对

先在原始 RGB 上标记物体内点和有把握的关系，再使用同次注册深度与两套估计轨迹，将内点匹配到发布地图的实际实例。候选图不参与画面标注。第二层两段录像开发，第一层和第三层的四段录像确认，同层录像留在同一组。原始默认、原判据配新重力、完整新判据均使用同一实例对应。缺失、歧义、合并实例及未判定重力按无法解析处理，所有漏答正例计入漏连。[原始 RGB 标注](orbbec-rgb-pairs.json) · [开发结果](orbbec/development/per-query.csv) · [确认实例对应与重力](orbbec/confirmation/bindings.json)

开发 13 个正查询，两种判据均命中 2 个。确认 17 个正查询均命中 1 个、漏答 16 个。确认组 23 个负查询因端点或重力缺失而未解析，不能据此估计原生 Orbbec 错连率。例如同一实拍画面的笔记本和白桌面都落在地图的 27 号实例，实际可见的支撑关系无法用两个不同节点表达。该组属于有困难的目标样本，适合说明普通产品的失败条件。

另外将同一份 RGB 内点、正负关系和匹配规则应用于 `ReVeMap-open-recall-followup/released` 的完整归档。该归档与上述精简包的 8 个 PLY 哈希逐一相同，另含投影原始 RGB 所需的两套估计轨迹。其结果同样为开发 2/13、确认 1/17。两批实测分别保存，以便复核产品版本。[公开版开发逐问题](orbbec-published/development/per-query.csv) · [公开版确认逐问题](orbbec-published/confirmation/per-query.csv) · [对应实例和地图哈希](orbbec-published/confirmation/bindings.json)

## 封存与复核

评分代码、场景选择和原始标签均在本目录内。3DSSG 使用 `score_3dssg.py`，真实地图近邻使用 `score_scannet_near.py seal` 再 `score_scannet_near.py score`，Orbbec 使用 `score_orbbec.py`。补充精简包缺失旁证与 UTF-8 兼容处理后，重新生成的 35 房近邻预测文件 SHA-256 仍为 `04a656fbffca58be5e93a36b29df433f07516c8c8f4938d9df81cd18f998138f`，两个 3DSSG 分组的 CSV 和汇总也逐字节相同。

实测双侧近邻、局部承托面与多帧观察区域已在最终 8 段 Orbbec 产品和 35 个 ScanNet 房间配对复核。[第二轮逐问题结果与普通查询入口](round2/README.md)
