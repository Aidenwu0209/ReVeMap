# R18 多视角 RGB-D 复核

[模块与文件](pipeline.md) · [物体级深度融合](object-depth-fusion.md) · [离场记忆](temporal-object-query.md) · [文档目录](README.md)

## 何时使用

已有配准点云、开放名称和原始观测时，可以单独在 CPU 上检查相机位姿、掩膜边界和多视角实例归属。复核保留原地图、类别表、已定位名称、原始掩膜、采集位姿与设备标定。普通 `run-sam3` 目录本身不包含这里要求的跨流配准与观测索引。

## 输入清单

在仓库根目录运行[复核工具](../tools/run_track_binding.py)。输入 JSON 包含整数 `measured_count` 和以下六项文件记录。每项提供 `path` 和 `sha256`，相对路径以清单所在目录为基准。传感器、类别字典和逐帧索引应与深度融合时相同。生成清单前，先留出独立的评价帧。

| 字段 | 内容 | 检查要点 |
|---|---|---|
| `map` | 输入点云 | PLY 只有一个 vertex 元素，含 XYZ、RGB、`semantic_id`、`display_semantic_id`、`instance_id`、`naming_support` 和 `grounded_name_id` |
| `classes` | 当前地图类别表 | 能解释点云中的语义编号 |
| `native_classes` | 原始掩膜类别表 | 用于解释掩膜中的类别编号 |
| `sensor` | 原始 RGB-D 录制 | 与选定帧及原始查询对应 |
| `ledger` | 按帧列出的掩膜记录 | 每个 `frame_id` 唯一，相邻 `frames/` 目录中的掩膜 NPZ 需通过校验 |
| `registration` | 配准与相机位姿 NPZ | 主流为 `registered`、`frames`、`poses`，辅流为 `other_frames`、`other_poses` |

`registered` 是 N × 3 的主流坐标，`poses` 为所选帧原始相机到世界的变换。仅选有掩膜的帧。辅流使用原地图索引区间 `[N, measured_count)` 中的坐标，没有辅流时提供空的辅流数组。地图可保留额外的尾部顶点，这些点不直接参与投票。

## 复核和发布

每次使用新目录。若要重放记忆，保留场景目录名，例如从 `original/ROOM` 发布到 `reviewed/ROOM`。

```bash
python tools/run_track_binding.py manifest.json reviewed/ROOM --review-rgbd
```

完整模式限制主相机的纠偏范围，检查跨视角一致性，按 RGB-D 表面细分原始掩膜，检查接触与平行面，再更新类别和实例归属。只做实例关联时去掉 `--review-rgbd`，此时也可在清单中提供已校验的 `pose_update`。并行处理多场景时，每个进程使用一个 BLAS 线程。

| 复核输出 | 用途 |
|---|---|
| `map_labeled.ply`、`classes.json` | 复核后的点云与对应的类别表 |
| `changes.npz`、`receipt.json` | 变化点的前后字段和本次复核统计 |
| `primary_poses.npz` | 完整模式单独保存的主相机位姿，原始轨迹保留 |
| `result.json` | 回看与关系查询读取的完成状态、顶点范围和文件哈希 |

若原图同目录的 `result.json` 已完成且同时绑定输入点云与类别表，复核会校验并保留可用的 `grounded_names.json`、`grounded_name_regions.npz` 和 `observations/` 下的主辅原始轨迹。已声明的传感器必须一致。缺失的辅助文件会跳过，已绑定文件内容不符时停止发布。缺少名称表时，不能仅凭名称编号还原文字。旧目录若只有 `receipt.json`，需使用原输入在新目录复核后再回看。

## 回看、关系与历史记录

下列命令分别打开[地图回看](capture-and-query.md#windows-与-ipad-地图回看)、生成新图和查询。回看服务会占用当前终端，其他命令可在另一终端执行。

```bash
revemap review reviewed/ROOM
revemap build-scene-graph --result reviewed/ROOM --output reviewed/ROOM/scene_graph.json
revemap query-scene --graph reviewed/ROOM/scene_graph.json --question '有几把椅子'
```

场景图与记忆绑定具体地图。原查询来自同一录制，且新旧地图的 XYZ、RGB 和顶点次序逐行一致时，可用[记忆重放工具](../tools/build_object_memory.py)重新关联观测。

```bash
python tools/build_object_memory.py --query-directory old-query --sensor room.sens \
  --source-map original/ROOM --map reviewed/ROOM --output replay
revemap review reviewed/ROOM --memory replay/memory.json
```

新短语的 SAM3 定位仍需[含原始观测的开放地图](open-names.md#根据新短语定位)。请保留原始封存记录、观测目录和模型掩膜。复核不会自动生成新的查询、关系图或历史记忆。

## 视图补全与三维地图的区别

展示时分别保留原始投影和主相机纠偏候选。使用主相机 RGB-D 和更新位姿计算 `structure_witness.structure_counts`，对原始相机标签应用 `eligible_projection`，再将像素掩膜传给 `supported_reprojection.complete_view`。只有深度和颜色一致的缺口才可填入，结果仅用于视图显示，不计入新增三维几何。

已独立配准的设备流通过 `verified_rgbd_pose.fuse_level_views` 融合，保持设备标定。新相机需独立验证位姿。只更新一侧相机可能降低跨视角一致性。
