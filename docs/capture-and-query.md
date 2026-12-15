# 采集、地图回看与空间查询

[文档目录](README.md) · [模块与文件](pipeline.md) · [历史查询](temporal-object-query.md)

## 采集界面与恢复

`revemap gui`、`revemap-gui` 现在使用同一设备后端，支持 USB、iPad TCP/可恢复上传、无线 Orbbec 和 RGB-D 回放。iOS 源码在 [ios/](../ios/)，通过同一后端的内嵌网页查看和查询地图。原 `pose_pipeline.live_gui` 核心处理接口保留兼容；传入设备参数时转到统一入口。用 `revemap gui --help` 查看全部参数。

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

实际设备改用 `--ipad-port 7001` 或 `--wireless-host <采集主机IP> --wireless-port 1024`，每个服务只选择一种输入。页面的 HTTP 服务默认只监听本机；iPad 访问工作站时按已有可信网络配置指定 `--host`。`--library-root` 可重复添加两个设备原来的扫描目录，页面从 `/api/sessions` 统一列出，`/?session=<扫描ID>` 重开记录。原始采集和失败记录保留，每次重新处理写入新的 `session/attempts/<attempt>/pipeline/`。

扫描设置支持在原版 Qwen3-VL-2B NF4 与全 34 层 GPU 的 Empero 4B Q8 之间切换。配置步骤和接口见[运行中切换对象命名模型](live-naming-models.md)。

GUI 自动记录已完成阶段的检查点，“重新处理”创建新 attempt，并尝试复用上一次通过完整校验的建图和 SAM3 阶段；旧版结果没有检查点时会全量重跑。停止/失败时已保存的完整帧会尽可能封存。缺少彩色帧、深度帧或同步超限都会受到有效帧超时约束。

## 设备地图

完成建图后，设备页面支持“点云 / 表面”切换。表面是同一 RGB-D 和轨迹的 TSDF 三角网格，使用 RGB 顶点色；预览最多约 15 万个三角面，“导出表面”保存完整 PLY，iPad 使用系统分享。对象语义、实例选择及查询高亮使用点云视图。表面只覆盖实际观测到的区域，不自动补全遮挡或孔洞。

旧的完成记录可在已配置 Open3D 的处理环境补生成表面：`python -m pose_pipeline.surface --session /absolute/path/to/scan_record`。命令校验原输入与轨迹，新增独立表面产物及 `SURFACE.json`，保留原地图和清单；没有表面的旧记录仍可查看点云。新处理记录会自动导出表面。

完成后在“场景查询”中输入问题，命中实例会在同一地图中高亮，支持逐个选择歧义参考物体、查看命名观察裁图、导出物体 PLY 和场景图 JSON。iPad 内嵌视图右上角有“查询”按钮。裁图缺失或内容变化时明确提示不可用。查询与证据绑定扫描和当前处理结果，重跑后拒绝旧 context；历史记录的查询不切换正在采集的会话。计数、类别冲突和未知关系都保留在结果中。小对象的代表点会保留在预览预算内。

## Windows 与 iPad 地图回看

`revemap review` 读取独立发布的地图包。场景目录下需要 `map_labeled.ply`、`classes.json`、`result.json`。最后一份文件应记录完成状态和前两份的输出哈希。使用普通 `run-sam3` 结果时，先按下一节从运行目录构建场景图。

已发布的开放语义地图可在 CPU 工作站直接打开。解压地图包，选择包含各场景子目录的目录或某个单独场景。在项目环境运行以下命令。

```shell
revemap review "/path/to/extracted/maps"
```

浏览器可切换 RGB、语义和实例，搜索物体名称或编号，查询空间关系，导出完整点云或单个物体。预览每场最多 16 万点，导出保留原始分辨率。加载按帧封存的物体查询后，在“查看历史观测”输入帧号，可查看截至当时最后一次观察的帧与图像框。

```shell
revemap review "/path/to/extracted/maps" --memory "/path/to/query/memory.json"
```

自由文本查询可按录制帧号或采集时间回看对象的最后一次观测、原始图像和定位依据。接口见[按时间查询对象](temporal-object-query.md)。

观察历史按最近实测帧排序；可填写轨迹编号，回看指定物体离开视野前的原图。空间查询区分“在正上方”“比它高”和“由它支撑”，例如 `find laptops supported by #27`。

## 场景图与查询

下例接收[默认建图示例](run-rgbd.md#默认路径)的输出。设备后台完成处理时还会在当前尝试的 `pipeline/` 下构建场景图。

```bash
revemap build-scene-graph --result outputs/run-stride --output outputs/scene_graph.json
revemap query-scene --graph outputs/scene_graph.json --label chair
revemap query-scene --graph outputs/scene_graph.json --label chair --nearest-to 1
revemap query-scene --graph outputs/scene_graph.json --question '有几把椅子'
revemap query-scene --graph outputs/scene_graph.json --question '桌子附近有哪些椅子'
```

节点包含实例 ID、类别、中心、包围盒及可用的命名支持帧。未知对象和没有匹配项的查询会明确返回 `unknown`。最近对象按中心距离排序，等距时保留并列结果。名称证据是模型观察，不是人工确认标签。

默认建立 `near` 和有向包围盒关系 `contains`，反向查询使用 `inside`。有可核验来源的地图可以结合地面和轨迹估计向上方向。已知坐标系时，也可通过 `--world-up X Y Z` 显式指定，例如 Z 轴朝上时使用 `--world-up 0 0 1`。只有方向确定后才会生成 `above` 和 `supported_by`，并支持反向查询 `below`。包围盒包含、水平投影重叠和高度间隙提供几何依据，实际容纳和接触关系还需结合观测确认。

自然语言入口采用确定的有限语法：查找、当前地图实例计数、附近、上下方、包围盒包含、最近对象以及“且”组合。中英文类别可以匹配已记录的类别或名称。例如 `找出桌子附近且位于显示器下方的物体`。多个参考对象返回 `ambiguous` 和候选实例，选择实例后执行原查询；不自动猜选。未找到参考对象或未确定向上方向时返回 `unknown`，不当作零个。颜色、否定、或条件等未支持语法返回 `unsupported`。计数只表示当前地图中检测到的实例数量。

也可用 `--query-json plan.json` 提交结构化查询。条件均按“候选对象 relation 参考对象”解释，多个条件取交集，最多八个；`nearest` 在其他筛选完成后排序并保留并列结果。

```json
{"schema":"revemap.scene_query.v1","operation":"find","label":"chair","conditions":[{"relation":"near","reference":{"instance_id":1}},{"relation":"below","reference":{"instance_id":2}}]}
```

## 设备查询接口

HTTP 调用先读 `/s/<扫描ID>/api/status` 的 `scene_context`，再向同一路径的 `/api/query` 提交 `{"question":"有几把椅子","context":"..."}`，或用 `query` 提交上述结构化对象。POST 沿用页面提供的 `X-Scan-Token`；未知向上方向保持 `world_up: null`。`/scene_graph.json` 导出带地图哈希的图，`/api/evidence` 按实例、观察索引和 context 读取验证后的裁图。新结果遵循 `ARTIFACTS.json`；旧记录可读取，但图中保留未绑定来源标记。
