# ReVeMap 完整建图流程

[English](revemap-pipeline-en.md)

按编号查看[模块说明](../docs/pipeline.md)。箭头表示数据依赖。A 到 D 分别对应锚定补面图、精修主图、筛选图和 R18 最终图。 启用锚定补面后，基础命令发布 A 并自动构建场景图。B 至 D 使用源码仓库的精修工具。

```mermaid
flowchart TB
    S["01–04　RGB-D 采集或实录回放<br/>核验与预览 → 封存彩色、深度、内参和时间戳"]:::base
    P["05–07　DROID-W 跟踪 → 位姿图优化 → 逐帧回填"]:::base
    G["08　全帧 TSDF 几何重建"]:::base
    Sg["09–10　选帧与 SAM3 分割"]:::aux
    I["11　可见性与多核实例融合"]:::core
    V["12　VLM 裁图命名"]:::aux
    N["13　按实例汇总名称及观测证据"]:::core
    U["14–19　未知区域补标<br/>输入校验 → 准备 → 命名 → 决策 → 定位 → 写回"]:::core
    A["20　A　锚定补面 · 多视角深度支持已有实例"]:::mark
    R["21–24　主图重融与四视角投票<br/>OneFormer3D → PTv3 → 边界精修"]:::core
    J["25–26　B　精修主图<br/>MASt3R 闭环与联合位姿优化"]:::mark
    O["27–28　ORB-SLAM3 辅助轨迹<br/>对齐后取半幅位姿重建表面"]:::aux
    E["29　辅助表面实例预测<br/>OneFormer3D 单次推理"]:::aux
    C["30–31　C　双表面补点与严格筛选<br/>匹配同类实例 → 核查新增实测点"]:::mark
    D["32–33　D　最终地图 · 配准两路观测 → R18 多视角复核"]:::final
    Q["34–36　发布核验 → 场景图 → 物体查询、三维浏览和导出"]:::core
    S --> P
    P --> G --> I
    P --> Sg
    Sg --> I
    Sg --> V
    I --> N
    V --> N
    N --> U --> A
    A --> R --> J
    A --> O --> E
    J --> C
    E --> C
    C --> D --> Q
    classDef base fill:#eef4fb,stroke:#5b82ac,color:#173451,stroke-width:1.35px
    classDef core fill:#e0f4ef,stroke:#2e9388,color:#0c4239,stroke-width:1.35px
    classDef aux fill:#efecfa,stroke:#8068b5,color:#372b61,stroke-width:1.35px
    classDef mark fill:#174866,stroke:#174866,color:#ffffff,stroke-width:1.4px
    classDef final fill:#00685c,stroke:#00685c,color:#ffffff,stroke-width:1.4px
    linkStyle default stroke:#526a80,stroke-width:1.5px
```
