# ReVeMap 建图与查询流程

图中编号对应[模块说明](../docs/pipeline.md)。箭头表示主要数据依赖，阶段编号不代表执行时序。图中显示启用 VLM 和锚定补面的路径。发布后，设备页自动准备场景图，命令行需手动构建。虚线表示可选评估导出。

```mermaid
flowchart TB
    input["01　RGB-D 采集或回放<br/>彩色图 · 深度图 · 内参 · 时间戳"]
    pose["02　相机位姿<br/>DROID-W 跟踪 → 位姿图优化 → 非关键帧回填"]
    geo["03　几何重建<br/>全帧 TSDF 融合"]
    seg["04　物体分割<br/>选帧 → SAM3 掩膜与裁图"]
    fuse["05　实例关联与融合<br/>深度检查 · 跨视角投票"]
    name["06　开放命名<br/>VLM 根据裁图生成名称"]
    join["07　名称回填<br/>按实例关联名称和观察依据"]
    surface["08　地图发布<br/>锚定补面 → 校验并写入清单"]
    sceneGraph["09　物体关系<br/>场景图 → 空间查询"]
    exportMap["10　评估导出<br/>按需生成 CD / PQ 输入"]
    input --> pose
    pose --> geo
    pose --> seg
    geo --> fuse
    seg --> fuse
    seg --> name
    fuse --> join
    name --> join
    join --> surface
    surface --> sceneGraph
    surface -.-> exportMap
    classDef base fill:#edf3fa,stroke:#386686,color:#13344b,stroke-width:1.5px
    classDef vision fill:#e4f5ef,stroke:#147763,color:#103c34,stroke-width:1.5px
    classDef result fill:#164250,stroke:#164250,color:#ffffff,stroke-width:1.5px
    classDef option fill:#fffaee,stroke:#af792b,color:#5f4219,stroke-width:1.5px
    class input,pose,geo base
    class seg,fuse,name,join vision
    class surface result
    class sceneGraph,exportMap option
    linkStyle default stroke:#506774,stroke-width:1.7px
```

[流程图源文件](revemap-pipeline.mmd) · [静态图](revemap-pipeline.png) · [文档目录](../docs/README.md)
