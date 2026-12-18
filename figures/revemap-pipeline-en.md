# ReVeMap · Full mapping pipeline

[简体中文](revemap-pipeline.md)

Arrows indicate dependencies. A to D identify the anchored map, refined primary map, filtered map and R18 result. The standard command publishes A with a scene graph when anchored completion is enabled. Use the [refinement tools](../docs/pipeline.md#scannet-离线精修) for B through D.

```mermaid
flowchart TB
    S["01–04　RGB-D capture or replay<br/>Validate and preview → Seal RGB, depth, intrinsics and timing"]:::base
    P["05–07　DROID-W tracking → Pose graph → Per-frame poses"]:::base
    G["08　All-frame TSDF reconstruction"]:::base
    Sg["09–10　View selection and SAM3"]:::aux
    I["11　Visibility and multicore fusion"]:::core
    V["12　VLM naming from crops"]:::aux
    N["13　Aggregate names and evidence per instance"]:::core
    U["14–19　Refine unknown regions<br/>Validate → Prepare → Name → Decide → Localise → Apply"]:::core
    A["20　A　Anchored map · Complete surfaces from depth observations"]:::mark
    R["21–24　Reintegrate the primary surface<br/>OneFormer3D voting → PTv3 → Boundaries"]:::core
    J["25–26　B　Refined primary map<br/>MASt3R loops and joint pose graph"]:::mark
    O["27–28　ORB-SLAM3 secondary track<br/>Align and fuse at halfway poses"]:::aux
    E["29　Secondary instances<br/>OneFormer3D single pass"]:::aux
    C["30–31　C　Filter the combined map<br/>Match instances → Verify newly measured points"]:::mark
    D["32–33　D　Final map · Register both streams → R18 RGB-D review"]:::final
    Q["34–36　Verify and publish → Scene graph → Query, inspect and export"]:::core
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
