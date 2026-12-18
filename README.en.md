# ReVeMap

[简体中文](README.md) | **English**

ReVeMap turns RGB-D recordings into searchable 3D semantic maps. It estimates camera poses, reconstructs the geometry and matches SAM3 masks across views to identify individual objects. A vision-language model (VLM) suggests open-vocabulary names from image crops. You can locate objects, query their spatial relationships and look up earlier observations.

**[Pipeline and data flow](docs/pipeline.md) · [Guides and command reference](docs/README.md) · [R18 multi-view review](docs/rgbd-observation-review.md)**

The detailed guides are in Chinese.

## Choose an entry point

| Task | Command | Result |
|---|---|---|
| Check the installation and try a query | `revemap demo` | A synthetic map and scene graph |
| Connect an Orbbec camera or iPad | [`revemap gui`](docs/capture-and-query.md) | RGB-D recordings, maps and scan history |
| Reconstruct geometry only | [`revemap run-rgbd`](docs/run-rgbd.md#只重建几何) | An estimated trajectory and point cloud |
| Build a semantic map from a recording | [`revemap run-sam3`](docs/run-rgbd.md) | A point cloud with instance IDs, naming evidence and an artifact manifest |
| Inspect a separately published open-vocabulary map | [`revemap review`](docs/capture-and-query.md#windows-与-ipad-地图回看) | RGB, semantic and instance views in the browser |
| Look up an object that has left the scene | [`revemap query-memory`](docs/temporal-object-query.md) | Observations up to a given frame or time |

## Quick start

Use Python 3.11 or 3.12. On Linux or macOS, run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
revemap --help
revemap demo --output outputs/synthetic-demo
revemap query-scene --graph outputs/synthetic-demo/scene_graph.json --label chair
revemap query-scene --graph outputs/synthetic-demo/scene_graph.json --label cup --relation supported_by --reference-id 1
```

On Windows, use PowerShell to create the environment with `py -3.12 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Continue from the `pip install` command above.

The demo contains a table (instance 1), a cup (2) and a chair (3). The first query finds the chair. The second finds the cup on the table. The demo checks the installation, file handling and queries without running any models. Use a new output directory for each run.

## Map an RGB-D recording

Copy the [example configuration](configs/semantic_runtime.example.json) to `configs/semantic_runtime.local.json`. Follow the [runtime guide](docs/run-rgbd.md) to configure the external models and Python interpreters and prepare the RGB-D manifest. The base installation does not include model weights.

```bash
revemap run-sam3 --manifest /absolute/path/to/manifest.json \
  --runtime configs/semantic_runtime.local.json --output outputs/run-stride
revemap build-scene-graph --result outputs/run-stride --output outputs/scene_graph.json
revemap query-scene --graph outputs/scene_graph.json --question 'how many chairs are there'
```

The CLI enables VLM naming and anchored surface completion by default. After mapping, follow the `artifacts` field in `COMPLETE.json` to the [final map manifest](docs/pipeline.md#如何找到最终地图). Keep the class table and naming evidence with the map for queries that depend on object identity.

### CPU parallelism and stage scheduling

| Setting | What it controls |
| --- | --- |
| [Instance matching](src/pose_pipeline/instance_association.py) and [anchored completion](src/pose_pipeline/semantic_runtime/completion.py) | Both schedules use SciPy `workers=-1` for batched nearest-neighbor queries. Matching preserves the candidate order. In each direction, only points strictly less than 5 cm from their nearest neighbor count toward coverage. |
| [Stage scheduling](src/pose_pipeline/semantic_runtime/pipeline.py) | The `run-sam3` default, `--schedule parallel`, allows geometry fusion to overlap with segmentation and instance fusion to overlap with naming. The GUI defaults to `serial`, running one stage at a time. |
| Pose graph | `run-rgbd --graph-threads` sets the thread count for the pose graph stage alone. Fusion inherits the OpenMP, MKL and OpenBLAS settings of the launching environment. |

With the development dependencies installed, run `python -m pytest -q tests/test_fusion_threads.py` to check thread settings and the 5 cm boundary. Wall time also depends on point count, hardware and concurrent workloads.

## Scene graphs and queries

The [capture, query and HTTP guide](docs/capture-and-query.md) explains how to inspect instances, distinguish objects with the same name and export results. A static scene graph describes spatial relationships in a map. To look up past observations, build a separate [query timeline](docs/temporal-object-query.md) from the saved observations.

## Optional review and evaluation

* [R18 observation review](docs/rgbd-observation-review.md) uses a registered open-vocabulary map, the original sensor file and a mask index to refine camera poses, split masks and reassociate observations across views.
* [Open-vocabulary naming and refinement](docs/open-names.md) explains how to locate objects with new phrases while retaining their original classes and names.
* [Results and evaluation](docs/evaluation.md) covers exporting ScanNet inputs for CD and PQ. The evaluation vocabulary applies only to export and scoring.
* [Experiment history](docs/experiments.md) records test conditions, results and limitations. Run `python -m pytest -q` and `python -m build` to test and package the current checkout.
