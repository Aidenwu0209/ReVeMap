# Joint review of an open 3D map

These optional CPU tools operate on registered observations. They leave the source files intact. Use new output directories. The map review needs the intermediate evidence used to construct the map. A PLY alone cannot support replay.

```sh
python tools/run_joint_map_review.py manifest.json reviewed
python tools/run_contact_consensus.py graph.json map_labeled.ply classes.json contacts --regions graph_regions.npz
python tools/build_object_memory.py --query-directory observations/box --sensor room.sens --map original --surface-recall --output memory
```

## Map inputs

Each file entry in the JSON manifest has a path relative to the manifest (or absolute) and its SHA-256 hex digest, e.g. `"classes": {"path":"classes.json","sha256":"..."}`. Generate all evidence for the same coordinate system, image poses, vocabulary and vertex order. NumPy archives contain no pickled objects.

- `map` is an open annotated PLY. Its semantic_id and display_semantic_id must agree. `classes` is the original name dictionary. `measured_count` is an integer giving the length of the measured prefix before any completion points.
- `geometry` is a 4 cm grid with xyz and rgb of shape (N,3), inverse mapping vertices to cells, and one term, share, votes and prob per cell. `indoor` and `fresh` hold those four arrays for two independent camera evidence banks. `anchors` contains wall_plane and floor_plane.
- `measured` has sparse cell, word, owner, votes and share arrays keyed by unique cell indices. `observations` stores object labels, records and contacts. `relations` is JSON with a separate array of [object_id, object_id, evidence] triples. `masks` stores sparse pairs, votes and seen. Optional `previous_merges` is a list of [term, source_id, destination_id] triples in application order.
- The tool checks file hashes, builds a neighborhood graph and propagates object and surface evidence. Conflicting instance partitions are resolved jointly. Local assignments are withheld when rival owners compete for one connected region. Original names remain available to the viewer. Metric class projections are external to this tool.
- Outputs include map_labeled.ply, classes.json, sparse changes.npz and receipt.json. The receipt binds input hashes to outputs. Review local gains and regressions before replacing a live map.

## Query outputs

Build the input graph against the exact map, vocabulary and region index that will be queried. Omit --regions only for graphs built without regions. The contact tool checks these bindings. Its lookup hints extend spatial queries and do not assign permanent point identities. Review geometric support separately from the correctness of the names.

Surface recall uses historical regions, registration and current depth. Interpret a recalled surface as location evidence, and count a direct detection separately. Retain ambiguous or missing results when scoring recall. Use only evidence available through the requested frame for time-limited queries.
