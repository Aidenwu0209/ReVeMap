"""Append observed parts to an existing hinged-device submap. See docs/hinged-device.md."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fit_registered_surface import read_packet
from plyfile import PlyData, PlyElement
from reconstruct_hinged_device import append_vertices, extend_footprint, fit
from render_observed_camera import digest


def combine(vertices, device_start, parent_end, extras):
    """Move newly appended room samples before the registered device range."""
    if (
        not 0 <= device_start < parent_end <= len(vertices)
        or extras.dtype != vertices.dtype
    ):
        raise ValueError("Incompatible device range or vertex fields")
    return np.concatenate(
        [
            vertices[:device_start],
            vertices[parent_end:],
            vertices[device_start:parent_end],
            extras,
        ]
    )


def run(manifest, output):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(manifest.read_bytes())

    def checked(p, sha):
        if not sha or digest(p) != sha:
            raise ValueError("Input checksum mismatch")
        return p

    def ref(name):
        f = config[name]
        return checked(manifest.parent / f["path"], f["sha256"])

    src = ref("sources")
    if src.name != "sources.json":
        raise ValueError("Expected a source packet manifest")
    spec = json.loads(src.read_bytes())
    checked(src.parent / spec["anchors"], spec["anchors_sha"])
    for row in spec["views"]:
        checked(src.parent / row["file"], row["sha256"])
    anchors, views = read_packet(src.parent)
    v = PlyData.read(ref("map"), mmap="r")["vertex"].data
    classes = ref("classes")
    names = json.loads(classes.read_bytes())
    start, first, end = (
        config[k] for k in ("device_start", "first_fitted", "device_end")
    )
    panel, key, owner = (config[k] for k in ("screen_id", "input_id", "owner"))
    if any(
        type(i) is not int for i in (start, first, end, panel, key, owner)
    ) or not 0 <= start < first < end <= len(v):
        raise ValueError("Invalid source ranges")
    if str(panel) not in names or str(key) not in names:
        raise ValueError("Select existing open labels")
    block = v[start:end]
    if np.any(block["instance_id"] != owner) or np.any(block["semantic_id"] != key):
        raise ValueError("Unexpected owner or part in registered range")
    xyz = np.column_stack([block[k] for k in "xyz"])
    if xyz[: first - start].shape != anchors.shape or not np.allclose(
        xyz[: first - start], anchors, rtol=0, atol=1e-6
    ):
        raise ValueError("Registered anchors differ from input map")
    model = extend_footprint(fit(anchors, views), views, xyz[first - start :])
    extra = append_vertices(model, v, owner, panel, key)
    out = combine(v, start, end, extra)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "review"
        dest.mkdir()
        PlyData([PlyElement.describe(out, "vertex")]).write(
            str(dest / "map_labeled.ply")
        )
        np.savez_compressed(dest / "device-evidence.npz", **model)
        np.savez_compressed(dest / "device-extra.npz", extra=extra)
        (dest / "classes.json").write_bytes(classes.read_bytes())
        receipt = {
            "manifest_sha": digest(manifest),
            "parent_sha": config["map"]["sha256"],
            "device_start": start + len(v) - end,
            "first_fitted": first + len(v) - end,
            "extension_start": len(v),
            "extension_end": len(out),
            "panel": len(model["panel_xyz"]),
            "input": len(model["input_xyz"]),
            "outputs": {p.name: digest(p) for p in sorted(dest.iterdir())},
        }
        (dest / "receipt.json").write_text(
            json.dumps(receipt, indent=2), encoding="utf8"
        )
        dest.rename(output)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    print(json.dumps(run(a.manifest, a.output)))
