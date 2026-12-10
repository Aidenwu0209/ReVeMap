import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import fit_registered_surface as part
import fit_supported_surface as supported


def packet(tmp_path):
    anchors = np.array(
        [[-0.04, -0.02, 0.985], [0.055, 0.025, 0.985], [0.02, -0.01, 0.985]],
        dtype=np.float32,
    )
    np.save(tmp_path / "anchors.npy", anchors)
    views = []
    for index, cx in enumerate((-0.08, 0.0, 0.08, 0.13)):
        h, w = 64 + 2 * index, 88 + 4 * index
        y, x = np.indices((h, w))
        k = np.array([[135.0, 0, w / 2], [0, 135.0, h / 2], [0, 0, 1.0]])
        pose = np.eye(4)
        pose[0, 3] = cx
        wx = (x - k[0, 2]) / 135 * 0.985 + cx
        wy = (y - k[1, 2]) / 135 * 0.985
        body = (np.abs(wx) < 0.13) & (np.abs(wy) < 0.07)
        direct = body & (np.abs(wx) < 0.095) & (np.abs(wy) < 0.047)
        color = (40 + 160 * ((x + y) % 2)).astype("u1")
        rgb = np.repeat(color[:, :, None], 3, axis=2)
        file = f"v{index}.npz"
        np.savez(
            tmp_path / file,
            K=k,
            pose=pose,
            rgb=rgb,
            depth_m=np.where(body, 0.985, 1.0).astype("f4"),
            body=body,
            direct=direct,
            region=direct,
            support=~body,
        )
        views.append({"file": file, "segment": "A" if index == 0 else "B"})
    (tmp_path / "sources.json").write_text(
        json.dumps({"anchors": "anchors.npy", "views": views, "anchor_segment": "A"})
    )
    return part.read_packet(tmp_path)


@pytest.mark.parametrize("fitter", [part.fit, supported.fit])
def test_plane_uses_independent_views_and_preserves_texture(tmp_path, fitter):
    anchors, views = packet(tmp_path)
    result = fitter(anchors, views)
    assert len(result["xyz"]) > 50
    assert result["rgb"].shape == result["xyz"].shape
    assert np.allclose(result["xyz"][:, 2], 0.985, atol=0.011)
    assert result["support"].min() >= 2
    assert np.any(result["measured"] >= 2)


def test_packet_rejects_missing_segment(tmp_path):
    packet(tmp_path)
    p = tmp_path / "sources.json"
    spec = json.loads(p.read_text())
    spec["anchor_segment"] = "absent"
    p.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="anchor-segment"):
        part.read_packet(tmp_path)


def test_repeated_view_and_corrupt_source_are_rejected(tmp_path):
    packet(tmp_path)
    path = tmp_path / "sources.json"
    spec = json.loads(path.read_bytes())
    spec["views"].append(spec["views"][0])
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="one view"):
        part.read_packet(tmp_path)
    spec["views"].pop()
    spec["views"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        part.read_packet(tmp_path)
