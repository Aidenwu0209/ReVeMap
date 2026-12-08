import numpy as np

from pose_pipeline.scene_graph import _local_bearing, build_graph


def supported(extra, lower_z=0.0):
    # The raised back edge prevents a whole-box top from acting as a contact plane.
    q = np.arange(-.48, .49, .04)
    table = np.array([(x, y, lower_z) for x in q for y in q] +
                     [(x, .48, .20) for x in q] +
                     [(-.48, -.48, z) for z in np.arange(-.55, 0, .04)])
    upper = np.array([(x, y, z) for x in np.arange(-.16, .17, .04)
                      for y in np.arange(-.12, .13, .04) for z in (.016, .056, .096)])
    upper = np.vstack([upper, extra])
    xyz = np.vstack([upper, table])
    ids = np.repeat([1, 2], [len(upper), len(table)])
    graph = build_graph(xyz, ids, ids, {"0": "unknown", "1": "case", "2": "table"},
                        world_up=[0, 0, 1])
    return [edge for edge in graph["edges"] if edge["source"] == 1 and edge["target"] == 2
            and edge["relation"] == "supported_by"]


def test_detached_noise_preserves_contact_with_registered_plane():
    islands = np.array([[2.2, 0., -.5], [2.24, 0., -.51], [2.2, .05, -.52]])
    edge, = supported(islands)
    assert edge["detached_upper_cells"] >= 2
    assert edge["plane_up_cosine"] > .99
    assert not supported(islands, lower_z=-.24)


def test_two_substantial_components_do_not_get_one_contact():
    separate = np.array([(x, y, -.50) for x in np.arange(1.8, 2.2, .045)
                         for y in np.arange(0, .4, .045)])
    assert not supported(separate)


def test_partial_neighbour_plane_is_insufficient_after_trimming():
    upper = np.array([(x, y, .018) for x in np.arange(-.24, .25, .04)
                      for y in np.arange(-.12, .13, .04)])
    adjacent_plane = np.array([(x, y, .0) for x in np.arange(-.4, .001, .04)
                               for y in np.arange(-.3, .31, .04)])
    assert _local_bearing(upper, adjacent_plane, 2, {}, .05)
    assert not _local_bearing(upper, adjacent_plane, 2, {}, .05, recovered=True)
