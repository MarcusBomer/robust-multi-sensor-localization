import struct

import numpy as np

from msloc.datasets.hilti import parse_pointcloud2_xyz
from msloc.datasets.hilti import parse_pose_stamped
from msloc.datasets.hilti import pose_samples_to_matrices
from msloc.datasets.rosbag1 import parse_ros1_header


def _field(name: str, offset: int, datatype: int, count: int = 1) -> bytes:
    raw = name.encode("utf-8")
    return (
        struct.pack("<I", len(raw))
        + raw
        + struct.pack("<IBI", offset, datatype, count)
    )


def _std_header(seq: int, stamp: float, frame_id: str) -> bytes:
    sec = int(stamp)
    nsec = int(round((stamp - sec) * 1e9))
    raw_frame = frame_id.encode("utf-8")
    return struct.pack("<III", seq, sec, nsec) + struct.pack("<I", len(raw_frame)) + raw_frame


def test_parse_ros1_header_decodes_length_prefixed_fields():
    fields = [
        b"op=" + b"\x07",
        b"topic=/os_cloud_node/points",
        b"type=sensor_msgs/PointCloud2",
    ]
    header = b"".join(struct.pack("<I", len(f)) + f for f in fields)

    decoded = parse_ros1_header(header)

    assert decoded["op"] == b"\x07"
    assert decoded["topic"] == b"/os_cloud_node/points"
    assert decoded["type"] == b"sensor_msgs/PointCloud2"


def test_parse_pose_stamped_extracts_header_translation_and_quaternion():
    payload = (
        _std_header(9, 12.25, "vicon")
        + struct.pack("<ddd", 1.0, 2.0, 3.0)
        + struct.pack("<dddd", 0.1, 0.2, 0.3, 0.9)
    )

    pose = parse_pose_stamped(payload)

    assert pose.stamp == 12.25
    assert pose.frame_id == "vicon"
    assert np.allclose(pose.position, [1.0, 2.0, 3.0])
    assert np.allclose(pose.quaternion_xyzw, [0.1, 0.2, 0.3, 0.9])


def test_parse_pointcloud2_xyz_reads_finite_xyz_fields():
    points = [
        (1.0, 2.0, 3.0, 10.0),
        (4.0, 5.0, 6.0, 20.0),
        (np.nan, 8.0, 9.0, 30.0),
    ]
    data = b"".join(struct.pack("<ffff", *p) for p in points)
    payload = (
        _std_header(4, 20.5, "os_sensor")
        + struct.pack("<II", 1, len(points))
        + struct.pack("<I", 4)
        + _field("x", 0, 7)
        + _field("y", 4, 7)
        + _field("z", 8, 7)
        + _field("intensity", 12, 7)
        + struct.pack("<BII", 0, 16, len(data))
        + struct.pack("<I", len(data))
        + data
        + struct.pack("<B", 1)
    )

    cloud = parse_pointcloud2_xyz(payload)

    assert cloud.stamp == 20.5
    assert cloud.frame_id == "os_sensor"
    assert cloud.xyz.shape == (2, 3)
    assert np.allclose(cloud.xyz, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_pose_samples_to_matrices_uses_nearest_timestamps():
    payload_a = (
        _std_header(1, 1.0, "vicon")
        + struct.pack("<ddd", 1.0, 0.0, 0.0)
        + struct.pack("<dddd", 0.0, 0.0, 0.0, 1.0)
    )
    payload_b = (
        _std_header(2, 2.0, "vicon")
        + struct.pack("<ddd", 2.0, 0.0, 0.0)
        + struct.pack("<dddd", 0.0, 0.0, 0.0, 1.0)
    )
    poses = [parse_pose_stamped(payload_a), parse_pose_stamped(payload_b)]

    matrices = pose_samples_to_matrices(poses, np.array([0.9, 1.7]))

    assert matrices.shape == (2, 4, 4)
    assert np.allclose(matrices[:, :3, 3], [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
