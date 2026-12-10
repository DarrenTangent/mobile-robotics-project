import base64
import math

import numpy as np
from geometry_msgs.msg import Pose
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Header

from mission_control.map_view import downsample, grid_json, pose_json


def occupancy_grid(width, height, data, resolution=0.05, frame="odom"):
    message = OccupancyGrid()
    message.header.frame_id = frame
    message.info.width, message.info.height, message.info.resolution = width, height, resolution
    message.info.origin.position.x, message.info.origin.position.y = -1.0, -2.0
    message.info.origin.orientation.w = 1.0
    message.data = [int(value) for value in data]
    return message


def cells(grid):
    raw = np.frombuffer(base64.b64decode(grid["cells"]), dtype=np.uint8)
    return raw.reshape(grid["height"], grid["width"])


def test_small_grid_is_sent_cell_for_cell():
    grid = grid_json(occupancy_grid(3, 2, [-1, 0, 100, 50, -1, 0]), "mapping/premap_grid", 400)
    assert grid["topic"] == "mapping/premap_grid" and grid["frame"] == "odom"
    assert (grid["width"], grid["height"], grid["resolution"]) == (3, 2, 0.05)
    assert grid["origin"] == {"x": -1.0, "y": -2.0, "yaw": 0.0}
    assert grid["counts"] == {"occupied": 1, "free": 2, "unknown": 2}
    assert cells(grid).tolist() == [[255, 0, 100], [50, 255, 0]], "row 0 is the origin row"


def test_large_grid_keeps_thin_walls_and_unknown_blocks():
    data = np.full((8, 8), 0, dtype=np.int16)
    data[:, 5] = 100          # a one-cell wall
    data[4:, :4] = -1         # an unseen corner
    grid = grid_json(occupancy_grid(8, 8, data.flatten()), "/map", 4)
    assert (grid["width"], grid["height"]) == (4, 4)
    assert math.isclose(grid["resolution"], 0.1)
    assert grid["source_size"] == [8, 8]
    shown = cells(grid)
    assert shown[:, 2].tolist() == [100] * 4, "the wall survives"
    assert shown[2:, :2].tolist() == [[255, 255], [255, 255]]
    assert shown[0, 0] == 0


def test_downsample_pads_ragged_edges_with_unknown():
    reduced = downsample(np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.int16), 2)
    assert reduced.tolist() == [[0, 0], [0, 0]]
    assert downsample(np.array([[-1, -1, -1]], dtype=np.int16), 2).tolist() == [[-1, -1]]


def test_empty_grid():
    grid = grid_json(occupancy_grid(0, 0, []), "/map", 400)
    assert (grid["width"], grid["height"], grid["cells"]) == (0, 0, "")


def test_pose_json_gives_yaw():
    pose = Pose()
    pose.position.x, pose.position.y = 1.23456, -0.5
    pose.orientation.z, pose.orientation.w = math.sin(math.pi / 4), math.cos(math.pi / 4)
    header = Header(frame_id="map")
    assert pose_json(header, pose, "localization/pose") == {
        "topic": "localization/pose", "frame": "map", "x": 1.235, "y": -0.5, "yaw": 1.5708,
    }
