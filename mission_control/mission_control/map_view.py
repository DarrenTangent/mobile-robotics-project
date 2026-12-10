"""Occupancy grids and robot poses, packed for the dashboard's map view.

A grid is sent as one base64 string of uint8 cells, row 0 at the grid's origin (y up), with
255 for unknown and 0 to 100 for occupancy, the same values as nav_msgs/OccupancyGrid.
Grids larger than `max_cells` on a side are reduced by taking the most occupied cell of
each block, so thin walls survive and a block is unknown only if all of it is.
"""
from __future__ import annotations

import base64
import math
from typing import Any, Dict

import numpy as np

UNKNOWN = 255


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def downsample(cells: np.ndarray, factor: int) -> np.ndarray:
    """Max over factor x factor blocks of an int16 grid where -1 is unknown."""
    if factor <= 1:
        return cells
    height, width = cells.shape
    padded = np.full(
        (-(-height // factor) * factor, -(-width // factor) * factor), -1, dtype=np.int16
    )
    padded[:height, :width] = cells
    rows, cols = padded.shape[0] // factor, padded.shape[1] // factor
    return padded.reshape(rows, factor, cols, factor).max(axis=(1, 3))


def grid_json(message, topic: str, max_cells: int) -> Dict[str, Any]:
    info = message.info
    width, height = info.width, info.height
    cells = np.asarray(message.data, dtype=np.int16).reshape(height, width) if width and height \
        else np.zeros((0, 0), dtype=np.int16)
    factor = max(1, -(-max(width, height) // max_cells)) if max_cells > 0 else 1
    reduced = downsample(cells, factor)
    packed = np.where(reduced < 0, UNKNOWN, np.clip(reduced, 0, 100)).astype(np.uint8)
    origin = info.origin
    return {
        "topic": topic,
        "frame": message.header.frame_id,
        "stamp": message.header.stamp.sec + message.header.stamp.nanosec / 1e9,
        "width": int(packed.shape[1]) if packed.size else 0,
        "height": int(packed.shape[0]) if packed.size else 0,
        "resolution": info.resolution * factor,
        "source_size": [width, height],
        "source_resolution": info.resolution,
        "origin": {
            "x": origin.position.x, "y": origin.position.y, "yaw": yaw_of(origin.orientation),
        },
        "counts": {
            "occupied": int(np.count_nonzero(cells >= 65)),
            "free": int(np.count_nonzero((cells >= 0) & (cells <= 25))),
            "unknown": int(np.count_nonzero(cells < 0)),
        },
        "cells": base64.b64encode(packed.tobytes()).decode("ascii"),
    }


def viewpoints_json(message) -> Dict[str, Any]:
    """message: geometry_msgs/PoseArray of planned viewpoints, in planning order."""
    return {
        "frame": message.header.frame_id,
        "points": [
            {"x": round(p.position.x, 3), "y": round(p.position.y, 3), "yaw": round(yaw_of(p.orientation), 4)}
            for p in message.poses
        ],
    }


def pose_json(header, pose, topic: str) -> Dict[str, Any]:
    """pose: geometry_msgs/Pose."""
    return {
        "topic": topic,
        "frame": header.frame_id,
        "x": round(pose.position.x, 3),
        "y": round(pose.position.y, 3),
        "yaw": round(yaw_of(pose.orientation), 4),
    }
