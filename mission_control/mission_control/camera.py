"""Camera frames for the dashboard: a ROS image re-encoded as a small JPEG, kept for the
HTTP threads that stream it as MJPEG. The default source is perception's annotated
debug image, so the stream shows the YOLO boxes."""
from __future__ import annotations

import threading
from typing import Optional, Tuple

import numpy as np

# Channel order of each supported encoding, as indices into the BGR(A) result.
CHANNELS = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}


def image_to_bgr(message) -> np.ndarray:
    """sensor_msgs/Image (8-bit colour or mono) to a BGR array. Raises ValueError otherwise."""
    channels = CHANNELS.get(message.encoding)
    if channels is None:
        raise ValueError(f"Unsupported image encoding {message.encoding!r}")
    if message.step < message.width * channels:
        raise ValueError(f"Image step {message.step} is too small for {message.width} px of {message.encoding}")
    rows = np.frombuffer(bytes(message.data), np.uint8)
    if rows.size < message.height * message.step:
        raise ValueError("Image data is shorter than height * step")
    rows = rows[: message.height * message.step].reshape(message.height, message.step)
    pixels = rows[:, : message.width * channels].reshape(message.height, message.width, channels)
    if message.encoding == "mono8":
        return np.repeat(pixels, 3, axis=2)
    if message.encoding.startswith("rgb"):
        return np.ascontiguousarray(pixels[:, :, 2::-1])
    return np.ascontiguousarray(pixels[:, :, :3])


def encode_jpeg(bgr: np.ndarray, max_width: int, quality: int) -> Tuple[bytes, int, int]:
    """The frame, shrunk to at most max_width wide, as JPEG bytes, with its width and height."""
    import cv2  # only the dashboard's camera needs OpenCV

    height, width = bgr.shape[:2]
    if max_width > 0 and width > max_width:
        height, width = round(height * max_width / width), max_width
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data.tobytes(), width, height


class FrameStore:
    """The newest JPEG, shared between the ROS thread that writes it and the HTTP
    threads that stream it. A slow client skips frames rather than queueing them."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.seq = 0
        self.jpeg: Optional[bytes] = None
        self.closed = False

    def put(self, jpeg: bytes) -> None:
        with self.condition:
            self.seq += 1
            self.jpeg = jpeg
            self.condition.notify_all()

    def latest(self) -> Optional[bytes]:
        with self.condition:
            return self.jpeg

    def wait(self, seen: int, timeout: float) -> Tuple[Optional[bytes], int]:
        """Block until a frame newer than `seen`, or timeout. Returns (frame or None, seq)."""
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.seq != seen, timeout)
            if self.seq == seen:
                return None, seen
            return self.jpeg, self.seq

    def close(self) -> None:
        with self.condition:
            self.closed = True
            self.condition.notify_all()
