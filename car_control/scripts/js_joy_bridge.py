#!/usr/bin/env python3
"""Publish sensor_msgs/Joy from a Linux joystick device (/dev/input/js0).

A stand-in for joy_node when it cannot open the controller: joy_node reads
/dev/input/event*, which only the desktop's logged-in user (or gdm at the
login screen) can read, while /dev/input/js0 is readable by everyone.

Matches joy_node's conventions so car_control works unchanged:
  * axes are scaled to [-1, 1] with the sign flipped (stick up / left is
    positive; a trigger rests at +1 and is -1 fully pulled), with a 0.05 deadzone
  * buttons are 0/1, in the kernel's order (0 cross, 1 circle, 2 triangle, ...)
  * messages repeat at autorepeat_rate (20 Hz) while the controller is connected

When the controller disconnects the bridge stops publishing, so car_control's
0.5 s joy timeout stops the car. It never repeats a stale state.

Run:  python3 js_joy_bridge.py [--ros-args -p device:=/dev/input/js0]
"""
import array
import fcntl
import os
import select
import struct
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy

JSIOCGAXES = 0x80016a11
JSIOCGBUTTONS = 0x80016a12
JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80
EVENT = struct.Struct('<IhBB')  # time ms, value, type, number


class JsJoyBridge(Node):
    def __init__(self):
        super().__init__('js_joy_bridge')
        self.device = self.declare_parameter('device', '/dev/input/js0').value
        self.rate = float(self.declare_parameter('autorepeat_rate', 20.0).value)
        self.deadzone = float(self.declare_parameter('deadzone', 0.05).value)
        self.pub = self.create_publisher(Joy, 'joy', 10)

    def scale(self, value):
        v = -value / 32767.0
        v = max(-1.0, min(1.0, v))
        return 0.0 if abs(v) < self.deadzone else v

    def publish(self, axes, buttons):
        msg = Joy()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'joy'
        msg.axes = list(axes)
        msg.buttons = list(buttons)
        self.pub.publish(msg)

    def run_device(self, fd):
        n = array.array('B', [0])
        fcntl.ioctl(fd, JSIOCGAXES, n)
        axes = [0.0] * n[0]
        fcntl.ioctl(fd, JSIOCGBUTTONS, n)
        buttons = [0] * n[0]
        self.get_logger().info(
            f'Opened {self.device}: {len(axes)} axes, {len(buttons)} buttons')

        period = 1.0 / self.rate
        next_pub = time.monotonic()
        ready = False  # publish only once the driver has sent the initial state
        while rclpy.ok():
            timeout = max(0.0, next_pub - time.monotonic())
            r, _, _ = select.select([fd], [], [], timeout)
            changed = False
            if r:
                data = os.read(fd, EVENT.size * 64)
                if not data:
                    raise OSError('device closed')
                for off in range(0, len(data) - EVENT.size + 1, EVENT.size):
                    _, value, etype, number = EVENT.unpack_from(data, off)
                    kind = etype & ~JS_EVENT_INIT
                    if kind == JS_EVENT_AXIS and number < len(axes):
                        axes[number] = self.scale(value)
                    elif kind == JS_EVENT_BUTTON and number < len(buttons):
                        buttons[number] = 1 if value else 0
                    if not etype & JS_EVENT_INIT:
                        ready = changed = True
                if not ready:
                    # Initial-state events arrive in a burst on open; start
                    # publishing once they are in.
                    ready = True
                    continue
            now = time.monotonic()
            if ready and (changed or now >= next_pub):
                self.publish(axes, buttons)
                next_pub = now + period

    def spin(self):
        while rclpy.ok():
            try:
                fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
            except OSError as e:
                self.get_logger().warn(f'Waiting for {self.device}: {e}',
                                       throttle_duration_sec=10.0)
                time.sleep(1.0)
                continue
            try:
                self.run_device(fd)
            except OSError as e:
                # Stop publishing; car_control stops the car after 0.5 s.
                self.get_logger().error(f'{self.device} lost ({e}); joy stopped')
            finally:
                os.close(fd)
            time.sleep(1.0)


def main():
    rclpy.init()
    node = JsJoyBridge()
    try:
        node.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
