"""
Camera watchdog: restarts the RealSense node when its stream dies.

Over usbipd (USB 2) the D415 sometimes drops off the bus right as its stream starts; the
realsense2_camera node then floods "No such device" and never recovers by itself (the container
has no udev events to tell librealsense the camera came back). usbipd --auto-attach re-attaches
the camera within ~2 s, so a fresh camera node works again.

This node watches the colour topic. If no frame arrives within `startup_grace` s of a (re)start,
or frames stop for `timeout` s, it kills the realsense2_camera_node process; the launch file
starts it again (respawn=True).
"""
import os
import signal
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def find_pids(name):
    """PIDs of processes whose command line contains `name` (from /proc)."""
    pids = []
    for entry in os.listdir('/proc'):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            with open(f'/proc/{entry}/cmdline', 'rb') as f:
                cmd = f.read().replace(b'\0', b' ').decode(errors='ignore')
        except OSError:
            continue
        if name in cmd.split(' ')[0]:   # match the executable only, not arguments
            pids.append(int(entry))
    return pids


class CameraWatchdog(Node):

    def __init__(self):
        super().__init__('camera_watchdog')
        self.topic = self.declare_parameter('topic', '/camera/camera/color/image_raw').value
        self.timeout = float(self.declare_parameter('timeout', 5.0).value)
        self.startup_grace = float(self.declare_parameter('startup_grace', 10.0).value)
        self.process = self.declare_parameter('process', 'realsense2_camera_node').value

        self.last_frame = None              # time of the last frame (None: none since (re)start)
        self.started = time.monotonic()     # time of the last (re)start
        self.restarts = 0
        self.create_subscription(Image, self.topic, self.on_frame, qos_profile_sensor_data)
        self.create_timer(1.0, self.check)
        self.get_logger().info(f'Watching {self.topic} (restart after {self.timeout:.0f} s without frames)')

    def on_frame(self, _msg):
        if self.last_frame is None:
            msg = 'Camera streaming' + (f' again after restart {self.restarts}' if self.restarts else '')
            self.get_logger().info(msg)
        self.last_frame = time.monotonic()

    def check(self):
        now = time.monotonic()
        if self.last_frame is None:
            if now - self.started < self.startup_grace:
                return
            reason = f'no frames {self.startup_grace:.0f} s after start'
        elif now - self.last_frame > self.timeout:
            reason = f'no frames for {self.timeout:.0f} s'
        else:
            return

        pids = find_pids(self.process)
        self.restarts += 1
        self.get_logger().warn(f'Camera stream dead ({reason}): restarting camera node '
                               f'(restart {self.restarts}, pids {pids})')
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.last_frame = None
        self.started = now   # give the respawned node its start-up grace


def main(args=None):
    rclpy.init(args=args)
    node = CameraWatchdog()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
