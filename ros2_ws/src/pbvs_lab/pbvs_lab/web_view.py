"""
Web view: streams an annotated camera image to a browser and records it to a video file.

No display is needed in the container: open http://localhost:8080 on Windows (VS Code forwards the
port automatically; see the PORTS tab if it doesn't open).

Page
  /                    live view + Start/Stop recording buttons + list of recordings
  /stream              MJPEG stream (also works directly in an <img> tag or VLC)
  /snapshot            the current frame as a JPEG
  /status              JSON: recording state, file, length, incoming frame rate
  /record/start        POST: start recording        /record/stop   POST: stop recording
  /recordings/<file>   download / play a recording
ROS
  subscribes  <topic> (sensor_msgs/Image, default /PBVS_exercise/view)
              /web_view/record (std_msgs/Bool): true = start, false = stop recording
              (e.g.  ros2 topic pub -1 /web_view/record std_msgs/msg/Bool "{data: true}")

Recordings are H.264 .mp4 files (play in a browser, Windows Media Player, VLC) written in real time:
the recorder runs at a fixed `fps` and repeats the latest frame if the camera is slower, so the
video plays back at the speed things happened. Default folder: <repo>/recordings, which is the
repository's recordings/ folder on Windows too.

Parameters: topic, port (8080), fps (15), record_dir, title, jpeg_quality (80).
"""
import json
import os
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool


def default_record_dir():
    """<repo>/recordings, found from this file (src/pbvs_lab/pbvs_lab/web_view.py) or the cwd."""
    here = os.path.dirname(os.path.realpath(__file__))
    for root in (os.path.join(here, '..', '..', '..', '..'), os.getcwd()):
        root = os.path.abspath(root)
        if os.path.isdir(os.path.join(root, 'ros2_ws')):
            return os.path.join(root, 'recordings')
    return os.path.join(os.path.expanduser('~'), 'recordings')


PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
 body {{ font-family: sans-serif; background: #1e1e1e; color: #ddd; margin: 16px; }}
 h1 {{ font-size: 20px; margin: 0 0 10px; }}
 #view {{ max-width: 100%; border: 1px solid #444; background: #000; }}
 button {{ font-size: 15px; padding: 7px 16px; margin-right: 8px; border-radius: 4px; border: 0;
          cursor: pointer; }}
 #start {{ background: #c62828; color: #fff; }} #stop {{ background: #555; color: #fff; }}
 #status {{ margin: 10px 0; font-family: monospace; }}
 .rec {{ color: #ff5252; font-weight: bold; }}
 a {{ color: #64b5f6; }} li {{ margin: 3px 0; font-family: monospace; }}
</style></head>
<body>
<h1>{title} <small style="color:#888">({topic})</small></h1>
<img id="view" src="/stream" alt="waiting for camera...">
<div id="status">...</div>
<button id="start" onclick="cmd('start')">&#9679; Start recording</button>
<button id="stop" onclick="cmd('stop')">&#9632; Stop</button>
<a href="/snapshot" download="snapshot.jpg">Save snapshot</a>
<h3>Recordings <small style="color:#888">({record_dir})</small></h3>
<ul id="files"></ul>
<script>
async function cmd(c) {{ await fetch('/record/' + c, {{method: 'POST'}}); refresh(); }}
async function refresh() {{
  try {{
    const s = await (await fetch('/status')).json();
    const st = document.getElementById('status');
    st.innerHTML = (s.recording
        ? '<span class="rec">&#9679; REC</span> ' + s.file + '  ' + s.seconds.toFixed(1) + ' s'
        : 'not recording') + '   |   camera ' + s.fps_in.toFixed(1) + ' fps' +
        (s.age > 2 ? '   |   <span class="rec">no frames for ' + s.age.toFixed(0) + ' s</span>' : '');
    document.getElementById('files').innerHTML = s.files.map(f =>
        '<li><a href="/recordings/' + f.name + '" target="_blank">' + f.name + '</a>  ' +
        (f.size / 1e6).toFixed(1) + ' MB</li>').join('') || '<li>none yet</li>';
  }} catch (e) {{ document.getElementById('status').textContent = 'web_view node not reachable'; }}
}}
refresh(); setInterval(refresh, 1000);
</script>
</body></html>
"""


class WebView(Node):

    def __init__(self):
        super().__init__('web_view')
        self.topic = self.declare_parameter('topic', '/PBVS_exercise/view').value
        self.port = int(self.declare_parameter('port', 8080).value)
        self.fps = float(self.declare_parameter('fps', 15.0).value)
        self.record_dir = self.declare_parameter('record_dir', default_record_dir()).value
        self.title = self.declare_parameter('title', 'Camera view').value
        self.jpeg_quality = int(self.declare_parameter('jpeg_quality', 80).value)

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.new_jpeg = threading.Condition(self.lock)
        self.frame = None           # latest BGR frame
        self.jpeg = None            # latest frame as JPEG bytes (for the stream)
        self.frame_id = 0
        self.last_frame_time = None
        self.fps_in = 0.0

        # Recording state (guarded by self.lock)
        self.writer = None
        self.rec_file = None
        self.rec_size = None
        self.rec_start = None
        self.rec_frames = 0

        self.create_subscription(Image, self.topic, self.image_callback, 1)
        self.create_subscription(Bool, '/web_view/record', self.record_callback, 10)
        self.rec_timer = self.create_timer(1.0 / self.fps, self.record_tick)

        try:
            self.server = ThreadingHTTPServer(('0.0.0.0', self.port), self.make_handler())
        except OSError as e:
            self.get_logger().error(
                f"Port {self.port} is already in use ({e}). Another web_view is probably still running "
                f"(e.g. from an earlier launch). Stop it with:  pkill -f lib/pbvs_lab/web_view  "
                f"then relaunch, or pass a different port.")
            raise
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.get_logger().info(
            f"Web view of {self.topic}: open http://localhost:{self.port} "
            f"(recordings go to {self.record_dir})")

    # ---------------------------------------------------------------- images in
    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        now = time.monotonic()
        with self.lock:
            if self.last_frame_time is not None:
                dt = now - self.last_frame_time
                if dt > 0:
                    self.fps_in = 0.9 * self.fps_in + 0.1 * (1.0 / dt) if self.fps_in else 1.0 / dt
            self.last_frame_time = now
            self.frame = frame
            if ok:
                self.jpeg = buf.tobytes()
            self.frame_id += 1
            self.new_jpeg.notify_all()

    # ---------------------------------------------------------------- recording
    def start_recording(self):
        with self.lock:
            if self.writer is not None:
                return self.rec_file
            if self.frame is None:
                self.get_logger().warn('No camera frames yet: recording not started')
                return None
            os.makedirs(self.record_dir, exist_ok=True)
            name = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + \
                self.topic.strip('/').replace('/', '_') + '.mp4'
            path = os.path.join(self.record_dir, name)
            h, w = self.frame.shape[:2]
            writer = None
            for codec in ('avc1', 'mp4v'):      # H.264 plays everywhere; mp4v is the fallback
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), self.fps, (w, h))
                if writer.isOpened():
                    break
            if writer is None or not writer.isOpened():
                self.get_logger().error(f'Could not open a video writer for {path}')
                return None
            self.writer, self.rec_file, self.rec_size = writer, name, (w, h)
            self.rec_start, self.rec_frames = time.monotonic(), 0
        self.get_logger().info(f'Recording started: {path}')
        return name

    def stop_recording(self):
        with self.lock:
            writer, name, frames = self.writer, self.rec_file, self.rec_frames
            self.writer = None
        if writer is not None:
            writer.release()
            self.get_logger().info(
                f'Recording stopped: {name} ({frames} frames, {frames / self.fps:.1f} s)')
        return name

    def record_tick(self):
        """Writes frames at a fixed rate, repeating the latest one, so playback is real time."""
        with self.lock:
            if self.writer is None or self.frame is None:
                return
            due = int((time.monotonic() - self.rec_start) * self.fps) + 1
            frame = self.frame
            if (frame.shape[1], frame.shape[0]) != self.rec_size:
                frame = cv2.resize(frame, self.rec_size)
            while self.rec_frames < due:
                self.writer.write(frame)
                self.rec_frames += 1

    def record_callback(self, msg):
        self.start_recording() if msg.data else self.stop_recording()

    # ---------------------------------------------------------------- web
    def status(self):
        with self.lock:
            rec = self.writer is not None
            seconds = self.rec_frames / self.fps if rec else 0.0
            age = time.monotonic() - self.last_frame_time if self.last_frame_time else 1e9
            st = {'recording': rec, 'file': self.rec_file if rec else None, 'seconds': seconds,
                  'fps_in': self.fps_in if age < 2 else 0.0, 'age': min(age, 9999)}
        files = []
        if os.path.isdir(self.record_dir):
            for f in sorted(os.listdir(self.record_dir), reverse=True):
                if f.endswith(('.mp4', '.avi')):
                    files.append({'name': f, 'size': os.path.getsize(os.path.join(self.record_dir, f))})
        st['files'] = files
        return st

    def placeholder_jpeg(self):
        img = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(img, f'waiting for {self.topic} ...', (30, 240), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (200, 200, 200), 2)
        return cv2.imencode('.jpg', img)[1].tobytes()

    def make_handler(self):
        node = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass    # keep the ROS console clean

            def send_bytes(self, body, ctype, code=200, extra=None):
                self.send_response(code)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split('?')[0]
                if path == '/':
                    page = PAGE.format(title=node.title, topic=node.topic, record_dir=node.record_dir)
                    self.send_bytes(page.encode(), 'text/html; charset=utf-8')
                elif path == '/stream':
                    self.stream()
                elif path == '/snapshot':
                    with node.lock:
                        jpg = node.jpeg
                    self.send_bytes(jpg or node.placeholder_jpeg(), 'image/jpeg')
                elif path == '/status':
                    self.send_bytes(json.dumps(node.status()).encode(), 'application/json')
                elif path.startswith('/recordings/'):
                    self.send_file(os.path.basename(path))
                else:
                    self.send_bytes(b'not found', 'text/plain', 404)

            def do_POST(self):
                path = self.path.split('?')[0]
                if path == '/record/start':
                    node.start_recording()
                elif path == '/record/stop':
                    node.stop_recording()
                else:
                    self.send_bytes(b'not found', 'text/plain', 404)
                    return
                self.send_bytes(json.dumps(node.status()).encode(), 'application/json')

            def send_file(self, name):
                path = os.path.join(node.record_dir, name)
                if not name or not os.path.isfile(path):
                    self.send_bytes(b'not found', 'text/plain', 404)
                    return
                with open(path, 'rb') as f:
                    body = f.read()
                ctype = 'video/mp4' if name.endswith('.mp4') else 'video/x-msvideo'
                self.send_bytes(body, ctype, extra={'Content-Disposition': f'inline; filename="{name}"'})

            def stream(self):
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                last_id = -1
                try:
                    while rclpy.ok():
                        with node.lock:
                            node.new_jpeg.wait_for(lambda: node.frame_id != last_id, timeout=1.0)
                            jpg, last_id = node.jpeg, node.frame_id
                        if jpg is None:
                            jpg = node.placeholder_jpeg()
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' +
                                         str(len(jpg)).encode() + b'\r\n\r\n' + jpg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass    # browser tab closed

        return Handler

    def destroy_node(self):
        self.stop_recording()
        self.server.shutdown()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = WebView()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
