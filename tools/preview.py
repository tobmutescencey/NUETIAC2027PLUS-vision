"""Browser preview. Use --local for a camera attached to this machine."""

import argparse
import threading
import http.server
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
SSH = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=5", "pi5"]
REMOTE = "/mnt/data/NUETIAC2027PLUS/nailong_vision"


def camera_index(local):
    if local:
        devices = list(Path("/dev/v4l/by-id").glob("usb-*-video-index0"))
        # 有笔记本内置摄像头时，优先选择用外接摄像头模组。
        sonix = [p for p in devices if "sonix" in p.name.lower()]
        paths = [str(p.resolve()) for p in (sonix or devices)]
    else:
        probe = subprocess.run(
            SSH + ["readlink -f /dev/v4l/by-id/usb-*-video-index0"],
            capture_output=True,
            text=True,
        )
        paths = probe.stdout.splitlines() if probe.returncode == 0 else []
    if len(paths) != 1 or not paths[0].startswith("/dev/video"):
        raise ValueError("Cannot identify a unique camera. Specify its index.")
    return int(paths[0].removeprefix("/dev/video"))


camera_lock = threading.Lock()


class Preview(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        if not camera_lock.acquire(False):
            self.send_error(409, "Preview already open")
            return
        try:
            self.stream()
        finally:
            camera_lock.release()

    def stream(self):
        try:
            index = args.device if args.device is not None else camera_index(args.local)
        except (ValueError, OSError) as error:
            self.send_error(503, str(error))
            return
        command = [
            "env",
            f"VISION_HEIGHT={args.height}",
            f"VISION_PREVIEW_WIDTH={args.width}",
            f"VISION_PREVIEW_FPS={args.fps}",
            "./build/vision",
            "--preview",
            str(index),
        ]
        if not args.local:
            command = SSH + [f"cd {REMOTE} && exec " + " ".join(command)]
        print(f"{'local' if args.local else 'pi5'} /dev/video{index}", flush=True)
        try:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE)
        except OSError as error:
            self.send_error(503, str(error))
            return
        with process:
            try:
                first = process.stdout.read1(65536)
                if not first:
                    self.send_error(
                        503,
                        "No video. Check device index, permissions and camera usage.",
                    )
                    return
                self.send_response(200)
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(first)
                while data := process.stdout.read1(65536):
                    self.wfile.write(data)
            except ConnectionError:
                pass
            finally:
                process.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local", action="store_true", help="Use local camera instead of pi5"
    )
    parser.add_argument("device", nargs="?", type=int, help="V4L2 device index")
    parser.add_argument("--height", type=int, choices=(720, 1080), default=1080)
    parser.add_argument(
        "--width", type=int, default=960, help="Preview width, 320 to 1920"
    )
    parser.add_argument("--fps", type=int, default=15, help="Preview rate, 1 to 30")
    args = parser.parse_args()
    if not 320 <= args.width <= 1920 or not 1 <= args.fps <= 30:
        parser.error("Invalid preview width or fps")
    with http.server.ThreadingHTTPServer(("127.0.0.1", 8765), Preview) as server:
        print("http://127.0.0.1:8765/  Ctrl+C to stop", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
