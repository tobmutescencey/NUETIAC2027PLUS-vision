"""Sample live coordinate output on Linux without saving images."""
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

root = Path(__file__).resolve().parent.parent
device = str(int(sys.argv[1]))
for height in ("720", "1080"):
    with subprocess.Popen(["./build/vision", "--camera", device], cwd=root,
                          stdout=subprocess.PIPE, text=True,
                          env=dict(os.environ, VISION_HEIGHT=height)) as proc:
        try:
            for _ in range(15):
                if not proc.stdout.readline():
                    sys.exit("Camera unavailable")
            start = time.monotonic()
            samples = []
            for _ in range(120):
                row = proc.stdout.readline().split()
                if len(row) < 5:
                    sys.exit("Camera disconnected")
                samples.append(row)
            seconds = time.monotonic() - start
            status = Path(f"/proc/{proc.pid}/status").read_text().splitlines()
            peak = next(int(s.split()[1]) for s in status if s.startswith("VmHWM:"))
            times = sorted(float(row[3]) for row in samples)
            print(f"requested={height} actual={row[1]}x{row[2]} fps={120/seconds:.1f} "
                  f"peak_RSS={peak/1024:.1f}MiB median={statistics.median(times):.2f}ms "
                  f"p95={times[113]:.2f}ms mean_hits={statistics.mean(int(s[4]) for s in samples):.2f}")
        finally:
            proc.terminate()
