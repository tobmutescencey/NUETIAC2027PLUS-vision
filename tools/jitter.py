"""Read VISION_RAW=1 output with a static camera and one object per color."""
import sys
from collections import defaultdict
from statistics import pstdev

samples = defaultdict(list)
frames = 0
for line in sys.stdin:
    fields = line.split()
    if len(fields) < 5:
        continue
    if float(fields[3]) >= 0:
        frames += 1
    for i in range(5, len(fields), 3):
        name = fields[i]
        if fields[5::3].count(name) == 1:
            samples[name, "raw" if float(fields[3]) < 0 else "filtered"].append(
                tuple(map(float, fields[i+1:i+3])))
    if frames >= 300 and float(fields[3]) < 0:
        break
for key, points in sorted(samples.items()):
    xs, ys = zip(*points)
    print(*key, f"{len(points)}/{frames} sigma_x={pstdev(xs):.3f}px sigma_y={pstdev(ys):.3f}px")
