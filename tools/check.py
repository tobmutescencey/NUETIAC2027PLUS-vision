"""Run with the four original photos in upload order."""
import subprocess
import sys

expected = [
    {},
    {"blue": (2020, 2546)},
    {"blue": (2024, 590)},
    {"blue": (1410, 2300), "black": (2790, 2300), "yellow": (2140, 3200),
     "light_blue": (990, 3550), "red": (3230, 3420), "green": (2230, 4370)},
]
if len(sys.argv) != 5:
    sys.exit("python3 tools/check.py SIDE OVERHEAD OBLIQUE GROUP")
for bench in (False, True):
    cmd = ["build/vision"] + (["--bench"] if bench else []) + sys.argv[1:]
    rows = subprocess.check_output(cmd, text=True).splitlines()
    assert len(rows) == 4
    for row, targets in zip(rows, expected):
        print(row)
        fields = row.split()
        assert int(fields[4]) == len(targets)
        actual = {fields[i]: tuple(map(float, fields[i+1:i+3]))
                  for i in range(5, len(fields), 3)}
        assert actual.keys() == targets.keys()
        for name, (x, y) in targets.items():
            if bench:
                x, y = 639-y*640/5712, x*480/4284
            u, v = actual[name]
            assert (x-u)**2+(y-v)**2 < (4 if bench else 30)**2, name
