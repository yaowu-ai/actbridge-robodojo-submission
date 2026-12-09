"""The calibration scene's objects (PROTOCOL.md's grid), shared by scene.py and run.py. Standard library only."""

from __future__ import annotations

import math

WIDTHS = (0.02, 0.04, 0.06)  # m: a cuboid's two horizontal sides, a cylinder's diameter
HEIGHTS = (0.01, 0.04, 0.10)  # m
SHAPES = ("cuboid", "cylinder")  # a cylinder stands on its end
FRICTIONS = (0.5, 1.0)  # static = dynamic
DENSITY = 500.0  # kg/m3


def objects() -> list[dict]:
    found = []
    for shape in SHAPES:
        for width in WIDTHS:
            for height in HEIGHTS:
                for friction in FRICTIONS:
                    area = width * width if shape == "cuboid" else math.pi * width * width / 4
                    found.append({
                        "name": f"{shape}_w{round(width * 1000):03d}_h{round(height * 1000):03d}_f{round(friction * 10):02d}",
                        "shape": shape, "width": width, "height": height, "friction": friction,
                        "mass": round(DENSITY * area * height, 6),
                    })
    return found
