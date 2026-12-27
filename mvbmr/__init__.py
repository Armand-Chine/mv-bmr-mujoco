"""Observation-driven MuJoCo reproduction of MV-BMR, SI units throughout."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
RESULTS = ROOT / 'results'
HOME = (3.35, 0.)
G = 9.81
TERMINAL = 7.9    # MV-BMR §3.2.2, 0.79 cm/ms
DRAG = G / TERMINAL**2
COR = .72        # assumed normal restitution, not measured
CORK_RADIUS = .013
CONTACT = .017   # cork radius plus effective string bed half thickness
SENSOR_DT = 1/160
