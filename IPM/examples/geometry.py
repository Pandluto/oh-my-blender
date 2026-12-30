"""Infer the pitch of a facade and the apothem of a polygonal collar."""
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from IPM.algorithms.rules import collar_apothem, fit_bays


if __name__ == "__main__":
    bays = fit_bays(12, [0, 1, 3, 4], [2, 4, 8, 10], total=5)
    print(f"pitch={bays.pitch:g}, margin={bays.margin:g}, RMS={bays.rms:g}")
    print("unseen center =", bays.centers(12)[2])
    print("wider facade =", bays.centers(15).tolist())
    radius = collar_apothem([[1, 1], [-1, -1]], sides=8, clearance=0.1)
    print(f"collar apothem = {radius:.8f}")
