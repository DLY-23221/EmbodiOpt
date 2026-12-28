"""Preview HOME pivot choices in a synthetic scene, without a robot or a map."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "core")]
try:
    from as2_agent.inspection.pose85 import arrival_radius
    from as2_agent.inspection.turn_recovery85 import TurnRecovery
except FileNotFoundError as exc:
    if not exc.filename or Path(exc.filename).parent != ROOT / "core":
        raise
    raise SystemExit(f"缺少参考文件 {Path(exc.filename).name}，请先运行 python3 scripts/fetch_assets.py") from exc


def main():
    # The robot has entered HOME, facing along +X. A cell obstructs the turn.
    scene = SimpleNamespace(yaw=0., hits=np.array([[.45, 0.]]))
    radius = arrival_radius("HOME", entry_m=.23)
    for target in ([.217, -.079], [.32, 0.], [.35, 0.]):
        status = {}
        length = TurnRecovery.home_retreat(
            scene, math.radians(-42), np.zeros(3), np.array(target), radius, status
        )
        print(f"\nHOME offset {target} m    allowed radius {radius:.2f} m")
        print("retreat (cm)    with braking (cm)    pivot check")
        for row in status["reverse_candidates"]:
            print(f'{100 * row["distance_m"]:12.1f}    {100 * row["reach_m"]:17.1f}    {row["result"]}')
        print("No candidate" if length is None else f"Candidate {100 * length:g} cm")


if __name__ == "__main__":
    main()
