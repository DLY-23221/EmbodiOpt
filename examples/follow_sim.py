"""Run one synthetic closed-loop scenario without a robot or model weights."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from as2_agent.app.sim50 import SCENES, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", choices=SCENES, default="corner")
    name = parser.parse_args().scene
    summary, rows = simulate(name)
    print(name, summary["result"], summary["steps"], "steps")
    last = None
    for row in rows:
        if last != row["mode"]:
            last = row["mode"]
            x, y, _ = row["pose"]
            print(f'{row["t"]:5.1f} s   ({x:5.2f}, {y:5.2f}) m   {last}')


if __name__ == "__main__":
    main()
