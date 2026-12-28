"""Validate a model tool call locally. No network, weights, camera or device."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from as2_agent.agent.tools import parse_action


def main():
    payload = '{"tool":"find","target":"红色灭火器"}'
    print(json.dumps(parse_action(payload), ensure_ascii=False))
    try:
        parse_action('{"tool":"active_approach","target":"椅子"}')
    except ValueError as exc:
        print(f"默认只读，未执行运动工具。{exc}")
    else:
        raise AssertionError("An unapproved motion tool was accepted")


if __name__ == "__main__":
    main()
