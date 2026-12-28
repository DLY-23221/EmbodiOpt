"""Write a synthetic visit and daily CSV under reports/examples only."""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from as2_agent import ROOT
from as2_agent.inspection.report85 import Journal


def main():
    base = ROOT / "reports" / "examples"
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="demo_", dir=base))
    journal = Journal(out, ["CART", "ROBOT", "MEETING"], "synthetic",
                      daily_dir=out / "daily")
    journal.record("CART", dict(status="OK", count=2, frame_counts=[2, 2, 2]))
    journal.record("ROBOT", dict(status="MISMATCH", count=2, frame_counts=[2, 2, 2]))
    journal.record("MEETING", dict(status="OK", people="NOT_SEEN", light="ON",
                                   door="OPEN", light_source="BRIGHTNESS"))
    result = journal.finish("COMPLETE")
    print("以下为合成示例，未写入正式巡检记录。")
    for path in result["daily_csv"]:
        print(Path(path).read_text(encoding="utf-8-sig"))
    print((out / "index.html").as_uri())


if __name__ == "__main__":
    main()
