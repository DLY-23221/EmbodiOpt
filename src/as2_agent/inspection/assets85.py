"""Lab inventory and route order. A location is distinct from its camera views."""

from pathlib import Path

# Retain all three survey views for atlas validation and old reports.
MEETING_SURVEY = ("MEETING-C", "MEETING-L", "MEETING-R")
MEETING_PATROL = ("MEETING-C", "MEETING-R")
EXT_POINTS = ("EXT-A", "EXT-B", "EXT-C")
ASSETS = {
    "CART": ("小车设备区", 2, "辆"),
    "ROBOT": ("机器人设备区", 3, "台"),
    **{key: (f"灭火器 {key[-1]}", 1, "具") for key in EXT_POINTS},
    "MEETING": ("会议室", None, ""),
}
EXPECTED = {key: row[1] for key, row in ASSETS.items() if row[1] is not None}
ZONE_NAMES = {key: row[0].replace("设备区", "区") for key, row in ASSETS.items()}
# Only the exterior observation for each zone is a supervised point visit.
ATLAS_STATIONS = frozenset(zone+"-C" for zone in ZONE_NAMES)
POINT_GOALS = ATLAS_STATIONS | {"HOME"}


def patrol_atlas(root, requested=None):
    """A site-local choice, never the newest survey or a partial capture."""
    if requested is not None:
        return Path(requested)
    maps = root / "reports" / "mapping99"
    try:
        name = (maps / "default_patrol.txt").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None  # Installations without a selected atlas keep their existing workflow.
    if not name or name.startswith(".") or Path(name).name != name:
        raise ValueError("本机默认巡检图配置无效，请检查 reports/mapping99/default_patrol.txt。")
    return maps / name


def visit_scope(env, mission_id, station):
    """Match the child to this visit, including the exact requested station."""
    if not mission_id:
        return None
    if station=="HOME" and env.get("AS2_HOME_VISIT")==mission_id:
        return "return_home"
    if station=="CART-C" and env.get("AS2_CART_VISIT")==mission_id:
        return "cart_auto"
    if (station in ATLAS_STATIONS and station!="CART-C"
            and env.get("AS2_STATION_VISIT")==mission_id and env.get("AS2_STATION_GOAL")==station):
        return "station_auto"
    return None
