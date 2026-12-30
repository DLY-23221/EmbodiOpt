"""R6.63 跟随/转弯速度调优。仅本版本生效，不改共享 core/limits6.py。

所有输出仍经过 sweep()/corridor56()/plan() 的整段机身扫掠，
drive56.verified() 继续作为最后一道防线。实机必须在有人监护、随时急停下验证。
"""
import math

FORWARD_PROFILES = (0.30, 0.60, 0.90)
STATION_CRUISE = 0.60
STATION_ADVANCE_M = .20  # Forward clearance before replanning a blocked station turn
STATION_DRIVE_W_RAD_S = 0.30  # CART-C / HOME, while translating
OBJECT_DRIVE_W_RAD_S = 0.18
APPROACH_CURVATURE = 1.5  # rad/m, retained at low forward speed
TARGET_CONF = 0.40
RECOVER_COS = 0.50  # Full-person ReID after loss, independent of detector confidence.
LOST_SCAN_W = 0.30  # rad/s, ordinary in-place search after losing the target
MOVE_INTERVAL_S = .049
YAW_ACCEL = .45
WIDE_DETOUR_YAW_ACCEL = .75
IDENTITY_WAIT = frozenset(("CONFIRM", "REVIEW", "IDENTITY_REVIEW", "REBOUND", "TARGET_UNCERTAIN"))
EXTRA_DEPTH_HOLD = frozenset(("LOW_SHARED_SUPPORT", "MIXED_DEPTH"))
SOFT_DEPTH_HOLD = EXTRA_DEPTH_HOLD | {"WIDE_DEPTH", "TWO_LAYERS", "RANGE_MISMATCH"}


def detour_cap(width):
    """Centred swept corridor width in metres, including the body."""
    return .45 if width >= .55 else .36 if width >= .50 else .30


def off_axis_cap(goal, distance, detour, width, proposal):
    """Limit a checked bypass independently of close-range tracking."""
    v, _, w = proposal
    if not detour or distance < 1.5 or v <= 0:
        return NEAR_V_MPS
    # Ramp from .16 at 42 cm to .30 at 49 cm. Keep the original
    # curvature and do not increase the yaw demand on tight turns.
    room = NEAR_V_MPS + 2. * max(0., width - .42)
    turn = .24 * v / abs(w) if w else .30
    return round(min(.30, room, max(NEAR_V_MPS, turn),
                     .52 * (distance - goal), forward_cap(goal, distance)), 6)


def forward_cap(goal, distance):
    """Reserve nine scan intervals, reaction and modeled braking before the goal."""
    if distance < 1.5:
        return NEAR_V_MPS
    room = max(0., distance - goal - 0.10)
    speed = math.sqrt(1.04 ** 2 + 1.6 * room) - 1.04
    return min(0.90, max(0.30, math.floor(speed * 1000) / 1000))


def follow_speed(goal, distance, maximum, departing=0.):
    """Continuous range demand inside the selected speed and braking bounds."""
    gap = max(0., distance - goal)
    near = min(NEAR_V_MPS, .4 * gap)
    ramp = max(0., distance - max(1.50, goal + .40))
    # At 3 m the default following gap permits the selected cruise speed.
    target = near + (maximum - NEAR_V_MPS) * min(1., ramp / 1.50)
    # Fade out speed matching near the gap. The braking envelope still wins.
    target += .60 * max(0., departing) * min(1., ramp / .50)
    return min(maximum, forward_cap(goal, distance), round(target, 6))


def station_speed(distance, width, maximum):
    """A rolling map point has no human standoff. Taper by checked room."""
    # Keep the original narrow-corridor and docking ramp.
    # Smoothstep avoids a jump when the lookahead changes across a corner.
    room=min((distance-.40)/.50,(width-.45)/.15)
    u=min(1.,max(0.,room))
    cruise=NEAR_V_MPS+(.30-NEAR_V_MPS)*u*u*(3.-2.*u)
    # Additional cruise speed only on long, wide, checked station legs.
    # At .60 m/s horizon46 checks 1.005 m before the body margin.
    if maximum > .30:
        u=min(1.,max(0.,min((distance-1.)/.80,(width-.60)/.20)))
        cruise+=(min(maximum,STATION_CRUISE)-.30)*u*u*(3.-2.*u)
    return min(maximum,round(min(.4*distance,cruise),6))


REVERSE_SPEED = 0.45
REVERSE_DISTANCE = 0.20
REVERSE_SHORT_PROBE = 0.22  # Maximum rear proof for an in-zone correction.
# Same straight stopping model as follow17.LIMIT, without importing numpy
# in the isolated SDK process. Round the map probe up to whole centimetres.
REVERSE_LATENCY = 0.40
REVERSE_DECEL = 0.80
REVERSE_PROBE = math.ceil(100 * (
    REVERSE_SPEED * REVERSE_LATENCY + REVERSE_SPEED ** 2 / (2 * REVERSE_DECEL)
)) / 100


def reverse_reach(remaining, checked):
    # Extra room is for braking only. Never move the original endpoint.
    reserve = max(.02, checked - REVERSE_DISTANCE)
    return round(max(.04, min(checked, remaining + reserve)), 9)


def reverse_vx(remaining, reach):
    # Invert v * latency + v² / (2 * decel) <= verified reach.
    offset = REVERSE_DECEL * REVERSE_LATENCY
    cap = math.sqrt(offset ** 2 + 2 * REVERSE_DECEL * reach) - offset
    # Taper over the last nominal 100 ms planning interval.
    approach = min(math.sqrt(2 * REVERSE_DECEL * remaining), remaining / .10)
    return -math.floor(min(REVERSE_SPEED, cap, approach) * 1e6) / 1e6


SIDE_SPEED = 0.05
SIDE_DISTANCE = 0.08
SIDE_GOAL_TOLERANCE = 0.005
SIDE_PROBE = 0.12
BYPASS_SPEED = 0.12
BYPASS_LIMIT = 1.60
BYPASS_PROBE = 0.36
NARROW_WIDTH = .38       # Planning, full-body sweep and command verification.
NARROW_MAX_GAP = .50
NARROW_MAX_CURVATURE = .65  # 1/m, forward corrections only


def narrow_proof(proof, cmd, *, tracking=False):
    """Allow yaw only on a checked tracking arc. A lost-target bypass stays straight."""
    gap = proof.get("opening68")
    k = proof.get("curvature68")
    return (type(cmd) is list and len(cmd) == 3 and type(cmd[0]) in (float,int)
            and proof.get("envelope68") == NARROW_WIDTH
            and type(gap) in (float,int) and NARROW_WIDTH <= gap <= NARROW_MAX_GAP
            and 0 < cmd[0] <= BYPASS_SPEED and cmd[1] == 0.
            and ((k is None and cmd[2] == 0.) or
                 (tracking and type(k) in (float,int) and 0 < abs(k) <= NARROW_MAX_CURVATURE
                  and type(cmd[2]) in (float,int) and cmd[2]*k > 0
                  and abs(cmd[2]-k*cmd[0]) <= 1.e-6)))


NEAR_V_MPS = 0.16     # 近距(<1.5 m)前向速度上限。原 CLOSE_SPEED=0.10
NEAR_W_RAD_S = 0.40   # 近距(<1.5 m)转弯角速度上限。原硬编码 0.07
DRIVE_W_RAD_S = 0.40  # 行进中转弯角速度上限。原 MOVING_W=0.20
PIVOT_W_RAD_S = 0.55  # 原地转身角速度上限。原 MAX_W=0.30
HEAD_CUT_RAD = 0.60   # 前向速度随航向误差线性衰减到 0 的角度。原 0.48
