"""Sim against footage: every cycle time on the website and in the READMEs comes from here.

    .venv/bin/python sim/sim2real.py

Rules, after getting them wrong once:
  * Compare each clip with the code the robot ran on that day.  The footage comes from two builds:
    January 2019 (Dynamixel servos, different legs) and July 2019 (PWM servos, the build the sim
    models).  Only July clips are compared with the sim; January clips only with their own code.
  * The gaits are open loop: the code sleeps a fixed time after each move and never waits for the
    servos.  So a cycle time is set by the code, not by the physics:
        cycle = sum of the code's sleeps + servo writes x time per write
    The time per write (I2C or USB, plus Python and its prints) is the one free parameter of a
    build: fit it on one gait, then check the others against it.  A fit is not a prediction.
  * The July settings are config_2019_07(), not the retuned defaults.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Footage cycle times, measured by autocorrelation of motion energy (sim/README.md), except the
# handheld payload clip: one leg timed over three swings.  Source: the phone originals.
FOOTAGE = [
    # clip,                     build,  gait,         payload, cycle s, note
    ("VID_20190104_174424",     "jan",  "trot",       0.0,  1.73, "site: trot_a"),
    ("VID_20190104_153209",     "jan",  "creep turn", 0.0,  3.93, "site: turn_a"),
    ("VID_20190712_080428",     "jul",  "trot",       0.0,  1.83, ""),
    ("VID_20190712_080828",     "jul",  "trot",       0.0,  1.77, ""),
    ("VID_20190712_080033",     "jul",  "trot",       0.0,  1.63, "short clip"),
    ("VID_20190712_161248",     "jul",  "creep",      0.44, 4.80, "site: payload_a; see HYPOTHESES"),
]

# January 2019 code (commit 8905b51, 6 Jan; the 4 Jan clips ran uncommitted code between 3 and
# 6 Jan): per cycle, the sleeps and the servo writes, counted from Venom.py.
JAN_CODE = {"trot": (6 * 0.08, 48),                        # trotDelay 0.08
            "creep turn": (12 * 0.2 + 2 * 0.1, 60)}         # STEP_UP_DELAY 0.2, 2 body shifts


# Gaps the recorded settings do not close, and what would.  Not proven: the change was not committed.
HYPOTHESES = {
    "VID_20190712_161248": ("the payload run was slowed on purpose: creep step delay 0.3 s, not the "
                            "committed 0.25 s (the clip is from 12 July, a day after the last commit)",
                            dict(step_delay=0.3)),
}


def jan_cycle(gait, per_write):
    sleeps, writes = JAN_CODE[gait]
    return sleeps + writes * per_write


def sim_cycle(gait, per_write, payload=0.0, cycles=3, step_delay=None):
    """Cycle time of the July 2019 build in the sim, with its own settings (step_delay: a
    different creep step delay, to test a hypothesis)."""
    from venom import sim
    from venom.robot.config import config_2019_07
    world = sim.Physics(payload_kg=payload, imu="ideal")
    world.WRITE_LATENCY = per_write
    venom, k = sim.make_robot(world)
    venom.cfg = config_2019_07()
    if step_delay is not None:
        venom.cfg = venom.cfg.replace("leg", step_delay=step_delay)
    venom.go2CreepStartPosition()
    world.snap_to_ctrl()
    mode = {"trot": k.TROT, "creep": k.CREEP, "creep turn": k.CREEP_TURN_LEFT}[gait]
    venom.walkOnce(mode)
    t0 = world.d.time
    for _ in range(cycles):
        venom.walkOnce(mode)
    return (world.d.time - t0) / cycles


def fit(cycle_of, target, lo=0.0, hi=0.1):
    """Time per write that makes cycle_of(t) == target (cycle time grows with t)."""
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cycle_of(mid) < target else (lo, mid)
    return (lo + hi) / 2


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


if __name__ == "__main__":
    real = lambda build, gait: [c for _, b, g, _, c, _ in FOOTAGE if b == build and g == gait]

    w_jan = fit(lambda t: jan_cycle("trot", t), real("jan", "trot")[0])
    print(f"January 2019 build (Dynamixel, code 8905b51), not simulated: {w_jan*1e3:.1f} ms per write, fitted on the trot")
    for gait in JAN_CODE:
        print(f"  {gait:11s} code {jan_cycle(gait, w_jan):.2f} s   footage {real('jan', gait)[0]:.2f} s")

    trot_jul = median(real("jul", "trot"))
    # the sim blocks a write for whole 2 ms physics steps, so search those
    w_jul = min((k * 0.002 for k in range(16)), key=lambda t: abs(sim_cycle("trot", t) - trot_jul))
    print(f"July 2019 build (PWM, config_2019_07), in the sim: {w_jul*1e3:.1f} ms per write, fitted on the trot (median of {len(real('jul', 'trot'))} clips, {trot_jul:.2f} s)")
    print(f"  trot        sim {sim_cycle('trot', w_jul):.2f} s   footage {trot_jul:.2f} s")
    print(f"  creep 0.44 kg  sim {sim_cycle('creep', w_jul, payload=0.44):.2f} s   footage {real('jul', 'creep')[0]:.2f} s")
    why, change = HYPOTHESES["VID_20190712_161248"]
    print(f"    hypothesis: {why}: sim {sim_cycle('creep', w_jul, payload=0.44, **change):.2f} s"
          f" (about 0.1 s less with the 2019 creep's 5 pauses instead of 6)")
