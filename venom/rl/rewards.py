"""Rewards: a function of the env returning {term name: value}; the reward is their sum.
They may read the simulator's true state, which the policy never sees.

The env calls the function once per control step (50 times a second), so a 10 s episode adds up
500 of these.  A positive term is something to do more of; a negative one is a penalty.  Most
penalties are squared: small errors are nearly free and large ones cost much more.  The weights
differ a lot because the units do (rad, m/s): they are starting guesses, so check what each term
actually costs in TensorBoard (reward_terms/...).

Each builds on an earlier one:  simple -> straight -> step -> no_speed_limit, forward, effort.
Use `forward` for new experiments: `step` is nearly flat at standstill, so a run may never walk.

To add one: write the function and register it in REWARDS."""
import math


def simple(env):
    """Walk forward and stay upright: the fewest terms that can show learning."""
    return {
        # The goal.  1.0 at env.target_speed (m/s, default 0.08), falling off on both sides (a bell
        # curve), so both standing still (0.02) and rushing earn little.  The curve's width is half
        # the target: that far off earns 0.37.  vx: forward speed (m/s), averaged over
        # the last 0.5 s so that shaking in place does not count as walking.
        "speed": math.exp(-((env.vx - env.target_speed) / (env.target_speed / 2)) ** 2),

        # A fixed bonus for every step not fallen.  A fall ends the episode and loses all the
        # bonus still to come; it also keeps the total from going negative, where falling early
        # would be the best way to stop collecting penalties.
        "alive": 0.2,

        # Keep the body level.  tilt: angle between the body and level (rad).  Lean up to
        # env.free_tilt is free (default 0), so a gait that rocks a little is not ruled out; only
        # the excess is penalised.  10 deg of excess: -0.06.
        "tilt": -2.0 * max(env.tilt - env.free_tilt, 0.0) ** 2,

        # Move smoothly: the change in each of the 12 actions since the previous step, squared
        # and summed.  Protects the servos from twitching.
        "jerk": -0.02 * float((((env.last_action - env.prev_action) * env.jerk_scale) ** 2).sum()),
    }


def straight(env):
    """simple plus terms against curving and drifting."""
    terms = simple(env)
    terms.update(
        # Face the starting direction.  yaw: how far the body has turned since the start (rad).
        # This penalises the angle, not the turn rate, because a slow curve has a tiny rate that
        # would hardly cost anything.  10 deg: -0.015, 50 deg: -0.38.
        heading=-0.5 * env.yaw ** 2,

        # No crab-walking.  vy: sideways speed (m/s), averaged like vx.  2 cm/s: -0.008.
        drift=-20.0 * env.vy ** 2,

        # Stay within what the servos can do.  new_clamps: how many of this step's joint commands
        # were beyond a servo's travel and got clipped.  -0.05 each.
        clamps=-0.05 * env.new_clamps,
    )
    return terms


def step(env):
    """straight plus a price on dragging the feet."""
    terms = straight(env)
    terms.update(
        # A foot that moves while touching the ground costs, so the cheap way to move a foot is to
        # lift it.  foot_slip: horizontal speed of the touching feet, summed (m/s).  Not squared.
        # One foot sliding at 10 cm/s: -0.1.
        slip=-1.0 * env.foot_slip,

        # A command that would make the robot's parts touch each other was held back (only the
        # "full" action type checks this).  -0.05 each.
        collisions=-0.05 * env.new_collisions,
    )
    return terms


def no_speed_limit(env):
    """step, except that faster forward always earns more."""
    terms = step(env)
    # A straight line with no peak: 1.0 per env.target_speed (default 0.08 m/s, so 16 cm/s earns 2
    # and 24 cm/s earns 3).  Going backwards costs.  target_speed is only the unit here, not a goal.
    # The other terms are unchanged, so they weigh relatively less the faster the robot goes.
    terms["speed"] = env.vx / env.target_speed
    return terms


def forward(env):
    """step, but going backwards costs as much as going forward earns, so rocking pays nothing."""
    terms = step(env)
    # A straight line from standstill up to env.target_speed (so the first cm/s already pays, and
    # backwards is negative), then step's bell curve above it.  With the bell curve alone, lunging
    # forward and back in place collected the forward half and lost nothing on the way back.
    if env.vx < env.target_speed:
        terms["speed"] = env.vx / env.target_speed
    return terms


def effort(env):
    """step, with no speed target and a price on servo torque: faster always pays, but less and less."""
    terms = step(env)
    # v: speed in units of env.target_speed (0.15 m/s, only the unit here).  log2(1 + v): 1.0 at
    # 15 cm/s, 1.6 at 30, 2.6 at 77; no peak.  Backwards is a straight line with the slope at zero,
    # which keeps the whole curve concave: any back-and-forth then averages to less than nothing.
    v = env.vx / env.target_speed
    terms["speed"] = math.log2(1 + v) if v >= 0 else v / math.log(2)
    # env.overload: how far each servo is above env.py's TORQUE_FREE (0.5 N*m), in units of 0.3 N*m,
    # squared, averaged over the 12 servos and the step.  Standing: 0.  With a straight-line speed
    # reward, no weight both let it walk uphill and stopped it running the servos flat out.
    terms["torque"] = -1.2 * env.overload
    return terms


def stand(env):
    """Only get up and keep still: step without a speed target (env.py adds the "up" term)."""
    terms = step(env)
    del terms["speed"], terms["tilt"]
    terms["drift"] = -20.0 * (env.vx ** 2 + env.vy ** 2)
    return terms


# The "nudge" runs: a ladder, each rung one idea more.  No speed target and no level-body term.
SPEED_UNIT = 0.15           # m/s, only the unit of the speed reward


def go(env):
    """Speed alone: log2(1 + v), 1.0 at 15 cm/s, 1.6 at 30, no peak.  Backwards is a straight line
    with the same slope at zero, so rocking back and forth earns less than nothing."""
    v = env.vx / SPEED_UNIT
    return {"speed": math.log2(1 + v) if v >= 0 else v / math.log(2), "alive": 0.2,
            "jerk": simple(env)["jerk"]}


def go_straight(env):
    """go plus keeping its heading, not drifting sideways, and staying within the servos' travel."""
    return dict(go(env), heading=-0.5 * env.yaw ** 2, drift=-20.0 * env.vy ** 2, clamps=-0.05 * env.new_clamps)


def go_step(env):
    """go_straight plus a price on sliding feet (and on moves held back as self-collisions)."""
    return dict(go_straight(env), slip=-1.0 * env.foot_slip, collisions=-0.05 * env.new_collisions)


def go_smooth(env):
    """go_step plus a steady body: a price on jerk, not on angle, so a smooth rocking gait is free.
    env.jerk_lin (m/s3) and env.jerk_ang (rad/s3): the body's, over the step.  A walking gait is
    about 120 and 600, which costs 0.2; thrashing about five times that."""
    return dict(go_step(env), shake=-(env.jerk_lin / 1000.0 + env.jerk_ang / 6000.0))


def go_linear(env):
    """go_smooth with speed paid in a straight line: does diminishing returns matter?"""
    return dict(go_smooth(env), speed=env.vx / SPEED_UNIT)


REWARDS = {"go": go, "go_straight": go_straight, "go_step": go_step, "go_smooth": go_smooth,
           "go_linear": go_linear, "stand": stand, "effort": effort, "forward": forward, "simple": simple, "straight": straight, "step": step, "no_speed_limit": no_speed_limit}
