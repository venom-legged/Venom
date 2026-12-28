<div align="center">

# Venom

**A spider-legged robot that learned to climb stairs, crawl over gravel and level itself on a slope, then got a twin that lives in a physics engine.**

[![License](http://img.shields.io/:license-mit-blue.svg?style=flat-square)](http://badges.mit-license.org)
![DOF](https://img.shields.io/badge/DOF-12-ff6a22?style=flat-square)
![Sim](https://img.shields.io/badge/sim-MuJoCo-ff6a22?style=flat-square)
![Same code](https://img.shields.io/badge/robot%20code-unmodified-2ea44f?style=flat-square)

<a href="https://www.youtube.com/watch?v=NFO0sFC34yE&t=108s"><img src="docs/media/hero_real.jpg" width="49%" alt="Venom robot (demo video)"></a>
<img src="sim/demo_gravel_goal.jpg" width="49%" alt="Venom in simulation, walking over gravel to a goal flag">

*Left: the real robot ([demo video](https://www.youtube.com/watch?v=NFO0sFC34yE&t=108s)). Right: its simulated twin, running the same code over 8 cm gravel.*

</div>

Venom is a 12-servo quadruped with a sprawling, spider-like stance, an IMU and a Jetson Nano brain. It was built in 2018.
This repository holds the robot's code, a [MuJoCo](https://mujoco.org) twin that runs that code untouched, the 3D model, and an [interactive website](https://venom-legged.github.io/venom-web/) (separate repo) that explains all of it.

## At a glance

| Hardware | Gaits | Sim vs real | Terrain |
|---|---|---|---|
| **12** servos, 3 per leg | **6** gaits plus IMU levelling: creep, trot, turns, spot rotate, dynamic creep | **1.77 s vs 1.78 s** real vs sim trot cycle | **8 cm** gravel, stairs and 15° ramps in sim |

## What it can do

<table>
<tr><th align="center">Real robot</th><th align="center">Simulation</th></tr>
<tr>
<td align="center"><img src="docs/media/real_trot.gif" width="100%" alt="Real robot trotting on a concrete floor"><br><sub>Trot on concrete</sub></td>
<td align="center"><img src="docs/media/trot.gif" width="100%" alt="Trot in simulation"><br><sub>Trot</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/media/real_slope.gif" width="100%" alt="Real robot creeping up a cloth-covered slope"><br><sub>Creeping up a slope</sub></td>
<td align="center"><img src="docs/media/slope.gif" width="100%" alt="Simulation climbing a 15 degree ramp with levelling"><br><sub>15° ramp, body kept level</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/media/real_outdoors.gif" width="100%" alt="Real robot walking on paving outdoors"><br><sub>Outdoors, rubber balloon feet</sub></td>
<td align="center"><img src="docs/media/gravel.gif" width="100%" alt="Simulation crossing 8 cm gravel"><br><sub>8 cm gravel</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/media/real_payload.gif" width="100%" alt="Real robot walking with a payload"><br><sub>Carrying a payload</sub></td>
<td align="center"><img src="docs/media/stairs.gif" width="100%" alt="Simulation climbing stairs with the tall stance"><br><sub>Stairs, tall stance</sub></td>
</tr>
</table>

*Footage from 2018-2019 hardware tests, next to the simulated twin.*

- **Climb** a 15° ramp while keeping its body level: IMU levelling cuts peak tilt from 19° to 8–12°.
- **Step up** 5 cm stairs with a tall stance, where the normal stance stalls at the first step.
- **Cross gravel** with rocks up to 8 cm, steering itself to a goal flag.
- **Turn on the spot**, creep in an arc, and switch between gaits mid-stride (100 transitions tested).

## Real vs simulated

The twin is only useful if it is honest. So we measured it against the July 2019 build, running the robot's settings from that month (`config_2019_07()`):

| | Result |
|---|---|
| Trot cycle time | 1.78 s in sim vs 1.77 s on the robot, after fitting one value: 12 ms per servo write |
| Creep with payload | 4.32 s in sim vs 4.8 s. Hypothesis: that run was slowed on purpose; a step delay of 0.3 s instead of the committed 0.25 s reproduces it, but the change was never committed |
| Mass | exact, 1.82 kg |
| Ramp levelling | holds in all 160 simulated level runs |
| Friction sensitivity | nothing climbs at μ 0.4; the climb depends on grip (252-run sweep) |
| Earlier build | January 2019 clips (Dynamixel servos, different legs) are checked against their own code, not the sim: the creep turn is 4.16 s vs 3.93 s |
| Not yet | the true payload limit is untested |

The gaits are open loop, so cycle times test the code's settings, not the physics. Each clip is compared with the code from its own date.

Numbers and method: [sim/README.md](sim/README.md#sim-against-footage), from `sim/sim2real.py`.

## The website

Drag a foot target and watch the real CAD model follow. Poke at gaits, terrain limits and the physics model, scroll the build story from frame to simulation, or drive the robot yourself.

Live at <https://venom-legged.github.io/venom-web/>. Source: [venom-legged/venom-web](https://github.com/venom-legged/venom-web).

The site's generated files (`js/constants.js`, `assets/venom.glb`, `assets/physics.json`) come from this repo. To regenerate them, clone `venom-web` next to this repo (or set `VENOM_WEB`) and run, from here:

```shell
python site-tools/tools/export_constants.py   # robot code and sim -> js/constants.js
python site-tools/tools/export_physics.py     # model/ -> assets/physics.json
python site-tools/tools/build_glb.py          # CAD meshes -> assets/venom.glb
python site-tools/verify/crosscheck.py        # Python getInverse vs ik.js (needs node)
```

## Try it

The simulator needs Python 3.10 or newer. From the repository root:

```shell
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[sim]"
python sim/demo.py          # autonomous walk to a goal over gravel
python sim/teleop.py        # drive it with the keyboard
```

Tests: `pip install -e ".[dev]"`, then `pytest` (unit tests and the golden gait traces) and
`python sim/test_demos.py` (the demo regression suite).

The robot's code is a plain Python package, so you can drive the simulated robot yourself:

```python
from venom import sim

world = sim.SimWorld()                       # headless; SimWorld(terrain=...) for rough ground
venom, k = sim.make_robot(world)             # the robot's own code on simulated hardware
venom.go2CreepStartPosition()
world.snap_to_ctrl()
for _ in range(5):
    venom.walkOnce(k.TROT)                   # one gait cycle; the gaits are in venom/robot/gaits/
print(world.trunk_pose()[0])                 # x, y, z of the body (m)
```

On the robot itself (Python 3.7+, from the repository root; see [docs/robot.md](docs/robot.md)):

```shell
python3 -m venom.robot      # dynamic creep (CREEP_DYN)
```

## Repository

| Path | What |
|---|---|
| [`venom/robot/`](venom/robot) | Robot code: gaits, inverse kinematics, servo and IMU drivers ([docs/robot.md](docs/robot.md), parts and wiring in [docs/hardware.md](docs/hardware.md)) |
| [`venom/sim/`](venom/sim) | The MuJoCo twin as a library: physics, servo and IMU models, terrain, the robot model |
| [`sim/`](sim) | Demos, keyboard driving, gait traces, tests and the sensitivity sweep, running the unmodified robot code ([sim/README.md](sim/README.md)) |
| [`venom/rl/`](venom/rl) | Learned walking policies on the twin, simulation only ([venom/rl/README.md](venom/rl/README.md), [results](docs/rl-experiments.md)) |
| [`tests/`](tests) | Unit tests and the golden-trace check |
| [`model/`](model) | URDF, MJCF, whole-robot GLB / STL and the Fusion 360 CAD parts ([model/README.md](model/README.md)) |
| [`site-tools/`](site-tools) | generators and cross-check for the website, which lives in [venom-web](https://github.com/venom-legged/venom-web) |
| [`experiments/`](experiments) | ideas we explored but did not adopt, kept for the record ([experiments/README.md](experiments/README.md)) |

## License

[MIT](LICENSE)
