"""Run a policy and print how it did:

    python -m venom.rl.evaluate stand
    python -m venom.rl.evaluate ppo_joints --video walk.mp4"""
import argparse, math, os
import numpy as np
from .configs import EXPERIMENTS
from .env import DT, VenomWalkEnv
from .policies import BASELINES, Trained


def run(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    total, terms, done = 0.0, {}, False
    while not done:
        obs, reward, fell, timeout, info = env.step(policy.act(obs))
        total += reward
        for k, v in info["terms"].items():
            terms[k] = terms.get(k, 0.0) + v
        done = fell or timeout
    return dict(reward=total, distance=info["distance"], seconds=env.steps * DT, fell=fell, turned_deg=math.degrees(env.yaw), sideways=env.y,
                clamps=env.robot.stats["servo_clamps"],
                terms={k: v / env.steps for k, v in terms.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", choices=sorted(EXPERIMENTS) + sorted(BASELINES))
    p.add_argument("--model", help="default: runs/<experiment>/model.zip")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--video", help="also film one episode to this file")
    a = p.parse_args()
    if a.policy in BASELINES:
        env_args, policy = {}, BASELINES[a.policy]()
    else:
        cfg = EXPERIMENTS[a.policy]
        env_args = cfg["env"]
        policy = Trained(a.model or os.path.join("runs", a.policy, "model.zip"), cfg["algo"])
    env = VenomWalkEnv(**env_args)
    results = [run(env, policy, seed) for seed in range(a.episodes)]
    for key in ("reward", "distance", "seconds", "turned_deg", "sideways", "clamps"):
        print(f"{key:>10}: {np.mean([r[key] for r in results]):.3f}")
    print(f"    falls: {sum(r['fell'] for r in results)} of {len(results)}")
    print("    per step:", {k: round(float(np.mean([r['terms'][k] for r in results])), 3) for k in results[0]["terms"]})
    if a.video:
        film = VenomWalkEnv(record=a.video, **env_args)
        run(film, policy, 0)
        film.world.save_video(a.video)
        print("video:", a.video)


if __name__ == "__main__":
    main()
