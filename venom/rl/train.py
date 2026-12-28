"""Train one experiment:  python -m venom.rl.train ppo_joints --steps 2000000

Writes runs/<experiment>/model.zip, progress.csv, TensorBoard events and checkpoints/model_<steps>_steps.zip."""
import argparse, os
import numpy as np
import stable_baselines3 as sb3
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv
from .configs import EXPERIMENTS
from .env import VenomWalkEnv


class EpisodeStats(BaseCallback):
    """Log how finished episodes went: distance, falls and each reward term (mean per step).
    Averaged over the episodes since the last dump."""
    def _on_training_start(self):
        self.sums = [{} for _ in range(self.training_env.num_envs)]

    def _on_rollout_end(self):
        self.logger.record("progress/percent", 100 * min(self.num_timesteps / self.locals["total_timesteps"], 1.0))

    def _on_step(self):
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            for k, v in info["terms"].items():
                self.sums[i][k] = self.sums[i].get(k, 0.0) + v
            if done:
                steps = info["episode"]["l"]
                for k, v in self.sums[i].items():
                    self.logger.record_mean(f"reward_terms/{k}", v / steps)
                self.logger.record_mean("walk/distance_m", float(info["distance"]))
                self.logger.record_mean("walk/fall_rate", float(np.float32(info["fell"])))
                self.logger.record_mean("walk/self_hit_rate", float(info["self_hit"]))
                self.sums[i] = {}
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=sorted(EXPERIMENTS))
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-std", type=float, help="initial exploration, in place of the config's log_std_init")
    p.add_argument("--checkpoint-every", type=int, default=100_000, help="steps between saved copies")
    p.add_argument("--out", help="default: runs/<experiment>")
    p.add_argument("--overwrite", action="store_true", help="replace the model already in --out")
    a = p.parse_args()
    cfg = EXPERIMENTS[a.experiment]
    out = a.out or os.path.join("runs", a.experiment)
    if os.path.exists(os.path.join(out, "model.zip")) and not a.overwrite:
        p.error(f"{out} already holds a model: give another --out, or --overwrite")
    env = make_vec_env(VenomWalkEnv, n_envs=a.envs, seed=a.seed, env_kwargs=cfg["env"], vec_env_cls=SubprocVecEnv)
    kwargs = cfg["kwargs"]
    if a.log_std is not None:
        kwargs = dict(kwargs, policy_kwargs=dict(kwargs["policy_kwargs"], log_std_init=a.log_std))
    model = getattr(sb3, cfg["algo"])("MlpPolicy", env, seed=a.seed, device="cpu", verbose=1, **kwargs)
    model.set_logger(configure(out, ["stdout", "csv", "tensorboard"]))
    # the callback counts calls, and each call is one step in every env
    checkpoints = CheckpointCallback(max(a.checkpoint_every // a.envs, 1), os.path.join(out, "checkpoints"), "model")
    try:
        model.learn(total_timesteps=a.steps, callback=[checkpoints, EpisodeStats()], progress_bar=True)
    finally:                                    # keep what was learned if stopped with Ctrl-C
        model.save(os.path.join(out, "model"))
        env.close()


if __name__ == "__main__":
    main()
