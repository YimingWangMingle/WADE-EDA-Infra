from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from time import perf_counter

from stable_baselines3.common.vec_env import DummyVecEnv


class SharedVecEnv(DummyVecEnv):
    def __init__(self, factories):
        super().__init__(factories)
        self.sessions = [getattr(env.unwrapped, "store", None) for env in self.envs]
        engine = getattr(self.sessions[0], "engine", None)
        self.scheduler = engine if engine is not None and engine.mode == "aewo" else None
        slots = min(self.num_envs, engine.frontier_size) if self.scheduler else self.num_envs
        self.pool = ThreadPoolExecutor(max_workers=slots)

    def step_wait(self):
        order = list(range(self.num_envs))
        engine = self.scheduler
        if engine is not None:
            waiting = {s: i for i, s in enumerate(self.sessions)}
            order = []
            while waiting:
                group = engine.generation_order(waiting, engine.frontier_size, perf_counter())
                if not group:
                    raise RuntimeError("no generation-ready session in active vector")
                order.extend(waiting.pop(s) for s in group)
        jobs = [None] * self.num_envs
        for i in order:
            jobs[i] = self.pool.submit(self.envs[i].step, self.actions[i])
        for i, job in enumerate(jobs):
            obs, self.buf_rews[i], term, trunc, info = job.result()
            self.buf_dones[i] = term or trunc
            self.buf_infos[i] = dict(info, **{"TimeLimit.truncated": trunc and not term})
            if self.buf_dones[i]:
                self.buf_infos[i]["terminal_observation"] = obs
                obs, self.reset_infos[i] = self.envs[i].reset()
            self._save_obs(i, obs)
        return (
            self._obs_from_buf(),
            self.buf_rews.copy(),
            self.buf_dones.copy(),
            deepcopy(self.buf_infos),
        )

    def close(self):
        self.pool.shutdown()
        super().close()
