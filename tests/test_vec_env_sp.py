import time
import numpy as np
import silver_palace_rs as sp

spec = sp.sp_obs_spec()
print("Spec:", spec)
F = spec["float_obs_dim"]
assert spec["action_dim"] == 36

for mode_name, endless in [("stage_clear", False), ("endless", True)]:
    n_envs = 128
    n_steps = 500
    env = sp.PySilverPalaceVecEnv(n_envs, base_seed=123, endless_mode=endless, max_rounds=80 if endless else 24)
    obs, ids, mask = env.observe()
    assert obs.shape == (n_envs, F)
    assert ids.shape == (n_envs, 17)
    assert mask.shape == (n_envs, 36)
    assert np.all(np.isfinite(obs))
    assert np.all(mask.sum(axis=1) > 0)

    rng = np.random.default_rng(7)
    t0 = time.perf_counter()
    done_cnt = 0
    for _ in range(n_steps):
        probs = mask.astype(np.float64)
        probs /= probs.sum(axis=1, keepdims=True)
        cdf = probs.cumsum(axis=1)
        u = rng.random(n_envs)[:, None]
        acts = (u > cdf).sum(axis=1).astype(np.int64)
        acts = np.clip(acts, 0, 35)
        obs, ids, mask, rew, done, infos = env.step(acts)
        done_cnt += len(infos)
        assert np.all(np.isfinite(obs))
        assert np.all(mask.sum(axis=1) > 0)
    dt = time.perf_counter() - t0
    sps = (n_envs * n_steps) / dt
    print(f"[{mode_name}] {n_envs*n_steps:,} steps in {dt:.2f}s -> {sps:,.0f} env steps/sec (episodes finished: {done_cnt})")

print("PASS: PySilverPalaceVecEnv smoke + throughput OK!")