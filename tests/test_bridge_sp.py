import json
import sys
from pathlib import Path
import numpy as np

RL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RL_DIR / "python"))

import silver_palace_rs as sp
from bridge_sp import LiveAdvisor

vec = sp.PySilverPalaceVecEnv(1, base_seed=123, endless_mode=True)
rng = np.random.default_rng(7)
max_obs_diff = 0.0
steps = 0

for step_i in range(80):
    obs_v, ids_v, mask_v = vec.observe()
    st_json = vec.get_state_json(0)
    st = json.loads(st_json)
    obs_l, ids_l, mask_l, c_ord, j_ord, s_slots = sp.sp_encode_live_state(st_json, 0, -1)
    assert np.array_equal(ids_v[0], ids_l), f"ids mismatch at step {step_i}: {ids_v[0]} vs {ids_l}"
    if sum(1 for c in st["hand"] if c["selected"]) == 0:
        diff = float(np.max(np.abs(obs_v[0, :690] - obs_l[:690])))
        max_obs_diff = max(max_obs_diff, diff)
        assert diff < 1e-5, f"obs[:690] mismatch {diff} at step {step_i}"
        assert np.array_equal(mask_v[0], mask_l), f"mask mismatch at step {step_i}"
    valid = np.where(mask_v[0] > 0)[0]
    act = int(rng.choice(valid))
    vec.step(np.array([act], dtype=np.int64))
    steps += 1

adv = LiveAdvisor(RL_DIR / "checkpoints" / "s2_best.pt")
sample_st = json.loads(vec.get_state_json(0))
res = adv.advise(sample_st)
print(f"PASS: {steps} steps, max obs[:690] diff={max_obs_diff:.2e}, sample advice={res['summary']}")