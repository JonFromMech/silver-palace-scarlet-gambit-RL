# Silver Palace - Scarlet Gambit PPO Model & Rust Simulator

High-speed Rust/PyO3 simulator (`silver_palace_rs`) and PyTorch PPO Set-Transformer (`SilverSetActorCritic`) trained against Silver Palace's Scarlet Gambit ruleset. Self-contained: the 12 JSON config tables live under `rust_sim_sp/tables/`.

## Related Repositories
- Silver Palace Local Remake: https://github.com/JonFromMech/silver-palace-scarlet-gambit-remake
- Standalone In-Game Advisor Engine: https://github.com/JonFromMech/scarlet-gambit-advisor
- Tooltip.GG Remake (earlier track): https://github.com/JonFromMech/scarlet-gambit-Tooltip-remake
- Tooltip.GG PPO Model: https://github.com/JonFromMech/scarlet-gambit-tooltip-ppo-model-

## Setup & Build
Requires Python 3.10+, PyTorch, NumPy, Rust (`cargo`), and `maturin`.

~~~bash
pip install torch numpy maturin
cd rust_sim_sp
maturin develop --release
cd ..
~~~

## Usage
~~~bash
python python/eval_sp.py
python python/diagnose_sp.py
python python/watch_sp.py
python python/train_s1.py
python python/train_s2.py
python tests/test_vec_env_sp.py
python tests/test_bridge_sp.py
~~~
- Checkpoints in `checkpoints/`: `s1_best.pt`, `s1_best_hell.pt`, `s1_latest.pt`, `s2_best.pt`, `s2_peak.pt`, `s2_latest.pt`.
- `python/bridge_sp.py` is the earlier Python localhost inference server (port `4176`), superseded for end-users by `scarlet-gambit-advisor`.

---

## Attribution & Disclaimer

- **Silver Palace & Scarlet Gambit**: *Silver Palace*, *Scarlet Gambit*, and all associated characters, artwork, music, card designs, and in-game assets are the intellectual property and copyright of Silver Studios (and/or its respective publishers/licensors). This project is an independent, unofficial fan-made research study and is not affiliated with, endorsed by, or sponsored by Silver Studios.
- **Balatro**: *Balatro* is created by LocalThunk and published by Playstack. *Scarlet Gambit* is an in-game minigame inspired by Balatro mechanics.
- **Tooltip.GG**: Tooltip.GG is an independent fan resource website. This repository does not contain or redistribute any proprietary code, scripts, compiled binaries, page dumps, or data tables belonging to Tooltip.GG. All third-party Tooltip.GG files originally referenced during early exploratory research have been completely removed from this repository and its version history at the request of the site owner.
- **Non-Commercial / Educational Use**: This repository and all accompanying code, models, and data are provided strictly for educational, academic, and reinforcement learning research purposes under fair use. No commercial use or monetization is intended.
- **Warranty Disclaimer**: All software and models are provided "as is" without warranty of any kind, express or implied. Use of any accompanying game modifications or standalone tools is done at the user's own discretion and risk.
