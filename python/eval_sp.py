import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse, math
import numpy as np
import torch
import silver_palace_rs as sp
from model import SilverSetActorCritic

NAMES = {1: "Rosy", 2: "Alf", 3: "Lorin", 4: "Bentham", 5: "Argos", 6: "Gratia"}
DEFAULT_BENCH = [(1, 106), (1, 107), (1, 108), (2, 203), (3, 303), (4, 403), (5, 503), (6, 603)]


@torch.no_grad()
def eval_model(model, device, pairs=DEFAULT_BENCH, num_seeds=500, endless=False, max_rounds=80, seed_base=1_000_000, deterministic=False):
    model.eval()
    rows = []
    for pid, lid in pairs:
        seeds = [seed_base + i for i in range(num_seeds)]
        env = sp.PySilverPalaceVecEnv(len(seeds), base_seed=seed_base, endless_mode=endless, max_rounds=max_rounds)
        env.reset_fixed(seeds, pid, lid)
        obs, ids, mask = env.observe()
        alive = np.ones(len(seeds), dtype=bool)
        res_round = np.zeros(len(seeds), dtype=np.int32)
        res_clear = np.zeros(len(seeds), dtype=bool)
        res_hell = np.zeros(len(seeds), dtype=bool)
        res_maxh = np.zeros(len(seeds), dtype=np.int64)
        res_cons = np.zeros(len(seeds), dtype=np.int32)
        res_plan = np.zeros(len(seeds), dtype=np.int32)
        res_reroll = np.zeros(len(seeds), dtype=np.int32)
        idx_map = np.arange(len(seeds))

        while alive.any():
            o_t = torch.from_numpy(obs).to(device)
            i_t = torch.from_numpy(ids).to(device)
            m_t = torch.from_numpy(mask).to(device)
            act, _, _, _ = model.get_action_and_value(o_t, i_t, m_t, deterministic=deterministic)
            obs, ids, mask, rew, done, infos = env.step(act.cpu().numpy().astype(np.int64))
            if done.any():
                done_pos = np.where(done > 0)[0]
                for p, info in zip(done_pos, infos):
                    orig = idx_map[p]
                    if alive[orig]:
                        alive[orig] = False
                        res_round[orig] = info["final_round"]
                        res_clear[orig] = info["cleared_stage"]
                        res_hell[orig] = info["reached_hell"]
                        res_maxh[orig] = info["max_hand"]
                        res_cons[orig] = info["cons_used"]
                        res_plan[orig] = info["planets_bought"]
                        res_reroll[orig] = info["rerolls"]

        l10 = float(np.mean([math.log10(max(1, int(x))) for x in res_maxh]))
        rows.append({
            "name": f"{NAMES[pid]}({lid})",
            "clear": float(res_clear.mean() * 100.0),
            "hell": float(res_hell.mean() * 100.0),
            "mean_r": float(res_round.mean()),
            "med_r": float(np.median(res_round)),
            "max_r": int(res_round.max()),
            "log10": l10,
            "med_h": int(np.median(res_maxh)),
            "max_h": int(res_maxh.max()),
            "cons": float(res_cons.mean()),
            "plan": float(res_plan.mean()),
            "reroll": float(res_reroll.mean()),
        })
    return rows


def print_rows(rows):
    print(f"{'Stage':<14} {'Clr%':>6} {'Hell%':>6} {'MeanR':>6} {'MedR':>5} {'MaxR':>5} {'log10':>6} {'MedHand':>12} {'MaxHand':>14} {'Tar':>5} {'Pln':>5} {'Rrl':>5}")
    for r in rows:
        print(f"{r['name']:<14} {r['clear']:5.1f}% {r['hell']:5.1f}% {r['mean_r']:6.2f} {r['med_r']:5.1f} {r['max_r']:5d} {r['log10']:6.3f} {r['med_h']:12,d} {r['max_h']:14,d} {r['cons']:5.1f} {r['plan']:5.1f} {r['reroll']:5.1f}")
    mc = np.mean([r["clear"] for r in rows])
    mh = np.mean([r["hell"] for r in rows])
    mr = np.mean([r["mean_r"] for r in rows])
    ml = np.mean([r["log10"] for r in rows])
    print(f"{'MEAN':<14} {mc:5.1f}% {mh:5.1f}% {mr:6.2f} {'':>5} {'':>5} {ml:6.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=500)
    ap.add_argument("--endless", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--seed-base", type=int, default=1_000_000)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for ck_path in args.ckpt:
        model = SilverSetActorCritic().to(device)
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        mode = "DET" if args.deterministic else "SAMPLED"
        kind = "ENDLESS" if args.endless else "STAGE_CLEAR"
        print(f"\n=== {os.path.basename(ck_path)} (upd={ck.get('update','?')}) | {mode} | {kind} | {args.seeds} seeds ===")
        rows = eval_model(model, device, num_seeds=args.seeds, endless=args.endless, seed_base=args.seed_base, deterministic=args.deterministic)
        print_rows(rows)


if __name__ == "__main__":
    main()