import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import silver_palace_rs as sp
from model import SilverSetActorCritic
from eval_sp import eval_model, print_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", required=True, help="Warm-start from s1_best.pt or s2_best.pt")
    ap.add_argument("--total-steps", type=int, default=20_000_000)
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--rollout-len", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-end", type=float, default=1e-5)
    ap.add_argument("--ent-coef", type=float, default=0.015)
    ap.add_argument("--ent-end", type=float, default=0.001)
    ap.add_argument("--gamma", type=float, default=0.9985)
    ap.add_argument("--gae-lambda", type=float, default=0.97)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--bust-penalty", type=float, default=4.0)
    ap.add_argument("--cons-bonus", type=float, default=0.12)
    ap.add_argument("--cons-end", type=float, default=0.0)
    ap.add_argument("--min-clear-gate", type=float, default=70.0)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-seeds", type=int, default=150)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--p-weights", default="0.16,0.28,0.14,0.10,0.17,0.15")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "checkpoints"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    spec = sp.sp_obs_spec()
    F, A = spec["float_obs_dim"], spec["action_dim"]
    N, T = args.num_envs, args.rollout_len
    batch_size = N * T
    num_updates = max(1, args.total_steps // batch_size)

    p_weights = [float(x) for x in args.p_weights.split(",")]
    env = sp.PySilverPalaceVecEnv(
        N, base_seed=args.seed, endless_mode=True, max_rounds=80,
        bust_penalty=args.bust_penalty, cons_bonus=args.cons_bonus,
        player_weights=p_weights, use_char_stages=True,
    )

    model = SilverSetActorCritic().to(device)
    ck0 = torch.load(args.resume, map_location=device, weights_only=False)
    model.load_state_dict(ck0["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5)
    print(f"Warm-started S2 Endless from {args.resume} (stage={ck0.get('stage','?')})")

    best_score = -1e9
    best_peak = 0
    b_obs = torch.zeros((T, N, F), dtype=torch.float32, device=device)
    b_ids = torch.zeros((T, N, 17), dtype=torch.int64, device=device)
    b_mask = torch.zeros((T, N, A), dtype=torch.uint8, device=device)
    b_act = torch.zeros((T, N), dtype=torch.int64, device=device)
    b_logp = torch.zeros((T, N), dtype=torch.float32, device=device)
    b_val = torch.zeros((T, N), dtype=torch.float32, device=device)
    b_rew = torch.zeros((T, N), dtype=torch.float32, device=device)
    b_done = torch.zeros((T, N), dtype=torch.float32, device=device)

    obs_np, ids_np, mask_np = env.observe()
    t_start = time.perf_counter()
    ep_clears, ep_rounds, ep_l10, ep_cons, ep_plan, ep_reroll = [], [], [], [], [], []

    for upd in range(1, num_updates + 1):
        frac = (upd - 1) / max(1, num_updates - 1)
        lr = args.lr + (args.lr_end - args.lr) * frac
        ent_coef = args.ent_coef + (args.ent_end - args.ent_coef) * frac
        cons_b = args.cons_bonus + (args.cons_end - args.cons_bonus) * frac
        env.set_cons_bonus(cons_b)
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.eval()
        with torch.no_grad():
            for t in range(T):
                o_t = torch.from_numpy(obs_np).to(device)
                i_t = torch.from_numpy(ids_np).to(device)
                m_t = torch.from_numpy(mask_np).to(device)
                act, logp, _, val = model.get_action_and_value(o_t, i_t, m_t)
                b_obs[t] = o_t
                b_ids[t] = i_t
                b_mask[t] = m_t
                b_act[t] = act
                b_logp[t] = logp
                b_val[t] = val
                obs_np, ids_np, mask_np, rew_np, done_np, infos = env.step(act.cpu().numpy().astype(np.int64))
                b_rew[t] = torch.from_numpy(rew_np).to(device)
                b_done[t] = torch.from_numpy(done_np.astype(np.float32)).to(device)
                for info in infos:
                    ep_clears.append(1.0 if info["cleared_stage"] else 0.0)
                    ep_rounds.append(info["final_round"])
                    ep_l10.append(math.log10(max(1, int(info["max_hand"]))))
                    ep_cons.append(info["cons_used"])
                    ep_plan.append(info["planets_bought"])
                    ep_reroll.append(info["rerolls"])

            next_val = model.forward(
                torch.from_numpy(obs_np).to(device),
                torch.from_numpy(ids_np).to(device),
            )[1]
            adv = torch.zeros_like(b_rew)
            last_gae = 0.0
            for t in reversed(range(T)):
                nxt_nt = 1.0 - b_done[t]
                nxt_v = next_val if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + args.gamma * nxt_v * nxt_nt - b_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * nxt_nt * last_gae
                adv[t] = last_gae
            ret = adv + b_val

        f_obs = b_obs.reshape(batch_size, F)
        f_ids = b_ids.reshape(batch_size, 17)
        f_mask = b_mask.reshape(batch_size, A)
        f_act = b_act.reshape(batch_size)
        f_logp = b_logp.reshape(batch_size)
        f_adv = adv.reshape(batch_size)
        f_ret = ret.reshape(batch_size)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        model.train()
        pg_losses, v_losses, ents = [], [], []
        for _ in range(args.epochs):
            perm = torch.randperm(batch_size, device=device)
            for s in range(0, batch_size, args.minibatch):
                mb = perm[s:s + args.minibatch]
                _, new_logp, ent, new_v = model.get_action_and_value(f_obs[mb], f_ids[mb], f_mask[mb], f_act[mb])
                ratio = (new_logp - f_logp[mb]).exp()
                l1 = -f_adv[mb] * ratio
                l2 = -f_adv[mb] * ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps)
                pg_loss = torch.max(l1, l2).mean()
                v_loss = 0.5 * (new_v - f_ret[mb]).pow(2).mean()
                ent_mean = ent.mean()
                loss = pg_loss + args.vf_coef * v_loss - ent_coef * ent_mean
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ents.append(ent_mean.item())

        if upd % 5 == 0 or upd == 1:
            dt = time.perf_counter() - t_start
            sps = (upd * batch_size) / max(1e-6, dt)
            c_str = f"{np.mean(ep_clears[-500:])*100:5.1f}%" if ep_clears else "  n/a "
            r_str = f"{np.mean(ep_rounds[-500:]):5.2f}" if ep_rounds else " n/a "
            l_str = f"{np.mean(ep_l10[-500:]):.3f}" if ep_l10 else "n/a"
            print(f"upd {upd:4d}/{num_updates} | sps={sps:,.0f} | clr={c_str} rnd={r_str} l10={l_str} | tar={np.mean(ep_cons[-500:]) if ep_cons else 0:.2f} pln={np.mean(ep_plan[-500:]) if ep_plan else 0:.2f} rrl={np.mean(ep_reroll[-500:]) if ep_reroll else 0:.2f} | pg={np.mean(pg_losses):.4f} vl={np.mean(v_losses):.3f} ent={np.mean(ents):.3f} | lr={lr:.1e} cb={cons_b:.3f}")

        if upd % args.eval_every == 0 or upd == num_updates:
            rows = eval_model(model, device, num_seeds=args.eval_seeds, endless=True, deterministic=True)
            print(f"\n--- Endless Eval @ upd {upd} ---")
            print_rows(rows)
            mean_clear = float(np.mean([r["clear"] for r in rows]))
            mean_r = float(np.mean([r["mean_r"] for r in rows]))
            mean_l10 = float(np.mean([r["log10"] for r in rows]))
            peak_h = max(r["max_h"] for r in rows)
            score = mean_r + 1.5 * mean_l10
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "update": upd, "best_score": score, "stage": "s2"}
            torch.save(ck, out_dir / "s2_latest.pt")
            if mean_clear >= args.min_clear_gate and score > best_score:
                best_score = score
                torch.save(ck, out_dir / "s2_best.pt")
                print(f"  >> NEW BEST s2_best.pt (clr={mean_clear:.1f}%, meanR={mean_r:.2f}, l10={mean_l10:.3f})")
            if peak_h > best_peak:
                best_peak = peak_h
                torch.save(ck, out_dir / "s2_peak.pt")
                print(f"  >> NEW PEAK s2_peak.pt (max_hand={best_peak:,d})")
            print("")


if __name__ == "__main__":
    main()