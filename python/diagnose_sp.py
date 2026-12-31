import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse
from collections import Counter
import numpy as np
import torch
import silver_palace_rs as sp
from model import SilverSetActorCritic

NAMES = {1: "Rosy", 2: "Alf", 3: "Lorin", 4: "Bentham", 5: "Argos", 6: "Gratia"}
HAND_NAMES = ["StraightFlush", "FourOfAKind", "FullHouse", "Flush", "Straight", "ThreeOfAKind", "TwoPair", "Pair", "HighCard"]
PLANET_NAMES = {1: "Mercury(Pair)", 2: "Venus(3oaK)", 3: "Earth(FullHouse)", 4: "Mars(4oaK)", 5: "Jupiter(Flush)", 6: "Saturn(Straight)", 7: "Uranus(2Pair)", 8: "Neptune(StrFlush)", 9: "Pluto(HighCard)"}
TAROT_NAMES = {
    1: "TheEmpress", 2: "TheHierophant", 3: "TheLovers", 4: "TheHermit",
    5: "TheStar", 6: "TheMoon", 7: "TheSun", 8: "TheWorld",
    9: "TheTower", 10: "TheChariot", 11: "TheJustice", 12: "Devil",
    13: "TheFoil", 14: "TheHolographic", 15: "ThePolychrome", 16: "TheCopy",
    17: "TheMagic", 18: "TheDestruct",
}
JOKER_NAMES = {
    1: "GreedJoker", 2: "LustJoker", 3: "WrathJoker", 4: "GluttonyJoker",
    5: "JoyousJoker", 6: "EccentricJoker", 7: "LunaticJoker", 8: "WildJoker", 9: "ZanyJoker",
    10: "TreacherousJoker", 11: "CunningJoker", 12: "CleverJoker", 13: "InsidiousJoker", 14: "ShrewdJoker",
    15: "Splash", 16: "UseItem", 17: "GoldenJoker", 18: "FourFinger", 19: "Tribe",
    20: "BlurredJoker", 21: "HappyAndy", 22: "King", 23: "DiscordGrow", 24: "TheBanner",
    25: "DiscordMoney", 26: "OddStandUp", 27: "EvenStandUp", 28: "TheRunner", 29: "Shortcut",
    30: "Order", 31: "Vision", 32: "HorrorFace", 33: "JQKMult", 34: "ComedyAndTragedy",
    35: "Triboulet", 36: "DiscordMult", 37: "StoneJoker", 38: "Hologram", 39: "MarbleJoker",
    40: "AbstractJoker", 41: "SpaceJoker", 42: "Acrobat", 43: "Satellite", 44: "SteelJoker",
    45: "EvenSteven", 46: "OddTodd", 47: "Vampire", 48: "Juggler", 49: "Drunkard",
    50: "Doctor1", 51: "HandAllLevelMult", 52: "HandLevelUp", 53: "SameHand", 54: "HandGrow",
    55: "OneTurnKill", 56: "Poor2", 57: "Magic", 58: "RefreshStronger2", 59: "HandLevelChips",
    60: "UniqueRanks", 61: "SuitStraight", 62: "FullHand", 63: "TwoCrads", 64: "SpareCards",
    65: "CardDestruction", 66: "FaceDestruction", 67: "ThinDeck", 68: "LuckyTrigger", 69: "MarkVariety",
    70: "LagreHand", 71: "SparePair", 72: "PlainCards",
}


@torch.no_grad()
def diagnose_pair(model, device, pid, lid, num_seeds=200, endless=False, deterministic=True, seed_base=2_000_000):
    seeds = [seed_base + i for i in range(num_seeds)]
    env = sp.PySilverPalaceVecEnv(num_seeds, base_seed=seed_base, endless_mode=endless, max_rounds=80 if endless else 24)
    env.reset_fixed(seeds, pid, lid)
    obs, ids, mask = env.observe()
    alive = np.ones(num_seeds, dtype=bool)

    end_jokers = Counter()
    end_jokers_clear = Counter()
    bought_jokers = Counter()
    tarots_used = Counter()
    tarots_sold = Counter()
    planets_bought = Counter()
    hand_totals = np.zeros(9, dtype=np.int64)
    end_j_counts = []
    end_et_counts = []
    end_money_win = []
    end_money_lose = []
    bust_buckets = Counter()
    act_counts = Counter()
    clears, hells, rounds, max_hands = [], [], [], []
    rerolls_list, cons_list = [], []

    while alive.any():
        o_t = torch.from_numpy(obs).to(device)
        i_t = torch.from_numpy(ids).to(device)
        m_t = torch.from_numpy(mask).to(device)
        act_t, _, _, _ = model.get_action_and_value(o_t, i_t, m_t, deterministic=deterministic)
        acts = act_t.cpu().numpy().astype(np.int64)

        # Snapshot pre-step state for active envs
        pre_obs = obs
        pre_ids = ids
        obs, ids, mask, rew, done, infos = env.step(acts)

        # Track actions on still-alive envs
        alive_idx = np.where(alive)[0]
        for i in alive_idx:
            a = int(acts[i])
            if a < 13: act_counts["pick"] += 1
            elif a == 13: act_counts["play"] += 1
            elif a == 14: act_counts["discard"] += 1
            elif a in (15, 16):
                act_counts["use_tarot"] += 1
                tid = int(pre_ids[i, 11 + (a - 15)]) - 81
                if 1 <= tid <= 18: tarots_used[tid] += 1
            elif a in (17, 18):
                act_counts["sell_tarot"] += 1
                tid = int(pre_ids[i, 11 + (a - 17)]) - 81
                if 1 <= tid <= 18: tarots_sold[tid] += 1
            elif 19 <= a <= 22:
                sid = int(pre_ids[i, 13 + (a - 19)])
                if 1 <= sid <= 72:
                    act_counts["buy_joker"] += 1
                    bought_jokers[sid] += 1
                elif 73 <= sid <= 81:
                    act_counts["buy_planet"] += 1
                    planets_bought[sid - 72] += 1
                elif 82 <= sid <= 99:
                    act_counts["buy_tarot"] += 1
            elif a == 23: act_counts["reroll"] += 1
            elif a == 24: act_counts["next_round"] += 1
            else: act_counts["sell_joker"] += 1

        if done.any():
            done_pos = np.where(done > 0)[0]
            for p, info in zip(done_pos, infos):
                if not alive[p]:
                    continue
                alive[p] = False
                clr = bool(info["cleared_stage"])
                rnd = int(info["final_round"])
                clears.append(clr)
                hells.append(bool(info["reached_hell"]))
                rounds.append(rnd)
                max_hands.append(int(info["max_hand"]))
                rerolls_list.append(int(info["rerolls"]))
                cons_list.append(int(info["cons_used"]))

                g = pre_obs[p, 638:]
                money = float(g[12] * 50.0)
                if clr: end_money_win.append(money)
                else:
                    end_money_lose.append(money)
                    if rnd <= 4: bust_buckets["R1-4"] += 1
                    elif rnd <= 8: bust_buckets["R5-8"] += 1
                    elif rnd <= 12: bust_buckets["R9-12"] += 1
                    elif rnd <= 15: bust_buckets["R13-15"] += 1
                    elif rnd <= 20: bust_buckets["R16-20"] += 1
                    else: bust_buckets["R21+"] += 1

                hc = np.rint(g[43:52] * 20.0).astype(np.int64)
                hand_totals += hc

                jfeat = pre_obs[p, 416:570].reshape(11, 14)
                jc, etc = 0, 0
                for s in range(11):
                    if jfeat[s, 0] > 0.5:
                        jc += 1
                        if jfeat[s, 6] > 0.5: etc += 1
                        jid = int(pre_ids[p, s])
                        if jid > 0:
                            end_jokers[jid] += 1
                            if clr: end_jokers_clear[jid] += 1
                end_j_counts.append(jc)
                end_et_counts.append(etc)

    print(f"\n==================== {NAMES[pid]}({lid}) | {num_seeds} seeds | {'DET' if deterministic else 'SAMPLED'} | {'ENDLESS' if endless else 'STAGE'} ====================")
    print(f"Clear={np.mean(clears)*100:.1f}% | Hell={np.mean(hells)*100:.1f}% | MeanR={np.mean(rounds):.2f} (Med={np.median(rounds):.1f}, Max={max(rounds)})")
    print(f"MedHand={int(np.median(max_hands)):,d} | MaxHand={max(max_hands):,d} | EndJokers avg={np.mean(end_j_counts):.2f} max={max(end_j_counts)} | EndEternal avg={np.mean(end_et_counts):.2f}")
    print(f"Rerolls/ep={np.mean(rerolls_list):.1f} | TarotsUsed/ep={np.mean(cons_list):.2f} | EndMoney win={np.mean(end_money_win) if end_money_win else 0:.1f} lose={np.mean(end_money_lose) if end_money_lose else 0:.1f}")
    print(f"Busts: {dict(sorted(bust_buckets.items()))}")
    print(f"Actions: play={act_counts['play']} disc={act_counts['discard']} buyJ={act_counts['buy_joker']} sellJ={act_counts['sell_joker']} buyP={act_counts['buy_planet']} buyT={act_counts['buy_tarot']} useT={act_counts['use_tarot']} sellT={act_counts['sell_tarot']} rrl={act_counts['reroll']}")

    ht_sum = max(1, int(hand_totals.sum()))
    top_h = sorted([(HAND_NAMES[i], int(hand_totals[i])) for i in range(9)], key=lambda x: -x[1])
    print("Hands played:", ", ".join(f"{k}={v}({v*100/ht_sum:.1f}%)" for k, v in top_h if v > 0))
    print("Top EndJokers (all):", ", ".join(f"{JOKER_NAMES.get(k,k)}={v}" for k, v in end_jokers.most_common(12)))
    print("Top EndJokers (win):", ", ".join(f"{JOKER_NAMES.get(k,k)}={v}" for k, v in end_jokers_clear.most_common(10)))
    print("Top Bought Jokers:  ", ", ".join(f"{JOKER_NAMES.get(k,k)}={v}" for k, v in bought_jokers.most_common(10)))
    print("Planets bought:     ", ", ".join(f"{PLANET_NAMES.get(k,k)}={v}" for k, v in planets_bought.most_common(9)) or "none")
    print("Tarots USED:        ", ", ".join(f"{TAROT_NAMES.get(k,k)}={v}" for k, v in tarots_used.most_common(10)) or "none")
    print("Tarots SOLD:        ", ", ".join(f"{TAROT_NAMES.get(k,k)}={v}" for k, v in tarots_sold.most_common(8)) or "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--endless", action="store_true")
    ap.add_argument("--sampled", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SilverSetActorCritic().to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"Diagnosing {os.path.basename(args.ckpt)} (upd={ck.get('update','?')})")
    for pid, lid in [(1, 108), (2, 203), (3, 303), (4, 403), (5, 503), (6, 603)]:
        diagnose_pair(model, device, pid, lid, num_seeds=args.seeds, endless=args.endless, deterministic=not args.sampled)


if __name__ == "__main__":
    main()