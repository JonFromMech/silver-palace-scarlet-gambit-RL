import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
import silver_palace_rs as sp
from model import SilverSetActorCritic

HERE = Path(__file__).resolve().parent
CKPT_DIR = HERE.parent / "checkpoints"
DEFAULT_SAVED = Path(r"C:\Program Files\SilverPalaceLauncherGlobal\Silver Palace\SilverPalace\Saved")

TABLES_DIR = HERE.parent.parent / "SilverPalaceRemake" / "data" / "tables"
def _load_shop_prices():
    j_prices, p_prices, t_prices = {}, {}, {}
    try:
        for r in json.loads((TABLES_DIR / "P_BalatroJokersTable.json").read_text(encoding="utf-8")):
            j_prices[int(r["ID"])] = r["BuyPrice"]
        for r in json.loads((TABLES_DIR / "P_BalatroPlanetsTable.json").read_text(encoding="utf-8")):
            p_prices[int(r["ID"])] = int(r["BuyPrice"])
        for r in json.loads((TABLES_DIR / "P_BalatroTarotsTable.json").read_text(encoding="utf-8")):
            t_prices[int(r["ID"])] = int(r["BuyPrice"])
    except Exception:
        pass
    return j_prices, p_prices, t_prices
JOKER_BUY_PRICES, PLANET_BUY_PRICES, TAROT_BUY_PRICES = _load_shop_prices()

RANKS = {1: "A", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K"}
SUITS = {1: "Moon", 2: "Rose", 3: "Snow", 4: "Feather"}
SUIT_SYMBOLS = {1: "\u263d", 2: "\u2665", 3: "\u2744", 4: "\u2767"}
BUFFS = {0: "", 1: "Bellow", 2: "Seize", 3: "Morph", 4: "Sacrifice", 5: "Lurk", 6: "Bind", 7: "Chance", 8: "Chaos"}
EDITIONS = {0: "", 1: "", 2: "Fear", 3: "Cunning", 4: "Delight", 5: "Fervour"}
PLANET_NAMES = {
    1: "Golden Lager (Pair)", 2: "Triple Brew Lager (3oaK)", 3: "Smokey Lager (FH)", 4: "Quadra Lager (4oaK)",
    5: "Unity Lager (Flush)", 6: "Five Moons Lager (Str)", 7: "Double Strength Lager (2Pair)", 8: "Ambrosia Lager (SF)", 9: "Solo Lager (High)",
}
TAROT_NAMES = {
    1: "Empowerment", 2: "Ascension", 3: "Alchemy", 4: "Data Leak",
    5: "Frost Over", 6: "Spout Wings", 7: "Verdant Growth", 8: "Moonlight Fervour",
    9: "Transformation", 10: "Disappearance", 11: "Offering", 12: "Chains",
    13: "Deterrence", 14: "Affectation", 15: "Ingratiation", 16: "Fission",
    17: "Opportunity", 18: "Decay",
}
JOKER_NAMES = {
    1: "Frost Crown", 2: "Bloodrose Crown", 3: "Crescent Crown", 4: "Windswept Crown",
    5: "Pair Crown", 6: "Trio Crown", 7: "Mirror Crown", 8: "Flow Crown", 9: "Family Crown",
    10: "Gemini Crown", 11: "Triple Crown", 12: "Synergy Crown", 13: "Consecutive Crown", 14: "Lineage Crown",
    15: "Radiatio", 16: "Wax Collector", 17: "Silverium Insight", 18: "Clemency", 19: "Family Ties",
    20: "Alliance", 21: "The Deal", 22: "Betrayal", 23: "Austerity", 24: "Frugality",
    25: "Commoner's Chronicle", 26: "Odd Supremacy", 27: "Even Supremacy", 28: "Rhythm Crown",
    29: "Leap of Faith", 30: "Straight and Narrow", 31: "Ensemble", 32: "Elite Privilege",
    33: "Grand Debut", 34: "Encore", 35: "Coronation", 36: "Cornered Crown",
    37: "Chaos Crown", 38: "The Benevolent", 39: "Chaos Summoner", 40: "Acquaintances",
    41: "Fortune Crown", 42: "Final Throes", 43: "Professional Quaffer", 44: "The Lurker",
    45: "Convergence Crown", 46: "Wonder Crown", 47: "Devouring Crown", 48: "The Privileged",
    49: "The Fastidious", 50: "Ouroboros Crown", 51: "Goodwill Crown", 52: "Favoured Crown",
    53: "Streak Crown", 54: "Twin Crown", 55: "Double Dealer", 56: "Solitary Crown",
    57: "Horned Crown", 58: "Refreshing Approach", 59: "Higher Education", 60: "Diversity Set",
    61: "Cajoling", 62: "Complete Set", 63: "Duality Crown", 64: "Sacrificial Crown",
    65: "Thief", 66: "Spy", 67: "Assassin", 68: "Speculator", 69: "Collector",
    70: "Miser", 71: "High Stability", 72: "Heir Crown",
}


def card_label(c: dict, use_unicode: bool = False) -> str:
    if c.get("buff_type", 0) == 8:
        base = "Stone"
    else:
        suits = SUIT_SYMBOLS if use_unicode else SUITS
        base = f"{RANKS.get(c.get('number', 0), '?')}{suits.get(c.get('suit', 0), '?')}"
    b = BUFFS.get(c.get("buff_type", 0), "")
    e = EDITIONS.get(c.get("edition", 0), "")
    tags = [x for x in (e, b) if x and x != "Stone"]
    return f"{base}[{'/'.join(tags)}]" if tags else base


def describe_action(a: int, state: dict, card_live_order: list, joker_live_order: list, shop_live_slots: list) -> str:
    hand = state.get("hand", [])
    cons = state.get("consumables", [])
    shop = state.get("shop_items", [])
    jokers = state.get("jokers", [])
    if a < 13:
        if a < len(card_live_order):
            li = card_live_order[a]
            return f"Pick #{li + 1} ({card_label(hand[li])})"
        return f"Pick [{a}]"
    if a == 13:
        return "PLAY"
    if a == 14:
        return "DISCARD"
    if a in (15, 16):
        i = a - 15
        nm = TAROT_NAMES.get(cons[i]["id"], f"T{cons[i]['id']}") if i < len(cons) else "?"
        return f"USE Tarot #{i + 1}: {nm}"
    if a in (17, 18):
        i = a - 17
        nm = TAROT_NAMES.get(cons[i]["id"], f"T{cons[i]['id']}") if i < len(cons) else "?"
        return f"SELL Tarot #{i + 1}: {nm}"
    if 19 <= a <= 22:
        si = a - 19
        li = shop_live_slots[si] if si < len(shop_live_slots) else si
        if li < len(shop):
            o = shop[li]
            it, oid = o.get("item_type", 0), o.get("id", 0)
            ed_i = max(1, int(o.get("edition", 1)))
            pr = int(o.get("price", 0) or 0)
            if pr <= 0:
                if it == 1 and oid in JOKER_BUY_PRICES:
                    pr = int(JOKER_BUY_PRICES[oid][min(ed_i - 1, 4)])
                elif it == 2 and oid in PLANET_BUY_PRICES:
                    pr = PLANET_BUY_PRICES[oid]
                elif it == 3 and oid in TAROT_BUY_PRICES:
                    pr = TAROT_BUY_PRICES[oid]
            if it == 1:
                nm = JOKER_NAMES.get(oid, f"J{oid}")
                ed = EDITIONS.get(ed_i, "")
                et = " [ET]" if o.get("is_eternal") else ""
                return f"BUY Shop #{li + 1}: {(ed + ' ') if ed else ''}{nm}{et} (${pr})"
            if it == 2:
                return f"BUY Shop #{li + 1}: {PLANET_NAMES.get(oid, f'P{oid}')} (${pr})"
            if it == 3:
                return f"BUY Shop #{li + 1}: {TAROT_NAMES.get(oid, f'T{oid}')} (${pr})"
        return f"BUY Shop #{li + 1}"
    if a == 23:
        rc = state.get("refresh_cost", 4 + state.get("shop_refresh_count", 0))
        return f"REROLL (${rc})"
    if a == 24:
        return "NEXT ROUND"
    ji_sorted = a - 25
    if 0 <= ji_sorted < len(joker_live_order):
        li = joker_live_order[ji_sorted]
        nm = JOKER_NAMES.get(jokers[li]["joker_id"], f"J{jokers[li]['joker_id']}")
        return f"SELL Joker #{li + 1}: {nm}"
    return f"Act {a}"


class LiveAdvisor:
    def __init__(self, ckpt_path: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SilverSetActorCritic().to(self.device)
        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.ckpt_name = ckpt_path.name
        self.lock = threading.Lock()

    @torch.no_grad()
    def _eval_one(self, state_json: str, sel_mask: int, last_sel: int):
        obs_np, ids_np, mask_np, card_order, joker_order, shop_slots = sp.sp_encode_live_state(state_json, sel_mask, last_sel)
        obs = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
        ids = torch.from_numpy(ids_np).unsqueeze(0).to(self.device)
        mask = torch.from_numpy(mask_np).unsqueeze(0).to(self.device)
        logits, val = self.model(obs, ids)
        masked = logits.masked_fill(mask == 0, -1e9)
        probs = torch.softmax(masked, dim=-1)[0].float().cpu().numpy()
        return int(masked.argmax(dim=-1).item()), float(val[0].item()), probs, mask_np, list(card_order), list(joker_order), list(shop_slots)

    def advise(self, state: dict) -> dict:
        bs = state.get("blind_state", 0)
        hand = state.get("hand", [])
        if bs == 0 or (bs == 1 and len(hand) == 0):
            return {
                "ok": True, "ckpt": self.ckpt_name, "blind_state": bs,
                "round": state.get("current_round", 0), "value": 0.0,
                "summary": "WAITING (transition)", "command_action": -1, "command_label": "WAIT",
                "picked_live_indices_0": [], "picked_live_indices_1": [], "picked_cards": [],
                "needs_joker_sort": False, "joker_live_order_0": [], "joker_sort_labels": [],
                "top_actions": [],
            }

        state_json = json.dumps(state, separators=(",", ":"))
        with self.lock:
            a0, v0, probs0, mask0, card_order, joker_order, shop_slots = self._eval_one(state_json, 0, -1)
            if int(mask0.sum()) == 0:
                return {
                    "ok": True, "ckpt": self.ckpt_name, "blind_state": bs,
                    "round": state.get("current_round", 0), "value": round(v0, 3),
                    "summary": "WAITING (no legal actions)", "command_action": -1, "command_label": "WAIT",
                    "picked_live_indices_0": [], "picked_live_indices_1": [], "picked_cards": [],
                    "needs_joker_sort": False, "joker_live_order_0": [], "joker_sort_labels": [],
                    "top_actions": [],
                }

            valid = np.where(mask0 > 0)[0]
            top_idx = sorted(valid.tolist(), key=lambda a: float(probs0[a]), reverse=True)[:4]
            top_actions = [
                {"action": int(a), "prob": round(float(probs0[a]), 4), "label": describe_action(int(a), state, card_order, joker_order, shop_slots)}
                for a in top_idx
            ]

            picked_live = []
            sel_mask = 0
            last_sel = -1
            cur_a = a0
            for _ in range(6):
                if cur_a < 13:
                    if cur_a < len(card_order):
                        picked_live.append(card_order[cur_a])
                    sel_mask |= (1 << cur_a)
                    last_sel = cur_a
                    cur_a, _, _, _, _, _, _ = self._eval_one(state_json, sel_mask, last_sel)
                else:
                    break

            jokers = state.get("jokers", [])
            picked_labels = [f"#{li + 1} {card_label(hand[li])}" for li in picked_live if li < len(hand)]
            cmd_label = describe_action(cur_a, state, card_order, joker_order, shop_slots)
            summary = f"{cmd_label}: " + ", ".join(picked_labels) if picked_labels else cmd_label

            needs_joker_sort = len(joker_order) > 1 and joker_order != list(range(len(joker_order)))
            joker_sort_labels = [
                f"#{li + 1} {JOKER_NAMES.get(jokers[li]['joker_id'], 'J' + str(jokers[li]['joker_id']))}"
                for li in joker_order if li < len(jokers)
            ]

            return {
                "ok": True,
                "ckpt": self.ckpt_name,
                "blind_state": bs,
                "round": state.get("current_round", 0),
                "value": round(v0, 3),
                "summary": summary,
                "command_action": int(cur_a),
                "command_label": cmd_label,
                "picked_live_indices_0": picked_live,
                "picked_live_indices_1": [i + 1 for i in picked_live],
                "picked_cards": picked_labels,
                "needs_joker_sort": needs_joker_sort,
                "joker_live_order_0": joker_order,
                "joker_sort_labels": joker_sort_labels,
                "shop_live_slots_0": shop_slots,
                "top_actions": top_actions,
            }


def format_hud_text(adv: dict) -> str:
    if adv.get("command_action", -1) == -1:
        return f"R{adv.get('round', 0)} | {adv.get('summary', 'WAITING')}"
    lines = [f"R{adv.get('round', 0)}  |  V = {adv.get('value', 0):.2f}  |  {adv.get('ckpt', '')}"]
    picked = adv.get("picked_cards", [])
    if picked:
        lines.append(f"BEST: {adv.get('command_label', '')}")
        # Wrap picked cards cleanly (max 3 per line for compact HUD)
        for i in range(0, len(picked), 3):
            lines.append("  " + ", ".join(picked[i:i+3]))
    else:
        lines.append(f"BEST: {adv.get('summary', '')}")
    if adv.get("needs_joker_sort"):
        lines.append("REORDER INFORMANTS:")
        lines.append("  " + " -> ".join(adv.get("joker_sort_labels", [])))
    top = adv.get("top_actions", [])[:3]
    if top:
        lines.append("TOP OPTIONS:")
        for ta in top:
            lines.append(f"  {ta['prob']*100:5.1f}%  {ta['label']}")
    return "\n".join(lines)


def watch_saved_loop(advisor: LiveAdvisor, saved_dir: Path):
    state_file = saved_dir / "BalatroLiveState.json"
    out_json = saved_dir / "BalatroAdvice.json"
    out_txt = saved_dir / "BalatroAdvice.txt"
    last_mtime = 0.0
    last_canon = ""
    while True:
        try:
            if state_file.exists():
                mt = state_file.stat().st_mtime
                if mt > last_mtime:
                    last_mtime = mt
                    time.sleep(0.015)
                    raw = state_file.read_text(encoding="utf-8")
                    if raw.strip():
                        st = json.loads(raw)
                        st_canon = dict(st)
                        st_canon.pop("reason", None)
                        canon_str = json.dumps(st_canon, sort_keys=True, separators=(",", ":"))
                        if canon_str == last_canon:
                            continue
                        last_canon = canon_str
                        adv = advisor.advise(st)
                        out_json.write_text(json.dumps(adv, indent=2), encoding="utf-8")
                        lines = [
                            f"[{adv['ckpt']}] R{adv['round']} | V={adv['value']}",
                            f"BEST: {adv['summary']}",
                        ]
                        if adv["needs_joker_sort"]:
                            lines.append("SORT: " + " -> ".join(adv["joker_sort_labels"]))
                        for ta in adv["top_actions"][:3]:
                            lines.append(f"  {ta['prob']*100:5.1f}%  {ta['label']}")
                        out_txt.write_text("\n".join(lines), encoding="utf-8")
                        if adv["command_action"] != -1:
                            print(f"[Saved] {adv['summary']} (V={adv['value']})")
        except Exception as e:
            print(f"[Saved watcher err] {e}")
        time.sleep(0.04)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="s2_best.pt")
    ap.add_argument("--port", type=int, default=4176)
    ap.add_argument("--saved-dir", default=str(DEFAULT_SAVED))
    ap.add_argument("--no-watch-saved", action="store_true")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        ckpt_path = CKPT_DIR / args.ckpt
    advisor = LiveAdvisor(ckpt_path)
    saved_dir = Path(args.saved_dir)

    if not args.no_watch_saved and saved_dir.exists():
        t = threading.Thread(target=watch_saved_loop, args=(advisor, saved_dir), daemon=True)
        t.start()
        print(f"Watching {saved_dir / 'BalatroLiveState.json'}")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code: int, obj: dict):
            b = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            p = urlparse(self.path).path
            if p == "/health":
                self._send(200, {"ok": True, "ckpt": advisor.ckpt_name})
                return
            if p in ("/advise", "/advise_text"):
                sf = saved_dir / "BalatroLiveState.json"
                if not sf.exists():
                    if p == "/advise_text":
                        b = b"Waiting for Balatro state..."
                        self.send_response(200)
                        self.send_header("Content-Type", "text/plain; charset=utf-8")
                        self.send_header("Content-Length", str(len(b)))
                        self.end_headers()
                        self.wfile.write(b)
                        return
                    self._send(404, {"ok": False, "error": "BalatroLiveState.json not found"})
                    return
                raw = ""
                for _ in range(3):
                    try:
                        raw = sf.read_text(encoding="utf-8")
                        st = json.loads(raw)
                        break
                    except Exception:
                        time.sleep(0.01)
                else:
                    self._send(500, {"ok": False, "error": "state parse retry failed"})
                    return
                adv = advisor.advise(st)
                if p == "/advise_text":
                    print(f"[HTTP] /advise_text -> {adv['summary']}")
                    b = format_hud_text(adv).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
                self._send(200, adv)
                return
            self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            if urlparse(self.path).path != "/advise":
                self._send(404, {"ok": False, "error": "not found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n).decode("utf-8")
            adv = advisor.advise(json.loads(body))
            self._send(200, adv)

    print(f"Silver Palace RL Bridge listening on http://127.0.0.1:{args.port} (ckpt={advisor.ckpt_name}, device={advisor.device})")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()