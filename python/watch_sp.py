import os
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

import argparse
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
import silver_palace_rs as sp
from model import SilverSetActorCritic

HERE = Path(__file__).resolve().parent
CKPT_DIR = HERE.parent / "checkpoints"

PLAYERS = {1: "Rosy", 2: "Alf", 3: "Lorin", 4: "Bentham", 5: "Argos", 6: "Gratia"}
LEVELS_BY_PLAYER = {
    1: [101, 102, 103, 104, 105, 106, 107, 108],
    2: [201, 202, 203],
    3: [301, 302, 303],
    4: [401, 402, 403],
    5: [501, 502, 503],
    6: [601, 602, 603],
}
RANKS = {1: "A", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K"}
SUITS = {1: "♠", 2: "♥", 3: "♦", 4: "♣"}
BUFFS = {0: "", 1: "Mult", 2: "Bonus", 3: "Wild", 4: "Glass", 5: "Steel", 6: "Gold", 7: "Lucky", 8: "Stone"}
EDITIONS = {0: "", 1: "", 2: "Foil", 3: "Holo", 4: "Poly", 5: "Neg"}
HAND_NAMES = {4: "StrFlush", 5: "4oaK", 6: "FullHouse", 7: "Flush", 8: "Straight", 9: "3oaK", 10: "2Pair", 11: "Pair", 12: "HighCard"}
PLANET_NAMES = {1: "Mercury (Pair)", 2: "Venus (3oaK)", 3: "Earth (FH)", 4: "Mars (4oaK)", 5: "Jupiter (Flush)", 6: "Saturn (Str)", 7: "Uranus (2Pair)", 8: "Neptune (SF)", 9: "Pluto (High)"}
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
    30: "Order", 31: "Vision", 32: "HorrorFace", 33: "JQKMult", 34: "Comedy&Tragedy",
    35: "Triboulet", 36: "DiscordMult", 37: "StoneJoker", 38: "Hologram", 39: "MarbleJoker",
    40: "AbstractJoker", 41: "SpaceJoker", 42: "Acrobat", 43: "Satellite", 44: "SteelJoker",
    45: "EvenSteven", 46: "OddTodd", 47: "Vampire", 48: "Juggler", 49: "Drunkard",
    50: "Doctor1", 51: "HandAllLvMult", 52: "HandLevelUp", 53: "SameHand", 54: "HandGrow",
    55: "OneTurnKill", 56: "Poor2", 57: "Magic", 58: "RefreshStronger2", 59: "HandLevelChips",
    60: "UniqueRanks", 61: "SuitStraight", 62: "FullHand", 63: "TwoCrads", 64: "SpareCards",
    65: "CardDestruct", 66: "FaceDestruct", 67: "ThinDeck", 68: "LuckyTrigger", 69: "MarkVariety",
    70: "LagreHand", 71: "SparePair", 72: "PlainCards",
}


def action_label(a: int, state: dict) -> str:
    hand = state["hand"]
    cons = state["consumables"]
    shop = state["shop_items"]
    jokers = state["jokers"]
    sel_n = sum(1 for c in hand if c["selected"])
    if a < 13:
        if a < len(hand):
            c = hand[a]
            if c["buff_type"] == 8:
                return f"Pick [{a}] Stone"
            return f"Pick [{a}] {RANKS.get(c['number'], '?')}{SUITS.get(c['suit'], '?')}"
        return f"Pick [{a}]"
    if a == 13:
        return f"PLAY ({sel_n} cards)"
    if a == 14:
        return f"DISCARD ({sel_n} cards)"
    if a in (15, 16):
        i = a - 15
        name = TAROT_NAMES.get(cons[i]["id"], f"T{cons[i]['id']}") if i < len(cons) else "?"
        return f"Use Tarot[{i}]: {name}"
    if a in (17, 18):
        i = a - 17
        name = TAROT_NAMES.get(cons[i]["id"], f"T{cons[i]['id']}") if i < len(cons) else "?"
        return f"Sell Tarot[{i}]: {name}"
    if 19 <= a <= 22:
        i = a - 19
        if i < len(shop):
            o = shop[i]
            oid = o["id"]
            if o["item_type"] == 1:
                nm = JOKER_NAMES.get(oid, f"J{oid}")
                ed = EDITIONS.get(o["edition"], "")
                et = " [ET]" if o["is_eternal"] else ""
                prefix = (ed + " ") if ed else ""
                return f"Buy [{i}] {prefix}{nm}{et} (${o['price']})"
            if o["item_type"] == 2:
                nm = PLANET_NAMES.get(oid, f"P{oid}")
                return f"Buy [{i}] {nm} (${o['price']})"
            if o["item_type"] == 3:
                nm = TAROT_NAMES.get(oid, f"T{oid}")
                return f"Buy [{i}] {nm} (${o['price']})"
        return f"Buy [{i}]"
    if a == 23:
        return f"REROLL (${state['refresh_cost']})"
    if a == 24:
        return "NEXT ROUND"
    ji = a - 25
    name = JOKER_NAMES.get(jokers[ji]["joker_id"], f"J{jokers[ji]['joker_id']}") if ji < len(jokers) else "?"
    return f"Sell Joker[{ji}]: {name}"


class Watcher:
    def __init__(self, ckpt_name: str):
        self.lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.ckpt_name = ""
        self.ckpt_meta = {}
        self.env = None
        self.obs = None
        self.ids = None
        self.mask = None
        self.player_id = 1
        self.level_id = 108
        self.seed = 424242
        self.endless = True
        self.deterministic = True
        self.done = False
        self.last_info = None
        self.log = []
        self.load_ckpt(ckpt_name)
        self.new_run(self.player_id, self.level_id, self.seed, self.endless)

    def list_ckpts(self):
        return sorted(p.name for p in CKPT_DIR.glob("*.pt"))

    def load_ckpt(self, name: str):
        p = CKPT_DIR / name
        if not p.exists():
            avail = self.list_ckpts()
            if not avail:
                raise FileNotFoundError(f"No checkpoints in {CKPT_DIR}")
            p = CKPT_DIR / avail[0]
            name = p.name
        m = SilverSetActorCritic().to(self.device)
        ck = torch.load(p, map_location=self.device, weights_only=False)
        m.load_state_dict(ck["model"])
        m.eval()
        self.model = m
        self.ckpt_name = name
        self.ckpt_meta = {"update": ck.get("update", "?"), "stage": ck.get("stage", "?")}

    def new_run(self, player_id: int, level_id: int, seed: int, endless: bool):
        self.player_id = int(player_id)
        self.level_id = int(level_id)
        self.seed = int(seed)
        self.endless = bool(endless)
        self.env = sp.PySilverPalaceVecEnv(1, base_seed=self.seed, endless_mode=self.endless, max_rounds=80 if self.endless else 24)
        self.env.reset_fixed([self.seed], self.player_id, self.level_id)
        self.obs, self.ids, self.mask = self.env.observe()
        self.done = False
        self.last_info = None
        self.log = [f"NEW RUN: {PLAYERS[self.player_id]}({self.level_id}) seed={self.seed} endless={self.endless} model={self.ckpt_name}"]

    @torch.no_grad()
    def predict(self, state: dict):
        o_t = torch.from_numpy(self.obs).to(self.device)
        i_t = torch.from_numpy(self.ids).to(self.device)
        m_t = torch.from_numpy(self.mask).to(self.device)
        logits, val = self.model.forward(o_t, i_t)
        masked = logits.masked_fill(m_t == 0, -1e9)
        probs = torch.softmax(masked, dim=-1)[0].cpu().numpy()
        top_idx = np.argsort(-probs)[:5]
        top = []
        for idx in top_idx:
            if self.mask[0, idx] > 0:
                top.append({"action": int(idx), "prob": float(probs[idx]), "label": action_label(int(idx), state)})
        if self.deterministic:
            chosen = int(np.argmax(masked[0].cpu().numpy()))
        else:
            chosen = int(np.random.choice(len(probs), p=probs / probs.sum()))
        return chosen, float(val[0].item()), top

    def snapshot(self, pred=None):
        st = json.loads(self.env.get_state_json(0))
        if pred is None and not self.done:
            chosen, value, top = self.predict(st)
        elif pred is not None:
            chosen, value, top = pred
        else:
            chosen, value, top = -1, 0.0, []
        return {
            "state": st,
            "done": self.done,
            "last_info": self.last_info,
            "ckpt": self.ckpt_name,
            "ckpts": self.list_ckpts(),
            "ckpt_meta": self.ckpt_meta,
            "player_id": self.player_id,
            "level_id": self.level_id,
            "seed": self.seed,
            "endless": self.endless,
            "deterministic": self.deterministic,
            "value": value,
            "next_action": chosen,
            "top_actions": top,
            "log": self.log[-40:],
            "names": {
                "players": PLAYERS, "levels": LEVELS_BY_PLAYER, "ranks": RANKS,
                "suits": SUITS, "buffs": BUFFS, "editions": EDITIONS,
                "hands": HAND_NAMES, "planets": PLANET_NAMES, "tarots": TAROT_NAMES, "jokers": JOKER_NAMES,
            },
        }

    def step_once(self):
        if self.done:
            return self.snapshot((-1, 0.0, []))
        pre = json.loads(self.env.get_state_json(0))
        chosen, val, top = self.predict(pre)
        lbl = action_label(chosen, pre)
        prev_round = pre["current_round"]
        prev_total = pre["total_score"]
        prev_money = pre["current_money"]
        prev_target = pre["target_score"]

        self.obs, self.ids, self.mask, rew, done, infos = self.env.step(np.array([chosen], dtype=np.int64))
        is_done = bool(done[0] > 0)
        if is_done:
            self.done = True
            info = infos[0]
            self.last_info = info
            tag = "CLEARED/ENDED" if info["cleared_stage"] else "BUSTED"
            self.log.append(f"R{prev_round} {lbl} -> {tag}! FinalR={info['final_round']} MaxHand={info['max_hand']:,} Tar={info['cons_used']} Pln={info['planets_bought']} Rrl={info['rerolls']}")
            return self.snapshot((-1, val, top))

        post = json.loads(self.env.get_state_json(0))
        if chosen == 13:
            if post["blind_state"] == 2 and pre["blind_state"] == 1:
                self.log.append(f"R{prev_round} {lbl} -> WIN ROUND! (target {prev_target:,}, money ${prev_money}->${post['current_money']})")
            else:
                gain = post["total_score"] - prev_total
                self.log.append(f"R{prev_round} {lbl} -> +{gain:,} ({post['total_score']:,}/{prev_target:,})")
        elif chosen >= 14:
            self.log.append(f"R{prev_round} {lbl} (${prev_money}->${post['current_money']})")
        return self.snapshot()


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Silver Palace Balatro — RL Agent Watcher</title>
<style>
  :root { --bg:#0d090c; --panel:#171117; --card:#221922; --border:#3d2b38; --gold:#e7b85f; --crimson:#d94862; --txt:#f2e9ed; --muted:#a4939c; --ok:#4bd18b; --et:#b06dff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:Inter,system-ui,Segoe UI,sans-serif; background:radial-gradient(circle at top,#22121a 0%,#0d090c 55%); color:var(--txt); padding:14px; }
  h1 { margin:0 0 10px; font-size:18px; color:var(--gold); letter-spacing:.4px; }
  .bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px; margin-bottom:10px; }
  select,input,button { background:#241b23; color:var(--txt); border:1px solid var(--border); border-radius:7px; padding:6px 10px; font-size:13px; }
  button { cursor:pointer; font-weight:600; }
  button:hover { border-color:var(--gold); }
  button.primary { background:linear-gradient(135deg,#8d2538,#5b1826); border-color:var(--crimson); }
  button.active { background:linear-gradient(135deg,#2e6d4b,#1d4a33); border-color:var(--ok); }
  .grid { display:grid; grid-template-columns: 1fr 340px; gap:10px; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px; margin-bottom:10px; }
  .ptitle { font-size:12px; text-transform:uppercase; letter-spacing:1px; color:var(--muted); margin-bottom:8px; display:flex; justify-content:space-between; }
  .stats { display:grid; grid-template-columns: repeat(6,1fr); gap:8px; }
  .stat { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:8px; }
  .stat .k { font-size:11px; color:var(--muted); }
  .stat .v { font-size:17px; font-weight:700; color:var(--gold); margin-top:2px; }
  .progress { height:8px; background:#2b1e29; border-radius:999px; overflow:hidden; margin-top:8px; }
  .progress > div { height:100%; background:linear-gradient(90deg,var(--crimson),var(--gold)); transition:width .15s; }
  .row { display:flex; flex-wrap:wrap; gap:8px; }
  .joker { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:8px; min-width:138px; max-width:165px; font-size:12px; }
  .joker.eternal { border-color:var(--et); box-shadow:0 0 8px #b06dff33; }
  .joker .name { font-weight:700; color:#fff; margin-bottom:3px; }
  .badge { display:inline-block; font-size:10px; padding:1px 5px; border-radius:4px; background:#3a2735; color:var(--gold); margin-right:3px; margin-top:2px; }
  .badge.et { background:#3a1f58; color:#e0b8ff; }
  .badge.ed-Foil { background:#23435a; color:#9bd8ff; }
  .badge.ed-Holo { background:#552345; color:#ffade2; }
  .badge.ed-Poly { background:#2a4f3f; color:#9affcb; }
  .badge.ed-Neg { background:#111; color:#ffd782; border:1px solid #ffd78266; }
  .pcard { width:72px; height:102px; border-radius:8px; background:#f8f3ee; color:#191417; border:2px solid #725d69; padding:5px; display:flex; flex-direction:column; justify-content:space-between; transition:transform .12s, box-shadow .12s; }
  .pcard.red { color:#b91c34; }
  .pcard.sel { transform:translateY(-12px); border-color:var(--gold); box-shadow:0 0 14px #e7b85f88; }
  .pcard.stone { background:#6b6a72; color:#fff; }
  .pcard .rk { font-size:17px; font-weight:800; line-height:1; }
  .pcard .su { font-size:20px; text-align:center; }
  .pcard .tags { font-size:9px; font-weight:700; text-align:center; color:#4b2354; }
  .offer { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:8px; min-width:165px; font-size:12px; }
  .offer .price { float:right; color:var(--ok); font-weight:700; }
  .prob { display:flex; justify-content:space-between; font-size:12px; margin:4px 0 2px; }
  .pbar { height:6px; background:#2b1e29; border-radius:999px; overflow:hidden; margin-bottom:6px; }
  .pbar > div { height:100%; background:linear-gradient(90deg,var(--ok),var(--gold)); }
  .log { font-family:ui-monospace,Consolas,monospace; font-size:11.5px; line-height:1.45; max-height:360px; overflow:auto; background:#0f0a0e; border:1px solid var(--border); border-radius:8px; padding:8px; }
  .log div { border-bottom:1px solid #1d151c; padding:1px 0; }
  .hl { display:grid; grid-template-columns:repeat(3,1fr); gap:5px; font-size:11px; }
  .hl > div { background:var(--card); border:1px solid var(--border); border-radius:6px; padding:4px 6px; display:flex; justify-content:space-between; }
  .banner { background:#4b1b26; border:1px solid var(--crimson); padding:10px; border-radius:8px; margin-bottom:10px; font-weight:700; color:#ffd7de; }
  .banner.win { background:#183e2b; border-color:var(--ok); color:#c8ffe0; }
  @media (max-width:1050px){ .grid{grid-template-columns:1fr;} .stats{grid-template-columns:repeat(3,1fr);} }
</style>
</head>
<body>
<h1>Silver Palace Balatro — RL Agent Watcher</h1>
<div class="bar">
  <label>Model <select id="ckpt"></select></label>
  <label>Char <select id="player"></select></label>
  <label>Stage <select id="level"></select></label>
  <label>Seed <input id="seed" type="number" style="width:95px" value="424242"/></label>
  <button id="randSeed">Rand Seed</button>
  <label><input id="endless" type="checkbox" checked/> Endless</label>
  <label><input id="det" type="checkbox" checked/> DET (argmax)</label>
  <button id="newRun" class="primary">New Run</button>
  <button id="playBtn">Play</button>
  <button id="stepBtn">Step</button>
  <label>Speed <input id="speed" type="range" min="20" max="1500" value="220"/> <span id="spdLbl">220ms</span></label>
</div>
<div id="doneBanner"></div>
<div class="grid">
  <div>
    <div class="panel">
      <div class="ptitle"><span id="phaseLbl">PHASE</span><span id="metaLbl"></span></div>
      <div class="stats" id="stats"></div>
      <div class="progress"><div id="prog" style="width:0%"></div></div>
    </div>
    <div class="panel">
      <div class="ptitle"><span>Jokers</span><span id="jokerCap"></span></div>
      <div class="row" id="jokers"></div>
    </div>
    <div class="panel">
      <div class="ptitle"><span>Shop Offers (4 slots)</span><span id="shopMeta"></span></div>
      <div class="row" id="shop"></div>
    </div>
    <div class="panel">
      <div class="ptitle"><span>Hand Cards</span><span id="handMeta"></span></div>
      <div class="row" id="hand"></div>
    </div>
    <div class="panel">
      <div class="ptitle"><span>Consumables</span><span id="consMeta"></span></div>
      <div class="row" id="cons"></div>
    </div>
    <div class="panel">
      <div class="ptitle"><span>Hand Levels (Active 9)</span><span></span></div>
      <div class="hl" id="hl"></div>
    </div>
  </div>
  <div>
    <div class="panel">
      <div class="ptitle"><span>Agent Brain</span><span id="valLbl">V(s) = 0.00</span></div>
      <div id="topActs"></div>
    </div>
    <div class="panel">
      <div class="ptitle"><span>Action Log</span><span id="stepLbl"></span></div>
      <div class="log" id="log"></div>
    </div>
  </div>
</div>
<script>
let timer = null, playing = false, busy = false, initDone = false, NAMES = null;

async function api(path, body) {
  const res = await fetch(path, body ? { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body) } : {});
  return await res.json();
}

function fmt(n){ return Number(n||0).toLocaleString(); }

function render(d) {
  NAMES = d.names;
  if (!initDone) {
    const ck = document.getElementById('ckpt');
    ck.innerHTML = d.ckpts.map(c => `<option ${c===d.ckpt?'selected':''}>${c}</option>`).join('');
    const pl = document.getElementById('player');
    pl.innerHTML = Object.entries(NAMES.players).map(([k,v]) => `<option value="${k}" ${Number(k)===d.player_id?'selected':''}>${k}: ${v}</option>`).join('');
    fillLevels(d.player_id, d.level_id);
    document.getElementById('seed').value = d.seed;
    document.getElementById('endless').checked = d.endless;
    document.getElementById('det').checked = d.deterministic;
    initDone = true;
  }
  const s = d.state;
  const phase = d.done ? 'ENDED' : (s.blind_state === 1 ? 'PLAYING' : 'SHOP');
  document.getElementById('phaseLbl').textContent = `${NAMES.players[s.player_id]} · Stage ${s.level_id} · ${phase}${s.blue_notes?' · BlueNotes(-1 Disc)':''}${s.eternal_rate>0?` · Eternal ${Math.round(s.eternal_rate*100)}%`:''}`;
  document.getElementById('metaLbl').textContent = `Seed ${s.seed} · MaxHand ${fmt(s.max_hand_score)} · Model ${d.ckpt}`;

  const db = document.getElementById('doneBanner');
  if (d.done && d.last_info) {
    stopAuto();
    const ok = d.last_info.cleared_stage;
    db.innerHTML = `<div class="banner ${ok?'win':''}">${ok?'STAGE CLEARED / RUN COMPLETE':'BUSTED'} — Final Round: R${d.last_info.final_round} · Max Hand: ${fmt(d.last_info.max_hand)} · Tarots: ${d.last_info.cons_used} · Planets: ${d.last_info.planets_bought} · Rerolls: ${d.last_info.rerolls}</div>`;
  } else db.innerHTML = '';

  const pct = s.target_score > 0 ? Math.min(100, (s.total_score / s.target_score) * 100) : 0;
  document.getElementById('prog').style.width = `${pct.toFixed(1)}%`;
  document.getElementById('stats').innerHTML = [
    ['Round', `${s.current_round} / ${s.last_round}${s.current_round>s.last_round?' (ENDLESS)':''}`],
    ['Score / Target', `${fmt(s.total_score)} / ${fmt(s.target_score)}`],
    ['Money', `$${s.current_money}${s.player_id===4?' (0 int)':''}`],
    ['Hands / Discards', `${s.hands_remaining} / ${s.discards_remaining}`],
    ['Reroll Cost', `$${s.refresh_cost} (${s.shop_refresh_count}x)`],
    ['Deck', `${s.deck_len} / ${s.total_cards}`],
  ].map(([k,v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');

  document.getElementById('jokerCap').textContent = `${s.jokers.length} / ${s.max_joker_slots}`;
  document.getElementById('jokers').innerHTML = s.jokers.length ? s.jokers.map(j => {
    const ed = NAMES.editions[j.edition] || '';
    const bits = [];
    if (j.chips) bits.push(`+${Math.round(j.chips)}c`);
    if (j.mult) bits.push(`+${Math.round(j.mult)}m`);
    if (j.mult_mul && Math.abs(j.mult_mul-1)>1e-4) bits.push(`×${j.mult_mul.toFixed(2)}`);
    if (j.aux0) bits.push(`aux=${j.aux0}`);
    if (j.joker_type===22 && j.target_suit) bits.push(`suit=${NAMES.suits[j.target_suit]}`);
    return `<div class="joker ${j.is_eternal?'eternal':''}"><div class="name">${NAMES.jokers[j.joker_id]||'J'+j.joker_id}</div>` +
      `<div>${ed?`<span class="badge ed-${ed}">${ed}</span>`:''}${j.is_eternal?'<span class="badge et">ETERNAL</span>':''}<span class="badge">sell $${j.sale_price}</span></div>` +
      `<div style="margin-top:4px;color:#d6c8d0">${bits.join(' ')||'—'}</div></div>`;
  }).join('') : '<span style="color:var(--muted);font-size:12px">None</span>';

  document.getElementById('shopMeta').textContent = `Planets used: ${s.total_planets_used}`;
  document.getElementById('shop').innerHTML = (s.blind_state !== 2) ? '<span style="color:var(--muted);font-size:12px">Shop closed (playing round)</span>' : s.shop_items.length ? s.shop_items.map((o,i) => {
    let nm = '?', extra = '';
    if (o.item_type===1) {
      nm = NAMES.jokers[o.id]||'J'+o.id;
      const ed = NAMES.editions[o.edition]||'';
      extra = `${ed?`<span class="badge ed-${ed}">${ed}</span>`:''}${o.is_eternal?'<span class="badge et">ETERNAL</span>':''}`;
    } else if (o.item_type===2) nm = NAMES.planets[o.id]||'P'+o.id;
    else if (o.item_type===3) nm = NAMES.tarots[o.id]||'T'+o.id;
    return `<div class="offer"><span class="price">$${o.price}</span><b>[${i}] ${nm}</b><div>${extra}</div></div>`;
  }).join('') : '<span style="color:var(--muted);font-size:12px">Empty</span>';

  document.getElementById('handMeta').textContent = `${s.hand.length} / ${s.hand_limit}`;
  document.getElementById('hand').innerHTML = s.hand.map(c => {
    const isRed = (c.suit===2||c.suit===3) && c.buff_type!==8;
    const ed = NAMES.editions[c.edition]||'';
    const bf = NAMES.buffs[c.buff_type]||'';
    return `<div class="pcard ${isRed?'red':''} ${c.selected?'sel':''} ${c.buff_type===8?'stone':''}">` +
      `<div class="rk">${c.buff_type===8?'◆':(NAMES.ranks[c.number]||'?')}</div>` +
      `<div class="su">${c.buff_type===8?'STN':(NAMES.suits[c.suit]||'?')}</div>` +
      `<div class="tags">${[bf,ed].filter(Boolean).join('·')}</div></div>`;
  }).join('') || '<span style="color:var(--muted);font-size:12px">No hand cards (Shop phase)</span>';

  document.getElementById('consMeta').textContent = `${s.consumables.length} / ${s.max_consumable_slots}`;
  document.getElementById('cons').innerHTML = s.consumables.length ? s.consumables.map((c,i) =>
    `<div class="offer"><b>[${i}] ${NAMES.tarots[c.id]||'T'+c.id}</b> <span class="badge">sell $${c.sale}</span></div>`
  ).join('') : '<span style="color:var(--muted);font-size:12px">Empty</span>';

  document.getElementById('hl').innerHTML = s.hand_levels.map(h =>
    `<div><span>${NAMES.hands[h.hand_type]||h.hand_type} Lv${h.level}</span><span style="color:var(--muted)">${h.played}x</span></div>`
  ).join('');

  document.getElementById('valLbl').textContent = `V(s) = ${d.value.toFixed(2)}`;
  document.getElementById('topActs').innerHTML = d.top_actions.map((t,idx) =>
    `<div class="prob"><span style="color:${idx===0?'var(--gold)':'var(--txt)'}">${idx===0?'▸ ':''}${t.label}</span><span>${(t.prob*100).toFixed(1)}%</span></div>` +
    `<div class="pbar"><div style="width:${(t.prob*100).toFixed(1)}%"></div></div>`
  ).join('') || '<span style="color:var(--muted);font-size:12px">Run finished</span>';

  document.getElementById('stepLbl').textContent = `step ${s.ep_steps}`;
  const lg = document.getElementById('log');
  lg.innerHTML = d.log.slice().reverse().map(x => `<div>${x}</div>`).join('');
}

function fillLevels(pid, chosen) {
  const lv = document.getElementById('level');
  const arr = NAMES.levels[pid] || [108];
  lv.innerHTML = arr.map(x => `<option value="${x}" ${x===chosen?'selected':''}>${x}</option>`).join('');
}

function stopAuto() {
  playing = false;
  if (timer) { clearTimeout(timer); timer = null; }
  const b = document.getElementById('playBtn');
  b.textContent = 'Play'; b.classList.remove('active');
}

async function tick() {
  if (!playing || busy) return;
  busy = true;
  const d = await api('/api/step', {});
  render(d);
  busy = false;
  if (playing && !d.done) {
    const ms = Number(document.getElementById('speed').value);
    timer = setTimeout(tick, ms);
  }
}

document.getElementById('playBtn').onclick = () => {
  if (playing) stopAuto();
  else {
    playing = true;
    const b = document.getElementById('playBtn');
    b.textContent = 'Pause'; b.classList.add('active');
    tick();
  }
};
document.getElementById('stepBtn').onclick = async () => { stopAuto(); render(await api('/api/step', {})); };
document.getElementById('randSeed').onclick = () => { document.getElementById('seed').value = Math.floor(Math.random()*9000000)+100000; };
document.getElementById('speed').oninput = (e) => { document.getElementById('spdLbl').textContent = e.target.value + 'ms'; };
document.getElementById('player').onchange = (e) => {
  const pid = Number(e.target.value);
  const def = pid === 1 ? 108 : pid * 100 + 3;
  fillLevels(pid, def);
};
document.getElementById('ckpt').onchange = async (e) => { render(await api('/api/ckpt', { ckpt: e.target.value })); };
document.getElementById('det').onchange = async (e) => { render(await api('/api/mode', { deterministic: e.target.checked })); };
document.getElementById('newRun').onclick = async () => {
  stopAuto();
  const body = {
    player_id: Number(document.getElementById('player').value),
    level_id: Number(document.getElementById('level').value),
    seed: Number(document.getElementById('seed').value),
    endless: document.getElementById('endless').checked,
    deterministic: document.getElementById('det').checked,
  };
  render(await api('/api/new', body));
};

(async () => { render(await api('/api/state')); })();
</script>
</body>
</html>
"""


def make_handler(watcher: Watcher):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj, code=200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                data = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/api/state":
                with watcher.lock:
                    self._send_json(watcher.snapshot())
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            with watcher.lock:
                if path == "/api/step":
                    self._send_json(watcher.step_once())
                elif path == "/api/new":
                    watcher.deterministic = bool(body.get("deterministic", watcher.deterministic))
                    watcher.new_run(
                        body.get("player_id", watcher.player_id),
                        body.get("level_id", watcher.level_id),
                        body.get("seed", random.randint(100000, 9999999)),
                        body.get("endless", watcher.endless),
                    )
                    self._send_json(watcher.snapshot())
                elif path == "/api/ckpt":
                    watcher.load_ckpt(body.get("ckpt", watcher.ckpt_name))
                    self._send_json(watcher.snapshot())
                elif path == "/api/mode":
                    watcher.deterministic = bool(body.get("deterministic", True))
                    self._send_json(watcher.snapshot())
                else:
                    self.send_response(404)
                    self.end_headers()
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="s2_best.pt")
    ap.add_argument("--port", type=int, default=4175)
    args = ap.parse_args()
    w = Watcher(args.ckpt)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(w))
    print(f"Silver Palace RL Watcher running at http://127.0.0.1:{args.port} (model={w.ckpt_name}, device={w.device})")
    print("Press Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()