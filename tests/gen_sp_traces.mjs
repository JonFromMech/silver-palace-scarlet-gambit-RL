import fs from 'node:fs';
import { getDefaultConfig } from '../../SilverPalaceRemake/src/engine/data.mjs';
import { LCGRandom } from '../../SilverPalaceRemake/src/engine/rng.mjs';
import { GameController, BlindStatus, RunStatus } from '../../SilverPalaceRemake/src/engine/game_controller.mjs';
import { EBalatroShopItemType } from '../../SilverPalaceRemake/data/enums.mjs';

const cfg = getDefaultConfig();
const outPath = process.argv[2] || 'sp_traces.json';
const NUM_GAMES = Number(process.argv[3] || 300);

const LEVELS_BY_PLAYER = {
  1: [102, 103, 104, 105, 106, 107, 108],
  2: [201, 202, 203],
  3: [301, 302, 303],
  4: [401, 402, 403],
  5: [501, 502, 503],
  6: [601, 602, 603],
};

function makePicker(seed) {
  let s = (BigInt(seed) * 1664525n + 1013904223n) & 0xffffffffn;
  return (n) => {
    s = (s * 1664525n + 1013904223n) & 0xffffffffn;
    return Number(s % BigInt(n));
  };
}

function pickDistinct(pick, len, k) {
  const pool = Array.from({ length: len }, (_, i) => i);
  const out = [];
  for (let i = 0; i < k && pool.length > 0; i++) {
    const idx = pick(pool.length);
    out.push(pool.splice(idx, 1)[0]);
  }
  return out;
}

const traces = [];
for (let g = 0; g < NUM_GAMES; g++) {
  const seed = 10000 + g * 97;
  const pick = makePicker(seed + 777);
  const playerID = (g % 6) + 1;
  const pool = LEVELS_BY_PLAYER[playerID];
  const levelID = pool[pick(pool.length)];

  const ctrl = new GameController(new LCGRandom(seed), cfg, playerID, levelID, 1);
  ctrl.StartRun(false);

  const ops = [];
  const expected = [];

  for (let step = 0; step < 180; step++) {
    const gm = ctrl.GameManager;
    if (ctrl.GameState === RunStatus.WIN || ctrl.GameState === RunStatus.LOSE) break;
    if (ctrl.GameState === RunStatus.HELL_GATEWAY) {
      ctrl.ContinueEndless();
      ops.push({ op: 'continue_endless' });
      expected.push({ op: 'continue_endless', game_state: ctrl.GameState, blind_state: ctrl.BlindState });
      continue;
    }

    if (ctrl.BlindState === BlindStatus.PLAYING) {
      const r = pick(100);
      if (gm.ConsumableSlots.length > 0 && r < 22) {
        const ci = pick(gm.ConsumableSlots.length);
        const item = gm.ConsumableSlots[ci];
        if (item.Type === EBalatroShopItemType.Tarot) {
          const tType = item.Data.TarotType;
          const useCnt = item.Data.Cfg?.UseCount ?? 0;
          let sel = [];
          if (tType === 4) sel = [];
          else if (tType === 3) sel = gm.HandCards.length >= 1 ? pickDistinct(pick, gm.HandCards.length, 1) : [];
          else if (useCnt > 0 && gm.HandCards.length >= 1) {
            const k = 1 + pick(Math.min(useCnt, gm.HandCards.length));
            sel = pickDistinct(pick, gm.HandCards.length, k);
          } else continue;
          const [ok] = ctrl.UseConsumable(ci, sel);
          ops.push({ op: 'use_cons', idx: ci, indices: sel });
          expected.push({ op: 'use_cons', ok, money: gm.CurrentMoney, cons: gm.ConsumableSlots.length, hand_len: gm.HandCards.length, deck_len: gm.DeckCards.length });
          continue;
        }
      }
      if (gm.DiscardsRemaining > 0 && gm.HandCards.length > 0 && r < 52) {
        const k = 1 + pick(Math.min(5, gm.HandCards.length));
        const idxs = pickDistinct(pick, gm.HandCards.length, k);
        const ok = ctrl.DiscardCards(idxs);
        ops.push({ op: 'discard', indices: idxs });
        expected.push({ op: 'discard', ok, money: gm.CurrentMoney, discards: gm.DiscardsRemaining, deck_len: gm.DeckCards.length, hand_len: gm.HandCards.length });
        continue;
      }
      if (gm.HandCards.length > 0 && gm.HandsRemaining > 0) {
        const k = 1 + pick(Math.min(5, gm.HandCards.length));
        const idxs = pickDistinct(pick, gm.HandCards.length, k);
        const res = ctrl.PlayHand(idxs);
        ops.push({ op: 'play', indices: idxs });
        expected.push({
          op: 'play', ok: res.success, score: res.score,
          ht: res.scoreDetails?.handType ?? 0,
          win: res.resultType === 'Win', lose: res.resultType === 'Lose',
          money: gm.CurrentMoney, total: ctrl.TotalScore,
          hands: gm.HandsRemaining, discards: gm.DiscardsRemaining,
          deck_len: gm.DeckCards.length, hand_len: gm.HandCards.length,
        });
        if (res.resultType === 'Win' || res.resultType === 'Lose') {
          const isWin = res.resultType === 'Win';
          const rw = ctrl.EndRoundAndEnterShop(isWin);
          ops.push({ op: 'end_round', is_win: isWin });
          expected.push({
            op: 'end_round', gold_delta: rw.goldDelta, interest: rw.moneyProfit,
            gold_card: rw.goldCardReward ?? 0, pe_bonus: rw.playerEffectBonus,
            money: gm.CurrentMoney, round: gm.CurrentRound, target: gm.TargetScore,
            game_state: ctrl.GameState, refresh_cost: ctrl.ShopManager.RefreshCost,
            shop_len: ctrl.ShopManager.ShopItems.length,
          });
        }
        continue;
      }
      break;
    } else if (ctrl.BlindState === BlindStatus.SHOP) {
      const r = pick(100);
      if (ctrl.ShopManager.ShopItems.length > 0 && r < 45) {
        const si = pick(ctrl.ShopManager.ShopItems.length);
        const ok = ctrl.BuyShopItem(si);
        ops.push({ op: 'buy', idx: si });
        expected.push({ op: 'buy', ok, money: gm.CurrentMoney, jokers: gm.JokerSlots.length, cons: gm.ConsumableSlots.length, shop_len: ctrl.ShopManager.ShopItems.length });
        continue;
      }
      if (gm.ConsumableSlots.length > 0 && r < 55) {
        const ci = pick(gm.ConsumableSlots.length);
        if (gm.ConsumableSlots[ci].Data?.TarotType === 4) {
          const [ok] = ctrl.UseConsumable(ci, []);
          ops.push({ op: 'use_cons', idx: ci, indices: [] });
          expected.push({ op: 'use_cons', ok, money: gm.CurrentMoney, cons: gm.ConsumableSlots.length, hand_len: gm.HandCards.length, deck_len: gm.DeckCards.length });
        } else {
          const [ok] = ctrl.SellConsumable(ci);
          ops.push({ op: 'sell_cons', idx: ci });
          expected.push({ op: 'sell_cons', ok, money: gm.CurrentMoney, cons: gm.ConsumableSlots.length });
        }
        continue;
      }
      if (gm.JokerSlots.length > 0 && r < 62) {
        const ji = pick(gm.JokerSlots.length);
        const [ok] = ctrl.SellJoker(ji);
        ops.push({ op: 'sell_joker', idx: ji });
        expected.push({ op: 'sell_joker', ok, money: gm.CurrentMoney, jokers: gm.JokerSlots.length });
        continue;
      }
      if (gm.CurrentMoney >= ctrl.ShopManager.RefreshCost && r < 76) {
        const ok = ctrl.RefreshShopManual();
        ops.push({ op: 'reroll' });
        expected.push({ op: 'reroll', ok, money: gm.CurrentMoney, refresh_cost: ctrl.ShopManager.RefreshCost, refresh_count: gm.ShopRefreshCount, shop_len: ctrl.ShopManager.ShopItems.length });
        continue;
      }
      ctrl.LeaveShop();
      ops.push({ op: 'leave_shop' });
      expected.push({ op: 'leave_shop', round: gm.CurrentRound, hands: gm.HandsRemaining, discards: gm.DiscardsRemaining, deck_len: gm.DeckCards.length, hand_len: gm.HandCards.length });
    }
  }
  traces.push({ seed, player_id: playerID, level_id: levelID, ops, expected });
}

fs.writeFileSync(outPath, JSON.stringify(traces));
const totalOps = traces.reduce((a, t) => a + t.ops.length, 0);
console.log(`Generated ${traces.length} games (${totalOps} state transitions) -> ${outPath}`);