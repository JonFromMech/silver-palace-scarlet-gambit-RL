mod data;
mod engine;
mod rng;
mod scoring;
mod types;
mod vec_env;

use engine::GameState;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::{json, Value};
use types::*;
use vec_env::{EnvInstance, SilverPalaceVecEnv, CONS_FEAT_DIM, FLOAT_OBS_DIM, GLOB_DIM, ID_VOCAB_SIZE, JOKER_FEAT_DIM, SHOP_FEAT_DIM, CARD_FEAT_DIM};

#[pyfunction]
fn sp_obs_spec(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("float_obs_dim", FLOAT_OBS_DIM)?;
    d.set_item("action_dim", ACTION_DIM)?;
    d.set_item("glob_dim", GLOB_DIM)?;
    d.set_item("max_hand", MAX_HAND_SLOTS)?;
    d.set_item("max_jokers", MAX_JOKER_SLOTS)?;
    d.set_item("max_cons", MAX_CONSUMABLE_SLOTS)?;
    d.set_item("max_shop", MAX_SHOP_SLOTS)?;
    d.set_item("card_dim", CARD_FEAT_DIM)?;
    d.set_item("joker_dim", JOKER_FEAT_DIM)?;
    d.set_item("cons_dim", CONS_FEAT_DIM)?;
    d.set_item("shop_dim", SHOP_FEAT_DIM)?;
    d.set_item("id_vocab_size", ID_VOCAB_SIZE)?;
    Ok(d.into())
}

#[pyfunction]
fn sp_replay_trace(seed: i64, player_id: u8, level_id: i32, actions_json: &str) -> PyResult<String> {
    let ops: Vec<Value> = serde_json::from_str(actions_json).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let mut gs = GameState::new(seed, player_id, level_id, 1, false); // auto_sort=false for bit-exact JS parity
    gs.start_run(false);
    let mut out = Vec::with_capacity(ops.len());

    for op in ops {
        let kind = op["op"].as_str().unwrap_or("");
        match kind {
            "play" => {
                let idxs: Vec<usize> = op["indices"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                let res = gs.play_hand(&idxs);
                out.push(json!({"op":"play","ok":res.ok,"score":res.score,"ht":res.hand_type,"win":res.is_win,"lose":res.is_lose,"money":gs.current_money,"total":gs.total_score,"hands":gs.hands_remaining,"discards":gs.discards_remaining,"deck_len":gs.deck.len(),"hand_len":gs.hand.len()}));
            }
            "discard" => {
                let idxs: Vec<usize> = op["indices"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                let ok = gs.discard_cards(&idxs);
                out.push(json!({"op":"discard","ok":ok,"money":gs.current_money,"discards":gs.discards_remaining,"deck_len":gs.deck.len(),"hand_len":gs.hand.len()}));
            }
            "end_round" => {
                let is_win = op["is_win"].as_bool().unwrap_or(false);
                let rw = gs.end_round_and_enter_shop(is_win);
                out.push(json!({"op":"end_round","gold_delta":rw.gold_delta,"interest":rw.money_profit,"gold_card":rw.gold_card_reward,"pe_bonus":rw.player_effect_bonus,"money":gs.current_money,"round":gs.current_round,"target":gs.target_score,"game_state":gs.game_state,"refresh_cost":gs.refresh_cost,"shop_len":gs.shop_items.len()}));
            }
            "buy" => {
                let idx = op["idx"].as_u64().unwrap() as usize;
                let ok = gs.buy_shop_item(idx);
                out.push(json!({"op":"buy","ok":ok,"money":gs.current_money,"jokers":gs.jokers.len(),"cons":gs.consumables.len(),"shop_len":gs.shop_items.len()}));
            }
            "reroll" => {
                let ok = gs.reroll_shop();
                out.push(json!({"op":"reroll","ok":ok,"money":gs.current_money,"refresh_cost":gs.refresh_cost,"refresh_count":gs.shop_refresh_count,"shop_len":gs.shop_items.len()}));
            }
            "use_cons" => {
                let idx = op["idx"].as_u64().unwrap() as usize;
                let sel: Vec<usize> = op["indices"].as_array().map(|a| a.iter().map(|v| v.as_u64().unwrap() as usize).collect()).unwrap_or_default();
                let ok = gs.use_consumable(idx, &sel);
                out.push(json!({"op":"use_cons","ok":ok,"money":gs.current_money,"cons":gs.consumables.len(),"hand_len":gs.hand.len(),"deck_len":gs.deck.len()}));
            }
            "sell_joker" => {
                let idx = op["idx"].as_u64().unwrap() as usize;
                let ok = gs.sell_joker(idx);
                out.push(json!({"op":"sell_joker","ok":ok,"money":gs.current_money,"jokers":gs.jokers.len()}));
            }
            "sell_cons" => {
                let idx = op["idx"].as_u64().unwrap() as usize;
                let ok = gs.sell_consumable(idx);
                out.push(json!({"op":"sell_cons","ok":ok,"money":gs.current_money,"cons":gs.consumables.len()}));
            }
            "leave_shop" => {
                gs.leave_shop();
                out.push(json!({"op":"leave_shop","round":gs.current_round,"hands":gs.hands_remaining,"discards":gs.discards_remaining,"deck_len":gs.deck.len(),"hand_len":gs.hand.len()}));
            }
            "continue_endless" => {
                gs.continue_endless();
                out.push(json!({"op":"continue_endless","game_state":gs.game_state,"blind_state":gs.blind_state}));
            }
            _ => {}
        }
    }
    Ok(serde_json::to_string(&out).unwrap())
}

#[pyclass]
struct PySilverPalaceVecEnv {
    inner: SilverPalaceVecEnv,
}

#[pymethods]
impl PySilverPalaceVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, base_seed=42, endless_mode=false, max_rounds=24, bust_penalty=4.0, cons_bonus=0.0, player_weights=None, stage_pool=None, use_char_stages=true))]
    fn new(
        num_envs: usize,
        base_seed: u64,
        endless_mode: bool,
        max_rounds: i32,
        bust_penalty: f32,
        cons_bonus: f32,
        player_weights: Option<Vec<f32>>,
        stage_pool: Option<Vec<i32>>,
        use_char_stages: bool,
    ) -> Self {
        Self {
            inner: SilverPalaceVecEnv::new(
                num_envs, base_seed, endless_mode, max_rounds, bust_penalty, cons_bonus,
                player_weights.unwrap_or_default(), stage_pool.unwrap_or_default(), use_char_stages,
            ),
        }
    }

    fn set_cons_bonus(&mut self, bonus: f32) {
        self.inner.cons_bonus = bonus;
        for e in &mut self.inner.envs { e.cons_bonus = bonus; }
    }

    fn set_hard_seeds(&mut self, seeds: Vec<(i64, u8, i32)>, prob: f32) {
        self.inner.hard_seeds = seeds;
        self.inner.hard_prob = prob;
    }

    fn set_player_weights(&mut self, weights: Vec<f32>) {
        if weights.len() == 6 { self.inner.player_weights = weights; }
    }

    fn reset_fixed(&mut self, seeds: Vec<i64>, player_id: u8, level_id: i32) {
        self.inner.envs.clear();
        for s in seeds {
            self.inner.envs.push(EnvInstance::new(
                s, player_id, level_id, self.inner.endless_mode, self.inner.max_rounds, self.inner.bust_penalty, self.inner.cons_bonus,
            ));
        }
    }

    #[pyo3(signature = (env_idx=0))]
    fn get_state_json(&self, env_idx: usize) -> PyResult<String> {
        let env = self.inner.envs.get(env_idx)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("env_idx out of range"))?;
        let gs = &env.gs;
        let hand: Vec<Value> = gs.hand.iter().enumerate().map(|(i, c)| json!({
            "idx": i, "number": c.number, "suit": c.suit,
            "buff_type": c.buff_type, "edition": c.edition,
            "selected": (env.sel_mask & (1u16 << i)) != 0,
        })).collect();
        let jokers: Vec<Value> = gs.jokers.iter().map(|j| json!({
            "joker_id": j.joker_id, "joker_type": j.joker_type, "quality": j.quality,
            "edition": j.edition, "is_eternal": j.is_eternal,
            "price": j.price, "sale_price": j.sale_price,
            "chips": j.chips, "mult": j.mult, "mult_mul": j.mult_mul,
            "aux0": j.aux0, "aux1": j.aux1,
            "target_suit": j.target_suit, "last_hand": j.last_hand,
        })).collect();
        let consumables: Vec<Value> = gs.consumables.iter().map(|c| json!({
            "item_type": c.item_type, "id": c.id, "subtype": c.subtype,
            "quality": c.quality, "price": c.price, "sale": c.sale, "use_count": c.use_count,
        })).collect();
        let shop_items: Vec<Value> = gs.shop_items.iter().map(|o| json!({
            "item_type": o.item_type, "id": o.id, "subtype": o.subtype,
            "quality": o.quality, "edition": o.edition, "is_eternal": o.is_eternal,
            "price": o.price, "target_hand_type": o.target_hand_type,
        })).collect();
        let active_hands = [4usize,5,6,7,8,9,10,11,12];
        let hand_levels: Vec<Value> = active_hands.iter().map(|&ht| json!({
            "hand_type": ht, "level": gs.hand_levels[ht], "played": gs.played_hand_counts[ht],
        })).collect();
        let v = json!({
            "seed": gs.base_seed, "player_id": gs.player_id, "level_id": gs.level_id,
            "field_id": gs.field_id, "hell_start": gs.hell_start, "last_round": gs.last_round,
            "blue_notes": gs.blue_notes, "eternal_rate": gs.eternal_rate,
            "game_state": gs.game_state, "blind_state": gs.blind_state,
            "current_round": gs.current_round, "target_score": gs.target_score,
            "total_score": gs.total_score, "max_hand_score": gs.max_hand_score,
            "current_money": gs.current_money, "hands_remaining": gs.hands_remaining,
            "discards_remaining": gs.discards_remaining, "hand_limit": gs.hand_limit,
            "max_joker_slots": gs.max_joker_slots, "max_consumable_slots": gs.max_consumable_slots,
            "refresh_cost": gs.refresh_cost, "refresh_times": gs.refresh_times,
            "shop_refresh_count": gs.shop_refresh_count,
            "deck_len": gs.deck.len(),
            "total_cards": gs.deck.len() + gs.hand.len() + gs.played_cards.len() + gs.discard_pile.len(),
            "destruct_len": gs.destruct_cards.len(),
            "total_planets_used": gs.total_planets_used(),
            "ep_steps": env.ep_steps, "passed_hell": env.passed_hell,
            "hand": hand, "jokers": jokers, "consumables": consumables,
            "shop_items": shop_items, "hand_levels": hand_levels,
        });
        Ok(serde_json::to_string(&v).unwrap())
    }
    fn observe<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<u8>>) {
        let n = self.inner.envs.len();
        let mut obs = vec![0.0f32; n * FLOAT_OBS_DIM];
        let mut ids = vec![0i64; n * 17];
        let mut masks = vec![0u8; n * ACTION_DIM];
        self.inner.write_all_obs_mask(&mut obs, &mut ids, &mut masks);
        (
            obs.into_pyarray(py).reshape([n, FLOAT_OBS_DIM]).unwrap(),
            ids.into_pyarray(py).reshape([n, 17]).unwrap(),
            masks.into_pyarray(py).reshape([n, ACTION_DIM]).unwrap(),
        )
    }

    #[allow(clippy::type_complexity)]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<i64>>,
        Bound<'py, PyArray2<u8>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<u8>>,
        Vec<Py<PyDict>>,
    )> {
        let acts = actions.as_slice()?;
        let n = self.inner.envs.len();
        let mut obs = vec![0.0f32; n * FLOAT_OBS_DIM];
        let mut ids = vec![0i64; n * 17];
        let mut masks = vec![0u8; n * ACTION_DIM];
        let mut rewards = vec![0.0f32; n];
        let mut dones = vec![0u8; n];
        let infos = self.inner.step_all(acts, &mut obs, &mut ids, &mut masks, &mut rewards, &mut dones);
        let mut py_infos = Vec::with_capacity(infos.len());
        for info in infos {
            let d = PyDict::new(py);
            d.set_item("cleared_stage", info.cleared_stage)?;
            d.set_item("reached_hell", info.reached_hell)?;
            d.set_item("final_round", info.final_round)?;
            d.set_item("max_hand", info.max_hand)?;
            d.set_item("cons_used", info.cons_used)?;
            d.set_item("planets_bought", info.planets_bought)?;
            d.set_item("rerolls", info.rerolls)?;
            d.set_item("player_id", info.player_id)?;
            d.set_item("level_id", info.level_id)?;
            py_infos.push(d.into());
        }
        Ok((
            obs.into_pyarray(py).reshape([n, FLOAT_OBS_DIM]).unwrap(),
            ids.into_pyarray(py).reshape([n, 17]).unwrap(),
            masks.into_pyarray(py).reshape([n, ACTION_DIM]).unwrap(),
            rewards.into_pyarray(py),
            dones.into_pyarray(py),
            py_infos,
        ))
    }
}


#[pyfunction]
#[pyo3(signature = (state_json, sel_mask=0, last_sel=-1))]
fn sp_encode_live_state<'py>(
    py: Python<'py>,
    state_json: &str,
    sel_mask: u16,
    last_sel: i32,
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<u8>>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
)> {
    let v: Value = serde_json::from_str(state_json)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let data = data::GameData::global();

    let player_id = v["player_id"].as_u64().unwrap_or(1).clamp(1, 6) as u8;
    let field_id_in = v["field_id"].as_i64().unwrap_or(0) as i32;
    let mut level_id = v["level_id"].as_i64().unwrap_or(0) as i32;
    if level_id == 0 && field_id_in > 0 {
        if let Some(lv) = data.levels.values().find(|lv| lv.field_id == field_id_in && lv.character_id == player_id) {
            level_id = lv.id;
        } else if let Some(lv) = data.levels.values().find(|lv| lv.field_id == field_id_in) {
            level_id = lv.id;
        }
    }
    if level_id == 0 {
        level_id = match player_id { 1 => 108, 2 => 203, 3 => 303, 4 => 403, 5 => 503, 6 => 603, _ => 108 };
    }
    let current_round = v["current_round"].as_i64().unwrap_or(1).max(1) as i32;
    let mut gs = GameState::new(1, player_id, level_id, current_round, true);

    if field_id_in > 0 { gs.field_id = field_id_in; }
    if let Some(lr) = v["last_round"].as_i64() { if lr > 0 { gs.last_round = lr as i32; } }
    if let Some(hs) = v["hell_start"].as_i64() { gs.hell_start = hs as i32; }
    if let Some(bn) = v["blue_notes"].as_bool() { gs.blue_notes = bn; }
    if let Some(er) = v["eternal_rate"].as_f64() { gs.eternal_rate = er as f32; }

    gs.game_state = v["game_state"].as_u64().unwrap_or(1) as u8;
    gs.blind_state = v["blind_state"].as_u64().unwrap_or(1) as u8;
    gs.current_round = current_round;
    gs.target_score = v["target_score"].as_i64().unwrap_or(gs.target_score);
    gs.total_score = v["total_score"].as_i64().unwrap_or(0);
    gs.max_hand_score = v["max_hand_score"].as_i64().unwrap_or(0);
    gs.current_money = v["current_money"].as_i64().unwrap_or(0) as i32;
    gs.hands_remaining = v["hands_remaining"].as_i64().unwrap_or(0) as i32;
    gs.discards_remaining = v["discards_remaining"].as_i64().unwrap_or(0) as i32;
    gs.hand_limit = v["hand_limit"].as_i64().unwrap_or(8) as i32;
    gs.max_joker_slots = v["max_joker_slots"].as_i64().unwrap_or(5) as i32;
    gs.max_consumable_slots = v["max_consumable_slots"].as_i64().unwrap_or(2) as i32;
    gs.shop_refresh_count = v["shop_refresh_count"].as_i64().unwrap_or(0) as i32;
    gs.refresh_cost = v["refresh_cost"].as_i64().unwrap_or((data.gc.shop_refresh_cost + gs.shop_refresh_count) as i64) as i32;

    let mut hand_pairs: Vec<(Card, usize)> = Vec::new();
    if let Some(arr) = v["hand"].as_array() {
        for (idx, c) in arr.iter().enumerate() {
            let mut card = Card::new(
                c["number"].as_u64().unwrap_or(0) as u8,
                c["suit"].as_u64().unwrap_or(0) as u8,
            );
            card.buff_type = c["buff_type"].as_u64().unwrap_or(0) as u8;
            card.buff_value = c["buff_value"].as_i64().unwrap_or(0) as i16;
            card.edition = c["edition"].as_u64().unwrap_or(0) as u8;
            hand_pairs.push((card, idx));
        }
    }
    let weight = |c: &Card| -> u8 {
        if c.number == 0 { 0 } else if c.number == 1 { 14 } else { c.number }
    };
    hand_pairs.sort_by(|(a, ia), (b, ib)| {
        weight(b).cmp(&weight(a))
            .then_with(|| a.suit.cmp(&b.suit))
            .then_with(|| b.buff_type.cmp(&a.buff_type))
            .then_with(|| b.edition.cmp(&a.edition))
            .then_with(|| ia.cmp(ib))
    });
    let card_live_order: Vec<usize> = hand_pairs.iter().map(|(_, idx)| *idx).collect();
    gs.hand = hand_pairs.into_iter().map(|(c, _)| c).collect();

    gs.jokers.clear();
    if let Some(arr) = v["jokers"].as_array() {
        for (idx, jv) in arr.iter().enumerate() {
            let jid = jv["joker_id"].as_u64().unwrap_or(0) as u8;
            let ed = jv["edition"].as_u64().unwrap_or(1) as u8;
            let is_et = jv["is_eternal"].as_bool().unwrap_or(false);
            if let Some(mut j) = scoring::create_joker(data, jid, ed, is_et, &mut gs.rng) {
                j.pending_rec = idx as i32;
                if let Some(sp) = jv["sale_price"].as_i64() { if sp > 0 { j.sale_price = sp as i32; } }
                if let Some(ch) = jv["chips"].as_f64() { if ch != 0.0 { j.chips = ch; } }
                if let Some(mu) = jv["mult"].as_f64() { if mu != 0.0 { j.mult = mu; } }
                if let Some(mm) = jv["mult_mul"].as_f64() { if mm != 0.0 && mm != 1.0 { j.mult_mul = mm; } }
                if let Some(a0) = jv["aux0"].as_i64() { j.aux0 = a0 as i32; }
                if let Some(a1) = jv["aux1"].as_i64() { j.aux1 = a1 as i32; }
                if let Some(ts) = jv["target_suit"].as_u64() { if ts > 0 { j.target_suit = ts as u8; } }
                if let Some(lh) = jv["last_hand"].as_u64() { if lh > 0 { j.last_hand = lh as u8; } }
                gs.jokers.push(j);
            }
        }
    }
    scoring::auto_sort_jokers(data, &mut gs.jokers, gs.shop_refresh_count);
    let joker_live_order: Vec<usize> = gs.jokers.iter().map(|j| j.pending_rec as usize).collect();

    gs.consumables.clear();
    if let Some(arr) = v["consumables"].as_array() {
        for cv in arr {
            let itype = cv["item_type"].as_u64().unwrap_or(ITEM_TAROT as u64) as u8;
            let id = cv["id"].as_u64().unwrap_or(0) as u8;
            let trow = data.tarots.get(id as usize).and_then(|x| x.as_ref());
            let sub = cv["subtype"].as_u64().filter(|&x| x > 0).map(|x| x as u8).unwrap_or_else(|| trow.map(|t| t.tarot_type).unwrap_or(id));
            let quality = cv["quality"].as_u64().filter(|&x| x > 0).map(|x| x as u8).unwrap_or_else(|| trow.map(|t| t.quality).unwrap_or(1));
            let price = cv["price"].as_i64().filter(|&x| x > 0).map(|x| x as i32).unwrap_or_else(|| trow.map(|t| t.buy_price).unwrap_or(3));
            let sale = cv["sale"].as_i64().filter(|&x| x > 0).map(|x| x as i32).unwrap_or_else(|| trow.map(|t| t.sell_price).unwrap_or(1));
            let use_count = cv["use_count"].as_u64().filter(|&x| x > 0).map(|x| x as u8).unwrap_or_else(|| trow.and_then(|t| t.use_count).unwrap_or(1));
            gs.consumables.push(ConsumableSlot { item_type: itype, id, subtype: sub, quality, price, sale, use_count, param: 0 });
        }
    }

    gs.shop_items.clear();
    let mut shop_live_slots: Vec<usize> = Vec::new();
    if let Some(arr) = v["shop_items"].as_array() {
        for (live_slot, sv) in arr.iter().enumerate() {
            if sv["is_sold"].as_bool() == Some(true) { continue; }
            let itype = sv["item_type"].as_u64().unwrap_or(0) as u8;
            let id = sv["id"].as_u64().unwrap_or(0) as u8;
            if itype == 0 || id == 0 { continue; }
            let ed = sv["edition"].as_u64().unwrap_or(1).max(1) as u8;
            let is_et = sv["is_eternal"].as_bool().unwrap_or(false);
            let mut sub = sv["subtype"].as_u64().unwrap_or(0) as u8;
            let mut quality = sv["quality"].as_u64().unwrap_or(0) as u8;
            let mut price = sv["price"].as_i64().unwrap_or(0) as i32;
            let mut tht = sv["target_hand_type"].as_u64().unwrap_or(0) as u8;

            match itype {
                ITEM_JOKER => {
                    if let Some(jr) = data.jokers.get(id as usize).and_then(|x| x.as_ref()) {
                        if sub == 0 { sub = jr.joker_type; }
                        if quality == 0 { quality = jr.quality; }
                        if price <= 0 { price = jr.pick_buy_price(ed); }
                    }
                }
                ITEM_PLANET => {
                    if let Some(pr) = data.planets.get(id as usize).and_then(|x| x.as_ref()) {
                        if sub == 0 { sub = pr.planet_type; }
                        if quality == 0 { quality = pr.quality; }
                        if price <= 0 { price = pr.buy_price; }
                        if tht == 0 { tht = pr.target_hand_type.first().copied().unwrap_or(0); }
                    }
                }
                ITEM_TAROT => {
                    if let Some(tr) = data.tarots.get(id as usize).and_then(|x| x.as_ref()) {
                        if sub == 0 { sub = tr.tarot_type; }
                        if quality == 0 { quality = tr.quality; }
                        if price <= 0 { price = tr.buy_price; }
                    }
                }
                _ => {}
            }
            if quality == 0 { quality = 1; }
            if sub == 0 { sub = id; }
            shop_live_slots.push(live_slot);
            gs.shop_items.push(ShopOffer {
                item_type: itype, id, subtype: sub, quality, edition: ed,
                is_eternal: is_et, price, sale: 0, target_hand_type: tht, use_count: 1, param: 0,
            });
        }
    }

    if let Some(arr) = v["hand_levels"].as_array() {
        for hv in arr {
            let ht = hv["hand_type"].as_u64().unwrap_or(0) as usize;
            if ht < 14 {
                gs.hand_levels[ht] = hv["level"].as_i64().unwrap_or(1) as i32;
                gs.played_hand_counts[ht] = hv["played"].as_i64().unwrap_or(0) as i32;
            }
        }
    }
    if let Some(tp) = v["total_planets_used"].as_i64() {
        gs.used_planet_types = [0; 10];
        gs.used_planet_types[1] = tp as i32;
    } else {
        let approx_planets: i32 = [4usize,5,6,7,8,9,10,11,12].iter().map(|&ht| (gs.hand_levels[ht] - 1).max(0)).sum();
        gs.used_planet_types = [0; 10];
        gs.used_planet_types[1] = approx_planets;
    }

    gs.deck.clear();
    if let Some(arr) = v["deck"].as_array() {
        for dv in arr {
            let mut c = Card::new(
                dv["number"].as_u64().unwrap_or(0) as u8,
                dv["suit"].as_u64().unwrap_or(0) as u8,
            );
            c.buff_type = dv["buff_type"].as_u64().unwrap_or(0) as u8;
            c.edition = dv["edition"].as_u64().unwrap_or(0) as u8;
            gs.deck.push(c);
        }
    }
    if gs.deck.is_empty() {
        if let Some(dl) = v["deck_len"].as_u64() {
            gs.deck.resize(dl as usize, Card::default());
        }
    }
    gs.discard_pile.clear();
    if let Some(tc) = v["total_cards"].as_u64() {
        let known = gs.deck.len() + gs.hand.len();
        if (tc as usize) > known {
            gs.discard_pile.resize((tc as usize) - known, Card::default());
        }
    }

    let env = EnvInstance {
        gs,
        sel_mask,
        last_sel,
        ep_best_hand: 0,
        ep_steps: 0,
        max_rounds: 80,
        endless_mode: true,
        bust_penalty: 4.0,
        cons_bonus: 0.0,
        passed_hell: false,
        done_info: Default::default(),
    };
    let mut obs = vec![0.0f32; FLOAT_OBS_DIM];
    let mut ids = vec![0i64; 17];
    let mut mask = vec![0u8; ACTION_DIM];
    env.write_obs(&mut obs, &mut ids);
    env.write_mask(&mut mask);

    Ok((
        obs.into_pyarray(py),
        ids.into_pyarray(py),
        mask.into_pyarray(py),
        card_live_order,
        joker_live_order,
        shop_live_slots,
    ))
}

#[pymodule]
fn silver_palace_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sp_obs_spec, m)?)?;
    m.add_function(wrap_pyfunction!(sp_replay_trace, m)?)?;
    m.add_function(wrap_pyfunction!(sp_encode_live_state, m)?)?;
    m.add_class::<PySilverPalaceVecEnv>()?;
    Ok(())
}