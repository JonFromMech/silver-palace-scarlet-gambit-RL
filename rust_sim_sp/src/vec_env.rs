use crate::data::GameData;
use crate::engine::GameState;
use crate::types::*;
use rayon::prelude::*;

pub const CARD_FEAT_DIM: usize = 32;
pub const JOKER_FEAT_DIM: usize = 14;
pub const CONS_FEAT_DIM: usize = 6;
pub const SHOP_FEAT_DIM: usize = 14;
pub const GLOB_DIM: usize = 82;
pub const FLOAT_OBS_DIM: usize =
    MAX_HAND_SLOTS * CARD_FEAT_DIM +
    MAX_JOKER_SLOTS * JOKER_FEAT_DIM +
    MAX_CONSUMABLE_SLOTS * CONS_FEAT_DIM +
    MAX_SHOP_SLOTS * SHOP_FEAT_DIM +
    GLOB_DIM; // 655
pub const ID_VOCAB_SIZE: usize = 100; // 0=empty, 1..=72 joker, 73..=81 planet, 82..=99 tarot

#[inline]
pub fn shop_offer_vocab_id(offer: &ShopOffer) -> i64 {
    match offer.item_type {
        ITEM_JOKER => offer.id as i64,
        ITEM_PLANET => 72 + offer.id as i64,
        ITEM_TAROT => 81 + offer.id as i64,
        _ => 0,
    }
}

#[derive(Clone, Debug)]
pub struct EnvInstance {
    pub gs: GameState,
    pub sel_mask: u16,          // bitmask of picked hand indices (max 5)
    pub last_sel: i32,          // -1 or last picked index (monotonic cursor)
    pub ep_best_hand: i64,
    pub ep_steps: i32,
    pub max_rounds: i32,
    pub endless_mode: bool,
    pub bust_penalty: f32,
    pub cons_bonus: f32,
    pub passed_hell: bool,
    pub done_info: StepDoneInfo,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StepDoneInfo {
    pub cleared_stage: bool,
    pub reached_hell: bool,
    pub final_round: i32,
    pub max_hand: i64,
    pub cons_used: i32,
    pub planets_bought: i32,
    pub rerolls: i32,
    pub player_id: u8,
    pub level_id: i32,
}

impl EnvInstance {
    pub fn new(seed: i64, player_id: u8, level_id: i32, endless: bool, max_rounds: i32, bust_penalty: f32, cons_bonus: f32) -> Self {
        let mut gs = GameState::new(seed, player_id, level_id, 1, true);
        gs.start_run(false);
        Self {
            gs, sel_mask: 0, last_sel: -1, ep_best_hand: 0, ep_steps: 0,
            max_rounds, endless_mode: endless, bust_penalty, cons_bonus, passed_hell: false,
            done_info: StepDoneInfo { player_id, level_id, ..Default::default() },
        }
    }

    #[inline] fn sel_count(&self) -> usize { self.sel_mask.count_ones() as usize }
    #[inline] fn clear_sel(&mut self) { self.sel_mask = 0; self.last_sel = -1; }

    fn selected_indices(&self) -> Vec<usize> {
        let mut v = Vec::with_capacity(5);
        for i in 0..self.gs.hand.len().min(MAX_HAND_SLOTS) {
            if (self.sel_mask & (1u16 << i)) != 0 { v.push(i); }
        }
        v
    }

    pub fn write_mask(&self, mask: &mut [u8]) {
        mask.fill(0);
        if self.gs.blind_state == BLIND_PLAYING {
            let n = self.gs.hand.len().min(MAX_HAND_SLOTS);
            let sc = self.sel_count();
            if sc < 5 {
                let start = (self.last_sel + 1).max(0) as usize;
                for i in start..n { mask[ACT_PICK_START + i] = 1; }
            }
            if sc >= 1 && sc <= 5 && self.gs.hands_remaining > 0 { mask[ACT_PLAY] = 1; }
            if sc >= 1 && sc <= 5 && self.gs.discards_remaining > 0 { mask[ACT_DISCARD] = 1; }
            for ci in 0..self.gs.consumables.len().min(MAX_CONSUMABLE_SLOTS) {
                let item = &self.gs.consumables[ci];
                let (min_c, max_c) = GameState::tarot_sel_bounds(item);
                let ok_sel = if min_c == 0 { sc == 0 } else { sc >= min_c && sc <= max_c };
                if ok_sel && item.item_type == ITEM_TAROT { mask[ACT_USE_CONS_START + ci] = 1; }
                mask[ACT_SELL_CONS_START + ci] = 1;
            }
        } else if self.gs.blind_state == BLIND_SHOP {
            for ci in 0..self.gs.consumables.len().min(MAX_CONSUMABLE_SLOTS) {
                let item = &self.gs.consumables[ci];
                if item.item_type == ITEM_TAROT && item.subtype == 4 { mask[ACT_USE_CONS_START + ci] = 1; } // TheHermit
                mask[ACT_SELL_CONS_START + ci] = 1;
            }
            for si in 0..self.gs.shop_items.len().min(MAX_SHOP_SLOTS) {
                if self.gs.can_buy_shop_item(si) { mask[ACT_BUY_START + si] = 1; }
            }
            if self.gs.current_money >= self.gs.refresh_cost { mask[ACT_REROLL] = 1; }
            mask[ACT_NEXT_ROUND] = 1;
        }
        for ji in 0..self.gs.jokers.len().min(MAX_JOKER_SLOTS) {
            if !self.gs.jokers[ji].is_eternal { mask[ACT_SELL_JOKER_START + ji] = 1; }
        }
    }

    /// Writes float obs (FLOAT_OBS_DIM) and IDs ([joker(11), cons(2), shop(4)]). Zero hidden pile leak.
    pub fn write_obs(&self, out: &mut [f32], ids_out: &mut [i64]) {
        out.fill(0.0);
        ids_out.fill(0);
        let gs = &self.gs;
        let data = GameData::global();
        let mut off = 0usize;

        // 1. Hand cards (13 x 32)
        for i in 0..gs.hand.len().min(MAX_HAND_SLOTS) {
            let c = &gs.hand[i];
            let base = off + i * CARD_FEAT_DIM;
            out[base] = 1.0;
            if !c.is_stone() {
                if c.number >= 1 && c.number <= 13 { out[base + c.number as usize] = 1.0; }
                if c.suit >= 1 && c.suit <= 4 && !c.is_wild() { out[base + 13 + c.suit as usize] = 1.0; }
            }
            if c.buff_type >= 1 && c.buff_type <= 8 { out[base + 17 + c.buff_type as usize] = 1.0; }
            if c.edition >= 2 && c.edition <= 5 { out[base + 24 + c.edition as usize] = 1.0; }
            if (self.sel_mask & (1u16 << i)) != 0 { out[base + 30] = 1.0; }
            if c.is_face() { out[base + 31] = 1.0; }
        }
        off += MAX_HAND_SLOTS * CARD_FEAT_DIM;

        // 2. Jokers (11 x 14) + joker_ids (0..11)
        for i in 0..gs.jokers.len().min(MAX_JOKER_SLOTS) {
            let j = &gs.jokers[i];
            ids_out[i] = j.joker_id as i64;
            let base = off + i * JOKER_FEAT_DIM;
            out[base] = 1.0;
            if j.edition >= 1 && j.edition <= 5 { out[base + j.edition as usize] = 1.0; }
            if j.is_eternal { out[base + 6] = 1.0; }
            out[base + 7] = (j.quality as f32) / 4.0;
            out[base + 8] = (j.sale_price as f32) / 10.0;
            out[base + 9] = ((j.chips / 100.0) as f32).clamp(-5.0, 20.0);
            out[base + 10] = ((j.mult / 50.0) as f32).clamp(-5.0, 20.0);
            out[base + 11] = (((j.mult_mul - 1.0) / 5.0) as f32).clamp(-1.0, 20.0);
            out[base + 12] = ((j.aux0 as f32) / 20.0).clamp(0.0, 20.0);
            out[base + 13] = if j.joker_type == 22 { (j.target_suit as f32) / 4.0 } else { (j.last_hand as f32) / 12.0 };
        }
        off += MAX_JOKER_SLOTS * JOKER_FEAT_DIM;

        // 3. Consumables (2 x 6) + cons_ids (11..13)
        let sc = self.sel_count();
        for i in 0..gs.consumables.len().min(MAX_CONSUMABLE_SLOTS) {
            let c = &gs.consumables[i];
            ids_out[11 + i] = if c.item_type == ITEM_TAROT { 81 + c.id as i64 } else { 0 };
            let base = off + i * CONS_FEAT_DIM;
            let (min_c, max_c) = GameState::tarot_sel_bounds(c);
            let usable = if gs.blind_state == BLIND_PLAYING {
                if min_c == 0 { sc == 0 } else { sc >= min_c && sc <= max_c }
            } else {
                gs.blind_state == BLIND_SHOP && c.subtype == 4
            };
            out[base] = 1.0;
            out[base + 1] = (c.sale as f32) / 5.0;
            out[base + 2] = (min_c as f32) / 3.0;
            out[base + 3] = (max_c as f32) / 3.0;
            out[base + 4] = if usable { 1.0 } else { 0.0 };
            out[base + 5] = if c.subtype == 4 { 1.0 } else { 0.0 };
        }
        off += MAX_CONSUMABLE_SLOTS * CONS_FEAT_DIM;

        // 4. Shop offers (4 x 14) + shop_ids (13..17)
        for i in 0..gs.shop_items.len().min(MAX_SHOP_SLOTS) {
            let o = &gs.shop_items[i];
            ids_out[13 + i] = shop_offer_vocab_id(o);
            let base = off + i * SHOP_FEAT_DIM;
            out[base] = 1.0;
            if o.item_type >= 1 && o.item_type <= 3 { out[base + o.item_type as usize] = 1.0; }
            if o.item_type == ITEM_JOKER && o.edition >= 1 && o.edition <= 5 { out[base + 3 + o.edition as usize] = 1.0; }
            if o.is_eternal { out[base + 9] = 1.0; }
            out[base + 10] = (o.price as f32) / 15.0;
            out[base + 11] = if gs.current_money >= o.price { 1.0 } else { 0.0 };
            let slot_ok = match o.item_type {
                ITEM_JOKER => {
                    let nb = if o.edition == ED_NEG { data.gc.negative_slot } else { 0 };
                    (gs.jokers.len() as i32) < (gs.max_joker_slots + nb)
                }
                ITEM_PLANET => true,
                ITEM_TAROT => (gs.consumables.len() as i32) < gs.max_consumable_slots,
                _ => false,
            };
            out[base + 12] = if slot_ok { 1.0 } else { 0.0 };
            out[base + 13] = (o.quality as f32) / 4.0;
        }
        off += MAX_SHOP_SLOTS * SHOP_FEAT_DIM;

        // 5. Global (82)
        let g = &mut out[off..off + GLOB_DIM];
        g[0] = if gs.blind_state == BLIND_PLAYING { 1.0 } else { 0.0 };
        g[1] = if gs.blind_state == BLIND_SHOP { 1.0 } else { 0.0 };
        g[2] = (gs.current_round as f32) / 24.0;
        g[3] = ((gs.last_round - gs.current_round).max(0) as f32) / 24.0;
        g[4] = if gs.current_round > gs.last_round && gs.last_round > 0 { 1.0 } else { 0.0 };
        g[5] = ((gs.total_score.max(0) as f64).ln_1p() / 15.0) as f32;
        g[6] = ((gs.target_score.max(0) as f64).ln_1p() / 15.0) as f32;
        g[7] = if gs.target_score > 0 { (gs.total_score as f32 / gs.target_score as f32).min(2.0) } else { 0.0 };
        g[8] = ((gs.max_hand_score.max(0) as f64).ln_1p() / 25.0) as f32;
        g[9] = (gs.hands_remaining as f32) / 6.0;
        g[10] = (gs.discards_remaining as f32) / 6.0;
        g[11] = (gs.hand_limit as f32) / 13.0;
        g[12] = ((gs.current_money as f32) / 50.0).clamp(-1.0, 10.0);
        g[13] = if gs.player_id == 4 { 0.0 } else { 1.0 }; // interest cap active (0 for Bentham)
        g[14] = (gs.refresh_cost as f32) / 15.0;
        g[15] = (gs.shop_refresh_count as f32) / 10.0;
        g[16] = (gs.jokers.len() as f32) / 11.0;
        g[17] = (gs.max_joker_slots as f32) / 11.0;
        g[18] = (gs.consumables.len() as f32) / 2.0;
        g[19] = (gs.total_planets_used() as f32) / 20.0;
        g[20] = (sc as f32) / 5.0;
        g[21] = (gs.deck.len() as f32) / 52.0;
        g[22] = ((gs.deck.len() + gs.hand.len() + gs.played_cards.len() + gs.discard_pile.len()) as f32) / 52.0;
        if gs.player_id >= 1 && gs.player_id <= 6 { g[22 + gs.player_id as usize] = 1.0; }
        g[29] = (gs.last_round as f32) / 24.0;
        g[30] = (gs.hell_start as f32) / 24.0;
        g[31] = if gs.blue_notes { 1.0 } else { 0.0 };
        g[32] = gs.eternal_rate;
        g[33] = ((gs.next_target_preview().max(0) as f64).ln_1p() / 15.0) as f32;
        let active_hands = [4usize,5,6,7,8,9,10,11,12];
        for (i, &ht) in active_hands.iter().enumerate() {
            g[34 + i] = ((gs.hand_levels[ht] - 1) as f32) / 10.0;
            g[43 + i] = (gs.played_hand_counts[ht].min(50) as f32) / 20.0;
        }
        // Unordered remaining deck composition (zero draw-order leak!)
        for c in &gs.deck {
            if !c.is_stone() {
                if c.number >= 1 && c.number <= 13 { g[51 + c.number as usize] += 0.125; }
                if c.suit >= 1 && c.suit <= 4 { g[64 + c.suit as usize] += 1.0 / 26.0; }
            }
            if c.buff_type >= 1 && c.buff_type <= 8 { g[68 + c.buff_type as usize] += 0.1; }
            if c.edition >= 2 && c.edition <= 5 { g[75 + c.edition as usize] += 0.2; }
        }
        g[81] = (self.last_sel + 1) as f32 / (MAX_HAND_SLOTS as f32);
    }

    pub fn step(&mut self, action: usize) -> (f32, bool) {
        self.ep_steps += 1;
        let mut reward = 0.0_f32;
        let mut done = false;

        if action < ACT_PLAY {
            let idx = action;
            if idx < self.gs.hand.len() && self.sel_count() < 5 && (idx as i32) > self.last_sel {
                self.sel_mask |= 1u16 << idx;
                self.last_sel = idx as i32;
            }
        } else if action == ACT_PLAY {
            let sel = self.selected_indices();
            self.clear_sel();
            if !sel.is_empty() {
                let res = self.gs.play_hand(&sel);
                if res.ok {
                    if self.endless_mode && res.score > self.ep_best_hand {
                        let prev = (self.ep_best_hand.max(1) as f64).log10();
                        let cur = (res.score.max(1) as f64).log10();
                        reward += (2.0 * (cur - prev)) as f32;
                        self.ep_best_hand = res.score;
                    }
                    if res.is_win {
                        let prev_r = self.gs.current_round;
                        self.gs.end_round_and_enter_shop(true);
                        reward += if self.endless_mode { 0.8 } else { 1.0 };
                        if self.gs.game_state == RUN_HELL_GATEWAY {
                            self.passed_hell = true;
                            self.done_info.reached_hell = true;
                            if self.endless_mode && self.gs.current_round <= self.max_rounds {
                                self.gs.continue_endless();
                                reward += 2.0;
                            } else {
                                self.done_info.cleared_stage = true;
                                reward += 4.0;
                                done = true;
                            }
                        } else if self.gs.game_state == RUN_WIN {
                            self.done_info.cleared_stage = true;
                            reward += 4.0;
                            done = true;
                        } else if self.endless_mode && prev_r >= self.max_rounds {
                            self.done_info.cleared_stage = true;
                            done = true;
                        }
                    } else if res.is_lose {
                        self.gs.end_round_and_enter_shop(false);
                        let won_hell = self.gs.game_state == RUN_WIN || self.passed_hell;
                        if won_hell {
                            self.done_info.cleared_stage = true;
                            if !self.endless_mode { reward += 2.0; }
                        } else {
                            reward -= self.bust_penalty;
                        }
                        done = true;
                    }
                }
            }
        } else if action == ACT_DISCARD {
            let sel = self.selected_indices();
            self.clear_sel();
            if !sel.is_empty() { self.gs.discard_cards(&sel); }
        } else if action >= ACT_USE_CONS_START && action < ACT_SELL_CONS_START {
            let ci = action - ACT_USE_CONS_START;
            let sel = self.selected_indices();
            self.clear_sel();
            if self.gs.use_consumable(ci, &sel) {
                self.done_info.cons_used += 1;
                reward += self.cons_bonus;
            }
        } else if action >= ACT_SELL_CONS_START && action < ACT_BUY_START {
            self.gs.sell_consumable(action - ACT_SELL_CONS_START);
        } else if action >= ACT_BUY_START && action < ACT_REROLL {
            let si = action - ACT_BUY_START;
            let is_planet = self.gs.shop_items.get(si).map(|o| o.item_type == ITEM_PLANET).unwrap_or(false);
            if self.gs.buy_shop_item(si) && is_planet {
                self.done_info.planets_bought += 1;
                reward += self.cons_bonus * 0.5;
            }
        } else if action == ACT_REROLL {
            if self.gs.reroll_shop() { self.done_info.rerolls += 1; }
        } else if action == ACT_NEXT_ROUND {
            self.clear_sel();
            self.gs.leave_shop();
        } else if action >= ACT_SELL_JOKER_START && action < ACTION_DIM {
            self.gs.sell_joker(action - ACT_SELL_JOKER_START);
        }

        if self.ep_steps >= 4000 { done = true; }
        if done {
            self.done_info.final_round = self.gs.current_round;
            self.done_info.max_hand = self.gs.max_hand_score;
        }
        (reward, done)
    }
}

pub struct SilverPalaceVecEnv {
    pub envs: Vec<EnvInstance>,
    pub endless_mode: bool,
    pub max_rounds: i32,
    pub bust_penalty: f32,
    pub cons_bonus: f32,
    pub rng_state: u64,
    pub player_weights: Vec<f32>,
    pub stage_pool: Vec<i32>, // level IDs per character or fixed list
    pub use_char_stages: bool,
    pub hard_seeds: Vec<(i64, u8, i32)>,
    pub hard_prob: f32,
}

impl SilverPalaceVecEnv {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_envs: usize,
        base_seed: u64,
        endless_mode: bool,
        max_rounds: i32,
        bust_penalty: f32,
        cons_bonus: f32,
        player_weights: Vec<f32>,
        stage_pool: Vec<i32>,
        use_char_stages: bool,
    ) -> Self {
        let mut s = Self {
            envs: Vec::with_capacity(num_envs),
            endless_mode,
            max_rounds,
            bust_penalty,
            cons_bonus,
            rng_state: base_seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            player_weights: if player_weights.len() == 6 { player_weights } else { vec![1.0; 6] },
            stage_pool: if stage_pool.is_empty() { vec![106, 107, 108] } else { stage_pool },
            use_char_stages,
            hard_seeds: Vec::new(),
            hard_prob: 0.0,
        };
        for i in 0..num_envs {
            let (pid, lid) = s.sample_cfg();
            let seed = s.next_seed();
            s.envs.push(EnvInstance::new(seed, pid, lid, endless_mode, max_rounds, bust_penalty, cons_bonus));
            let _ = i;
        }
        s
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.rng_state = x;
        x
    }

    #[inline]
    fn next_seed(&mut self) -> i64 {
        ((self.next_u64() % 2_000_000_000) + 1) as i64
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn sample_cfg(&mut self) -> (u8, i32) {
        if !self.hard_seeds.is_empty() && self.next_f32() < self.hard_prob {
            let idx = (self.next_u64() as usize) % self.hard_seeds.len();
            let (_, pid, lid) = self.hard_seeds[idx];
            return (pid, lid);
        }
        let sum: f32 = self.player_weights.iter().sum();
        let mut r = self.next_f32() * sum.max(1e-6);
        let mut pid = 1u8;
        for (i, &w) in self.player_weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 { pid = (i + 1) as u8; break; }
        }
        let lid = if self.use_char_stages {
            if pid == 1 {
                let choices = [104, 105, 106, 107, 108];
                choices[(self.next_u64() as usize) % choices.len()]
            } else {
                let off = 1 + ((self.next_u64() as usize) % 3); // X01, X02, X03
                (pid as i32) * 100 + off as i32
            }
        } else {
            let idx = (self.next_u64() as usize) % self.stage_pool.len(); self.stage_pool[idx]
        };
        (pid, lid)
    }

    pub fn write_all_obs_mask(&self, obs: &mut [f32], ids: &mut [i64], masks: &mut [u8]) {
        obs.par_chunks_mut(FLOAT_OBS_DIM)
            .zip(ids.par_chunks_mut(17))
            .zip(masks.par_chunks_mut(ACTION_DIM))
            .zip(self.envs.par_iter())
            .for_each(|(((o, id), m), env)| {
                env.write_obs(o, id);
                env.write_mask(m);
            });
    }

    pub fn step_all(
        &mut self,
        actions: &[i64],
        obs: &mut [f32],
        ids: &mut [i64],
        masks: &mut [u8],
        rewards: &mut [f32],
        dones: &mut [u8],
    ) -> Vec<StepDoneInfo> {
        let mut resets = Vec::with_capacity(self.envs.len());
        for _i in 0..self.envs.len() {
            let (pid, lid, seed) = if !self.hard_seeds.is_empty() && self.next_f32() < self.hard_prob {
                let idx = (self.next_u64() as usize) % self.hard_seeds.len();
                let (hs, hp, hl) = self.hard_seeds[idx];
                (hp, hl, hs)
            } else {
                let (p, l) = self.sample_cfg();
                (p, l, self.next_seed())
            };
            resets.push((pid, lid, seed));
        }

        let endless = self.endless_mode;
        let max_r = self.max_rounds;
        let bust = self.bust_penalty;
        let cb = self.cons_bonus;

        let infos: Vec<Option<StepDoneInfo>> = self
            .envs
            .par_iter_mut()
            .zip(actions.par_iter())
            .zip(rewards.par_iter_mut())
            .zip(dones.par_iter_mut())
            .zip(obs.par_chunks_mut(FLOAT_OBS_DIM))
            .zip(ids.par_chunks_mut(17))
            .zip(masks.par_chunks_mut(ACTION_DIM))
            .zip(resets.par_iter())
            .map(|(((((((env, &act), r), d), o), id), m), &(pid, lid, seed))| {
                let (rew, done) = env.step(act.max(0) as usize);
                *r = rew;
                *d = if done { 1 } else { 0 };
                let out_info = if done {
                    let info = env.done_info;
                    *env = EnvInstance::new(seed, pid, lid, endless, max_r, bust, cb);
                    Some(info)
                } else {
                    None
                };
                env.write_obs(o, id);
                env.write_mask(m);
                out_info
            })
            .collect();

        infos.into_iter().flatten().collect()
    }
}