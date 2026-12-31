use crate::data::GameData;
use crate::rng::{compute_round_shuffle_seed, LCGRandom};
use crate::scoring::{auto_sort_jokers, calculate_score, create_joker, get_mod_rules, is_face_considered, DeckStats};
use crate::types::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlayResult {
    pub ok: bool,
    pub score: i64,
    pub hand_type: u8,
    pub is_win: bool,
    pub is_lose: bool,
    pub lucky_money: i32,
}

#[derive(Clone, Debug)]
pub struct GameState {
    pub base_seed: i64,
    pub rng: LCGRandom,
    pub player_id: u8,
    pub level_id: i32,
    pub field_id: i32,
    pub hell_start: i32,
    pub last_round: i32,
    pub blue_notes: bool,
    pub eternal_rate: f32,
    pub auto_sort_jokers: bool,

    pub game_state: u8,
    pub blind_state: u8,
    pub current_round: i32,
    pub target_score: i64,
    pub total_score: i64,
    pub max_hand_score: i64,
    pub round_bonus: i32,
    pub custom_deck_id: i32,
    pub b_first_play_round: bool,

    pub current_money: i32,
    pub money_at_blind_start: i32,
    pub money_at_blind_play_sell: i32,
    pub hands_remaining: i32,
    pub discards_remaining: i32,
    pub hand_limit: i32,
    pub max_joker_slots: i32,
    pub max_consumable_slots: i32,
    pub sort_mode: u8,

    pub shop_items: Vec<ShopOffer>,
    pub current_shop_id: i32,
    pub refresh_cost: i32,
    pub refresh_times: i32,
    pub shop_refresh_count: i32,

    pub formal_deck: Vec<Card>,
    pub deck: Vec<Card>,
    pub hand: Vec<Card>,
    pub played_cards: Vec<Card>,
    pub discard_pile: Vec<Card>,
    pub destruct_cards: Vec<Card>,

    pub jokers: Vec<JokerInstance>,
    pub consumables: Vec<ConsumableSlot>,
    pub hand_levels: [i32; 14],
    pub played_hand_counts: [i32; 14],
    pub used_planet_types: [i32; 10],
    pub total_cards_played: i32,
    pub total_cards_discarded: i32,

    pub pending_gold_card_reward: i32,
    pub calc_blind_ignore_money: i32,
    pub reward_ctx: Option<BlindRewardCtx>,
    pub last_score_achieved: i64,
    pub last_reward_gold: i32,
}

impl GameState {
    pub fn new(base_seed: i64, player_id: u8, level_id: i32, round_index: i32, auto_sort_jokers: bool) -> Self {
        let data = GameData::global();
        let gc = &data.gc;
        let (field_id, hell_start, blue_notes) = if let Some(lv) = data.levels.get(&level_id) {
            (lv.field_id, lv.hell_start_round_index, lv.effect_id.contains(&4))
        } else {
            (level_id, 0, false)
        };
        let last_round = data.field_last_round.get(&field_id).copied().unwrap_or(0);
        let (target_score, round_bonus, init_shop_id) = data
            .fields
            .get(&field_id)
            .and_then(|m| m.get(&round_index))
            .map(|r| (r.goal_point, r.reward_id, r.shop_id))
            .unwrap_or((100, 0, 100));

        let eternal_rate = match init_shop_id {
            106 => 0.1,
            107 => 0.2,
            108 => 0.3,
            _ => 0.0,
        };

        let mut hand_levels = [1i32; 14];
        for t in 0..14 { hand_levels[t] = 1; }

        let mut st = Self {
            base_seed,
            rng: LCGRandom::new(base_seed),
            player_id,
            level_id,
            field_id,
            hell_start,
            last_round,
            blue_notes,
            eternal_rate,
            auto_sort_jokers,
            game_state: RUN_PLAYING,
            blind_state: BLIND_READY,
            current_round: round_index.max(1),
            target_score,
            total_score: 0,
            max_hand_score: 0,
            round_bonus,
            custom_deck_id: 0,
            b_first_play_round: false,
            current_money: gc.initial_money,
            money_at_blind_start: gc.initial_money,
            money_at_blind_play_sell: 0,
            hands_remaining: gc.initial_hands,
            discards_remaining: gc.initial_discards,
            hand_limit: gc.hand_limit,
            max_joker_slots: gc.max_joker_slots,
            max_consumable_slots: gc.max_consumable_slots,
            sort_mode: SORT_NUMBER_PRIORITY,
            shop_items: Vec::with_capacity(MAX_SHOP_SLOTS),
            current_shop_id: init_shop_id,
            refresh_cost: gc.shop_refresh_cost,
            refresh_times: 0,
            shop_refresh_count: 0,
            formal_deck: Vec::with_capacity(64),
            deck: Vec::with_capacity(64),
            hand: Vec::with_capacity(MAX_HAND_SLOTS),
            played_cards: Vec::with_capacity(32),
            discard_pile: Vec::with_capacity(32),
            destruct_cards: Vec::with_capacity(16),
            jokers: Vec::with_capacity(MAX_JOKER_SLOTS),
            consumables: Vec::with_capacity(MAX_CONSUMABLE_SLOTS),
            hand_levels,
            played_hand_counts: [0; 14],
            used_planet_types: [0; 10],
            total_cards_played: 0,
            total_cards_discarded: 0,
            pending_gold_card_reward: 0,
            calc_blind_ignore_money: 0,
            reward_ctx: None,
            last_score_achieved: 0,
            last_reward_gold: 0,
        };
        st.recalc_hand_limit();
        st.recalc_max_joker_slots();
        st
    }

    pub fn start_run(&mut self, first_play_round: bool) {
        let data = GameData::global();
        self.b_first_play_round = first_play_round;
        self.init_deck();
        let first_shop = if first_play_round {
            data.fields.get(&self.field_id).and_then(|m| m.get(&self.current_round)).and_then(|r| r.first_shop_id)
        } else { None };
        if let Some(sid) = first_shop {
            self.blind_state = BLIND_SHOP;
            self.reset_for_new_shop();
            self.refresh_shop(sid);
        } else {
            self.leave_shop();
        }
    }

    fn init_deck(&mut self) {
        let data = GameData::global();
        let gc = &data.gc;
        if self.formal_deck.is_empty() {
            match self.player_id {
                3 => { // Lorin: 40 cards (1..=10)
                    for suit in 1..=gc.poker_suit_count {
                        for num in 1..=(gc.poker_number_count - 3) {
                            self.formal_deck.push(Card::new(num, suit));
                        }
                    }
                }
                6 => { // Gratia: 26 Spades + 26 Clubs
                    for suit in [SUIT_SPADES, SUIT_SPADES, SUIT_CLUBS, SUIT_CLUBS] {
                        for num in 1..=gc.poker_number_count {
                            self.formal_deck.push(Card::new(num, suit));
                        }
                    }
                }
                _ => {
                    for suit in 1..=gc.poker_suit_count {
                        for num in 1..=gc.poker_number_count {
                            self.formal_deck.push(Card::new(num, suit));
                        }
                    }
                }
            }
        }
        self.custom_deck_id = 0;
        self.deck.clear();
        if self.b_first_play_round {
            if let Some(dk) = data.fields.get(&self.field_id).and_then(|m| m.get(&self.current_round)).and_then(|r| r.deck_id) {
                if dk > 0 {
                    if let Some(rows) = data.custom_decks.get(&dk) {
                        self.custom_deck_id = dk;
                        for &(n, s) in rows { self.deck.push(Card::new(n, s)); }
                    }
                }
            }
        }
        if self.custom_deck_id == 0 {
            self.deck.extend_from_slice(&self.formal_deck);
        }
        self.shuffle_deck();
    }

    pub fn shuffle_deck(&mut self) {
        if self.custom_deck_id > 0 { return; }
        let seed = compute_round_shuffle_seed(self.base_seed, self.current_round);
        let mut r = LCGRandom::new(seed);
        for i in (2..=self.deck.len()).rev() {
            let j = r.random_int(i as i32) as usize;
            self.deck.swap(i - 1, j - 1);
        }
    }

    #[inline]
    pub fn total_planets_used(&self) -> i32 {
        self.used_planet_types.iter().sum()
    }

    #[inline]
    pub fn player_joker_slot_mod(&self) -> i32 {
        let data = GameData::global();
        let p = data.players[self.player_id as usize].as_ref();
        match self.player_id {
            2 => p.and_then(|x| x.params.first().copied()).unwrap_or(1.0) as i32,
            5 => -(p.and_then(|x| x.params.get(1).copied()).unwrap_or(1.0) as i32),
            _ => 0,
        }
    }

    #[inline]
    pub fn player_hand_limit_mod(&self) -> i32 {
        let data = GameData::global();
        let p = data.players[self.player_id as usize].as_ref();
        match self.player_id {
            5 => p.and_then(|x| x.params.first().copied()).unwrap_or(2.0) as i32,
            _ => 0,
        }
    }

    #[inline]
    pub fn player_hands_mod(&self) -> i32 {
        let data = GameData::global();
        let p = data.players[self.player_id as usize].as_ref();
        match self.player_id {
            2 => -(p.and_then(|x| x.params.get(1).copied()).unwrap_or(1.0) as i32),
            _ => 0,
        }
    }

    pub fn recalc_hand_limit(&mut self) {
        let data = GameData::global();
        let mut delta = self.player_hand_limit_mod();
        for j in &self.jokers {
            let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => continue };
            match j.joker_type {
                21 => delta -= cfg.p(0, 1.0) as i32, // HappyAndy
                48 => delta += cfg.p(0, 1.0) as i32, // Juggler
                83 => delta += cfg.p(0, 2.0) as i32, // LagreHand
                _ => {}
            }
        }
        self.hand_limit = (data.gc.hand_limit + delta).max(1);
    }

    pub fn recalc_max_joker_slots(&mut self) {
        let gc = &GameData::global().gc;
        let neg_cnt = self.jokers.iter().filter(|j| j.edition == ED_NEG).count() as i32;
        self.max_joker_slots = gc.max_joker_slots + self.player_joker_slot_mod() + neg_cnt * gc.negative_slot;
    }

    fn compute_initial_hands(&self) -> i32 {
        let data = GameData::global();
        let mut total = data.gc.initial_hands + self.player_hands_mod();
        for j in &self.jokers {
            if j.joker_type == 83 {
                if let Some(cfg) = data.jokers[j.joker_id as usize].as_ref() { total -= cfg.p(1, 1.0) as i32; }
            }
        }
        total.max(0)
    }

    fn compute_initial_discards(&self) -> i32 {
        let data = GameData::global();
        let mut total = data.gc.initial_discards;
        if self.blue_notes { total -= 1; }
        for j in &self.jokers {
            let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => continue };
            match j.joker_type {
                21 => total += cfg.p(1, 3.0) as i32, // HappyAndy
                49 => total += cfg.p(0, 1.0) as i32, // Drunkard
                _ => {}
            }
        }
        total.max(0)
    }

    pub fn sort_hand_cards(&mut self) {
        let mode = self.sort_mode;
        let weight = |c: &Card| -> u8 {
            if c.number == 0 { 0 } else if c.number == 1 { 14 } else { c.number }
        };
        self.hand.sort_by(|a, b| {
            let tail = || b.buff_type.cmp(&a.buff_type).then_with(|| b.edition.cmp(&a.edition));
            if mode == SORT_NUMBER_PRIORITY {
                weight(b).cmp(&weight(a)).then_with(|| a.suit.cmp(&b.suit)).then_with(tail)
            } else {
                a.suit.cmp(&b.suit).then_with(|| weight(b).cmp(&weight(a))).then_with(tail)
            }
        });
    }

    pub fn draw_cards(&mut self, count: usize) {
        for _ in 0..count {
            if self.deck.is_empty() || self.hand.len() >= self.hand_limit as usize { break; }
            if let Some(c) = self.deck.pop() { self.hand.push(c); }
        }
        self.sort_hand_cards();
    }

    pub fn refill_hand(&mut self) {
        let lim = self.hand_limit.max(0) as usize;
        if self.hand.len() < lim { self.draw_cards(lim - self.hand.len()); }
        else { self.sort_hand_cards(); }
    }

    pub fn leave_shop(&mut self) {
        self.blind_state = BLIND_PLAYING;
        self.total_score = 0;
        self.money_at_blind_start = self.current_money;
        self.money_at_blind_play_sell = 0;
        // OnRoundStart: MarbleJoker adds random Stone card to deck -> notifies Hologram
        let has_marble = self.jokers.iter().any(|j| j.joker_type == 39);
        if has_marble {
            let gc = &GameData::global().gc;
            let suit = self.rng.random_int(gc.poker_suit_count as i32) as u8;
            let num = self.rng.random_int(gc.poker_number_count as i32) as u8;
            let mut c = Card::new(num, suit);
            c.apply_buff(BUFF_STONE, 0);
            self.add_card_to_deck(c);
        }
        for j in &mut self.jokers {
            if j.joker_type == 66 { // OneTurnKill
                j.hands_played = 0; j.flag0 = false; j.flag1 = false;
            }
        }
        self.recalc_hand_limit();
        self.hands_remaining = self.compute_initial_hands();
        self.discards_remaining = self.compute_initial_discards();
        self.shuffle_deck();
        self.refill_hand();
    }

    fn add_card_to_deck(&mut self, card: Card) {
        self.deck.push(card);
        let data = GameData::global();
        for j in &mut self.jokers {
            if j.joker_type == 38 { // Hologram
                if let Some(cfg) = data.jokers[j.joker_id as usize].as_ref() {
                    j.aux0 += 1;
                    let trig = cfg.p(0, 1.0).max(1.0) as i32;
                    j.mult_mul = cfg.p(2, 1.0) + ((j.aux0 / trig) as f64) * cfg.p(1, 0.2);
                }
            }
        }
    }

    pub fn deck_stats(&self) -> DeckStats {
        let mut s = DeckStats { total_cards: 0, buff_counts: [0; 9] };
        for cont in [&self.deck, &self.hand, &self.played_cards, &self.discard_pile] {
            s.total_cards += cont.len();
            for c in cont {
                if (c.buff_type as usize) < 9 { s.buff_counts[c.buff_type as usize] += 1; }
            }
        }
        s
    }

    pub fn play_hand(&mut self, card_indices: &[usize]) -> PlayResult {
        if self.blind_state != BLIND_PLAYING || self.hands_remaining <= 0 || card_indices.is_empty() {
            return PlayResult { ok: false, score: 0, hand_type: 0, is_win: false, is_lose: false, lucky_money: 0 };
        }
        let data = GameData::global();
        if self.auto_sort_jokers {
            auto_sort_jokers(data, &mut self.jokers, self.shop_refresh_count);
        }
        let mut in_play = vec![false; self.hand.len()];
        let mut play_cards = Vec::with_capacity(card_indices.len());
        for &idx in card_indices {
            if idx < self.hand.len() {
                in_play[idx] = true;
                play_cards.push(self.hand[idx]);
            }
        }
        if play_cards.is_empty() {
            return PlayResult { ok: false, score: 0, hand_type: 0, is_win: false, is_lose: false, lucky_money: 0 };
        }
        let held_cards: Vec<Card> = self.hand.iter().enumerate().filter(|(i, _)| !in_play[*i]).map(|(_, c)| *c).collect();
        let mut dstats = self.deck_stats();
        let mut hrem = self.hands_remaining;
        let mut drem = self.discards_remaining;

        let out = calculate_score(
            data,
            &mut self.rng,
            &mut play_cards,
            &held_cards,
            &mut self.jokers,
            &mut self.hand_levels,
            &mut dstats,
            &mut hrem,
            &mut drem,
            self.shop_refresh_count,
            &mut self.current_money,
            &mut self.calc_blind_ignore_money,
        );
        self.hands_remaining = hrem;
        self.discards_remaining = drem;

        let Some(outcome) = out else {
            return PlayResult { ok: false, score: 0, hand_type: 0, is_win: false, is_lose: false, lucky_money: 0 };
        };
        if (outcome.hand_type as usize) < 14 { self.played_hand_counts[outcome.hand_type as usize] += 1; }
        if outcome.score > self.max_hand_score { self.max_hand_score = outcome.score; }
        self.total_score += outcome.score;

        // Remove played cards in descending order and push mutated play_cards to played_cards
        let mut desc = card_indices.to_vec();
        desc.sort_unstable_by(|a, b| b.cmp(a));
        // Map original hand index -> mutated card in play_cards
        let mut mut_idx = vec![None; self.hand.len()];
        let mut pi = 0usize;
        for &idx in card_indices {
            if idx < self.hand.len() { mut_idx[idx] = Some(pi); pi += 1; }
        }
        for idx in desc {
            if idx < self.hand.len() {
                let c = if let Some(mi) = mut_idx[idx] { play_cards[mi] } else { self.hand[idx] };
                self.played_cards.push(c);
                self.hand.remove(idx);
                self.total_cards_played += 1;
            }
        }
        self.hands_remaining -= 1;

        let is_win = self.total_score >= self.target_score;
        let is_lose = !is_win && (self.hands_remaining <= 0 || (self.deck.len() + self.hand.len()) == 0);
        if !is_win && !is_lose && self.hands_remaining > 0 {
            self.refill_hand();
        }
        PlayResult { ok: true, score: outcome.score, hand_type: outcome.hand_type, is_win, is_lose, lucky_money: outcome.lucky_money }
    }

    pub fn discard_cards(&mut self, card_indices: &[usize]) -> bool {
        if self.blind_state != BLIND_PLAYING || self.discards_remaining <= 0 || card_indices.is_empty() {
            return false;
        }
        let mut desc = card_indices.to_vec();
        desc.sort_unstable_by(|a, b| b.cmp(a));
        let mut discarded = Vec::with_capacity(desc.len());
        for idx in desc {
            if idx < self.hand.len() {
                let c = self.hand.remove(idx);
                discarded.push(c);
                self.discard_pile.push(c);
                self.total_cards_discarded += 1;
            }
        }
        self.discards_remaining -= 1;
        self.refill_hand();

        let data = GameData::global();
        let vision = get_mod_rules(&self.jokers).vision;
        for j in &mut self.jokers {
            let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => continue };
            match j.joker_type {
                22 => { // Castle
                    let req = cfg.p(0, 1.0).max(1.0) as i32;
                    let cnt = discarded.iter().filter(|c| c.is_wild() || c.suit == j.target_suit).count() as i32;
                    j.chips += ((cnt / req) as f64) * cfg.p(1, 3.0);
                }
                23 => { // Yorick
                    j.aux0 += discarded.len() as i32;
                    let thr = cfg.p(0, 23.0).max(1.0) as i32;
                    j.mult_mul = cfg.p(2, 1.0) + ((j.aux0 / thr) as f64) * cfg.p(1, 1.0);
                }
                25 => { // Faceless
                    let min_f = cfg.p(0, 3.0) as usize;
                    if discarded.iter().filter(|c| is_face_considered(c, vision)).count() >= min_f {
                        self.current_money += cfg.p(1, 5.0) as i32;
                    }
                }
                51 => { // King
                    let trig = cfg.p(0, 1.0).max(1.0) as i32;
                    j.aux0 += discarded.iter().filter(|c| is_face_considered(c, vision)).count() as i32;
                    let t = j.aux0 / trig;
                    if t > 0 { j.chips += (t as f64) * cfg.p(1, 5.0); j.aux0 %= trig; }
                }
                53 => { // DiscordMoney
                    let req = cfg.p(0, 2.0) as usize;
                    if discarded.iter().filter(|c| c.buff_type > 0).count() >= req {
                        self.current_money += cfg.p(1, 5.0) as i32;
                    }
                }
                _ => {}
            }
        }
        true
    }

    pub fn add_joker(&mut self, joker_id: u8, edition: u8, is_eternal: bool) -> bool {
        let data = GameData::global();
        let eff_max = self.max_joker_slots + if edition == ED_NEG { data.gc.negative_slot } else { 0 };
        if self.jokers.len() >= eff_max.max(0) as usize { return false; }
        let Some(mut j) = create_joker(data, joker_id, edition, is_eternal, &mut self.rng) else { return false; };
        if j.joker_type == 71 && !j.flag0 { // RefreshStronger2.OnAddToHand
            j.aux1 = self.shop_refresh_count;
            j.flag0 = true;
        }
        self.jokers.push(j);
        self.recalc_hand_limit();
        self.recalc_max_joker_slots();
        true
    }

    pub fn sell_joker(&mut self, idx: usize) -> bool {
        if idx >= self.jokers.len() || self.jokers[idx].is_eternal { return false; }
        let data = GameData::global();
        let j = self.jokers.remove(idx);
        if let Some(cfg) = data.jokers[j.joker_id as usize].as_ref() {
            match j.joker_type {
                21 => { // HappyAndy
                    self.hand_limit = (self.hand_limit + cfg.p(0, 1.0) as i32).max(0);
                    self.discards_remaining = (self.discards_remaining - cfg.p(1, 3.0) as i32).max(0);
                    self.refill_hand();
                }
                48 => { self.hand_limit = (self.hand_limit - cfg.p(0, 1.0) as i32).max(0); }
                49 => { self.discards_remaining = (self.discards_remaining - cfg.p(0, 1.0) as i32).max(0); }
                83 => { // LagreHand
                    self.hand_limit = (self.hand_limit - cfg.p(0, 2.0) as i32).max(0);
                    self.hands_remaining = (self.hands_remaining + cfg.p(1, 1.0) as i32).max(0);
                    self.refill_hand();
                }
                _ => {}
            }
        }
        self.recalc_max_joker_slots();
        self.current_money += j.sale_price;
        self.money_at_blind_play_sell += j.sale_price;
        true
    }

    pub fn sell_consumable(&mut self, idx: usize) -> bool {
        if idx >= self.consumables.len() { return false; }
        let c = self.consumables.remove(idx);
        self.current_money += c.sale;
        self.money_at_blind_play_sell += c.sale;
        true
    }

    pub fn use_consumable(&mut self, idx: usize, selected: &[usize]) -> bool {
        if idx >= self.consumables.len() { return false; }
        let item = self.consumables[idx];
        if item.item_type != ITEM_TAROT { return false; }
        let (min_c, max_c) = Self::tarot_sel_bounds(&item);
        if min_c > 0 && (selected.len() < min_c || selected.len() > max_c) { return false; }

        let mut ok = false;
        let mut destroyed_cards = Vec::new();
        match item.subtype {
            1 => { for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.apply_buff(BUFF_MULT, 4); } } ok = true; }
            2 => { for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.apply_buff(BUFF_BONUS, 0); } } ok = true; }
            3 => { if let Some(&si) = selected.first() { if let Some(c) = self.hand.get_mut(si) { c.apply_buff(BUFF_WILD, 0); } } ok = true; }
            4 => { self.current_money += self.current_money.min(20); ok = true; }
            5 => { for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.suit = SUIT_DIAMONDS; } } self.sort_hand_cards(); ok = true; }
            6 => { for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.suit = SUIT_CLUBS; } } self.sort_hand_cards(); ok = true; }
            7 => { for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.suit = SUIT_HEARTS; } } self.sort_hand_cards(); ok = true; }
            8 => { for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.suit = SUIT_SPADES; } } self.sort_hand_cards(); ok = true; }
            9 => { for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.apply_buff(BUFF_STONE, 0); } } ok = true; }
            10 => { for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.apply_buff(BUFF_STEEL, 0); } } ok = true; }
            11 => { for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.apply_buff(BUFF_GLASS, 0); } } ok = true; }
            12 => { for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.apply_buff(BUFF_GOLD, 0); } } ok = true; }
            13 => { // TheMagic
                let b = if item.param > 0 { item.param as u8 } else { BUFF_MULT };
                for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.apply_buff(b, 0); } }
                ok = true;
            }
            14..=16 => { // Edition
                let ed = if item.param > 0 { item.param as u8 } else { ED_FOIL };
                for &si in selected { if let Some(c) = self.hand.get_mut(si) { c.edition = ed; } }
                ok = true;
            }
            17 => { // TheCopy
                let copies: Vec<Card> = selected.iter().filter_map(|&si| self.hand.get(si).copied()).collect();
                for c in copies { self.add_card_to_deck(c); }
                ok = true;
            }
            19 => { // TheDestruct
                if selected.len() <= self.hand.len() {
                    let mut desc = selected.to_vec();
                    desc.sort_unstable_by(|a, b| b.cmp(a));
                    for si in desc {
                        if si < self.hand.len() {
                            let c = self.hand.remove(si);
                            destroyed_cards.push(c);
                            self.destruct_cards.push(c);
                        }
                    }
                    ok = true;
                }
            }
            _ => {}
        }
        if !ok { return false; }
        self.consumables.remove(idx);

        // EmitOnItemUsedEvents
        let data = GameData::global();
        let vision = get_mod_rules(&self.jokers).vision;
        let total_cards = self.deck.len() + self.hand.len() + self.played_cards.len() + self.discard_pile.len();
        for j in &mut self.jokers {
            let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => continue };
            match j.joker_type {
                50 => { // UseItem (Tarot = 3)
                    let it_req = cfg.p(0, 0.0) as u8;
                    if it_req == 0 || it_req == ITEM_TAROT {
                        j.aux0 += 1;
                        let trig = cfg.p(1, 1.0).max(1.0) as i32;
                        j.mult_mul = cfg.p(3, 1.0) + ((j.aux0 / trig) as f64) * cfg.p(2, 0.1);
                    }
                }
                78 => { if item.subtype == 19 { j.aux0 += destroyed_cards.len() as i32; } }
                79 => {
                    if item.subtype == 19 {
                        j.aux0 += destroyed_cards.iter().filter(|c| is_face_considered(c, vision)).count() as i32;
                    }
                }
                80 => {
                    let max_d = (data.gc.poker_suit_count as i32) * (data.gc.poker_number_count as i32);
                    j.mult = ((max_d - total_cards as i32).max(0) as f64) * cfg.p(0, 10.0);
                }
                _ => {}
            }
        }
        true
    }

    #[inline]
    pub fn tarot_sel_bounds(item: &ConsumableSlot) -> (usize, usize) {
        if item.subtype == 4 { return (0, 0); } // TheHermit
        if item.subtype == 3 { return (1, 1); } // TheLovers
        (1, item.use_count.max(1) as usize)
    }

    pub fn reset_for_new_shop(&mut self) {
        let gc = &GameData::global().gc;
        self.refresh_cost = gc.shop_refresh_cost;
        self.refresh_times = 0;
        self.shop_refresh_count = 0;
    }

    pub fn refresh_shop(&mut self, shop_id: i32) {
        let data = GameData::global();
        self.shop_items.clear();
        let Some(cfg) = data.shops.get(&shop_id) else { return; };
        self.current_shop_id = shop_id;
        let mut owned_types = [false; 90];
        for j in &self.jokers { if (j.joker_type as usize) < 90 { owned_types[j.joker_type as usize] = true; } }
        let mut used_types = [false; 90];
        for drop_id in [cfg.slot1, cfg.slot2, cfg.slot3, cfg.slot4] {
            if drop_id <= 0 { continue; }
            if let Some(offer) = self.generate_from_drop(drop_id, &owned_types, &used_types) {
                if offer.item_type == ITEM_JOKER && (offer.subtype as usize) < 90 {
                    used_types[offer.subtype as usize] = true;
                }
                self.shop_items.push(offer);
            }
        }
    }

    fn generate_from_drop(&mut self, drop_id: i32, owned: &[bool; 90], used: &[bool; 90]) -> Option<ShopOffer> {
        let data = GameData::global();
        let group = data.drops.get(&drop_id)?;
        let mut filtered_weight = 0i32;
        let mut filtered = Vec::with_capacity(group.entries.len());
        for e in &group.entries {
            if e.item_type == ITEM_JOKER {
                if let Some(jr) = data.jokers.get(e.sku_id as usize).and_then(|o| o.as_ref()) {
                    let t = jr.joker_type as usize;
                    if t < 90 && (owned[t] || used[t]) { continue; }
                }
            }
            filtered_weight += e.value;
            filtered.push(e);
        }
        if filtered.is_empty() || filtered_weight <= 0 { return None; }
        let roll = self.rng.random_int(filtered_weight);
        let mut acc = 0;
        let mut chosen = *filtered.last().unwrap();
        for e in filtered {
            acc += e.value;
            if roll <= acc { chosen = e; break; }
        }
        match chosen.item_type {
            ITEM_JOKER => {
                let ed = self.roll_edition(chosen.edition_value.as_deref());
                let et = self.roll_eternal(chosen.tag_value.as_deref());
                let jr = data.jokers.get(chosen.sku_id as usize)?.as_ref()?;
                Some(ShopOffer {
                    item_type: ITEM_JOKER, id: jr.id, subtype: jr.joker_type, quality: jr.quality,
                    edition: ed, is_eternal: et, price: jr.pick_buy_price(ed), sale: jr.pick_sell_price(ed),
                    target_hand_type: 0, use_count: 0, param: 0,
                })
            }
            ITEM_PLANET => {
                let pr = data.planets.get(chosen.sku_id as usize)?.as_ref()?;
                Some(ShopOffer {
                    item_type: ITEM_PLANET, id: pr.id, subtype: pr.planet_type, quality: pr.quality,
                    edition: 0, is_eternal: false, price: pr.buy_price, sale: pr.sell_price,
                    target_hand_type: pr.target_hand_type.first().copied().unwrap_or(0), use_count: 0, param: 0,
                })
            }
            ITEM_TAROT => {
                let tr = data.tarots.get(chosen.sku_id as usize)?.as_ref()?;
                Some(ShopOffer {
                    item_type: ITEM_TAROT, id: tr.id, subtype: tr.tarot_type, quality: tr.quality,
                    edition: 0, is_eternal: false, price: tr.buy_price, sale: tr.sell_price,
                    target_hand_type: 0, use_count: tr.use_count.unwrap_or(0), param: tr.param.unwrap_or(0),
                })
            }
            _ => None,
        }
    }

    fn roll_edition(&mut self, weights: Option<&[i32]>) -> u8 {
        let Some(ws) = weights else { return 1; };
        let total: i32 = ws.iter().sum();
        if total <= 0 { return 1; }
        let roll = self.rng.random_int(total);
        let mut acc = 0;
        for (i, &w) in ws.iter().enumerate() {
            acc += w;
            if roll <= acc { return (i + 1) as u8; }
        }
        1
    }

    fn roll_eternal(&mut self, tags: Option<&[i32]>) -> bool {
        let Some(ts) = tags else { return false; };
        if ts.len() < 2 { return false; }
        let total = ts[0] + ts[1];
        if total <= 0 { return false; }
        self.rng.random_int(total) > ts[0]
    }

    pub fn can_buy_shop_item(&self, idx: usize) -> bool {
        let Some(offer) = self.shop_items.get(idx) else { return false; };
        if self.current_money < offer.price { return false; }
        match offer.item_type {
            ITEM_JOKER => {
                let neg_bonus = if offer.edition == ED_NEG { GameData::global().gc.negative_slot } else { 0 };
                (self.jokers.len() as i32) < (self.max_joker_slots + neg_bonus)
            }
            ITEM_PLANET => true,
            ITEM_TAROT => (self.consumables.len() as i32) < self.max_consumable_slots,
            _ => false,
        }
    }

    pub fn buy_shop_item(&mut self, idx: usize) -> bool {
        if !self.can_buy_shop_item(idx) { return false; }
        let offer = self.shop_items[idx];
        match offer.item_type {
            ITEM_JOKER => {
                if !self.add_joker(offer.id, offer.edition, offer.is_eternal) { return false; }
                self.current_money -= offer.price;
                self.shop_items.remove(idx);
                true
            }
            ITEM_PLANET => {
                self.current_money -= offer.price;
                self.shop_items.remove(idx);
                if let Some(pr) = GameData::global().planets.get(offer.id as usize).and_then(|o| o.as_ref()) {
                    for &ht in &pr.target_hand_type {
                        if (ht as usize) < 14 { self.hand_levels[ht as usize] += 1; }
                    }
                    if (pr.planet_type as usize) < 10 {
                        self.used_planet_types[pr.planet_type as usize] += 1;
                    }
                }
                true
            }
            ITEM_TAROT => {
                self.current_money -= offer.price;
                self.consumables.push(ConsumableSlot {
                    item_type: ITEM_TAROT, id: offer.id, subtype: offer.subtype,
                    quality: offer.quality, price: offer.price, sale: offer.sale,
                    use_count: offer.use_count, param: offer.param,
                });
                self.shop_items.remove(idx);
                true
            }
            _ => false,
        }
    }

    pub fn reroll_shop(&mut self) -> bool {
        if self.blind_state != BLIND_SHOP || self.current_money < self.refresh_cost { return false; }
        self.current_money -= self.refresh_cost;
        self.refresh_times += 1;
        self.shop_refresh_count += 1;
        self.refresh_cost += GameData::global().gc.shop_refresh_cost_add;
        let sid = if self.current_shop_id > 0 { self.current_shop_id } else { 100 };
        self.refresh_shop(sid);
        true
    }

    pub fn end_round_and_enter_shop(&mut self, is_win: bool) -> BlindReward {
        let data = GameData::global();
        let gc = &data.gc;

        // _SettleHandCardBuffs
        let mut gold_card = 0;
        for c in &self.hand { if c.buff_type == BUFF_GOLD { gold_card += gc.gold_card_money; } }
        self.pending_gold_card_reward = gold_card;

        // ReturnCards
        for cont in [&mut self.hand, &mut self.played_cards, &mut self.discard_pile] {
            while let Some(c) = cont.pop() {
                if c.is_broken { self.destruct_cards.push(c); } else { self.deck.push(c); }
            }
        }
        self.last_score_achieved = self.total_score;

        // OnRoundEnd
        for j in &mut self.jokers {
            let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => continue };
            match j.joker_type {
                22 => { j.target_suit = self.rng.random_int(4) as u8; }
                52 => { if self.discards_remaining >= cfg.p(0, 3.0) as i32 { j.mult_mul += cfg.p(1, 0.3); } }
                56 => { j.round_buf = 0; j.pending_rec = 0; }
                63 => { j.last_hand = 0; }
                66 => {
                    if !j.flag0 {
                        j.flag0 = true;
                        if self.last_score_achieved >= self.target_score && j.hands_played <= cfg.p(0, 1.0) as i32 {
                            j.mult_mul += cfg.p(1, 0.1);
                        } else {
                            j.flag1 = true;
                        }
                    }
                }
                70 => { j.aux0 += self.shop_refresh_count; }
                71 => { j.aux0 += self.shop_refresh_count; j.aux1 = 0; }
                _ => {}
            }
        }

        // FreezeBlindRewardContext
        let pe_bonus = if self.player_id == 4 { self.hands_remaining + self.discards_remaining } else { 0 };
        let mut joker_reward_sum = 0;
        let total_planets = self.total_planets_used();
        for j in &self.jokers {
            let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => continue };
            match j.joker_type {
                17 => joker_reward_sum += cfg.p(0, 4.0) as i32,
                43 => joker_reward_sum += cfg.p(1, 0.0) as i32 + total_planets * (cfg.p(0, 1.0) as i32),
                66 => if j.flag1 { joker_reward_sum += cfg.p(3, 3.0) as i32; },
                _ => {}
            }
        }
        let ctx = BlindRewardCtx {
            current_money: self.current_money,
            money_at_blind_start: self.money_at_blind_start,
            hands_remaining: self.hands_remaining,
            round_bonus: self.round_bonus,
            gold_card_reward: self.pending_gold_card_reward,
            gm_force_reward: 0,
            joker_reward_sum,
            player_effect_bonus: pe_bonus,
            ignore_money: self.calc_blind_ignore_money,
            money_at_blind_play_sell: self.money_at_blind_play_sell,
        };
        self.pending_gold_card_reward = 0;
        self.calc_blind_ignore_money = 0;
        self.reward_ctx = Some(ctx);

        // Advance round & update target_score
        let mut next_shop_id = 0;
        if self.total_score >= self.target_score {
            self.current_round += 1;
            if let Some(nr) = data.fields.get(&self.field_id).and_then(|m| m.get(&self.current_round)) {
                self.target_score = nr.goal_point;
                self.round_bonus = nr.reward_id;
                next_shop_id = nr.shop_id;
            } else {
                self.target_score = ((self.target_score as f64) * gc.target_score_multiplier).floor() as i64;
            }
        }

        let mut reward = BlindReward::default();
        if is_win {
            let mut interest = ((ctx.current_money + ctx.gold_card_reward) / gc.money_profit.max(1)).min(gc.money_point_max);
            if self.player_id == 4 { interest = 0; } // Bentham: 0 interest
            let hands_money = gc.left_hands_reward * ctx.hands_remaining;
            let play_sell_delta = ctx.current_money - ctx.money_at_blind_start - ctx.money_at_blind_play_sell;
            let sum = interest + hands_money + ctx.round_bonus + ctx.gold_card_reward + ctx.joker_reward_sum + ctx.player_effect_bonus;
            reward = BlindReward {
                gold_delta: sum + play_sell_delta,
                money_profit: interest,
                hands_remaining: ctx.hands_remaining,
                round_bonus: ctx.round_bonus,
                gold_card_reward: ctx.gold_card_reward,
                player_effect_bonus: ctx.player_effect_bonus,
                ignore_money: ctx.ignore_money,
            };
            self.current_money += reward.gold_delta;
            self.last_reward_gold = reward.gold_delta;

            let completed_round = self.current_round - 1;
            if completed_round == self.last_round && self.hell_start > 0 {
                self.game_state = RUN_HELL_GATEWAY;
            } else if self.last_round > 0 && completed_round >= self.last_round && self.hell_start == 0 {
                self.game_state = RUN_WIN;
            }
            self.blind_state = BLIND_SHOP;
            let sid = if next_shop_id > 0 { next_shop_id } else { 100 };
            self.eternal_rate = match sid { 106 => 0.1, 107 => 0.2, 108 => 0.3, _ => 0.0 };
            self.reset_for_new_shop();
            self.refresh_shop(sid);
        } else {
            if self.hell_start > 0 && self.current_round >= self.hell_start {
                self.game_state = RUN_WIN;
            } else {
                self.game_state = RUN_LOSE;
            }
        }
        reward
    }

    pub fn continue_endless(&mut self) {
        self.game_state = RUN_PLAYING;
        self.blind_state = BLIND_SHOP;
    }

    pub fn next_target_preview(&self) -> i64 {
        let data = GameData::global();
        if let Some(nr) = data.fields.get(&self.field_id).and_then(|m| m.get(&(self.current_round + 1))) {
            nr.goal_point
        } else {
            ((self.target_score as f64) * data.gc.target_score_multiplier).floor() as i64
        }
    }
}