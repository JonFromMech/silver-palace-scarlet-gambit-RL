use crate::data::GameData;
use crate::rng::LCGRandom;
use crate::types::*;

#[derive(Clone, Copy, Debug)]
pub struct DeckStats {
    pub total_cards: usize,
    pub buff_counts: [i32; 9], // counts for buff_type 0..=8 across deck+hand+discard+played
}

impl DeckStats {
    #[inline]
    pub fn stone_count(&self) -> i32 { self.buff_counts[BUFF_STONE as usize] }
    #[inline]
    pub fn enhanced_count(&self) -> i32 {
        let mut s = 0;
        for b in 1..=8 { s += self.buff_counts[b]; }
        s
    }
    #[inline]
    pub fn distinct_buffs(&self) -> i32 {
        let mut d = 0;
        for b in 1..=8 { if self.buff_counts[b] > 0 { d += 1; } }
        d
    }
    #[inline]
    pub fn dec_buff(&mut self, b: u8) {
        if (b as usize) < 9 && self.buff_counts[b as usize] > 0 { self.buff_counts[b as usize] -= 1; }
    }
    #[inline]
    pub fn inc_buff(&mut self, b: u8) {
        if (b as usize) < 9 { self.buff_counts[b as usize] += 1; }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ModRules {
    pub four_finger: bool,
    pub blurred: bool,
    pub shortcut: bool,
    pub vision: bool,
    pub splash: bool,
}

#[inline]
pub fn get_mod_rules(jokers: &[JokerInstance]) -> ModRules {
    let mut r = ModRules::default();
    for j in jokers {
        match j.joker_type {
            18 => r.four_finger = true,
            20 => r.blurred = true,
            29 => r.shortcut = true,
            31 => r.vision = true,
            15 => r.splash = true,
            _ => {}
        }
    }
    r
}

#[inline]
pub fn is_face_considered(c: &Card, vision: bool) -> bool {
    c.is_face() || vision
}

#[inline]
fn card_num_for_hand(c: &Card) -> i32 {
    if c.number == 0 || c.is_stone() { -1 } else { c.number as i32 }
}

#[inline]
fn suit_key(suit: u8, blurred: bool) -> i32 {
    if blurred {
        if suit == SUIT_HEARTS || suit == SUIT_SPADES { 1 } else { 2 }
    } else {
        suit as i32
    }
}

fn is_same_suit_indices(cards: &[Card], indices: &[usize], rules: ModRules, min_count: Option<usize>) -> (bool, Vec<usize>) {
    if indices.is_empty() { return (false, Vec::new()); }
    let mut groups: [Vec<usize>; 5] = Default::default();
    let mut wild = Vec::new();
    let mut non_wild = 0usize;
    for &idx in indices {
        let c = &cards[idx];
        if c.is_stone() { continue; }
        if c.suit == 0 || c.is_wild() {
            wild.push(idx);
            continue;
        }
        let sk = suit_key(c.suit, rules.blurred) as usize;
        groups[sk].push(idx);
        non_wild += 1;
    }
    let mut best_k = 0usize;
    let mut best_len = 0usize;
    for k in 1..=4 {
        if groups[k].len() > best_len { best_len = groups[k].len(); best_k = k; }
    }
    let combine = || {
        let mut out = if best_k > 0 { groups[best_k].clone() } else { Vec::new() };
        out.extend_from_slice(&wild);
        out
    };
    if let Some(mc) = min_count {
        if best_len + wild.len() >= mc { (true, combine()) } else { (false, Vec::new()) }
    } else if best_len == non_wild {
        if non_wild == 0 { (true, wild) } else { (true, combine()) }
    } else {
        (false, Vec::new())
    }
}

fn greedy_scan_indices(cards: &[Card], sorted_idx: &[usize], min_cards: usize, max_gap: i32, high_ace: bool) -> (bool, Vec<usize>) {
    if sorted_idx.len() < min_cards { return (false, Vec::new()); }
    let rank_of = |i: usize| {
        let n = card_num_for_hand(&cards[i]);
        if high_ace && n == 1 { 14 } else { n }
    };
    let mut run = vec![sorted_idx[0]];
    let mut best = run.clone();
    for &curr in &sorted_idx[1..] {
        let prev = *run.last().unwrap();
        let diff = rank_of(curr) - rank_of(prev);
        if diff >= 1 && diff <= max_gap {
            run.push(curr);
            if run.len() > best.len() { best = run.clone(); }
        } else if diff > max_gap {
            run.clear();
            run.push(curr);
        }
    }
    if best.len() >= min_cards { (true, best) } else { (false, Vec::new()) }
}

fn check_is_straight(data: &GameData, cards: &[Card], indices: &[usize], rules: ModRules) -> (bool, Vec<usize>) {
    let mut min_cards = data.hands_by_type[HAND_STRAIGHT as usize].as_ref().map(|h| h.min_card_num).unwrap_or(5);
    if rules.four_finger { min_cards = min_cards.min(4); }
    if indices.len() < min_cards { return (false, Vec::new()); }
    let max_gap = if rules.shortcut { 2 } else { 1 };

    let mut sorted_low = indices.to_vec();
    sorted_low.sort_by_key(|&i| card_num_for_hand(&cards[i]));
    let (ok_low, run_low) = greedy_scan_indices(cards, &sorted_low, min_cards, max_gap, false);

    let has_ace = indices.iter().any(|&i| card_num_for_hand(&cards[i]) == 1);
    let (ok_high, run_high) = if has_ace {
        let mut sorted_high = indices.to_vec();
        sorted_high.sort_by_key(|&i| {
            let n = card_num_for_hand(&cards[i]);
            if n == 1 { 14 } else { n }
        });
        greedy_scan_indices(cards, &sorted_high, min_cards, max_gap, true)
    } else {
        (false, Vec::new())
    };

    let mut chosen = match (ok_low, ok_high) {
        (true, true) => if run_low.len() >= run_high.len() { run_low } else { run_high },
        (true, false) => run_low,
        (false, true) => run_high,
        (false, false) => return (false, Vec::new()),
    };

    if rules.four_finger {
        let mut suit_counts = [0i32; 5];
        let mut csk = vec![0i32; cards.len()];
        for &i in indices {
            let c = &cards[i];
            if c.is_stone() { csk[i] = -1; continue; }
            if c.suit == 0 || c.is_wild() { csk[i] = i32::MAX; continue; }
            let sk = suit_key(c.suit, rules.blurred);
            csk[i] = sk;
            suit_counts[sk as usize] += 1;
        }
        let score_sk = |sk: i32| -> i32 {
            if sk >= 1 && sk <= 4 { suit_counts[sk as usize] } else { sk }
        };
        let mut in_chosen = vec![false; cards.len()];
        for &ci in &chosen { in_chosen[ci] = true; }
        for &i in indices {
            if in_chosen[i] { continue; }
            let ni = card_num_for_hand(&cards[i]);
            for slot in chosen.iter_mut() {
                if card_num_for_hand(&cards[*slot]) == ni {
                    if score_sk(csk[i]) > score_sk(csk[*slot]) {
                        in_chosen[*slot] = false;
                        in_chosen[i] = true;
                        *slot = i;
                    }
                    break;
                }
            }
        }
    }
    (true, chosen)
}

fn number_counts(cards: &[Card], indices: &[usize]) -> [usize; 14] {
    let mut cnt = [0usize; 14];
    for &i in indices {
        let n = card_num_for_hand(&cards[i]);
        if n > 0 && n <= 13 { cnt[n as usize] = (cnt[n as usize] + 1).min(5); }
    }
    cnt
}

fn cards_with_num(cards: &[Card], indices: &[usize], num: i32, max_c: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for &i in indices {
        if card_num_for_hand(&cards[i]) == num {
            out.push(i);
            if out.len() >= max_c { break; }
        }
    }
    out
}

fn min_num(data: &GameData, ht: u8, fallback: usize) -> usize {
    data.hands_by_type[ht as usize].as_ref().map(|h| h.min_card_num).unwrap_or(fallback)
}

fn check_hand(data: &GameData, cards: &[Card], indices: &[usize], rules: ModRules, ht: u8) -> Option<Vec<usize>> {
    match ht {
        HAND_STRAIGHT_FLUSH => {
            let mut mc = min_num(data, ht, 5);
            if rules.four_finger { mc = mc.min(4); }
            if indices.len() < mc { return None; }
            let (ok, sc) = check_is_straight(data, cards, indices, rules);
            if ok && is_same_suit_indices(cards, &sc, rules, Some(mc)).0 { Some(sc) } else { None }
        }
        HAND_FOUR_OF_A_KIND => {
            let mc = min_num(data, ht, 4);
            if indices.len() < mc { return None; }
            let cnt = number_counts(cards, indices);
            for n in 1..=13 { if cnt[n] >= mc { return Some(cards_with_num(cards, indices, n as i32, mc)); } }
            None
        }
        HAND_FULL_HOUSE => {
            let mc = min_num(data, ht, 5);
            if indices.len() < mc { return None; }
            let cnt = number_counts(cards, indices);
            let mut three = None; let mut two = None;
            for n in 1..=13 { if cnt[n] == 3 { three = Some(n as i32); } if cnt[n] == 2 { two = Some(n as i32); } }
            if let (Some(t), Some(w)) = (three, two) {
                Some(indices.iter().copied().filter(|&i| { let x = card_num_for_hand(&cards[i]); x == t || x == w }).collect())
            } else { None }
        }
        HAND_FLUSH => {
            let mut mc = min_num(data, ht, 5);
            if rules.four_finger { mc = mc.min(4); }
            if indices.len() < mc { return None; }
            let (ok, fc) = is_same_suit_indices(cards, indices, rules, Some(mc));
            if ok { Some(fc) } else { None }
        }
        HAND_STRAIGHT => {
            let mut mc = min_num(data, ht, 5);
            if rules.four_finger { mc = mc.min(4); }
            if indices.len() < mc { return None; }
            let (ok, sc) = check_is_straight(data, cards, indices, rules);
            if ok { Some(sc) } else { None }
        }
        HAND_THREE_OF_A_KIND => {
            let mc = min_num(data, ht, 3);
            if indices.len() < mc { return None; }
            let cnt = number_counts(cards, indices);
            for n in 1..=13 { if cnt[n] >= mc { return Some(cards_with_num(cards, indices, n as i32, mc)); } }
            None
        }
        HAND_TWO_PAIR => {
            let mc = min_num(data, ht, 4);
            if indices.len() < mc { return None; }
            let cnt = number_counts(cards, indices);
            let pairs: Vec<i32> = (1..=13).filter(|&n| cnt[n] >= 2).map(|n| n as i32).collect();
            if pairs.len() >= 2 {
                let mut out = cards_with_num(cards, indices, pairs[0], 2);
                out.extend(cards_with_num(cards, indices, pairs[1], 2));
                Some(out)
            } else { None }
        }
        HAND_PAIR => {
            let mc = min_num(data, ht, 2);
            if indices.len() < mc { return None; }
            let cnt = number_counts(cards, indices);
            for n in 1..=13 { if cnt[n] >= mc { return Some(cards_with_num(cards, indices, n as i32, mc)); } }
            None
        }
        HAND_HIGH_CARD => {
            let mc = min_num(data, ht, 1);
            if indices.len() < mc { return None; }
            let mut best = indices[0];
            for &i in indices {
                let n = card_num_for_hand(&cards[i]);
                if n == 1 { best = i; break; }
                if n > card_num_for_hand(&cards[best]) { best = i; }
            }
            Some(vec![best])
        }
        _ => None,
    }
}

pub struct HandRecognition {
    pub hand_type: u8,
    pub scoring_indices: Vec<usize>, // 0-based into play_cards, preserving input order
    pub all_hand_types: Vec<u8>,
}

pub fn recognize_hand(data: &GameData, cards: &[Card], jokers: &[JokerInstance]) -> Option<HandRecognition> {
    if cards.is_empty() { return None; }
    let rules = get_mod_rules(jokers);
    let all_idx: Vec<usize> = (0..cards.len()).collect();
    let order = [
        HAND_STRAIGHT_FLUSH, HAND_FOUR_OF_A_KIND, HAND_FULL_HOUSE,
        HAND_FLUSH, HAND_STRAIGHT, HAND_THREE_OF_A_KIND, HAND_TWO_PAIR, HAND_PAIR,
    ];
    let mut primary = None;
    for ht in order {
        if let Some(sc) = check_hand(data, cards, &all_idx, rules, ht) { primary = Some((ht, sc)); break; }
    }
    let (hand_type, primary_sc) = primary.or_else(|| check_hand(data, cards, &all_idx, rules, HAND_HIGH_CARD).map(|sc| (HAND_HIGH_CARD, sc)))?;

    let mut all_hand_types = Vec::new();
    for ht in order {
        if check_hand(data, cards, &primary_sc, rules, ht).is_some() { all_hand_types.push(ht); }
    }
    if all_hand_types.is_empty() { all_hand_types.push(hand_type); }

    let scoring_indices = if rules.splash {
        all_idx
    } else {
        let mut mark = vec![false; cards.len()];
        for &i in &primary_sc { mark[i] = true; }
        for (i, c) in cards.iter().enumerate() { if c.is_stone() { mark[i] = true; } }
        (0..cards.len()).filter(|&i| mark[i]).collect()
    };
    Some(HandRecognition { hand_type, scoring_indices, all_hand_types })
}

#[inline]
pub fn create_joker(data: &GameData, joker_id: u8, edition: u8, is_eternal: bool, rng: &mut LCGRandom) -> Option<JokerInstance> {
    let cfg = data.jokers.get(joker_id as usize)?.as_ref()?;
    let ed = if edition == 0 { ED_NORMAL } else { edition };
    let mut j = JokerInstance {
        joker_id: cfg.id,
        joker_type: cfg.joker_type,
        quality: cfg.quality,
        edition: ed,
        is_eternal,
        price: cfg.pick_buy_price(ed),
        sale_price: cfg.pick_sell_price(ed),
        chips: 0.0,
        mult: 0.0,
        mult_mul: 1.0,
        money: 0,
        ..Default::default()
    };
    match j.joker_type {
        22 => { j.target_suit = rng.random_int(4) as u8; j.chips = cfg.p(2, 0.0); } // Castle
        50 => { j.mult_mul = cfg.p(3, 1.0); } // UseItem
        51 => { j.chips = cfg.p(2, 0.0); }    // King
        52 => { j.mult_mul = cfg.p(2, 1.0); } // DiscordGrow
        65 => { j.mult = cfg.p(2, 0.0); }     // HandGrow
        66 => { j.mult_mul = cfg.p(2, 1.0); } // OneTurnKill
        68 => { j.mult = cfg.p(2, 0.0); }     // Poor2
        71 => { j.chips = cfg.p(2, 20.0); j.mult_mul = cfg.p(4, 1.0); } // RefreshStronger2
        74 => { j.chips = cfg.p(2, 0.0); }    // SuitStraight
        75 => { j.mult = cfg.p(2, 0.0); }     // FullHand
        84 => { j.mult = cfg.p(2, 0.0); }     // SparePair
        _ => {}
    }
    Some(j)
}

#[inline]
pub fn joker_suit_matches(card: &Card, target_suit: u8, blurred: bool) -> bool {
    if card.is_wild() || card.suit == target_suit { return true; }
    if blurred {
        let ca = card.suit == SUIT_HEARTS || card.suit == SUIT_SPADES;
        let ta = target_suit == SUIT_HEARTS || target_suit == SUIT_SPADES;
        return ca == ta;
    }
    false
}

/// Exact affine left-to-right optimal sort key for PerJoker mult ordering.
/// Applying (a1, b1) before (a2, b2) beats reverse iff b1/(a1-1) >= b2/(a2-1).
pub fn auto_sort_jokers(data: &GameData, jokers: &mut [JokerInstance], shop_refresh_count: i32) {
    if jokers.len() <= 1 { return; }
    let poly_mul = data.gc.poly_mult;
    let holo_mult = data.gc.holo_mult;

    let key = |j: &JokerInstance| -> (i32, i64) {
        let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => return (0, 0) };
        let mut a = 1.0_f64;
        let mut b = 0.0_f64;
        if j.edition == ED_HOLO { b += holo_mult; }
        if j.edition == ED_POLY { a *= poly_mul; }
        match j.joker_type {
            5..=9 | 40 | 55 | 61 | 80 | 85 => b += cfg.p(0, 4.0),
            65 | 68 | 75 | 84 => b += j.mult.max(1.0),
            76 => b += cfg.p(1, 15.0),
            19 | 30 | 42 => a *= cfg.p(1, 2.0),
            38 | 47 | 50 | 52 | 66 | 79 | 81 => a *= j.mult_mul.max(1.0),
            44 | 82 => a *= 1.5,
            71 => {
                let rt = (j.aux0 + shop_refresh_count - j.aux1).max(0) as f64;
                a *= j.mult_mul + rt * cfg.p(3, 0.1);
            }
            _ => {}
        }
        if a <= 1.0 + 1e-9 {
            // Pure +Mult / +Chips / utility goes leftmost
            (0, -(b * 1000.0) as i64)
        } else if b <= 1e-9 {
            // Pure xMult goes rightmost
            (2, (a * 1000.0) as i64)
        } else {
            // Hybrid (+Mult AND Polychrome x1.5): descending b/(a-1)
            let ratio = b / (a - 1.0);
            (1, -(ratio * 10000.0) as i64)
        }
    };
    jokers.sort_by_key(key);
}

pub struct ScoreOutcome {
    pub hand_type: u8,
    pub score: i64,
    pub lucky_money: i32,
}

#[allow(clippy::too_many_arguments)]
pub fn calculate_score(
    data: &GameData,
    rng: &mut LCGRandom,
    play_cards: &mut [Card],
    held_cards: &[Card],
    jokers: &mut [JokerInstance],
    hand_levels: &mut [i32; 14],
    deck_stats: &mut DeckStats,
    hands_remaining: &mut i32,
    discards_remaining: &mut i32,
    shop_refresh_count: i32,
    money: &mut i32,
    ignore_money: &mut i32,
) -> Option<ScoreOutcome> {
    let rec = recognize_hand(data, play_cards, jokers)?;
    let ht = rec.hand_type;
    let hand_cfg = data.hands_by_type[ht as usize].as_ref()?;
    let rules = get_mod_rules(jokers);
    let gc = &data.gc;
    let play_len = play_cards.len();
    let score_len = rec.scoring_indices.len();
    let primary_all = rec.all_hand_types.first().copied().unwrap_or(ht);

    // Phase 2: Setup
    for j in jokers.iter_mut() {
        let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => continue };
        match j.joker_type {
            41 => { // SpaceJoker
                let prob = cfg.p(0, 2500.0) as i32;
                if rng.random_int(10000) <= prob {
                    hand_levels[ht as usize] += 1;
                }
            }
            62 => { // HandLevelUp
                let trig = cfg.p(0, 0.0) as i32;
                let play_ht = cfg.p(1, 0.0) as u8;
                let up_ht = cfg.p(2, 0.0) as u8;
                if trig > 0 && up_ht > 0 && primary_all == play_ht {
                    j.aux0 += 1;
                    if j.aux0 / trig > (j.aux0 - 1) / trig {
                        hand_levels[up_ht as usize] += 1;
                    }
                }
            }
            63 => { // SameHand
                let target_ht = cfg.p(0, 0.0) as u8;
                let reward = cfg.p(1, 0.0) as i32;
                if primary_all == target_ht && primary_all != 0 && primary_all == j.last_hand {
                    *money += reward;
                }
                j.last_hand = primary_all;
            }
            _ => {}
        }
    }

    // Phase 3: BaseScore (reads HandLevels AFTER Setup)
    let lv = hand_levels[ht as usize].max(1);
    let base_chips = hand_cfg.score + hand_cfg.growth_score * ((lv - 1) as f64);
    let base_mult = hand_cfg.rate + hand_cfg.growth_rate * ((lv - 1) as f64);

    // Phase 4: CardModify
    for j in jokers.iter_mut() {
        let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => continue };
        match j.joker_type {
            33 => { j.flag0 = false; j.aux0 = 0; } // Photograph
            47 => { // Vampire: devours buffs from ALL play_cards
                let trig = cfg.p(0, 1.0).max(1.0) as i32;
                let growth = cfg.p(1, 0.1);
                let base = cfg.p(2, 1.0);
                for c in play_cards.iter_mut() {
                    if c.buff_type > 0 {
                        deck_stats.dec_buff(c.buff_type);
                        deck_stats.inc_buff(0);
                        c.remove_buff();
                        j.aux0 += 1;
                    }
                }
                j.mult_mul = base + ((j.aux0 / trig) as f64) * growth;
            }
            56 => { // Doctor1: OnBeforeScore
                let trig = cfg.p(0, 0.0) as i32;
                let rec_n = cfg.p(1, 0.0) as i32;
                if trig > 0 {
                    for c in play_cards.iter() { if c.buff_type > 0 { j.round_buf += 1; } }
                    let t = j.round_buf / trig;
                    if t > 0 { j.pending_rec += t * rec_n; j.round_buf %= trig; }
                }
            }
            65 | 74 => { j.flag0 = false; } // HandGrow / SuitStraight
            66 => { j.hands_played += 1; }  // OneTurnKill
            69 => { // Magic
                let target_ht = cfg.p(0, 0.0) as u8;
                if primary_all == target_ht && !cfg.param1_raw.is_empty() {
                    let buffs = &cfg.param1_raw;
                    for &si in &rec.scoring_indices {
                        let c = &mut play_cards[si];
                        if c.buff_type == 0 {
                            let idx = (rng.random_int(buffs.len() as i32) - 1) as usize;
                            let nb = buffs[idx] as u8;
                            if nb > 0 {
                                deck_stats.dec_buff(0);
                                deck_stats.inc_buff(nb);
                                c.apply_buff(nb, 0);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Phase 5: PerCard (_RunPhaseC)
    let mut total_chips = base_chips;
    let mut total_mult = base_mult;
    let mut lucky_money_total = 0i32;
    let mut lucky_trigger_count = 0i32;
    let mut total_card_chips = 0.0_f64;

    for &si in &rec.scoring_indices {
        let orig_idx = (si + 1) as i32;
        let is_stone = play_cards[si].is_stone();

        let mut retriggers = 0i32;
        if !play_cards[si].is_broken && !is_stone {
            for j in jokers.iter() {
                let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => continue };
                match j.joker_type {
                    27 => { // FailedStandUp (ID 26 odd / ID 27 even)
                        let rc = cfg.params.last().copied().unwrap_or(1.0) as i32;
                        let nums = if cfg.params.len() > 1 { &cfg.params[..cfg.params.len() - 1] } else { &[][..] };
                        let n = play_cards[si].number as f64;
                        if nums.iter().any(|&x| (x as u8) == (n as u8)) { retriggers += rc; }
                    }
                    34 => { // ComedyAndTragedy
                        if is_face_considered(&play_cards[si], rules.vision) {
                            retriggers += cfg.p(0, 1.0) as i32;
                        }
                    }
                    _ => {}
                }
            }
        }

        let total_triggers = retriggers + 1;
        for _ in 0..total_triggers {
            if play_cards[si].is_broken { break; }
            let card = &mut play_cards[si];

            // Chip contrib
            let mut card_chips = if card.buff_type == BUFF_BONUS {
                card.chip_value() + gc.bonus_card_chips
            } else if card.buff_type == BUFF_STONE {
                gc.stone_card_chips
            } else {
                card.chip_value()
            };

            // Mult contrib
            if card.buff_type == BUFF_MULT {
                total_mult += gc.mult_card_bonus;
            } else if card.buff_type == BUFF_GLASS {
                if rng.random_int(100) <= gc.glass_break_chance { card.is_broken = true; }
                total_mult *= gc.glass_card_mult;
            } else if card.buff_type == BUFF_LUCKY {
                let mut tm = 0.0;
                let mut tmoney = 0;
                if rng.random_int(10000) <= gc.lucky_mult_chance { tm = gc.lucky_mult_bonus; }
                if rng.random_int(10000) <= gc.lucky_money_chance { tmoney = gc.lucky_money_bonus; }
                if tm > 0.0 { lucky_trigger_count += 1; total_mult += tm; }
                if tmoney > 0 {
                    lucky_trigger_count += 1;
                    lucky_money_total += tmoney;
                    *money += tmoney;
                    *ignore_money += tmoney;
                }
            }

            // Card edition
            match card.edition {
                ED_FOIL => card_chips += gc.foil_chips,
                ED_HOLO => total_mult += gc.holo_mult,
                ED_POLY => total_mult *= gc.poly_mult,
                _ => {}
            }

            if !is_stone {
                let c_snap = *card;
                for j in jokers.iter_mut() {
                    let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => continue };
                    match j.joker_type {
                        // OnCardChips
                        32 => { if is_face_considered(&c_snap, rules.vision) { card_chips += cfg.p(0, 30.0); } }
                        46 => {
                            let val = cfg.params.last().copied().unwrap_or(31.0);
                            let nums = &cfg.params[..cfg.params.len().saturating_sub(1)];
                            if nums.iter().any(|&x| (x as u8) == c_snap.number) { card_chips += val; }
                        }
                        // OnCardMult
                        1 => { if joker_suit_matches(&c_snap, SUIT_DIAMONDS, rules.blurred) { total_mult += cfg.p(0, 3.0); } }
                        2 => { if joker_suit_matches(&c_snap, SUIT_HEARTS, rules.blurred) { total_mult += cfg.p(0, 3.0); } }
                        3 => { if joker_suit_matches(&c_snap, SUIT_SPADES, rules.blurred) { total_mult += cfg.p(0, 3.0); } }
                        4 => { if joker_suit_matches(&c_snap, SUIT_CLUBS, rules.blurred) { total_mult += cfg.p(0, 3.0); } }
                        45 => { if c_snap.number >= 2 && c_snap.number <= 10 && c_snap.number % 2 == 0 { total_mult += cfg.p(0, 4.0); } }
                        54 => { if is_face_considered(&c_snap, rules.vision) { total_mult += cfg.p(0, 6.0); } }
                        // OnCardMultMul
                        33 => {
                            let mul = cfg.p(0, 2.0);
                            if j.aux0 == orig_idx { total_mult *= mul; }
                            else if !j.flag0 && is_face_considered(&c_snap, rules.vision) {
                                j.flag0 = true; j.aux0 = orig_idx; total_mult *= mul;
                            }
                        }
                        35 => {
                            let mul = cfg.params.last().copied().unwrap_or(2.0);
                            let nums = &cfg.params[..cfg.params.len().saturating_sub(1)];
                            if nums.iter().any(|&x| (x as u8) == c_snap.number) { total_mult *= mul; }
                        }
                        _ => {}
                    }
                }
            }
            total_card_chips += card_chips;
        }
    }
    total_chips += total_card_chips;

    // Phase 6: PerHeld (_RunPhaseD)
    for hc in held_cards {
        if hc.buff_type == BUFF_STEEL { total_mult *= gc.steel_card_mult; }
    }

    // Phase 7: PerJoker (Chips -> Mult -> MultMul -> Edition inside per-joker loop)
    let joker_count = jokers.len() as f64;
    let non_scoring = play_len.saturating_sub(score_len) as i32;
    let broken_count = play_cards.iter().filter(|c| c.is_broken).count() as i32;
    let plain_count = rec.scoring_indices.iter().filter(|&&si| play_cards[si].buff_type == 0).count() as f64;
    let all_levels_sum: i32 = [4,5,6,7,8,9,10,11,12].iter().map(|&t| hand_levels[t]).sum();
    let play_all_idx: Vec<usize> = (0..play_len).collect();

    for j in jokers.iter_mut() {
        let cfg = match data.jokers[j.joker_id as usize].as_ref() { Some(c) => c, None => continue };

        // OnJokerChips
        let jc = match j.joker_type {
            10 => if rec.all_hand_types.contains(&HAND_PAIR) { cfg.p(0, 0.0) } else { 0.0 },
            11 => if rec.all_hand_types.contains(&HAND_THREE_OF_A_KIND) { cfg.p(0, 0.0) } else { 0.0 },
            12 => if rec.all_hand_types.contains(&HAND_TWO_PAIR) { cfg.p(0, 0.0) } else { 0.0 },
            13 => if rec.all_hand_types.contains(&HAND_STRAIGHT) { cfg.p(0, 0.0) } else { 0.0 },
            14 => if rec.all_hand_types.contains(&HAND_FLUSH) { cfg.p(0, 0.0) } else { 0.0 },
            24 => (*discards_remaining as f64) * cfg.p(0, 30.0),
            28 => { // TheRunner
                let th = cfg.p(0, 0.0) as u8;
                if rec.all_hand_types.contains(&th) { j.chips += cfg.p(1, 15.0); }
                j.chips
            }
            37 => (deck_stats.stone_count() as f64) * cfg.p(1, 25.0), // StoneJoker
            51 => j.chips, // King
            56 => { // Doctor1
                if j.pending_rec > 0 { *discards_remaining += j.pending_rec; j.pending_rec = 0; }
                0.0
            }
            71 => { // RefreshStronger2
                let interval = cfg.p(0, 1.0).max(1.0) as i32;
                let rt = (j.aux0 + shop_refresh_count - j.aux1) / interval;
                cfg.p(2, 20.0) + (rt as f64) * cfg.p(1, 20.0)
            }
            72 => { // HandLevelChips
                let coeff = cfg.p(0, 1.0).max(1.0) as i32;
                ((hand_levels[primary_all as usize] / coeff) as f64) * cfg.p(1, 15.0)
            }
            73 => { // UniqueRanks
                if score_len >= 2 {
                    let mut seen = [false; 14];
                    let mut uniq = true;
                    for &si in &rec.scoring_indices {
                        let n = play_cards[si].number as usize;
                        if n <= 13 && seen[n] { uniq = false; break; }
                        if n <= 13 { seen[n] = true; }
                    }
                    if uniq { cfg.p(0, 60.0) } else { 0.0 }
                } else { 0.0 }
            }
            74 => { // SuitStraight
                if !j.flag0 {
                    j.flag0 = true;
                    if rec.all_hand_types.contains(&HAND_STRAIGHT) {
                        let need = cfg.p(0, 3.0) as usize;
                        if is_same_suit_indices(play_cards, &play_all_idx, rules, Some(need)).0 {
                            j.chips += cfg.p(1, 50.0);
                        }
                    }
                }
                j.chips
            }
            77 => (non_scoring.max(0) as f64) * cfg.p(0, 20.0),
            78 => { // CardDestruction
                if broken_count > 0 { j.aux0 += broken_count; }
                let val = cfg.p(1, 0.0) + cfg.p(0, 20.0) * (j.aux0 as f64);
                j.chips = val;
                val
            }
            85 => plain_count * cfg.p(0, 3.0),
            _ => 0.0,
        };
        total_chips += jc;

        // OnJokerMult
        let jm = match j.joker_type {
            5 => if rec.all_hand_types.contains(&HAND_PAIR) { cfg.p(0, 0.0) } else { 0.0 },
            6 => if rec.all_hand_types.contains(&HAND_THREE_OF_A_KIND) { cfg.p(0, 0.0) } else { 0.0 },
            7 => if rec.all_hand_types.contains(&HAND_TWO_PAIR) { cfg.p(0, 0.0) } else { 0.0 },
            8 => if rec.all_hand_types.contains(&HAND_STRAIGHT) { cfg.p(0, 0.0) } else { 0.0 },
            9 => if rec.all_hand_types.contains(&HAND_FLUSH) { cfg.p(0, 0.0) } else { 0.0 },
            40 => cfg.p(1, 0.0) + joker_count * cfg.p(0, 3.0),
            55 => if *discards_remaining >= (cfg.p(0, 2.0) as i32) { cfg.p(1, 15.0) } else { 0.0 },
            61 => (all_levels_sum as f64) * cfg.p(0, 2.0),
            65 => { // HandGrow
                if !j.flag0 {
                    j.flag0 = true;
                    let th = cfg.p(0, 11.0) as u8;
                    if rec.all_hand_types.contains(&th) { j.mult += cfg.p(1, 8.0); }
                }
                j.mult
            }
            68 => { // Poor2
                let trig = cfg.p(0, 1.0).max(1.0) as i32;
                if non_scoring > 0 {
                    j.aux0 += non_scoring;
                    let t = j.aux0 / trig;
                    if t > 0 { j.mult += (t as f64) * cfg.p(1, 4.0); j.aux0 %= trig; }
                }
                j.mult
            }
            75 => { // FullHand
                if score_len == (cfg.p(0, 5.0) as usize) { j.mult += cfg.p(1, 4.0); }
                j.mult
            }
            76 => if score_len == (cfg.p(0, 2.0) as usize) { cfg.p(1, 15.0) } else { 0.0 },
            80 => { // ThinDeck
                let max_d = (gc.poker_suit_count as i32) * (gc.poker_number_count as i32);
                let val = ((max_d - (deck_stats.total_cards as i32)).max(0) as f64) * cfg.p(0, 10.0);
                j.mult = val;
                val
            }
            84 => { // SparePair
                if non_scoring == (cfg.p(0, 2.0) as i32) { j.mult += cfg.p(1, 10.0); }
                j.mult
            }
            85 => plain_count * cfg.p(1, 2.0),
            _ => 0.0,
        };
        total_mult += jm;

        // OnJokerMultMul
        let jmm = match j.joker_type {
            19 | 30 => {
                let th = cfg.p(0, 0.0) as u8;
                if rec.all_hand_types.contains(&th) { cfg.p(1, 2.0) } else { 1.0 }
            }
            38 | 47 | 50 | 52 | 66 => j.mult_mul,
            42 => if *hands_remaining == 1 { cfg.p(0, 3.0) } else { 1.0 },
            44 => { // SteelJoker (ID 44: enhanced cards in Param1 = 1..8)
                let trig = cfg.p(0, 2.0).max(1.0) as i32;
                let triggers = deck_stats.enhanced_count() / trig;
                if triggers > 0 { 1.0 + (triggers as f64) * cfg.p(1, 0.15) } else { 1.0 }
            }
            71 => { // RefreshStronger2
                let interval = cfg.p(0, 1.0).max(1.0) as i32;
                let rt = (j.aux0 + shop_refresh_count - j.aux1) / interval;
                cfg.p(4, 1.0) + (rt as f64) * cfg.p(3, 0.1)
            }
            79 => { // FaceDestruction
                if broken_count > 0 { j.aux0 += broken_count; }
                let base = cfg.p(1, 1.0);
                if j.aux0 > 0 {
                    let v = base + cfg.p(0, 0.3) * (j.aux0 as f64);
                    j.mult_mul = v;
                    v
                } else { base }
            }
            81 => { // LuckyTrigger
                if lucky_trigger_count > 0 { j.aux0 += lucky_trigger_count; }
                let v = cfg.p(1, 1.0) + cfg.p(0, 0.2) * (j.aux0 as f64);
                j.mult_mul = v;
                v
            }
            82 => { // MarkVariety
                let d = deck_stats.distinct_buffs();
                if d > 0 {
                    let v = 1.0 + (d as f64) * cfg.p(0, 0.3);
                    j.mult_mul = v;
                    v
                } else { 1.0 }
            }
            _ => 1.0,
        };
        total_mult *= jmm;

        // Joker Edition
        match j.edition {
            ED_FOIL => total_chips += gc.foil_chips,
            ED_HOLO => total_mult += gc.holo_mult,
            ED_POLY => total_mult *= gc.poly_mult,
            _ => {}
        }
    }

    let score = (total_chips * total_mult).floor() as i64;
    Some(ScoreOutcome { hand_type: ht, score, lucky_money: lucky_money_total })
}