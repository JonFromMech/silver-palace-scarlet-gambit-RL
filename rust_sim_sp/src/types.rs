use serde::{Deserialize, Serialize};

pub const MAX_HAND_SLOTS: usize = 13;
pub const MAX_JOKER_SLOTS: usize = 11;
pub const MAX_CONSUMABLE_SLOTS: usize = 2;
pub const MAX_SHOP_SLOTS: usize = 4;

pub const ACT_PICK_START: usize = 0;       // 0..13
pub const ACT_PLAY: usize = 13;
pub const ACT_DISCARD: usize = 14;
pub const ACT_USE_CONS_START: usize = 15;  // 15..17
pub const ACT_SELL_CONS_START: usize = 17; // 17..19
pub const ACT_BUY_START: usize = 19;       // 19..23
pub const ACT_REROLL: usize = 23;
pub const ACT_NEXT_ROUND: usize = 24;
pub const ACT_SELL_JOKER_START: usize = 25;// 25..36
pub const ACTION_DIM: usize = 36;

pub const ED_NORMAL: u8 = 1;
pub const ED_FOIL: u8 = 2;
pub const ED_HOLO: u8 = 3;
pub const ED_POLY: u8 = 4;
pub const ED_NEG: u8 = 5;

pub const BUFF_NONE: u8 = 0;
pub const BUFF_MULT: u8 = 1;
pub const BUFF_BONUS: u8 = 2;
pub const BUFF_WILD: u8 = 3;
pub const BUFF_GLASS: u8 = 4;
pub const BUFF_STEEL: u8 = 5;
pub const BUFF_GOLD: u8 = 6;
pub const BUFF_LUCKY: u8 = 7;
pub const BUFF_STONE: u8 = 8;

pub const SUIT_SPADES: u8 = 1;
pub const SUIT_HEARTS: u8 = 2;
pub const SUIT_DIAMONDS: u8 = 3;
pub const SUIT_CLUBS: u8 = 4;

pub const HAND_STRAIGHT_FLUSH: u8 = 4;
pub const HAND_FOUR_OF_A_KIND: u8 = 5;
pub const HAND_FULL_HOUSE: u8 = 6;
pub const HAND_FLUSH: u8 = 7;
pub const HAND_STRAIGHT: u8 = 8;
pub const HAND_THREE_OF_A_KIND: u8 = 9;
pub const HAND_TWO_PAIR: u8 = 10;
pub const HAND_PAIR: u8 = 11;
pub const HAND_HIGH_CARD: u8 = 12;

pub const ITEM_JOKER: u8 = 1;
pub const ITEM_PLANET: u8 = 2;
pub const ITEM_TAROT: u8 = 3;
pub const ITEM_PACKAGE: u8 = 4;
pub const ITEM_POKER: u8 = 5;
pub const ITEM_SPECTRAL: u8 = 6;

pub const RUN_NONE: u8 = 0;
pub const RUN_PLAYING: u8 = 1;
pub const RUN_WIN: u8 = 2;
pub const RUN_LOSE: u8 = 3;
pub const RUN_HELL_GATEWAY: u8 = 4;

pub const BLIND_READY: u8 = 0;
pub const BLIND_PLAYING: u8 = 1;
pub const BLIND_SHOP: u8 = 2;

pub const SORT_SUIT_PRIORITY: u8 = 1;
pub const SORT_NUMBER_PRIORITY: u8 = 2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Card {
    pub number: u8,
    pub suit: u8,
    pub buff_type: u8,
    pub buff_value: i16,
    pub edition: u8,
    pub seal: u8,
    pub extra_bonus: i16,
    pub is_broken: bool,
}

impl Card {
    #[inline]
    pub fn new(number: u8, suit: u8) -> Self {
        Self { number, suit, buff_type: BUFF_NONE, buff_value: 0, edition: 0, seal: 0, extra_bonus: 0, is_broken: false }
    }
    #[inline] pub fn is_stone(&self) -> bool { self.buff_type == BUFF_STONE }
    #[inline] pub fn is_wild(&self) -> bool { self.buff_type == BUFF_WILD }
    #[inline] pub fn is_face(&self) -> bool { self.number >= 11 && self.number <= 13 }
    #[inline]
    pub fn chip_value(&self) -> f64 {
        match self.number { 1 => 11.0, 2..=10 => self.number as f64, 11..=13 => 10.0, _ => 0.0 }
    }
    #[inline] pub fn apply_buff(&mut self, buff_type: u8, buff_value: i16) { self.buff_type = buff_type; self.buff_value = buff_value; }
    #[inline] pub fn remove_buff(&mut self) { self.buff_type = BUFF_NONE; self.buff_value = 0; }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct JokerInstance {
    pub joker_id: u8,
    pub joker_type: u8,
    pub quality: u8,
    pub edition: u8,
    pub is_eternal: bool,
    pub price: i32,
    pub sale_price: i32,
    pub chips: f64,
    pub mult: f64,
    pub mult_mul: f64,
    pub money: i32,
    pub aux0: i32,
    pub aux1: i32,
    pub round_buf: i32,
    pub pending_rec: i32,
    pub hands_played: i32,
    pub target_suit: u8,
    pub last_hand: u8,
    pub flag0: bool,
    pub flag1: bool,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ConsumableSlot {
    pub item_type: u8,
    pub id: u8,
    pub subtype: u8,
    pub quality: u8,
    pub price: i32,
    pub sale: i32,
    pub use_count: u8,
    pub param: i32,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ShopOffer {
    pub item_type: u8,
    pub id: u8,
    pub subtype: u8,
    pub quality: u8,
    pub edition: u8,
    pub is_eternal: bool,
    pub price: i32,
    pub sale: i32,
    pub target_hand_type: u8,
    pub use_count: u8,
    pub param: i32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BlindReward {
    pub gold_delta: i32,
    pub money_profit: i32,
    pub hands_remaining: i32,
    pub round_bonus: i32,
    pub gold_card_reward: i32,
    pub player_effect_bonus: i32,
    pub ignore_money: i32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BlindRewardCtx {
    pub current_money: i32,
    pub money_at_blind_start: i32,
    pub hands_remaining: i32,
    pub round_bonus: i32,
    pub gold_card_reward: i32,
    pub gm_force_reward: i32,
    pub joker_reward_sum: i32,
    pub player_effect_bonus: i32,
    pub ignore_money: i32,
    pub money_at_blind_play_sell: i32,
}