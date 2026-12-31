use serde::Deserialize;
use std::collections::HashMap;
use std::sync::OnceLock;

const JSON_CONST: &str   = include_str!("../tables/P_BalatroConst.json");
const JSON_HANDS: &str   = include_str!("../tables/C_BalatroHandsTable.json");
const JSON_BUFFS: &str   = include_str!("../tables/C_BalatroPokerBuffTable.json");
const JSON_JOKERS: &str  = include_str!("../tables/P_BalatroJokersTable.json");
const JSON_TAROTS: &str  = include_str!("../tables/P_BalatroTarotsTable.json");
const JSON_PLANETS: &str = include_str!("../tables/P_BalatroPlanetsTable.json");
const JSON_PLAYERS: &str = include_str!("../tables/P_BalatroPlayerTable.json");
const JSON_LEVELS: &str  = include_str!("../tables/P_BalatroPVELevelTable.json");
const JSON_FIELDS: &str  = include_str!("../tables/P_BalatroPVEFieldTable.json");
const JSON_SHOPS: &str   = include_str!("../tables/P_BalatroShopTable.json");
const JSON_DROPS: &str   = include_str!("../tables/P_BalatroShopDropTable.json");
const JSON_DECKS: &str   = include_str!("../tables/C_BalatroDeckTable.json");

#[derive(Debug, Deserialize)]
struct RawConstRow { #[serde(rename = "Key")] key: String, #[serde(rename = "Value")] value: String }

#[derive(Debug, Clone, Deserialize)]
pub struct HandRow {
    #[serde(rename = "ID")] pub id: i32,
    #[serde(rename = "Type")] pub hand_type: u8,
    #[serde(rename = "Priority")] pub priority: i32,
    #[serde(rename = "MinumCardNum")] pub min_card_num: usize,
    #[serde(rename = "Score")] pub score: f64,
    #[serde(rename = "Rate")] pub rate: f64,
    #[serde(rename = "GrowthScore")] pub growth_score: f64,
    #[serde(rename = "GrowthRate")] pub growth_rate: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct RawBuffRow { #[serde(rename = "Type")] buff_type: u8, #[serde(rename = "Param")] param: Option<Vec<String>> }

#[derive(Debug, Clone, Deserialize)]
struct RawJokerRow {
    #[serde(rename = "ID")] id: u8,
    #[serde(rename = "Type")] joker_type: u8,
    #[serde(rename = "Quality")] quality: u8,
    #[serde(rename = "BuyPrice")] buy_price: [i32; 5],
    #[serde(rename = "SellPrice")] sell_price: [i32; 5],
    #[serde(rename = "Param")] param: Option<Vec<String>>,
    #[serde(rename = "Param1")] param1: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct JokerCfg {
    pub id: u8,
    pub joker_type: u8,
    pub quality: u8,
    pub buy_price: [i32; 5],
    pub sell_price: [i32; 5],
    pub params: Vec<f64>,
    pub param0_raw: Vec<f64>,
    pub param1_raw: Vec<f64>,
}

impl JokerCfg {
    #[inline] pub fn pick_buy_price(&self, ed: u8) -> i32 { self.buy_price[(ed.max(1) as usize - 1).min(4)] }
    #[inline] pub fn pick_sell_price(&self, ed: u8) -> i32 { self.sell_price[(ed.max(1) as usize - 1).min(4)] }
    #[inline] pub fn p(&self, idx: usize, d: f64) -> f64 { self.params.get(idx).copied().unwrap_or(d) }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TarotRow {
    #[serde(rename = "ID")] pub id: u8,
    #[serde(rename = "Type")] pub tarot_type: u8,
    #[serde(rename = "UseCount")] pub use_count: Option<u8>,
    #[serde(rename = "Quality")] pub quality: u8,
    #[serde(rename = "BuyPrice")] pub buy_price: i32,
    #[serde(rename = "SellPrice")] pub sell_price: i32,
    #[serde(rename = "Param")] pub param: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PlanetRow {
    #[serde(rename = "ID")] pub id: u8,
    #[serde(rename = "Type")] pub planet_type: u8,
    #[serde(rename = "Quality")] pub quality: u8,
    #[serde(rename = "BuyPrice")] pub buy_price: i32,
    #[serde(rename = "SellPrice")] pub sell_price: i32,
    #[serde(rename = "TargetHandType")] pub target_hand_type: Vec<u8>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawPlayerRow {
    #[serde(rename = "ID")] id: u8,
    #[serde(rename = "Effect")] effect: u8,
    #[serde(rename = "EffectParam")] effect_param: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct PlayerCfg { pub id: u8, pub effect: u8, pub params: Vec<f64> }

#[derive(Debug, Clone, Deserialize)]
pub struct LevelRow {
    #[serde(rename = "ID")] pub id: i32,
    #[serde(rename = "CharacterID")] pub character_id: u8,
    #[serde(rename = "FieldID")] pub field_id: i32,
    #[serde(rename = "EffectID")] pub effect_id: Vec<i32>,
    #[serde(rename = "HellStartRoundIndex")] pub hell_start_round_index: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FieldRow {
    #[serde(rename = "ID")] pub id: i32,
    #[serde(rename = "FieldID")] pub field_id: i32,
    #[serde(rename = "RoundIndex")] pub round_index: i32,
    #[serde(rename = "GoalPoint")] pub goal_point: i64,
    #[serde(rename = "RewardID")] pub reward_id: i32,
    #[serde(rename = "ShopID")] pub shop_id: i32,
    #[serde(rename = "FirstShopID")] pub first_shop_id: Option<i32>,
    #[serde(rename = "DecKID")] pub deck_id: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ShopRow {
    #[serde(rename = "ShopID")] pub shop_id: i32,
    #[serde(rename = "Slot1DropId")] pub slot1: i32,
    #[serde(rename = "Slot2DropId")] pub slot2: i32,
    #[serde(rename = "Slot3DropId")] pub slot3: i32,
    #[serde(rename = "Slot4DropId")] pub slot4: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DropRow {
    #[serde(rename = "DropID")] pub drop_id: i32,
    #[serde(rename = "Type")] pub item_type: u8,
    #[serde(rename = "Value")] pub value: i32,
    #[serde(rename = "SkuID")] pub sku_id: u8,
    #[serde(rename = "EditionValue")] pub edition_value: Option<Vec<i32>>,
    #[serde(rename = "TagValue")] pub tag_value: Option<Vec<i32>>,
}

#[derive(Debug, Clone)]
pub struct DropGroup { pub entries: Vec<DropRow>, pub total_weight: i32 }

#[derive(Debug, Clone, Deserialize)]
pub struct CustomDeckRow {
    #[serde(rename = "ID")] pub id: i32,
    #[serde(rename = "DeckID")] pub deck_id: i32,
    #[serde(rename = "PokerSuit")] pub suit: u8,
    #[serde(rename = "PokerPoint")] pub number: u8,
}

#[derive(Debug, Clone)]
pub struct GameConstants {
    pub poker_suit_count: u8,
    pub poker_number_count: u8,
    pub initial_money: i32,
    pub initial_hands: i32,
    pub initial_discards: i32,
    pub hand_limit: i32,
    pub max_joker_slots: i32,
    pub max_consumable_slots: i32,
    pub shop_refresh_cost: i32,
    pub shop_refresh_cost_add: i32,
    pub money_profit: i32,
    pub money_point_max: i32,
    pub left_hands_reward: i32,
    pub bonus_card_chips: f64,
    pub mult_card_bonus: f64,
    pub stone_card_chips: f64,
    pub gold_card_money: i32,
    pub glass_card_mult: f64,
    pub glass_break_chance: i32,
    pub steel_card_mult: f64,
    pub lucky_mult_chance: i32,
    pub lucky_mult_bonus: f64,
    pub lucky_money_chance: i32,
    pub lucky_money_bonus: i32,
    pub foil_chips: f64,
    pub holo_mult: f64,
    pub poly_mult: f64,
    pub negative_slot: i32,
    pub max_negative: i32,
    pub target_score_multiplier: f64,
    pub poker_base_price: i32,
}

pub struct GameData {
    pub gc: GameConstants,
    pub hands_by_type: [Option<HandRow>; 14],
    pub jokers: [Option<JokerCfg>; 73],
    pub jokers_by_type: HashMap<u8, u8>,
    pub tarots: [Option<TarotRow>; 19],
    pub planets: [Option<PlanetRow>; 10],
    pub players: [Option<PlayerCfg>; 7],
    pub levels: HashMap<i32, LevelRow>,
    pub fields: HashMap<i32, HashMap<i32, FieldRow>>,
    pub field_last_round: HashMap<i32, i32>,
    pub shops: HashMap<i32, ShopRow>,
    pub drops: HashMap<i32, DropGroup>,
    pub custom_decks: HashMap<i32, Vec<(u8, u8)>>,
}

fn parse_param_val(s: &str) -> f64 {
    let t = s.trim();
    if let Ok(v) = t.parse::<f64>() { return v; }
    match t.to_ascii_uppercase().as_str() { "A" => 1.0, "J" => 11.0, "Q" => 12.0, "K" => 13.0, _ => 0.0 }
}

fn parse_eq_pair(s: &str) -> (i32, i32) {
    let mut parts = s.split('=');
    let a = parts.next().and_then(|x| x.trim().parse::<i32>().ok()).unwrap_or(0);
    let b = parts.next().and_then(|x| x.trim().parse::<i32>().ok()).unwrap_or(0);
    (a, b)
}

impl GameData {
    pub fn global() -> &'static GameData {
        static DATA: OnceLock<GameData> = OnceLock::new();
        DATA.get_or_init(GameData::load)
    }

    fn load() -> GameData {
        let mut const_map = HashMap::<String, String>::new();
        for r in serde_json::from_str::<Vec<RawConstRow>>(JSON_CONST).expect("P_BalatroConst") {
            const_map.insert(r.key, r.value);
        }
        let get_i = |k: &str, d: i32| const_map.get(k).and_then(|v| v.parse::<i32>().ok()).unwrap_or(d);
        let get_f = |k: &str, d: f64| const_map.get(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);

        let mut gc = GameConstants {
            poker_suit_count: 4, poker_number_count: 13,
            initial_money: get_i("InitialMoney", 5),
            initial_hands: get_i("InitialHands", 4),
            initial_discards: get_i("InitialDiscards", 4),
            hand_limit: get_i("HandLimit", 8),
            max_joker_slots: get_i("MaxJokerSlots", 5),
            max_consumable_slots: get_i("MaxConsumableSlots", 2),
            shop_refresh_cost: get_i("ShopRefreshCost", 4),
            shop_refresh_cost_add: get_i("ShopRefreshCostAdd", 1),
            money_profit: get_i("MoneyProfit", 5),
            money_point_max: get_i("MoneyPointMax", 5),
            left_hands_reward: get_i("LeftHandsReward", 1),
            bonus_card_chips: 30.0, mult_card_bonus: 4.0, stone_card_chips: 50.0,
            gold_card_money: 3, glass_card_mult: 2.0,
            glass_break_chance: get_i("GlassCardBreakChance", 25),
            steel_card_mult: 1.5,
            lucky_mult_chance: 2000, lucky_mult_bonus: 20.0,
            lucky_money_chance: 700, lucky_money_bonus: 20,
            foil_chips: get_f("FoilChips", 50.0),
            holo_mult: get_f("HolographicMult", 10.0),
            poly_mult: get_f("PolychromeMult", 1.5),
            negative_slot: get_i("NegativeSlot", 1),
            max_negative: get_i("MaxNegative", 5),
            target_score_multiplier: 1.5, poker_base_price: 3,
        };

        for b in serde_json::from_str::<Vec<RawBuffRow>>(JSON_BUFFS).expect("C_BalatroPokerBuffTable") {
            let p = b.param.unwrap_or_default();
            match b.buff_type {
                1 => if let Some(v) = p.first().and_then(|s| s.parse().ok()) { gc.mult_card_bonus = v; },
                2 => if let Some(v) = p.first().and_then(|s| s.parse().ok()) { gc.bonus_card_chips = v; },
                4 => {
                    if let Some(v) = p.first().and_then(|s| s.parse().ok()) { gc.glass_card_mult = v; }
                    if let Some(v) = p.get(1).and_then(|s| s.parse().ok()) { gc.glass_break_chance = v; }
                }
                5 => if let Some(v) = p.first().and_then(|s| s.parse().ok()) { gc.steel_card_mult = v; },
                6 => if let Some(v) = p.first().and_then(|s| s.parse().ok()) { gc.gold_card_money = v; },
                7 => {
                    if let Some(s) = p.first() { let (c, val) = parse_eq_pair(s); if c > 0 { gc.lucky_mult_chance = c; gc.lucky_mult_bonus = val as f64; } }
                    if let Some(s) = p.get(1) { let (c, val) = parse_eq_pair(s); if c > 0 { gc.lucky_money_chance = c; gc.lucky_money_bonus = val; } }
                }
                8 => if let Some(v) = p.first().and_then(|s| s.parse().ok()) { gc.stone_card_chips = v; },
                _ => {}
            }
        }

        let mut hands_by_type: [Option<HandRow>; 14] = Default::default();
        for h in serde_json::from_str::<Vec<HandRow>>(JSON_HANDS).expect("C_BalatroHandsTable") {
            let idx = h.hand_type as usize; if idx < hands_by_type.len() { hands_by_type[idx] = Some(h); }
        }

        let mut jokers: [Option<JokerCfg>; 73] = std::array::from_fn(|_| None);
        let mut jokers_by_type = HashMap::new();
        for r in serde_json::from_str::<Vec<RawJokerRow>>(JSON_JOKERS).expect("P_BalatroJokersTable") {
            let p0: Vec<f64> = r.param.unwrap_or_default().iter().map(|s| parse_param_val(s)).collect();
            let p1: Vec<f64> = r.param1.unwrap_or_default().iter().map(|s| parse_param_val(s)).collect();
            let mut params = Vec::with_capacity(p0.len() + p1.len());
            params.extend_from_slice(&p0);
            params.extend_from_slice(&p1);
            jokers_by_type.entry(r.joker_type).or_insert(r.id);
            jokers[r.id as usize] = Some(JokerCfg {
                id: r.id, joker_type: r.joker_type, quality: r.quality,
                buy_price: r.buy_price, sell_price: r.sell_price,
                params, param0_raw: p0, param1_raw: p1,
            });
        }

        let mut tarots: [Option<TarotRow>; 19] = Default::default();
        for t in serde_json::from_str::<Vec<TarotRow>>(JSON_TAROTS).expect("P_BalatroTarotsTable") { let idx = t.id as usize; tarots[idx] = Some(t); }

        let mut planets: [Option<PlanetRow>; 10] = Default::default();
        for p in serde_json::from_str::<Vec<PlanetRow>>(JSON_PLANETS).expect("P_BalatroPlanetsTable") { let idx = p.id as usize; planets[idx] = Some(p); }

        let mut players: [Option<PlayerCfg>; 7] = Default::default();
        for pl in serde_json::from_str::<Vec<RawPlayerRow>>(JSON_PLAYERS).expect("P_BalatroPlayerTable") {
            let params: Vec<f64> = pl.effect_param.unwrap_or_default().iter().map(|s| parse_param_val(s)).collect();
            players[pl.id as usize] = Some(PlayerCfg { id: pl.id, effect: pl.effect, params });
        }

        let mut levels = HashMap::new();
        for lv in serde_json::from_str::<Vec<LevelRow>>(JSON_LEVELS).expect("P_BalatroPVELevelTable") { levels.insert(lv.id, lv); }

        let mut fields: HashMap<i32, HashMap<i32, FieldRow>> = HashMap::new();
        let mut field_last_round: HashMap<i32, i32> = HashMap::new();
        for f in serde_json::from_str::<Vec<FieldRow>>(JSON_FIELDS).expect("P_BalatroPVEFieldTable") {
            let last = field_last_round.entry(f.field_id).or_insert(0);
            if f.round_index > *last { *last = f.round_index; }
            fields.entry(f.field_id).or_default().insert(f.round_index, f);
        }

        let mut shops = HashMap::new();
        for s in serde_json::from_str::<Vec<ShopRow>>(JSON_SHOPS).expect("P_BalatroShopTable") { shops.insert(s.shop_id, s); }

        let mut drops: HashMap<i32, DropGroup> = HashMap::new();
        for d in serde_json::from_str::<Vec<DropRow>>(JSON_DROPS).expect("P_BalatroShopDropTable") {
            let g = drops.entry(d.drop_id).or_insert_with(|| DropGroup { entries: Vec::new(), total_weight: 0 });
            g.total_weight += d.value;
            g.entries.push(d);
        }

        let mut deck_buckets: HashMap<i32, Vec<CustomDeckRow>> = HashMap::new();
        for r in serde_json::from_str::<Vec<CustomDeckRow>>(JSON_DECKS).expect("C_BalatroDeckTable") {
            deck_buckets.entry(r.deck_id).or_default().push(r);
        }
        let mut custom_decks = HashMap::new();
        for (deck_id, mut rows) in deck_buckets {
            rows.sort_by_key(|r| r.id);
            let rev: Vec<(u8, u8)> = rows.into_iter().rev().map(|r| (r.number, r.suit)).collect();
            custom_decks.insert(deck_id, rev);
        }

        GameData { gc, hands_by_type, jokers, jokers_by_type, tarots, planets, players, levels, fields, field_last_round, shops, drops, custom_decks }
    }
}