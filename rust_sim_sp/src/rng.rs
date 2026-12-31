pub const LCG_A: i128 = 1_103_515_245;
pub const LCG_C: i128 = 12_345;
pub const LCG_M: i128 = 2_147_483_647;
pub const ROUND_SHUFFLE_MULT: i128 = 2_654_435_761;

#[derive(Clone, Copy, Debug)]
pub struct LCGRandom {
    pub seed: i64,
}

impl LCGRandom {
    pub fn new(seed: i64) -> Self { Self { seed } }

    #[inline]
    pub fn next_raw(&mut self) -> i64 {
        let next = (LCG_A * (self.seed as i128) + LCG_C) % LCG_M;
        self.seed = next as i64;
        self.seed
    }

    #[inline]
    pub fn random(&mut self) -> f64 {
        (self.next_raw() as f64) / (LCG_M as f64)
    }

    #[inline]
    pub fn random_int_range(&mut self, min: i32, max: i32) -> i32 {
        let span = (max - min + 1) as f64;
        (self.random() * span).floor() as i32 + min
    }

    #[inline]
    pub fn random_int(&mut self, max: i32) -> i32 {
        self.random_int_range(1, max)
    }
}

#[inline]
pub fn compute_round_shuffle_seed(base_seed: i64, current_round: i32) -> i64 {
    (((base_seed as i128) * ROUND_SHUFFLE_MULT + (current_round as i128)) % LCG_M) as i64
}