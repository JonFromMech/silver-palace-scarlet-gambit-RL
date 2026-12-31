import torch
import torch.nn as nn
from torch.distributions import Categorical
import silver_palace_rs as sp


class SilverSetActorCritic(nn.Module):
    def __init__(self, d_id: int = 32, d_card: int = 128, d_slot: int = 96, d_cons: int = 64, d_trunk: int = 256):
        super().__init__()
        spec = sp.sp_obs_spec()
        self.spec = spec
        self.n_hand = spec["max_hand"]           # 13
        self.n_joker = spec["max_jokers"]        # 11
        self.n_cons = spec["max_cons"]           # 2
        self.n_shop = spec["max_shop"]           # 4
        self.c_dim = spec["card_dim"]            # 32
        self.j_dim = spec["joker_dim"]           # 14
        self.co_dim = spec["cons_dim"]           # 6
        self.s_dim = spec["shop_dim"]            # 14
        self.g_dim = spec["glob_dim"]            # 82
        self.act_dim = spec["action_dim"]        # 36
        self.vocab_size = spec["id_vocab_size"]  # 100

        self.o_card = 0
        self.o_joker = self.o_card + self.n_hand * self.c_dim
        self.o_cons = self.o_joker + self.n_joker * self.j_dim
        self.o_shop = self.o_cons + self.n_cons * self.co_dim
        self.o_glob = self.o_shop + self.n_shop * self.s_dim

        self.id_emb = nn.Embedding(self.vocab_size, d_id, padding_idx=0)

        # Card Set-Attention (2 layers)
        self.card_in = nn.Sequential(nn.Linear(self.c_dim, d_card), nn.LayerNorm(d_card), nn.GELU())
        self.card_cls = nn.Parameter(torch.zeros(1, 1, d_card))
        c_layer = nn.TransformerEncoderLayer(
            d_model=d_card, nhead=4, dim_feedforward=d_card * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.card_enc = nn.TransformerEncoder(c_layer, num_layers=2)

        # Joker Set-Attention (1 layer)
        self.joker_in = nn.Sequential(nn.Linear(self.j_dim + d_id, d_slot), nn.LayerNorm(d_slot), nn.GELU())
        self.joker_cls = nn.Parameter(torch.zeros(1, 1, d_slot))
        j_layer = nn.TransformerEncoderLayer(
            d_model=d_slot, nhead=4, dim_feedforward=d_slot * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.joker_enc = nn.TransformerEncoder(j_layer, num_layers=1)

        # Consumable & Shop encoders
        self.cons_in = nn.Sequential(nn.Linear(self.co_dim + d_id, d_cons), nn.LayerNorm(d_cons), nn.GELU())
        self.shop_in = nn.Sequential(nn.Linear(self.s_dim + d_id, d_slot), nn.LayerNorm(d_slot), nn.GELU())

        trunk_in = d_card + d_slot + d_cons + d_slot + self.g_dim
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, d_trunk), nn.LayerNorm(d_trunk), nn.GELU(),
            nn.Linear(d_trunk, d_trunk), nn.LayerNorm(d_trunk), nn.GELU(),
        )

        # Equivariant pointer heads + 4-command head (Play, Discard, Reroll, NextRound)
        self.pick_head = nn.Linear(d_card + d_trunk, 1)
        self.use_cons_head = nn.Linear(d_cons + d_trunk, 1)
        self.sell_cons_head = nn.Linear(d_cons + d_trunk, 1)
        self.buy_head = nn.Linear(d_slot + d_trunk, 1)
        self.sell_joker_head = nn.Linear(d_slot + d_trunk, 1)
        self.cmd_head = nn.Linear(d_trunk, 4)

        self.value_head = nn.Sequential(
            nn.Linear(d_trunk, 128), nn.GELU(), nn.Linear(128, 1),
        )

    def forward(self, obs: torch.Tensor, ids: torch.Tensor):
        B = obs.shape[0]
        use_bf16 = obs.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            cards = obs[:, self.o_card:self.o_joker].view(B, self.n_hand, self.c_dim)
            jokers = obs[:, self.o_joker:self.o_cons].view(B, self.n_joker, self.j_dim)
            cons = obs[:, self.o_cons:self.o_shop].view(B, self.n_cons, self.co_dim)
            shop = obs[:, self.o_shop:self.o_glob].view(B, self.n_shop, self.s_dim)
            glob = obs[:, self.o_glob:]

            j_ids = ids[:, 0:self.n_joker]
            co_ids = ids[:, self.n_joker:self.n_joker + self.n_cons]
            s_ids = ids[:, self.n_joker + self.n_cons:]

            # Cards
            c_tok = self.card_in(cards)
            c_cls = self.card_cls.expand(B, -1, -1)
            c_seq = torch.cat([c_cls, c_tok], dim=1)
            c_pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=obs.device), cards[..., 0] < 0.5], dim=1)
            c_out = self.card_enc(c_seq, src_key_padding_mask=c_pad)
            c_pool, c_tok = c_out[:, 0], c_out[:, 1:]

            # Jokers
            j_tok = self.joker_in(torch.cat([jokers, self.id_emb(j_ids)], dim=-1))
            j_cls = self.joker_cls.expand(B, -1, -1)
            j_seq = torch.cat([j_cls, j_tok], dim=1)
            j_pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=obs.device), jokers[..., 0] < 0.5], dim=1)
            j_out = self.joker_enc(j_seq, src_key_padding_mask=j_pad)
            j_pool, j_tok = j_out[:, 0], j_out[:, 1:]

            # Consumables (masked mean pool)
            co_tok = self.cons_in(torch.cat([cons, self.id_emb(co_ids)], dim=-1))
            co_m = (cons[..., 0:1] > 0.5).to(co_tok.dtype)
            co_pool = (co_tok * co_m).sum(dim=1) / co_m.sum(dim=1).clamp(min=1.0)

            # Shop (masked mean pool)
            s_tok = self.shop_in(torch.cat([shop, self.id_emb(s_ids)], dim=-1))
            s_m = (shop[..., 0:1] > 0.5).to(s_tok.dtype)
            s_pool = (s_tok * s_m).sum(dim=1) / s_m.sum(dim=1).clamp(min=1.0)

            h = self.trunk(torch.cat([c_pool, j_pool, co_pool, s_pool, glob], dim=-1))

            pick_logits = self.pick_head(torch.cat([c_tok, h.unsqueeze(1).expand(-1, self.n_hand, -1)], dim=-1)).squeeze(-1)
            use_logits = self.use_cons_head(torch.cat([co_tok, h.unsqueeze(1).expand(-1, self.n_cons, -1)], dim=-1)).squeeze(-1)
            sell_co_logits = self.sell_cons_head(torch.cat([co_tok, h.unsqueeze(1).expand(-1, self.n_cons, -1)], dim=-1)).squeeze(-1)
            buy_logits = self.buy_head(torch.cat([s_tok, h.unsqueeze(1).expand(-1, self.n_shop, -1)], dim=-1)).squeeze(-1)
            sell_j_logits = self.sell_joker_head(torch.cat([j_tok, h.unsqueeze(1).expand(-1, self.n_joker, -1)], dim=-1)).squeeze(-1)
            cmd = self.cmd_head(h)

            logits = torch.cat([
                pick_logits,       # 0..13
                cmd[:, 0:2],       # 13=play, 14=discard
                use_logits,        # 15..17
                sell_co_logits,    # 17..19
                buy_logits,        # 19..23
                cmd[:, 2:4],       # 23=reroll, 24=next_round
                sell_j_logits,     # 25..36
            ], dim=-1)
            val = self.value_head(h).squeeze(-1)

        return logits.float(), val.float()

    def get_action_and_value(self, obs, ids, mask, action=None, deterministic=False):
        logits, val = self.forward(obs, ids)
        masked = logits.masked_fill(mask == 0, -1e9)
        dist = Categorical(logits=masked)
        if action is None:
            action = masked.argmax(dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), val