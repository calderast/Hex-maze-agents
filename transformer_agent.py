"""
transformer_agent.py

Actor-critic with a causal transformer over the step history, in place of the
recurrent memories in agent.py.

Each step's observation (the same 63 numbers the LSTM agent gets) is one token. At
every step the agent attends over the last `window` tokens of the current session
and reads its policy and value from the newest token. Nothing is pre-digested: no
trial-level memory, no special port tokens. If the agent wants to know what a port
paid, it has to learn to look back at the step where it arrived there.

Positions: no position embeddings. Each attention head has a learned bias per "age"
(how many steps back a token is), initialized like ALiBi so different heads start
out looking at different time scales.

Receptive field: one layer sees `window` steps back; stacked layers reach
n_layers * (window - 1) steps back, since a token's own representation already
summarizes the window before it.

Two ways to run the same network (they give identical outputs, see test_equivalence):
  * step():        one new token per env, with a cache of past keys/values.
                   Used while acting.
  * forward_seq(): a whole sequence at once, optionally after a cache of earlier
                   tokens. Used for the update (with gradients).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def alibi_slopes(n_heads):
    # Head h starts with bias -slope * age: steep slopes look at recent steps,
    # shallow ones further back
    return torch.tensor([2 ** (-8 * (h + 1) / n_heads) for h in range(n_heads)])


class Block(nn.Module):
    """Pre-LayerNorm transformer block: attention then MLP, each with a residual."""

    def __init__(self, d_model, n_heads, window, d_mlp):
        super().__init__()
        self.n_heads, self.d_head, self.window = n_heads, d_model // n_heads, window
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)  # d -> queries, keys, values
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_mlp), nn.GELU(), nn.Linear(d_mlp, d_model))
        # age_bias[h, a]: added to head h's attention score for a token a steps back
        ages = torch.arange(window, dtype=torch.float32)
        self.age_bias = nn.Parameter(-alibi_slopes(n_heads)[:, None] * ages[None])  # (H, window)
        self.record_attention = False  # set True to keep step()'s attention weights (analysis)

    def _split_heads(self, x):
        # (B, L, d) -> (B, H, L, d_head)
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.d_head).transpose(1, 2)

    def _qkv(self, x):
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)  # (B, L, d) each
        return self._split_heads(q), self._split_heads(k), self._split_heads(v)

    def _finish(self, x, attn_out):
        # attn_out: (B, H, L, d_head) -> (B, L, d), then residuals
        B, H, L, dh = attn_out.shape
        x = x + self.proj(attn_out.transpose(1, 2).reshape(B, L, H * dh))
        return x + self.mlp(self.ln2(x))

    def forward_seq(self, x, allowed, ages, k_prefix=None, v_prefix=None):
        """
        x: (B, L, d). Optional k_prefix, v_prefix: (B, H, P, d_head), keys/values of P
        earlier tokens (a cache) that the L new tokens may also attend to.
        allowed: (B, L, P+L) bool, query i may attend to key j.
        ages: (L, P+L) long, steps between query i and key j (clamped into the table;
        disallowed pairs are masked anyway).
        Returns new x (B, L, d) and the new tokens' keys, values (B, H, L, d_head).
        """
        q, k, v = self._qkv(x)
        keys = k if k_prefix is None else torch.cat([k_prefix, k], dim=2)     # (B, H, P+L, d_head)
        values = v if v_prefix is None else torch.cat([v_prefix, v], dim=2)
        bias = self.age_bias[:, ages.clamp(0, self.window - 1)]                # (H, L, P+L)
        bias = bias.unsqueeze(0).masked_fill(~allowed.unsqueeze(1), float("-inf"))  # (B, H, L, P+L)
        out = F.scaled_dot_product_attention(q, keys, values, attn_mask=bias)  # (B, H, L, d_head)
        return self._finish(x, out), k, v

    def forward_step(self, x, k_buffer, v_buffer, end, allowed):
        """
        x: (B, d), the newest token. k_buffer, v_buffer: (B, H, capacity, d_head), this
        layer's slice of a KVCache; slots [end-(window-1), end) hold the previous
        window-1 tokens. Writes this token's key/value into slot `end`, then attends over
        the window ending there. allowed: (B, window) bool over that window.
        Returns new x (B, d).
        """
        q, k, v = self._qkv(x.unsqueeze(1))                                   # (B, H, 1, d_head)
        k_buffer[:, :, end] = k[:, :, 0]
        v_buffer[:, :, end] = v[:, :, 0]
        window = slice(end - (self.window - 1), end + 1)
        keys, values = k_buffer[:, :, window], v_buffer[:, :, window]          # (B, H, window, d_head), views
        ages = torch.arange(self.window - 1, -1, -1, device=x.device)          # window-1 ... 0
        bias = self.age_bias[:, ages].unsqueeze(0).unsqueeze(2)                # (1, H, 1, window)
        bias = bias.masked_fill(~allowed[:, None, None, :], float("-inf"))     # (B, H, 1, window)
        out = F.scaled_dot_product_attention(q, keys, values, attn_mask=bias)  # (B, H, 1, d_head)
        if self.record_attention:
            # For analysis: attention weights over the window, oldest first (B, H, window)
            scores = (q @ keys.transpose(-1, -2)) / self.d_head ** 0.5 + bias
            self.last_attention = scores.softmax(-1).squeeze(2)
        return self._finish(x.unsqueeze(1), out).squeeze(1)                    # (B, d)


class KVCache:
    """
    Keys/values of each env's recent tokens, for step(). Preallocated, so acting copies
    nothing per step: each new token is written into the next free slot, and attention
    reads a view of the last `window` slots. Slots [end-(window-1), end) always hold the
    previous window-1 tokens, oldest first. When the buffer is full, those are moved to
    the front (rarely, so it's cheap).
    """

    def __init__(self, n_layers, batch, n_heads, window, d_head, capacity, device):
        self.window, self.capacity = window, capacity
        zeros = lambda: torch.zeros(batch, n_heads, capacity, d_head, device=device)
        self.k = [zeros() for _ in range(n_layers)]                            # each (B, H, capacity, d_head)
        self.v = [zeros() for _ in range(n_layers)]
        self.sess = torch.full((batch, capacity), -1, dtype=torch.long, device=device)  # -1 = empty slot
        self.end = window - 1

    def reserve(self, n):
        """Make room for n more tokens, moving the last window-1 to the front if needed."""
        assert self.window - 1 + n <= self.capacity, "capacity too small"
        if self.end + n > self.capacity:
            keep = slice(self.end - (self.window - 1), self.end)
            for buffer in self.k + self.v:
                buffer[:, :, :self.window - 1] = buffer[:, :, keep].clone()
            self.sess[:, :self.window - 1] = self.sess[:, keep].clone()
            self.end = self.window - 1

    def snapshot(self):
        """
        The previous window-1 tokens: (keys per layer, values per layer, session ids),
        each (B, H, window-1, d_head) or (B, window-1). Views, so only valid until the
        next move to the front: call reserve() for everything that follows first.
        """
        keep = slice(self.end - (self.window - 1), self.end)
        return [k[:, :, keep] for k in self.k], [v[:, :, keep] for v in self.v], self.sess[:, keep]


class TransformerAgent(nn.Module):
    def __init__(self, obs_dim, n_actions=6, d_model=128, n_layers=2, n_heads=4, window=128, d_mlp=256):
        super().__init__()
        self.window, self.n_layers = window, n_layers
        # Tokens needed before a position for its output to be exact (full receptive field)
        self.context_len = n_layers * (window - 1)
        self.embed = nn.Linear(obs_dim, d_model)                               # 63 -> 128
        self.blocks = nn.ModuleList(Block(d_model, n_heads, window, d_mlp) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.policy = nn.Linear(d_model, n_actions)                            # 128 -> 6
        self.value = nn.Linear(d_model, 1)                                     # 128 -> 1
        # Tiny initial policy weights -> near-uniform actions at the start (as in agent.py)
        nn.init.orthogonal_(self.policy.weight, 0.01)
        nn.init.zeros_(self.policy.bias)

    def _heads(self, x, mask):
        # x: (..., d), mask: (..., 6) -> masked action distribution, value (...)
        x = self.ln_f(x)
        logits = self.policy(x).masked_fill(~mask, -1e9)
        return Categorical(logits=logits), self.value(x).squeeze(-1)

    def forward_seq(self, obs, sess, mask, cache=None, return_kv=False):
        """
        obs: (B, L, 63), sess: (B, L) session id of each token (-1 = empty slot),
        mask: (B, L, 6). Optional cache: a KVCache.snapshot() of the window-1 tokens
        just before these. Each token attends to tokens up to window-1 steps back in the
        same session, and always to itself. Returns dist over (B, L), values (B, L)
        and, with return_kv, each layer's keys/values for the L tokens.
        """
        B, L = sess.shape
        if cache is None:
            k_prefixes, v_prefixes = [None] * self.n_layers, [None] * self.n_layers
            key_sess = sess                                                    # (B, L)
        else:
            k_prefixes, v_prefixes, cache_sess = cache
            key_sess = torch.cat([cache_sess, sess], dim=1)                    # (B, P+L)
        P = key_sess.shape[1] - L
        query_pos = torch.arange(P, P + L, device=obs.device)
        key_pos = torch.arange(P + L, device=obs.device)
        ages = query_pos[:, None] - key_pos[None, :]                          # (L, P+L)
        in_window = (ages >= 0) & (ages < self.window)
        same_sess = (sess[:, :, None] == key_sess[:, None, :]) & (key_sess[:, None, :] >= 0)  # (B, L, P+L)
        allowed = (in_window & same_sess) | (ages == 0)                        # always see itself
        x = self.embed(obs)                                                    # (B, L, 128)
        kv = []
        for block, k_prefix, v_prefix in zip(self.blocks, k_prefixes, v_prefixes):
            x, k, v = block.forward_seq(x, allowed, ages, k_prefix, v_prefix)
            kv.append((k, v))
        self.last_features = x                                                 # residual stream, for analysis
        dist, value = self._heads(x, mask)
        return (dist, value, kv) if return_kv else (dist, value)

    def empty_cache(self, batch, device="cpu", capacity=None):
        """A KVCache for step() before anything has happened (every slot empty)."""
        block = self.blocks[0]
        capacity = capacity or self.window - 1 + 1024
        return KVCache(self.n_layers, batch, block.n_heads, self.window, block.d_head, capacity, device)

    def step(self, obs, sess, mask, cache):
        """
        One new token per env. obs: (B, 63), sess: (B,), mask: (B, 6), cache: a KVCache,
        which this updates in place. Returns dist, value (B,), and the cache.
        """
        cache.reserve(1)
        end = cache.end
        cache.sess[:, end] = sess
        # May attend to tokens in the window from the same session (this one included)
        allowed = cache.sess[:, end - (self.window - 1):end + 1] == sess[:, None]  # (B, window)
        x = self.embed(obs)                                                    # (B, 128)
        for block, k_buffer, v_buffer in zip(self.blocks, cache.k, cache.v):
            x = block.forward_step(x, k_buffer, v_buffer, end, allowed)
        cache.end += 1
        self.last_features = x                                                 # (B, 128)
        dist, value = self._heads(x, mask)
        return dist, value, cache


def test_equivalence(seed=0):
    """
    Acting token by token with step(), and the update's forward_seq() over a rollout
    after a cache, must both match forward_seq() on the whole sequence.
    """
    torch.manual_seed(seed)
    B, L, R, obs_dim = 3, 90, 40, 63       # L tokens in all, the last R of them are the "rollout"
    agent = TransformerAgent(obs_dim, window=16, n_layers=2)
    obs = torch.randn(B, L, obs_dim)
    # Session changes mid-sequence, including inside the rollout
    sess = torch.zeros(B, L, dtype=torch.long)
    sess[1, 30:] = 1; sess[2, L - R - 5:] = 3; sess[2, L - 10:] = 4
    mask = torch.rand(B, L, 6) > 0.3
    mask[..., 0] = True
    with torch.no_grad():
        full_dist, full_value = agent.forward_seq(obs, sess, mask)
        # Small capacity, so the cache has to move its contents to the front along the way
        cache = agent.empty_cache(B, capacity=agent.window - 1 + R + 1)
        for t in range(L):
            if t == L - R:
                cache.reserve(R)  # as in training: room for the rollout, then snapshot
                rollout_start_cache = cache.snapshot()
            dist, value, cache = agent.step(obs[:, t], sess[:, t], mask[:, t], cache)
            assert torch.allclose(dist.logits, full_dist.logits[:, t], atol=1e-5), t
            assert torch.allclose(value, full_value[:, t], atol=1e-5), t
        roll_dist, roll_value = agent.forward_seq(obs[:, -R:], sess[:, -R:], mask[:, -R:], cache=rollout_start_cache)
        assert torch.allclose(roll_dist.logits, full_dist.logits[:, -R:], atol=1e-5)
        assert torch.allclose(roll_value, full_value[:, -R:], atol=1e-5)
    print("step() and forward_seq() after a cache both match forward_seq() on the full sequence")


if __name__ == "__main__":
    test_equivalence()
