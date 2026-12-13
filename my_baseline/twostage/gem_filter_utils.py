import os
import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import repeat_kv


def standard_dis_index(data, queries, k, norm=1, pool=False, kernel_size=5, sum_over_heads=False):
    inner_product = torch.matmul(queries, data.transpose(-1, -2))
    inner_product = inner_product[:, :, 0, :]
    if sum_over_heads:
        inner_product = torch.sum(inner_product, dim=1, keepdim=True)
    if pool:
        inner_product = F.avg_pool1d(
            inner_product, kernel_size=kernel_size, padding=kernel_size//2, stride=1)
    top_k = torch.topk(inner_product, k, dim=-1)
    indices = top_k.indices
    distances = top_k.values
    if norm != 1:
        distances = distances / norm
    return distances, indices


def moving_average(s, w):
    n = s.shape[0]
    w = max(1, min(w, n))
    cs = torch.cat([s.new_zeros(1), s.cumsum(0)])
    pos = torch.arange(n, device=s.device)
    lo = (pos - w // 2).clamp(0, n)
    hi = (pos - w // 2 + w).clamp(0, n)
    return (cs[hi] - cs[lo]) / (hi - lo).clamp(min=1)

BLOCK_SCHEDULES = {
    "v1":        ((12000, 1.65, 4, 2),
                  (10 ** 9, 1.65, 8, 2)),
    "fastkv_v1": ((12000, 1.10, 4, 0),
                  (32000, 1.20, 8, 2),
                  (64000, 1.50, 8, 2),
                  (10 ** 9, 1.65, 4, 4)),
}


def schedule_row(name, n):
    for row in BLOCK_SCHEDULES[name]:
        if n <= row[0]:
            return row
    return None


def _schedule_row(self, n):
    name = getattr(self, "select_block_schedule", None)
    if not name:
        return None
    return schedule_row(name, n)


def scheduled_ratio(self, n, default):
    row = _schedule_row(self, n)
    return default if row is None or row[1] is None else row[1]


def scheduled_ratio_for(model, n, default):
    return scheduled_ratio(model.model.layers[0].self_attn, n, default)


def scheduled_block(self, n):
    fixed = (max(1, int(self.select_block)),
             int(getattr(self, "select_block_pool", 0)))
    row = _schedule_row(self, n)
    return fixed if row is None else (row[2], row[3])


def block_select(s, keep, block, pool=0):
    n = s.shape[0]
    nb, rem = divmod(n, block)
    blk = s[:nb * block].view(nb, block).mean(dim=1) if nb else s.new_empty(0)
    if rem:
        blk = torch.cat([blk, s[nb * block:].mean().view(1)])
        nb += 1
    budget = max(1, min(keep // block, nb))
    if pool:
        k = 2 * int(pool) + 1
        blk_rank = F.max_pool1d(blk.view(1, 1, -1), kernel_size=k, stride=1,
                                padding=int(pool)).view(-1)[:nb]
        blk_idx = torch.topk(blk_rank, budget).indices
    else:
        blk_idx = torch.topk(blk, budget).indices

    offs = torch.arange(block, device=s.device)
    idx = (blk_idx.view(-1, 1) * block + offs).view(-1)
    return idx[idx < n]


def lowfreq_heads(self):
    if getattr(self, "_lowfreq_heads", None) is None:
        H, KV, d = self.num_heads, self.num_key_value_heads, self.head_dim
        wq = self.q_proj.weight.detach().cpu().float().view(H, d, -1)
        wk = self.k_proj.weight.detach().cpu().float().view(KV, d, -1)
        eq = wq[:, :d // 2].pow(2).sum(-1) + wq[:, d // 2:].pow(2).sum(-1)
        ek = wk[:, :d // 2].pow(2).sum(-1) + wk[:, d // 2:].pow(2).sum(-1)
        c = (eq * ek.repeat_interleave(H // KV, dim=0)).sqrt()
        low = c[:, d // 4:].sum(-1) / c.sum(-1)
        self._lowfreq_heads = torch.argsort(low, descending=True)[:H // 2].tolist()
    return self._lowfreq_heads


def snap_to_words(idx, n, word_start, cap=48):
    dev = idx.device
    ws = word_start.to(dev).bool().clone()
    assert ws.shape[0] == n, (ws.shape[0], n)
    pos = torch.arange(n, device=dev)
    last = torch.cummax(torch.where(ws, pos, torch.zeros_like(pos)), 0).values
    ws |= (pos - last) % int(cap) == 0
    wid = torch.cumsum(ws.long(), 0) - 1
    kept = torch.zeros(int(wid[-1]) + 1, dtype=torch.bool, device=dev)
    kept[wid[idx.view(-1)]] = True
    return torch.nonzero(kept[wid]).view(1, 1, -1)


def _maybe_snap(self, idx, n):
    cap = int(getattr(self, "select_word_snap", 0) or 0)
    if not cap:
        return idx
    ws = getattr(self, "select_word_start", None)
    if ws is None:
        raise RuntimeError("word snap is on but no word starts were set for this prompt")
    return snap_to_words(idx, n, ws, cap)


def swap_score(self, q_pre, k, w, n):
    lowhalf = getattr(self, "select_head_rule", "all") == "lowhalf"
    hs = lowfreq_heads(self) if lowhalf else list(range(k.shape[1]))
    qw = q_pre[:, hs, -w:, :].float()[0]
    raw = torch.einsum("hwd,hnd->hwn", qw, k[0, hs]) / qw.shape[-1] ** 0.5
    pos = torch.arange(n, device=raw.device)
    z = (raw - raw.mean(-1, keepdim=True)) / raw.std(-1, keepdim=True)
    s = z.masked_fill(pos[None] > pos[n - w:, None], float("-inf")).max(1).values.sum(0)
    s = F.avg_pool1d(s.view(1, 1, -1), kernel_size=5, stride=1, padding=2).view(-1)[:n]
    div = self.select_detrend_div
    return s - moving_average(s, n // div) if div else s


def refill_blocks(rest, s2, n_fill, fk, m, block, pool):
    dev = rest.device
    kept = torch.zeros(m, dtype=torch.bool, device=dev)
    kept[rest - fk] = True
    nb = -(-m // block)
    padn = nb * block - m
    kb = F.pad(kept.float(), (0, padn)).view(nb, block).amax(1) > 0
    blk = F.pad(s2[fk:fk + m], (0, padn), value=float("nan")).view(nb, block).nanmean(1)
    rank = (F.max_pool1d(blk.view(1, 1, -1), 2 * int(pool) + 1, 1, int(pool)).view(-1)
            if pool else blk.clone())
    rank[kb] = float("-inf")
    k_fill = min(n_fill // block, int((~kb).sum()))
    if k_fill <= 0:
        return rest
    bi = torch.topk(rank, k_fill).indices
    extra = (bi.view(-1, 1) * block + torch.arange(block, device=dev)).view(-1)
    return torch.cat([rest, extra[extra < m] + fk])


def coarse_select(self, q_pre, k_pre, k_budget):
    w = min(self.select_qwin, q_pre.shape[2])
    k = repeat_kv(k_pre, self.num_key_value_groups).float()
    q = q_pre[:, :, -w:, :].mean(dim=2).float()
    n = k.shape[2]
    if getattr(self, "select_head_rule", "all") == "lowhalf":
        hs = lowfreq_heads(self)
        s = torch.einsum('bhd,bhnd->bhn', q[:, hs], k[:, hs])[0].sum(0)
    else:
        s = torch.einsum('bhd,bhnd->bn', q, k)[0]
    s = F.avg_pool1d(s.view(1, 1, -1), kernel_size=5, stride=1,
                     padding=2).view(-1)[:n]
    div = self.select_detrend_div
    if div:
        s = s - moving_average(s, n // div)
    fk = max(0, min(int(self.select_fk_min), n))
    tl = max(0, min(int(self.select_tail_min), n - fk))
    keep = min(k_budget - fk - tl, n - fk - tl)
    n_swap = int(float(getattr(self, "select_swap", 0) or 0) * n)
    if n_swap >= keep:
        n_swap = 0
    keep -= n_swap
    if keep > 0:
        mid = s[fk:n - tl] if tl else s[fk:]
        block, pool = scheduled_block(self, n)
        if os.environ.get("COARSE_TRACE"):
            print(f"[coarse] n={n} layer={self.layer_idx} "
                  f"sched={getattr(self, 'select_block_schedule', None)} "
                  f"block={block} pool={pool} budget={k_budget}", flush=True)
        if block == 1:
            rest = torch.topk(mid, keep).indices + fk
        else:
            rest = block_select(mid, keep, block, pool) + fk
        if n_swap:
            rest = refill_blocks(rest, swap_score(self, q_pre, k, w, n), n_swap,
                                 fk, n - fk - tl, block, pool)
        dev = rest.device
        return _maybe_snap(self, torch.cat([torch.arange(fk, device=dev), rest,
                                            torch.arange(n - tl, n, device=dev)]).view(1, 1, -1), n)
    return _maybe_snap(self, torch.topk(s, k_budget).indices.view(1, 1, -1), n)


def find_context(self, query_states, key_states, print_idx_dis=False, q_pre=None, k_pre=None):
    b, h, n, d = key_states.shape
    if self.indecies is None and self.layer_idx == self.select_layer_idx:
        assert b == 1
        k_budget = min(self.topk, n)
        if q_pre is not None:
            self.indecies = coarse_select(self, q_pre, k_pre, k_budget)
            return
        key_states_repeat = repeat_kv(
            key_states, self.num_key_value_groups)
        query_last_states = query_states[:, :, -1:, :]
        _, indices = standard_dis_index(key_states_repeat, query_last_states,
                                        k_budget, pool=True, sum_over_heads=True)
        self.indecies = indices
        if print_idx_dis:
            print(self.layer_idx, torch.min(torch.abs(indices-62383)))
    return
