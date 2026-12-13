import torch
import time
import torch.nn.functional as F
import torch.nn as nn
import math

from typing import List


from typing import List, Optional, Tuple
from transformers.cache_utils import Cache

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class FastKVCluster():
    def __init__(self, window_size=8, kernel_size=7, pooling='avgpool',
                 tsp_layer=False, tsp_rate=0.25, retain_rate=0.25):
        self.window_size = window_size
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.tsp_layer = tsp_layer
        self.tsp_rate = tsp_rate
        self.retain_rate = retain_rate

        self.max_capacity_prompt = 0
        self.tsp_length = 0

        self.abs_ref = {}

    def update_kv(self, key_states, query_states, value_states, attention_mask, num_key_value_groups, layer_idx):
        assert key_states.shape[-2] == query_states.shape[-2]
        bsz, num_heads, q_len, head_dim = query_states.shape

        if layer_idx == 0:
            self.abs_ref['n'] = q_len
        budget_ref = self.abs_ref.get('n', q_len)

        self.max_capacity_prompt = int(budget_ref * self.retain_rate)

        if q_len < self.max_capacity_prompt or self.max_capacity_prompt <= self.window_size:
            avg_indices = None
            return key_states, value_states, avg_indices
        else:
            key_states_temp = repeat_kv(key_states, num_key_value_groups)
            attn_weights = torch.matmul(query_states[..., -self.window_size:, :], key_states_temp.transpose(2, 3)) / math.sqrt(head_dim)
            mask = torch.full((self.window_size, self.window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
            mask = mask.to(attn_weights.device)
            attention_mask = mask[None, None, :, :]

            attn_weights[:, :, -self.window_size:, -self.window_size:] += attention_mask

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights_sum = attn_weights[:, :, -self.window_size:, : -self.window_size].sum(dim = -2)
            if self.pooling == 'avgpool':
                attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            elif self.pooling == 'maxpool':
                attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            else:
                raise ValueError('Pooling method not supported')

            attn_cache = attn_cache.view(bsz, -1, num_key_value_groups, q_len-self.window_size).sum(dim=-2)
            indices = attn_cache.topk(self.max_capacity_prompt - self.window_size, dim=-1).indices
            indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)

            k_past_compress = key_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            v_past_compress = value_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            k_cur = key_states[:, :, -self.window_size:, :]
            v_cur = value_states[:, :, -self.window_size:, :]
            key_states = torch.cat([k_past_compress, k_cur], dim = 2)
            value_states = torch.cat([v_past_compress, v_cur], dim = 2)

            if self.tsp_layer:
                self.tsp_length = int(budget_ref * self.tsp_rate)

            if self.tsp_layer and (q_len > self.tsp_length) \
                    and (self.tsp_length > self.window_size):
                tsp_indices = attn_cache.sum(dim=-2).topk(self.tsp_length - self.window_size, dim=-1).indices
                window_indices = torch.arange(q_len - self.window_size, q_len, device=tsp_indices.device).unsqueeze(0).repeat(bsz,1)
                tsp_indices = torch.cat([tsp_indices, window_indices], dim=-1)
                tsp_indices, _ = torch.sort(tsp_indices, dim=1)
            else:
                tsp_indices = None

            return key_states, value_states, tsp_indices


def init_fastkv(self):
    self.kv_cluster = FastKVCluster()


def init_coarse(self):
    self.coarse_layer = False
    self.coarse_ratio = 1.65
    self.min_two_stage = 8192
    self.select_qwin = 32
    self.select_fk_min = 256
    self.select_detrend_div = 10
    self.select_tail_min = 256
    self.select_block = 1
    self.select_head_rule = 'all'


def set_fastkv_twostage(model, fir_select_layer=4, ratio=1.65, coarse_block=128,
                        coarse_qwin=32, coarse_fk_min=256, coarse_detrend_div=10,
                        coarse_tail_min=256, min_two_stage=8192,
                        coarse_block_pool=0, coarse_block_schedule=None,
                        **fastkv_kwargs):
    set_fastkv(model, **fastkv_kwargs)
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        attn.coarse_layer = (i == fir_select_layer)
        attn.coarse_ratio = ratio
        attn.min_two_stage = min_two_stage
        attn.select_qwin = coarse_qwin
        attn.select_fk_min = coarse_fk_min
        attn.select_detrend_div = coarse_detrend_div
        attn.select_tail_min = coarse_tail_min
        attn.select_block = coarse_block
        attn.select_block_pool = coarse_block_pool
        attn.select_block_schedule = coarse_block_schedule
    assert fir_select_layer < fastkv_kwargs.get('tsp_idx', 15), \
        'the coarse point has to come before the TSP layer'
    return


def set_fastkv(model, tsp_idx=15, tsp_rate=0.2, retain_rate=0.1,
               window_size=8, kernel_size=7, pooling='maxpool'):
    abs_ref = {}
    for i, layer in enumerate(model.model.layers):
        c = layer.self_attn.kv_cluster
        c.window_size = window_size
        c.kernel_size = kernel_size
        c.pooling = pooling
        c.tsp_rate = tsp_rate
        c.retain_rate = retain_rate
        c.tsp_layer = (i == tsp_idx)
        c.abs_ref = abs_ref
    return
