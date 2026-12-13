import math
import torch
from torch import nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Union
from transformers.cache_utils import Cache, DynamicCache, StaticCache
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, apply_rotary_pos_emb,repeat_kv
from transformers.modeling_flash_attention_utils import _flash_attention_forward
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
from .gem_filter_utils import find_context


class QwenselectAttention(Qwen2Attention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()
        self.reset()
        self.topk = 1024
        self.select_layer_idx = 14
        self.select_mode = False
        self.select_pre_rope = False
        self.select_qwin = 32
        self.select_fk_min = 256
        self.select_detrend_div = 10
        self.select_tail_min = 256
        self.select_block = 1
        self.select_block_pool = 0
        self.select_block_schedule = None
        self.select_head_rule = 'all'
        
    def reset(self):
        self.indecies = None
        return
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz , qlen ,_= hidden_states.size()
        
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        query_states = query_states.view(
            bsz, qlen , self.num_heads , self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz , qlen, self.num_key_value_heads , self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, qlen , self.num_key_value_heads , self.head_dim
        ).transpose(1 , 2)
        
        
        kv_seq_len = key_states.shape[2]
        if past_key_value is not None:
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len,self.layer_idx)
        cos, sin = self.rotary_emb(key_states,seq_len = self.rotary_emb.max_seq_len_cached)
        
        if self.select_mode and self.select_pre_rope and self.layer_idx == self.select_layer_idx:
            q_pre, k_pre = query_states , key_states
        else:
            q_pre = k_pre = None
            
        query_states, key_states = apply_rotary_pos_emb(query_states,key_states,cos , sin, position_ids)
        if self.select_mode:
            self.reset()
            find_context(self, query_states,key_states,q_pre=q_pre,k_pre=k_pre)
        
        if not self.select_mode and past_key_value is not None:
             cache_kwargs = {"sin": sin, "cos": cos,
                            "cache_position": cache_position}
             key_states, value_states = past_key_value.update(
                        key_states, value_states, self.layer_idx, cache_kwargs)
        
        attn_output, attn_weights = self.flash_softmax(
            query_states, key_states, value_states, attention_mask, qlen, position_ids)
        attn_output = attn_output.reshape(bsz, qlen, -1).contiguous()

        attn_output = self.o_proj(attn_output)
        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value
        
    def flash_softmax(self, query_states, key_states, value_states, attention_mask, q_len, position_ids):
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        input_dtype = query_states.dtype
        if input_dtype == torch.float32:
            query_states = query_states.to(torch.float16)
            key_states = key_states.to(torch.float16)
            value_states = value_states.to(torch.float16)

        attn_output = _flash_attention_forward(
            query_states,
            key_states,
            value_states,
            attention_mask,
            q_len,
            dropout=0.0,
            sliding_window=getattr(self, "sliding_window", None),
            use_top_left_mask=self._flash_attn_uses_top_left_mask,
            is_causal=True,
        )
        if input_dtype == torch.float32:
            attn_output = attn_output.to(torch.float32)
        return attn_output, None
