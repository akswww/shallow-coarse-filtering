import warnings

warnings.filterwarnings("ignore")

import torch
from transformers.cache_utils import DynamicCache

from my_baseline.twostage.gem_filter_utils import scheduled_ratio_for

def get_layer_context(model, tokenizer, input_ids, layer_idx, print_context=False,
                      return_idx=False):
    decoder_layer = model.model.layers[layer_idx]
    idx = decoder_layer.self_attn.indecies[0, 0, :]
    values, _ = torch.sort(idx)
    values = values.to('cuda:0')
    new_input_ids = input_ids.gather(0, values)
    if print_context:
        print(tokenizer.decode(new_input_ids))
    if return_idx:
        return new_input_ids.unsqueeze(0), values
    return new_input_ids.unsqueeze(0)

def reduce_layer(model, layer_idx):
    original_layers = model.model.layers
    model.model.layers = model.model.layers[:layer_idx+1]
    return model, original_layers

def recover_layer(model, layers):
    model.model.layers = layers
    return model

def set_topk(model, topk, mode='gemfilter'):
    decoder_layers = model.model.layers
    for i in range(len(decoder_layers)):
        if mode in ('gemfilter', 'twostage'):
            decoder_layers[i].self_attn.topk = topk
        elif mode == 'snapkv':
            decoder_layers[i].self_attn.config.max_capacity_prompt = topk 
        elif mode == 'h2o':
            recent_size = decoder_layers[i].self_attn.kv_cache.recent_size
            decoder_layers[i].self_attn.kv_cache.hh_size = topk - recent_size
            decoder_layers[i].self_attn.kv_cache.cache_max_size = topk
        else:
            raise NotImplementedError
    return

def set_coarse_heads(model, rule='all'):
    assert rule in ('all', 'lowhalf')
    for layer in model.model.layers:
        layer.self_attn.select_head_rule = rule
    return

def word_start_table(tokenizer):
    special = set(getattr(tokenizer, "added_tokens_decoder", {}).keys()) | set(tokenizer.all_special_ids)
    lead, trail = [], []
    for i in range(len(tokenizer)):
        t = tokenizer.decode([i])
        sp = i in special or t == ""
        lead.append(sp or t[0].isspace())
        trail.append(sp or t[-1].isspace())
    return torch.tensor([lead, trail], dtype=torch.bool).t().contiguous()


def word_starts(input_ids, table):
    t = table.to(input_ids.device)[input_ids]
    ws = t[:, 0].clone()
    ws[1:] |= t[:-1, 1]
    ws[0] = True
    return ws


def set_coarse_swap(model, pct=0):
    for layer in model.model.layers:
        layer.self_attn.select_swap = int(pct) / 100
    return

def set_coarse_word_snap(model, tokenizer, cap=48):
    # cap > 0: the coarse stage keeps whole words (see snap_to_words); cap = 0 turns it off
    for layer in model.model.layers:
        layer.self_attn.select_word_snap = int(cap)
    if not cap or getattr(model, "_word_snap_hook", None) is not None:
        return
    table = word_start_table(tokenizer)

    def grab(mod, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is not None and ids.shape[-1] > 1:
            ws = word_starts(ids[0], table)
            for layer in model.model.layers:
                layer.self_attn.select_word_start = ws
    model._word_snap_hook = model.model.register_forward_pre_hook(grab, with_kwargs=True)
    return


def set_coarse_scoring(model, pre_rope, qwin=None, fk_min=None, detrend_div=None, tail_min=None,
                       block=None, block_pool=None, block_schedule=None):
    knobs = {'select_qwin': qwin, 'select_fk_min': fk_min,
             'select_detrend_div': detrend_div, 'select_tail_min': tail_min,
             'select_block': block, 'select_block_pool': block_pool,
             'select_block_schedule': block_schedule}
    for layer in model.model.layers:
        layer.self_attn.select_pre_rope = pre_rope
        for name, value in knobs.items():
            if value is not None:
                setattr(layer.self_attn, name, value)
    return

def set_select_mode(model, mode):
    decoder_layers = model.model.layers
    for i in range(len(decoder_layers)):
        decoder_layers[i].self_attn.select_mode = mode
    return

def set_select_layer(model, select_layer_idx):
    if select_layer_idx is None:
        select_layer_idx = model.model.layers[0].self_attn.select_layer_idx
    else:
        decoder_layers = model.model.layers
        for i in range(len(decoder_layers)):
            decoder_layers[i].self_attn.select_layer_idx = select_layer_idx
    return select_layer_idx

@torch.no_grad()
def my_greedy_generate(model, tokenizer, pred_token_idx, past_key_values, max_gen_len,
                       free_each_step=False):
    generated_ids = [pred_token_idx.item()]
    for step in range(max_gen_len):
        outputs = model(
            input_ids=pred_token_idx,
            past_key_values=past_key_values,
        )
        past_key_values = outputs.past_key_values
        pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
        if free_each_step:
            del outputs
            torch.cuda.empty_cache()
        if pred_token_idx == tokenizer.eos_token_id:
            break
        generated_ids.append(pred_token_idx.item())
    return generated_ids


@torch.no_grad()
def my_greedy_generate_selection(input_ids, attn_mask, model, tokenizer, max_gen_len=50, select_layer_idx=None, print_context=False, strip=True):
    set_select_mode(model, True)
    select_layer_idx = set_select_layer(model, select_layer_idx)
    model, original_layers = reduce_layer(model, select_layer_idx)
    _ = model(input_ids, attention_mask=attn_mask, output_last_logits_only=True)

    new_input_ids = get_layer_context(
        model, tokenizer, input_ids[0], select_layer_idx,
        print_context=print_context)
    model = recover_layer(model, original_layers)

    set_select_mode(model, False)
    outputs = model(new_input_ids, attention_mask=attn_mask, output_last_logits_only=True)

    past_key_values = outputs.past_key_values
    pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)

    output_ids = my_greedy_generate(model, tokenizer, pred_token_idx, past_key_values,
                                    max_gen_len=max_gen_len)
    response = tokenizer.decode(output_ids, skip_special_tokens=True)
    if strip:
        response = response.strip()
    return response

@torch.no_grad()
def two_stage_greedy_generate_selection(input_ids, attn_mask, model, tokenizer, max_gen_len=50, select_layer_idx=None, fir_select_layer = 4, ratio = 2, coarse_pre_rope=True, coarse_qwin=None, coarse_fk_min=None, coarse_detrend_div=None, coarse_tail_min=None, coarse_block=None, coarse_block_pool=None, coarse_block_schedule=None, min_two_stage=8192, print_context=False, strip=True):
    set_select_mode(model, True)
    select_layer_idx = set_select_layer(model, select_layer_idx)
    topk = model.model.layers[0].self_attn.topk
    n = input_ids.shape[-1]

    set_coarse_scoring(model, coarse_pre_rope, coarse_qwin,
                       coarse_fk_min, coarse_detrend_div, coarse_tail_min,
                       coarse_block, coarse_block_pool, coarse_block_schedule)
    ratio = scheduled_ratio_for(model, n, ratio)

    if n > max(ratio * topk * 2, min_two_stage):
        print("Use two-stage selection")
        text_count = int(n / ratio)
        set_select_layer(model, fir_select_layer)
        set_topk(model, text_count)
        model, original_layers = reduce_layer(model, fir_select_layer)

        _ = model(input_ids, attention_mask=attn_mask, output_last_logits_only=True)
        mid_input_ids = get_layer_context(
            model, tokenizer, input_ids[0], fir_select_layer, print_context=False)
        model = recover_layer(model, original_layers)
        mid_attn_mask = torch.ones_like(mid_input_ids)
    else:
        mid_input_ids, mid_attn_mask = input_ids, attn_mask

    set_coarse_scoring(model, False)
    set_select_layer(model, select_layer_idx)
    set_topk(model, topk)
    model, original_layers = reduce_layer(model, select_layer_idx)

    _ = model(mid_input_ids, attention_mask=mid_attn_mask,
              output_last_logits_only=True)
    new_input_ids = get_layer_context(
        model, tokenizer, mid_input_ids[0], select_layer_idx,
        print_context=print_context)
    model = recover_layer(model, original_layers)

    set_select_mode(model, False)
    outputs = model(new_input_ids, attention_mask=torch.ones_like(new_input_ids),
                    output_last_logits_only=True)

    past_key_values = outputs.past_key_values
    pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)

    output_ids = my_greedy_generate(model, tokenizer, pred_token_idx, past_key_values,
                                    max_gen_len=max_gen_len)
    response = tokenizer.decode(output_ids, skip_special_tokens=True)
    if strip:
        response = response.strip()
    return response

@torch.no_grad()
def my_greedy_generate_standard(input_ids, attn_mask, model, tokenizer, max_gen_len=50, strip=True):
    outputs = model(input_ids, attention_mask=attn_mask, output_last_logits_only=True)

    past_key_values = outputs.past_key_values
    pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)

    output_ids = my_greedy_generate(model, tokenizer, pred_token_idx, past_key_values, max_gen_len=max_gen_len)
    response = tokenizer.decode(output_ids, skip_special_tokens=True)
    if strip:
        response = response.strip()
    return response
