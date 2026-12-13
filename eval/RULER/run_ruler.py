"""RULER predictions for one model and one method, ported from FastKV's RULER evaluation.

The prompt is FastKV's: each data row's input through the model's chat template, with no
answer prefix, and at most 64 output tokens per task (config/dataset2maxlen.json).
Writes results/<context_length>/<task>/<run name>.json, one line per question, and skips a
task whose file already holds every question. See README.md for the commands and config/.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from my_utils.load_model import load_model
from my_utils.naming import run_name, model_tag
from my_utils.my_generation import (my_greedy_generate_standard,
                                    my_greedy_generate_selection,
                                    two_stage_greedy_generate_selection,
                                    set_topk, set_select_layer, set_coarse_heads,
                                    set_coarse_word_snap, set_coarse_swap)
from my_baseline.fastkv.utils import set_fastkv, set_fastkv_twostage
from my_baseline.twostage.gem_filter_utils import schedule_row

# The 11 tasks FastKV evaluates, run by default. RULER's two QA tasks (SQuAD, HotpotQA) run
# with --datasets qa_1,qa_2.
DEFAULT_TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
                 "niah_multikey_2", "niah_multikey_3", "niah_multiquery",
                 "niah_multivalue", "cwe", "fwe", "vt"]


# ---------------------------------------------------------------- config
# Output token cap per task and context cap per model, as in eval/LongBench/config.
# The output cap is not part of the run name, so results from a changed cap need their own --save_dir.

def _load_config(name):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", name)) as f:
        return json.load(f)


dataset2maxlen = _load_config("dataset2maxlen.json")
model2maxlen = _load_config("model2maxlen.json")


def context_cap(model_path):
    """Context cap of the last model2maxlen key found in the model path (127500 if none)."""
    path, cap = model_path.lower(), 127500
    for key, value in model2maxlen.items():
        if key in path:
            cap = value
    return cap


# ---------------------------------------------------------------- prompt
def build_chat(tokenizer, prompt):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True)


def encode(tokenizer, prompt, max_len):
    """Token ids on the GPU. A prompt over max_len keeps its first and last max_len/2 tokens (FastKV)."""
    enc = tokenizer([prompt], padding="longest", return_tensors="pt", add_special_tokens=True)
    if enc.input_ids.shape[-1] > max_len:
        ids, half = enc.input_ids[0], max_len // 2
        prompt = (tokenizer.decode(ids[:half], skip_special_tokens=True)
                  + tokenizer.decode(ids[-half:], skip_special_tokens=True))
        enc = tokenizer(prompt, padding="longest", return_tensors="pt", add_special_tokens=True)
    enc = enc.to("cuda")
    return enc.input_ids, enc.attention_mask


# ---------------------------------------------------------------- method
def has_coarse(args):
    return args.method == "twostage" or (args.method == "fastkv" and bool(args.fastkv_coarse or args.block_schedule))


def arm_name(args):
    m = args.method
    gf = m in ("gemfilter", "twostage")
    ts_sched = m == "twostage" and args.block_schedule
    return run_name(model_tag(args.model_path), m,
                    sel=args.select_layer_idx if gf else None,
                    topk=args.topk if m != "fullkv" else None,
                    ratio=args.ratio, coarse=args.fir_select_layer if has_coarse(args) else None,
                    block=1 if ts_sched else args.coarse_block, pool=0 if ts_sched else args.coarse_block_pool,
                    schedule=args.block_schedule or None,
                    tsp=args.tsp_idx, tsp_rate=args.tsp_rate, retain_rate=args.retain_rate,
                    heads=args.coarse_heads, tmpl=True, qwin=args.coarse_qwin,
                    snap=args.coarse_word_snap, swap=args.coarse_swap)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def chunk_mlp(model, chunk):
    """Run every MLP in sequence chunks of `chunk` tokens, to fit long prompts in memory."""
    for layer in model.model.layers:
        mlp = layer.mlp
        if getattr(mlp, "_chunked", False):
            continue
        mlp._chunked = True
        inner = mlp.forward

        def fwd(x, _inner=inner):
            if x.shape[-2] <= chunk:
                return _inner(x)
            return torch.cat([_inner(x[..., i:i + chunk, :])
                              for i in range(0, x.shape[-2], chunk)], dim=-2)

        mlp.forward = fwd


def setup(model, args, ctx_len):
    """Set the per-prompt method state. The analysis drivers call this with a namespace that
    has no coarse_qwin, hence the getattr."""
    if args.method == "fullkv":
        return
    if args.method in ("gemfilter", "twostage"):
        set_select_layer(model, args.select_layer_idx)
        set_topk(model, args.topk, mode="gemfilter")
        return
    cfg = dict(tsp_idx=args.tsp_idx, tsp_rate=args.tsp_rate, retain_rate=args.retain_rate)
    qwin = getattr(args, "coarse_qwin", 32)
    if args.block_schedule:
        row = schedule_row(args.block_schedule, ctx_len)
        if ctx_len <= 8192 or row is None:
            set_fastkv(model, **cfg)
        else:
            _, ratio, block, pool = row
            set_fastkv_twostage(model, fir_select_layer=args.fir_select_layer, ratio=ratio,
                                coarse_block=block, coarse_block_pool=pool, coarse_qwin=qwin,
                                min_two_stage=0, **cfg)
    elif args.fastkv_coarse:
        set_fastkv_twostage(model, fir_select_layer=args.fir_select_layer, ratio=args.ratio,
                            coarse_block=args.coarse_block, coarse_block_pool=args.coarse_block_pool,
                            coarse_qwin=qwin, **cfg)
    else:
        set_fastkv(model, **cfg)


def generate(model, tokenizer, args, ids, mask, max_gen):
    if args.method == "gemfilter":
        return my_greedy_generate_selection(ids, mask, model, tokenizer, max_gen_len=max_gen,
                                            select_layer_idx=args.select_layer_idx)
    if args.method == "twostage":
        return two_stage_greedy_generate_selection(
            ids, mask, model, tokenizer, max_gen_len=max_gen, select_layer_idx=args.select_layer_idx,
            ratio=args.ratio, fir_select_layer=args.fir_select_layer, coarse_block=args.coarse_block,
            coarse_block_pool=args.coarse_block_pool, coarse_block_schedule=args.block_schedule or None,
            coarse_qwin=args.coarse_qwin)
    return my_greedy_generate_standard(ids, mask, model, tokenizer, max_gen_len=max_gen)


# ---------------------------------------------------------------- run
def run_task(model, tokenizer, args, task):
    data_file = os.path.join(args.data_dir, str(args.context_length), f"{task}.jsonl")
    with open(data_file, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    prompts = [build_chat(tokenizer, r["input"]) for r in rows]

    name = arm_name(args)
    out_dir = os.path.join(args.save_dir, str(args.context_length), task)
    out_path = os.path.join(out_dir, f"{name}.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = sum(1 for _ in f)
        if done == len(rows):
            print(f"  skip {task} / {name}: {done} samples already there")
            return
        print(f"  redo {task} / {name}: stale file with {done} samples")
        os.remove(out_path)
    os.makedirs(out_dir, exist_ok=True)

    max_len, max_gen = context_cap(args.model_path), dataset2maxlen[task]
    print(f"  {len(rows)} questions, longest {max(r['length'] for r in rows)} tokens, "
          f"context cap {max_len}, output cap {max_gen}")
    with open(out_path, "w") as fout:
        for row, prompt in tqdm(list(zip(rows, prompts)), desc=f"{task} / {name}", ncols=100):
            ids, mask = encode(tokenizer, prompt, max_len)
            setup(model, args, ids.shape[-1])
            pred = generate(model, tokenizer, args, ids, mask, max_gen)
            torch.cuda.empty_cache()
            fout.write(json.dumps({"prompt": prompt, "input": row["input"], "answers": row["outputs"],
                                   "pred": pred, "length": row["length"]}) + "\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=f"{ROOT}/eval/RULER/data",
                   help="RULER data folder, holding <context_length>/<task>.jsonl")
    p.add_argument("--save_dir", type=str, default=f"{ROOT}/eval/RULER/results", help="output folder")
    p.add_argument("--model_path", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct",
                   help="Hugging Face model id or local path")
    p.add_argument("--context_length", type=int, default=8192, help="8192, 16384, 32768, 65536 or 100000")
    p.add_argument("--datasets", type=str, default="",
                   help="comma-separated tasks (default: the 11 FastKV tasks; qa_1 and qa_2 also exist)")
    p.add_argument("--chunk_mlp", type=int, default=0,
                   help="run the MLP in chunks of this many tokens (0 = off); needed above 64K on a 32 GB GPU")

    p.add_argument("--method", type=str, default="fastkv", choices=["fullkv", "fastkv", "gemfilter", "twostage"])
    p.add_argument("--select_layer_idx", type=int, default=13, help="GemFilter selection layer")
    p.add_argument("--topk", type=int, default=1024, help="KV cache size for gemfilter / twostage")
    p.add_argument("--tsp_idx", type=int, default=15, help="FastKV TSP layer")
    p.add_argument("--tsp_rate", type=float, default=0.2, help="FastKV: fraction of tokens kept after the TSP layer")
    p.add_argument("--retain_rate", type=float, default=0.1,
                   help="FastKV: fraction of the prompt kept in each layer's KV cache")

    p.add_argument("--block_schedule", type=str, default="", choices=["", "v1", "fastkv_v1"],
                   help="pick ratio, block and pool from the prompt length ('v1' for twostage, 'fastkv_v1' for fastkv)")
    p.add_argument("--fastkv_coarse", action="store_true", help="add the coarse stage before FastKV's TSP layer")
    p.add_argument("--fir_select_layer", type=int, default=4, help="coarse selection layer")
    p.add_argument("--ratio", type=float, default=1.65, help="coarse stage keeps n/ratio tokens")
    p.add_argument("--coarse_block", type=int, default=4, help="coarse stage block size (1 = token-level)")
    p.add_argument("--coarse_block_pool", type=int, default=0, help="coarse stage block pooling width")
    p.add_argument("--coarse_heads", type=str, default="all", choices=["all", "lowhalf"],
                   help="heads the coarse stage scores with ('lowhalf' = the half whose q.k weights sit most in the slow RoPE pairs)")
    p.add_argument("--coarse_qwin", type=int, default=16,
                   help="coarse stage scores with the mean of the last N pre-RoPE queries")
    p.add_argument("--coarse_word_snap", action="store_true",
                   help="coarse stage keeps whole words: a kept span never ends inside a UUID, number or identifier")
    p.add_argument("--coarse_swap", type=int, default=0,
                   help="coarse stage gives up N%% of the prompt (its lowest-ranked blocks) and refills as much from the blocks it dropped, ranked by the per-query max score; the total kept is unchanged")
    args = p.parse_args()

    coarse_flags = args.coarse_heads != "all" or args.coarse_qwin != 16 or args.coarse_word_snap or args.coarse_swap
    if coarse_flags and not has_coarse(args):
        p.error("--coarse_heads / --coarse_qwin / --coarse_word_snap / --coarse_swap need a coarse stage "
                "(twostage, or fastkv with --fastkv_coarse / --block_schedule)")
    return args


def main():
    args = parse_args()
    set_seed(42)
    model, tokenizer = load_model(args.model_path, modified=None if args.method == "fullkv" else args.method,
                                  torch_dtype=torch.float16, flash_attention_2=True)
    model.eval()
    if args.chunk_mlp:
        chunk_mlp(model, args.chunk_mlp)
    if args.method in ("twostage", "fastkv"):
        set_coarse_heads(model, args.coarse_heads)
        if args.coarse_word_snap:
            set_coarse_word_snap(model, tokenizer)
        if args.coarse_swap:
            set_coarse_swap(model, args.coarse_swap)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tasks = [d.strip() for d in args.datasets.split(",") if d.strip()] or DEFAULT_TASKS
    for i, task in enumerate(tasks):
        print(f"Working on {task} - {i}/{len(tasks)}")
        run_task(model, tokenizer, args, task)


if __name__ == "__main__":
    main()
