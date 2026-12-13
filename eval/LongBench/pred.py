import os
from datasets import load_dataset
import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import numpy as np
import random
import argparse
import torch.multiprocessing as mp
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from my_utils.my_generation import set_topk, set_coarse_heads, set_coarse_word_snap, set_coarse_swap, my_greedy_generate_selection, my_greedy_generate_standard, two_stage_greedy_generate_selection
from my_baseline.fastkv.utils import set_fastkv, set_fastkv_twostage
from my_utils.load_model import load_model
from my_utils.naming import run_name, METHODS

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None, choices=[
        "llama-3.1-8b-instruct", "llama-3.1-8b-instruct-gemfilter", "llama-3.1-8b-instruct-twostage", "llama-3.1-8b-instruct-snapkv", "llama-3.1-8b-instruct-h2o","ministral-8b-instruct-2410", "ministral-8b-instruct-2410-gemfilter", "ministral-8b-instruct-2410-twostage", "ministral-8b-instruct-2410-snapkv", "ministral-8b-instruct-2410-h2o",
        "llama-3.1-8b-instruct-fastkv", "ministral-8b-instruct-2410-fastkv",
        "qwen2.5-7b-instruct-1m", "qwen2.5-7b-instruct-1m-gemfilter", "qwen2.5-7b-instruct-1m-twostage","qwen2.5-7b-instruct-1m-fastkv"], help='<model> for full KV, or <model>-<method>')
    parser.add_argument('--topk', type=int, default=None, help='KV cache size for gemfilter / twostage')
    parser.add_argument('--select_layer_idx', type=int, default=None, help='GemFilter selection layer')
    parser.add_argument('--ratio', type=float, default=1.65,
                        help='coarse stage keeps n/ratio tokens')
    parser.add_argument('--fir_select_layer', type=int, default=4,
                        help='coarse selection layer')
    parser.add_argument('--coarse_block_pool', type=int, default=0,
                        help='coarse stage block pooling width')
    parser.add_argument('--chat_template', action='store_true',
                        help="wrap the prompt in the model's chat template")
    parser.add_argument('--datasets', type=str, default='',
                        help='comma-separated subset of the 16 datasets')
    parser.add_argument('--block_schedule', type=str, default='',
                        choices=['', 'v1', 'fastkv_v1'],
                        help="pick ratio, block and pool from the prompt length ('v1' for twostage, 'fastkv_v1' for --fastkv_coarse)")
    parser.add_argument('--coarse_block', type=int, default=1,
                        help='coarse stage block size (1 = token-level)')
    parser.add_argument('--tsp_idx', type=int, default=15,
                        help='FastKV TSP layer')
    parser.add_argument('--tsp_rate', type=float, default=0.2,
                        help='FastKV: fraction of tokens kept after the TSP layer')
    parser.add_argument('--retain_rate', type=float, default=0.1,
                        help="FastKV: fraction of the prompt kept in each layer's KV cache")
    parser.add_argument('--fastkv_coarse', action='store_true',
                        help="add the coarse stage before FastKV's TSP layer")
    parser.add_argument('--coarse_heads', type=str, default='all', choices=['all', 'lowhalf'],
                        help="heads the coarse stage scores with ('lowhalf' = the half whose q.k weights sit most in the slow RoPE pairs)")
    parser.add_argument('--coarse_qwin', type=int, default=16,
                        help='coarse stage scores with the mean of the last N pre-RoPE queries')
    parser.add_argument('--coarse_word_snap', action='store_true',
                        help='coarse stage keeps whole words: a kept span never ends inside a UUID, number or identifier')
    parser.add_argument('--coarse_swap', type=int, default=0,
                        help='coarse stage gives up N%% of the prompt (its lowest-ranked blocks) and refills as much from the blocks it dropped, ranked by the per-query max score; the total kept is unchanged')
    return parser.parse_args(args)

def build_chat(tokenizer, prompt, model_name, chat_template=False):
    if chat_template:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
    return prompt


def get_pred(rank, world_size, data, max_length, max_gen, prompt_format, dataset, model_name, model2path, out_path, topk, select_layer_idx, ratio, coarse_block, fir_select_layer, fastkv_cfg=None,
             chat_template=False, coarse_pool=0, block_schedule='', coarse_heads='all',
             coarse_qwin=32, word_snap=False, coarse_swap=0):
    model, tokenizer, modified = load_model_and_tokenizer(
        model2path[model_name], model_name)
    if modified in ('twostage', 'fastkv'):
        set_coarse_heads(model, coarse_heads)
        if word_snap:
            set_coarse_word_snap(model, tokenizer)
        if coarse_swap:
            set_coarse_swap(model, coarse_swap)
    device = model.device
    for json_obj in tqdm(data):
        prompt = prompt_format.format(**json_obj)
        tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
        if len(tokenized_prompt) > max_length:
            half = int(max_length/2)
            prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
        if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]:
            prompt = build_chat(tokenizer, prompt, model_name, chat_template)
        input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        context_length = input.input_ids.shape[-1]

        if modified == 'fastkv':
            cfg = dict(fastkv_cfg)
            coarse = cfg.pop('coarse', None)
            if coarse:
                set_fastkv_twostage(model, **coarse, **cfg)
            else:
                set_fastkv(model, **cfg)
        elif modified:
            set_topk(model, topk, mode=modified)
        no_strip = dataset in ("lcc", "repobench-p")
        if 'gemfilter' in model_name:
            output = my_greedy_generate_selection(
                input['input_ids'], input['attention_mask'], model, tokenizer,
                max_gen_len=max_gen, select_layer_idx=select_layer_idx,
                strip=not no_strip)
        elif 'twostage' in model_name:
            output = two_stage_greedy_generate_selection(
                input['input_ids'], input['attention_mask'], model, tokenizer, max_gen_len=max_gen,
                select_layer_idx=select_layer_idx, ratio=ratio, coarse_block=coarse_block,
                fir_select_layer=fir_select_layer,
                coarse_block_pool=coarse_pool,
                coarse_block_schedule=block_schedule or None,
                coarse_qwin=coarse_qwin,
                strip=not no_strip)
        else:
            output = my_greedy_generate_standard(input['input_ids'], input['attention_mask'], model, tokenizer, max_gen_len=max_gen, strip=not no_strip)
        pred = output
        with open(out_path, "a", encoding="utf-8") as f:
            row = {"pred": pred, "answers": json_obj["answers"], "all_classes": json_obj["all_classes"], "length": json_obj["length"]}
            json.dump(row, f, ensure_ascii=False)
            f.write('\n')

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

def load_model_and_tokenizer(path, model_name):
    modified = None
    if ("llama" in model_name or "mistral" in model_name
            or "ministral" in model_name or "qwen" in model_name):
        flash_attention_2 = True
        if 'gemfilter' in model_name:
            modified = 'gemfilter'
            path = path.split("-gemfilter")[0]
        elif 'twostage' in model_name:
            modified = 'twostage'
            path = path.split("-twostage")[0]
        elif 'fastkv' in model_name:
            modified = 'fastkv'
            path = path.split("-fastkv")[0]
        elif 'snapkv' in model_name:
            modified = 'snapkv'
            path = path.split("-snapkv")[0]
        elif 'h2o' in model_name:
            modified = 'h2o'
            path = path.split("-h2o")[0]
            flash_attention_2 = False
        model, tokenizer = load_model(
            path, modified=modified, torch_dtype=torch.float16, flash_attention_2=flash_attention_2)
    model = model.eval()
    return model, tokenizer, modified


def split_model(model):
    for m in METHODS:
        if model.endswith('-' + m):
            return model[:-len(m) - 1], m
    return model, 'fullkv'


def get_data_folder_name(args):
    data = load_dataset('json', data_files={'test': f"data/{dataset}.jsonl"}, split='test')
    base, method = split_model(args.model)
    coarse = args.fir_select_layer if (method == 'twostage' or (method == 'fastkv' and args.fastkv_coarse)) else None
    folder = 'pred/' + run_name(base, method, sel=args.select_layer_idx, topk=args.topk,
                                tsp=args.tsp_idx, tsp_rate=args.tsp_rate, retain_rate=args.retain_rate,
                                coarse=coarse, ratio=args.ratio, block=args.coarse_block,
                                pool=args.coarse_block_pool, schedule=args.block_schedule or None,
                                heads=args.coarse_heads, tmpl=args.chat_template,
                                qwin=args.coarse_qwin, snap=args.coarse_word_snap, swap=args.coarse_swap)
    os.makedirs(folder, exist_ok=True)
    out_path = f"{folder}/{dataset}.jsonl"
    return data, out_path

if __name__ == '__main__':
    seed_everything(42)
    args = parse_args()
    world_size = 1 
    mp.set_start_method('spawn', force=True)

    model2path = json.load(open("config/model2path.json", "r"))
    model2maxlen = json.load(open("config/model2maxlen.json", "r"))
    model_name = args.model
    max_length = model2maxlen[model_name]
    if args.coarse_heads != 'all' and not (split_model(model_name)[1] == 'twostage' or args.fastkv_coarse):
        raise SystemExit('--coarse_heads needs a coarse stage (twostage, or fastkv with --fastkv_coarse)')
    if (args.coarse_qwin != 16 or args.coarse_word_snap or args.coarse_swap) and not (split_model(model_name)[1] == 'twostage' or args.fastkv_coarse):
        raise SystemExit('--coarse_qwin / --coarse_word_snap / --coarse_swap need a coarse stage (twostage, or fastkv with --fastkv_coarse)')
    fastkv_cfg = dict(tsp_idx=args.tsp_idx, tsp_rate=args.tsp_rate,
                      retain_rate=args.retain_rate)
    if args.fastkv_coarse:
        fastkv_cfg['coarse'] = dict(fir_select_layer=args.fir_select_layer,
                                    ratio=args.ratio, coarse_block=args.coarse_block,
                                    coarse_block_schedule=args.block_schedule or None,
                                    coarse_block_pool=args.coarse_block_pool,
                                    coarse_qwin=args.coarse_qwin)
    datasets = ["narrativeqa","qasper","multifieldqa_en","hotpotqa","2wikimqa","musique",
        "gov_report","qmsum","multi_news","trec","triviaqa","samsum",
        "passage_count","passage_retrieval_en","lcc","repobench-p"]

    if args.datasets:
        want = [d.strip() for d in args.datasets.split(',') if d.strip()]
        unknown = [d for d in want if d not in datasets]
        if unknown:
            raise SystemExit(f'unknown dataset(s): {unknown}')
        datasets = want

    dataset2prompt = json.load(open("config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("config/dataset2maxlen.json", "r"))
    if not os.path.exists("pred"):
        os.makedirs("pred")
    for dataset in datasets:
        print(dataset)
        data, out_path = get_data_folder_name(args)
        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        data_all = [dict(data_sample) for data_sample in data]
        data_subsets = [data_all[i::world_size] for i in range(world_size)]
        processes = []
        for rank in range(world_size):
            p = mp.Process(target=get_pred, args=(rank, world_size, data_subsets[rank], max_length, \
                                                  max_gen, prompt_format, dataset, model_name, model2path, \
                                                  out_path, args.topk, args.select_layer_idx,
                                                  args.ratio, args.coarse_block, args.fir_select_layer,
                                                  fastkv_cfg,
                                                  args.chat_template, args.coarse_block_pool,
                                                  args.block_schedule, args.coarse_heads,
                                                  args.coarse_qwin, args.coarse_word_snap, args.coarse_swap))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
