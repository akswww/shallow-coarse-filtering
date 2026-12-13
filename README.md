# Shallow-Layer Coarse Filtering for Layer-Wise Token Pruning

Code for the paper. A coarse filter at layer 4 drops clearly irrelevant prompt blocks before a layer-wise token pruning method (GemFilter or FastKV, the "host") makes its own selection. In the command examples under `eval/` the coarse filter is called DePoFilter.

## Install

```bash
conda create -n coarse python=3.12 -y && conda activate coarse
pip install torch==2.13.0                          # we used the CUDA 13.0 build
pip install flash-attn==2.8.3 --no-build-isolation
pip install -r requirements.txt
huggingface-cli login                              # Llama-3.1 and Ministral are gated
```

Do not install `python-Levenshtein`: the reported `lcc` and `repobench-p` scores use fuzzywuzzy's pure-Python fallback. On a 32 GB GPU, RULER at 100K needs `--chunk_mlp 16384`.

## Data

**Needle-in-a-haystack** needs nothing; the essays are in `eval/needle/`.

**LongBench**

```bash
cd eval/LongBench
wget https://huggingface.co/datasets/zai-org/LongBench/resolve/main/data.zip
unzip data.zip                                     # creates data/<dataset>.jsonl
```

**RULER** is generated with [NVIDIA RULER](https://github.com/NVIDIA/RULER)'s synthetic tasks, one folder per model with that model's tokenizer. After RULER's own data setup, in `RULER/scripts/data`:

```bash
TOK=meta-llama/Meta-Llama-3.1-8B-Instruct; OUT=/path/to/ruler_llama
for L in 16384 32768 65536 100000; do
  for T in niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 \
           niah_multiquery niah_multivalue cwe fwe vt; do
    python prepare.py --save_dir tmp_$L --task $T --tokenizer_path $TOK --tokenizer_type hf \
      --max_seq_length $L --num_samples 100 --model_template_type base
    mkdir -p $OUT/$L && cp tmp_$L/$T/validation.jsonl $OUT/$L/$T.jsonl
  done
done
```

Pass the folder to `run_ruler.py` with `--data_dir`.

## Run

The commands are in `eval/LongBench/README.md`, `eval/RULER/README.md` and `eval/needle/README.md`. The paper uses

| Model | GemFilter `--select_layer_idx` | FastKV `--tsp_idx` |
|---|---|---|
| Llama-3.1-8B-Instruct | 13 | 15 |
| Ministral-8B-Instruct-2410 | 17 | 17 |
| Qwen2.5-7B-Instruct-1M | 16 | 16 |

and the coarse filter at `--fir_select_layer 4` with `--coarse_heads lowhalf --coarse_swap 10 --coarse_word_snap`.

## Paper tables

| Table | How to reproduce |
|---|---|
| Retention ratio and block size per length | `BLOCK_SCHEDULES` in `my_baseline/twostage/gem_filter_utils.py` |
| RULER accuracy | `eval/RULER`: `run_ruler.py` at `--context_length` 16384, 32768, 65536 and 100000, then `eval_ruler.py` |
| RULER without niah_multikey_2 and niah_multikey_3 | the same runs, averaging the other 9 tasks |
| LongBench accuracy | `eval/LongBench`: `pred.py`, then `eval.py`. The table keeps only prompts over 8192 tokens; shorter prompts skip the coarse filter and give the host's output |
| Needle-in-a-haystack accuracy and heatmaps | `eval/needle`: `needle_in_haystack.py`, then `visualize.py`. The paper divides the word overlap by 11 (distinct answer words), `visualize.py` by 12 |
| Effect of the coarse-filter layer (accuracy) | the commands above with `--fir_select_layer 3` or `2` |

Not in this repository: time to first token, the "host scoring at layer 4" rows, and the answer-sentence retention tables.

## Acknowledgements

Built on [GemFilter](https://github.com/SalesforceAIResearch/GemFilter) (Apache-2.0) and [FastKV](https://github.com/dongwonjo/FastKV) (MIT). The LongBench, RULER and needle-in-a-haystack harnesses are adapted from their original repositories.
