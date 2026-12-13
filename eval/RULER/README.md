# RULER

A minimal harness for [RULER](https://github.com/NVIDIA/RULER), ported from FastKV's RULER evaluation. It runs the 11 tasks FastKV evaluates by default; RULER's two QA tasks, `qa_1` (SQuAD) and `qa_2` (HotpotQA), run with `--datasets qa_1,qa_2`.

## Run predictions

The examples use Llama at 32K. For another model, change `--model_path`, `--select_layer_idx` and `--tsp_idx`.

```bash
# Full KV
python run_ruler.py --model_path meta-llama/Meta-Llama-3.1-8B-Instruct --context_length 32768 \
  --method fullkv

# GemFilter
python run_ruler.py --model_path meta-llama/Meta-Llama-3.1-8B-Instruct --context_length 32768 \
  --method gemfilter --select_layer_idx 13 --topk 1024

# DePoFilter + GemFilter
python run_ruler.py --model_path meta-llama/Meta-Llama-3.1-8B-Instruct --context_length 32768 \
  --method twostage --select_layer_idx 13 --topk 1024 --fir_select_layer 4 --block_schedule v1 \
  --coarse_heads lowhalf --coarse_swap 10 --coarse_word_snap

# FastKV
python run_ruler.py --model_path meta-llama/Meta-Llama-3.1-8B-Instruct --context_length 32768 \
  --method fastkv --tsp_idx 15 --tsp_rate 0.2 --retain_rate 0.1

# DePoFilter + FastKV
python run_ruler.py --model_path meta-llama/Meta-Llama-3.1-8B-Instruct --context_length 32768 \
  --method fastkv --tsp_idx 15 --tsp_rate 0.2 --retain_rate 0.1 \
  --fastkv_coarse --fir_select_layer 4 --block_schedule fastkv_v1 \
  --coarse_heads lowhalf --coarse_swap 10 --coarse_word_snap
```

`--context_length` is 8192, 16384, 32768, 65536 or 100000. Above 64K on a 32 GB GPU, add `--chunk_mlp 16384` to run the MLP in sequence chunks. `--datasets niah_single_1,cwe` runs only those tasks.

`--block_schedule` picks the keep ratio, block size and pooling for each prompt from its length. Use `v1` with `--method twostage` and `fastkv_v1` with `--fastkv_coarse`.

The DePoFilter commands are the final setting. `--coarse_heads lowhalf`, `--coarse_swap 10` and `--coarse_word_snap` add `-lowhalf-swap10-ws` to the run name.

Results go to `results/<context_length>/<task>/<run name>.json`. A finished task is skipped when the same command is run again.

The prompt is the one FastKV's RULER evaluation uses: each data row's `input` goes through the model's chat template, and nothing is appended at the start of the model's turn (no answer prefix).

`config/` holds the settings per task and per model, as in `eval/LongBench/config`.

- `dataset2maxlen.json` is the output token cap per task, 64 for every task, as in FastKV's RULER evaluation.
- `model2maxlen.json` is the context cap per model. A model takes the value of the last key found in its path.

The cap is not part of the run name, so pass a separate `--save_dir` when you change it. `vt_cap/` holds such runs of `vt` with a 256- and a 512-token cap (`results_cap256`, `results_cap512`, scored by `analysis/vt_cap_score.py`).

## Evaluate

```bash
python eval_ruler.py --results_dir results/32768
```

This scores every run in `results/32768/` and writes `results/32768/results.csv`, one row per task and one column per run. The scores use RULER's metrics (`metrics.py`). The 11 default tasks use `string_match_all`, the share of the reference answers found in the output, and their mean is the `average` row. `qa_1` and `qa_2`, when their folders exist, use `string_match_part` (1 if any reference answer is found) and come after the average. A run without a task scores -1 there, and its average covers the tasks it has. The script prints a warning for a file with fewer questions than the rest and for a run that misses tasks. `--methods <run name>,<run name>` scores only those runs.

## Citation

```
@article{hsieh2024ruler,
  title={RULER: What's the Real Context Size of Your Long-Context Language Models?},
  author={Cheng-Ping Hsieh and Simeng Sun and Samuel Kriman and Shantanu Acharya and Dima Rekesh and Fei Jia and Yang Zhang and Boris Ginsburg},
  year={2024},
  journal={arXiv preprint arXiv:2404.06654},
}
```
