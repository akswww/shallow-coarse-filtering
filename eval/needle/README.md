# Needle-in-a-Haystack

A minimal harness for [Needle-in-a-Haystack](https://github.com/gkamradt/LLMTest_NeedleInAHaystack), adapted from the original code.

## Run predictions

The examples use Llama. For another model, change `--model_path`, `--select_layer_idx` and `--tsp_idx`.

```bash
# Full KV
python needle_in_haystack.py --s_len 0 --e_len 105205 \
  --model_path meta-llama/Meta-Llama-3.1-8B-Instruct

# GemFilter
python needle_in_haystack.py --s_len 0 --e_len 105205 \
  --model_path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --modified gemfilter --select_layer_idx 13 --topk 1024

# DePoFilter + GemFilter
python needle_in_haystack.py --s_len 0 --e_len 105205 \
  --model_path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --modified twostage --select_layer_idx 13 --topk 1024 --fir_select_layer 4 --block_schedule v1 \
  --coarse_heads lowhalf --coarse_swap 10 --coarse_word_snap

# FastKV
python needle_in_haystack.py --s_len 0 --e_len 105205 \
  --model_path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --modified fastkv --tsp_idx 15 --tsp_rate 0.2 --retain_rate 0.1

# DePoFilter + FastKV
python needle_in_haystack.py --s_len 0 --e_len 105205 \
  --model_path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --modified fastkv --tsp_idx 15 --tsp_rate 0.2 --retain_rate 0.1 \
  --fastkv_coarse --fir_select_layer 4 --block_schedule fastkv_v1 \
  --coarse_heads lowhalf --coarse_swap 10 --coarse_word_snap
```

The DePoFilter commands are the final setting. `--coarse_heads lowhalf`, `--coarse_swap 10` and `--coarse_word_snap` add `-lowhalf-swap10-ws` to the run name.

`--s_len` and `--e_len` limit the context lengths that are run. Results go to `results/<run name>/`, one `.json` per context length and needle depth.

## Visualize

Set `FOLDER_PATH` at the top of `visualize.py` to the run's folder, for example `results/llama-3.1-8b-instruct-twostage-layer-13-1024-r1.65-f4-schedv1-lowhalf-swap10-ws/`, then run:

```bash
python visualize.py
```

The heatmap is saved as `results/<run name>.pdf`.
