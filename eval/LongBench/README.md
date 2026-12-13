# LongBench

A minimal harness for the 16 English datasets of [LongBench](https://github.com/THUDM/LongBench) v1, adapted from the original code.

## Run predictions

The examples use Llama. For another model, change `--model`, `--select_layer_idx` and `--tsp_idx`
(Ministral: 17 and 17, Qwen: 16 and 16).

```bash
# Full KV
python pred.py --model llama-3.1-8b-instruct --chat_template

# GemFilter
python pred.py --model llama-3.1-8b-instruct-gemfilter \
  --select_layer_idx 13 --topk 1024 --chat_template

# DePoFilter + GemFilter
python pred.py --model llama-3.1-8b-instruct-twostage \
  --select_layer_idx 13 --topk 1024 --fir_select_layer 4 --block_schedule v1 \
  --coarse_heads lowhalf --coarse_swap 10 --coarse_word_snap --chat_template

# FastKV
python pred.py --model llama-3.1-8b-instruct-fastkv \
  --tsp_idx 15 --tsp_rate 0.2 --retain_rate 0.1 --chat_template

# DePoFilter + FastKV
python pred.py --model llama-3.1-8b-instruct-fastkv \
  --tsp_idx 15 --tsp_rate 0.2 --retain_rate 0.1 \
  --fastkv_coarse --fir_select_layer 4 --block_schedule fastkv_v1 \
  --coarse_heads lowhalf --coarse_swap 10 --coarse_word_snap --chat_template
```

The DePoFilter commands are the final setting. `--coarse_heads lowhalf`, `--coarse_swap 10` and `--coarse_word_snap` add `-lowhalf-swap10-ws` to the run name.

## Evaluate

```bash
python eval.py --model llama-3.1-8b-instruct-twostage-layer-13-1024-r1.65-f4-schedv1-lowhalf-swap10-ws-tmpl
```

This scores every `.jsonl` in `pred/<run name>/` and writes the per-dataset scores to `pred/<run name>/result.json`. The reported LongBench score is the mean over the 16 datasets.

## Citation

```
@article{bai2023longbench,
  title={LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding},
  author={Bai, Yushi and Lv, Xin and Zhang, Jiajie and Lyu, Hongchang and Tang, Jiankai and Huang, Zhidian and Du, Zhengxiao and Liu, Xiao and Zeng, Aohan and Hou, Lei and Dong, Yuxiao and Tang, Jie and Li, Juanzi},
  journal={arXiv preprint arXiv:2308.14508},
  year={2023}
}
```
