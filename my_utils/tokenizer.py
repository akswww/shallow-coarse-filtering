import json
import os

from transformers import AutoTokenizer


def load_tokenizer(model_id):
    try:
        return AutoTokenizer.from_pretrained(model_id)
    except Exception as e:
        if "ModelWrapper" not in str(e):
            raise
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    path = (os.path.join(model_id, "tokenizer.json") if os.path.isdir(model_id)
            else hf_hub_download(model_id, "tokenizer.json"))
    with open(path, encoding="utf-8") as fh:
        tok = json.load(fh)
    tok["model"]["merges"] = [" ".join(m) if isinstance(m, list) else m
                              for m in tok["model"]["merges"]]
    return AutoTokenizer.from_pretrained(
        model_id, tokenizer_object=Tokenizer.from_str(json.dumps(tok)))
