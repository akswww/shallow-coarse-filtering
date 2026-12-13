"""RULER's two metrics (NVIDIA/RULER scripts/eval/synthetic/constants.py), case-insensitive substring match."""


def string_match_all(preds, refs):
    """Share of the reference answers found in each prediction, averaged, x100 (niah, vt, cwe, fwe)."""
    score = sum([sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref) for pred, ref in zip(preds, refs)]) / len(preds) * 100
    return round(score, 2)


def string_match_part(preds, refs):
    """1 if any reference answer is found in the prediction, averaged, x100 (qa)."""
    score = sum([max([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) for pred, ref in zip(preds, refs)]) / len(preds) * 100
    return round(score, 2)
