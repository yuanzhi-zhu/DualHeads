# -*- coding: utf-8 -*-
"""Official GenEval score of GenEval-reward `python -m dualheads.evaluate --save_json` files.

Overall = mean over the six task categories of the per-category accuracy, where an image is correct
when the official GenEval check passes (flow_grpo `correct`, saved as `{tag}_accuracy`; images of
the other categories hold the sentinel -10). --strict uses the stricter `strict_correct` instead.

  python -m tools.geneval_score eval_4step.json eval_2step.json
"""
import argparse
import json

import numpy as np

TAGS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")
SENTINEL = -10.0


def geneval_score(components, strict=False):
    """Per-category accuracy and their mean ("overall") from evaluate.py reward_components."""
    suffix = "_strict_accuracy" if strict else "_accuracy"
    values = {tag: np.asarray(components[tag + suffix], dtype=np.float64) for tag in TAGS}
    counted = sum(v != SENTINEL for v in values.values())
    # Every image belongs to exactly one category.
    if not np.all(counted == 1):
        raise ValueError(f"{int(np.sum(counted != 1))} images are not in exactly one GenEval category")
    # A category without images (a partial run) has no accuracy, and then neither has the overall.
    scores = {tag: float(v[v != SENTINEL].mean()) if (v != SENTINEL).any() else float("nan")
              for tag, v in values.items()}
    scores["overall"] = float(np.mean([scores[tag] for tag in TAGS]))
    return scores


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="dualheads.evaluate --save_json outputs")
    ap.add_argument("--strict", action="store_true", help="score strict_correct instead of the official check")
    a = ap.parse_args(argv)
    print(f"{'file':<40}" + "".join(f"{tag:>14}" for tag in (*TAGS, "overall")))
    results = []
    for path in a.files:
        with open(path, encoding="utf-8") as stream:
            saved = json.load(stream)
        scores = geneval_score(saved["reward_components"], strict=a.strict)
        label = f"{saved.get('tag', path)} {saved.get('steps', '?')}-step seed {saved.get('seed', '?')}"
        print(f"{label:<40}" + "".join(f"{scores[tag]:>14.4f}" for tag in (*TAGS, "overall")))
        results.append(scores)
    return results


if __name__ == "__main__":
    main()
