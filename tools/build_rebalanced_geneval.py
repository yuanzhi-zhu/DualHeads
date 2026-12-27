#!/usr/bin/env python3
"""Write a rebalanced GenEval prompt file by repeating under-represented categories.

The source corpus holds only 160 counting and 686 colors prompts, so their share can be raised
only by repetition, never by new prompts. Every output row is copied verbatim from the source.
The paper's training file (sha256 69f17a73...) is

  python tools/build_rebalanced_geneval.py --out dataset/geneval/train15k_count25_colorattr20_metadata.jsonl \
      --target counting=0.2462 --target colors=0.113333 --target color_attr=0.196667
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

SOURCE = Path('dataset/geneval/train10k_metadata.jsonl')
TEST = Path('dataset/geneval/test_metadata.jsonl')


def shares(rows):
    n = len(rows)
    return {t: c / n for t, c in collections.Counter(r['tag'] for r in rows).items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--target', action='append', default=[], metavar='TAG=SHARE',
                   help='desired final share, e.g. counting=0.18; repeat the flag per category')
    p.add_argument('--total', type=int,
                   help='final row count; --target must then give every category and sum to 1')
    args = p.parse_args()

    rows = [json.loads(l) for l in args.source.read_text().splitlines() if l.strip()]
    targets = dict(t.split('=') for t in args.target)
    targets = {k: float(v) for k, v in targets.items()}
    by_tag = collections.defaultdict(list)
    for r in rows:
        by_tag[r['tag']].append(r)

    for tag in targets:
        if not by_tag[tag]:
            raise SystemExit(f'{tag}: the source has no prompts, so its share cannot be raised')
    if args.total:
        # Every category is pinned, so the size cannot be solved for; it is given instead.
        if {t for t, v in by_tag.items() if v} - set(targets) or abs(sum(targets.values()) - 1) > 1e-3:
            raise SystemExit('with --total, --target must cover every category and sum to 1')
        total = args.total
    else:
        if sum(targets.values()) >= 1:
            raise SystemExit('targets must sum to less than 1')
        # Solve all targets together: every addition grows the total and dilutes the others,
        # so the final size is fixed by the categories that are NOT being repeated.
        fixed = sum(len(v) for t, v in by_tag.items() if t not in targets)
        total = fixed / (1 - sum(targets.values()))
    extra = []
    for tag, want in targets.items():
        pool = by_tag[tag]
        need = round(want * total) - len(pool)
        if need < 0 and args.total:   # rows are only ever added, so every prompt stays in
            raise SystemExit(f'{tag}: {want:.1%} of {total} rows is fewer than its {len(pool)} prompts')
        if need <= 0:
            print(f'{tag}: already at or above {want:.1%}, nothing added')
            continue
        reps, remainder = divmod(need, len(pool))
        extra += pool * reps + pool[:remainder]
        print(f'{tag}: {len(pool)} distinct prompts, adding {need} rows '
              f'({reps + 1 if remainder else reps}x max per prompt)')

    out_rows = rows + extra
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(''.join(json.dumps(r) + '\n' for r in out_rows))
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()

    test = [json.loads(l) for l in TEST.read_text().splitlines() if l.strip()]
    test_u = shares([dict(tag=t) for t, _ in {(r['tag'], r['prompt']) for r in test}])
    before, after = shares(rows), shares(out_rows)
    print(f'\n{len(rows)} -> {len(out_rows)} rows; every added row is a verbatim copy')
    print(f'{"category":15} {"before":>8} {"after":>8} {"test":>8} {"distinct":>9}')
    for tag in sorted(set(before) | set(after) | set(test_u)):
        print(f'{tag:15} {before.get(tag,0):7.1%} {after.get(tag,0):7.1%} {test_u.get(tag,0):7.1%} '
              f'{len(by_tag[tag]):9}')
    (args.out.with_suffix('.provenance.json')).write_text(json.dumps(dict(
        source=str(args.source), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        out=str(args.out), out_sha256=digest, rows=len(out_rows), targets=targets,
        distinct_prompts={t: len(v) for t, v in by_tag.items()},
        note='Added rows are repeats of existing prompts; the corpus contains no further '
             'counting or colors prompts. single_object has none at all and cannot be raised.'),
        indent=1) + '\n')
    print(f'\nwrote {args.out}\n      {args.out.with_suffix(".provenance.json")}')


if __name__ == '__main__':
    main()
