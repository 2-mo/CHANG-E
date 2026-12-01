"""Evaluate held-out image groups and prepare a blinded side-by-side review."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

from .data import read_jsonl, write_json, write_jsonl
from .inference import Generator, best
from .rules import Poem


def generate(dataset, model, adapter, rows, k, args):
    import gc
    import torch

    torch.manual_seed(args.seed)
    engine = Generator(model, adapter, batch_size=args.batch_size, image_tiles=args.image_tiles,
                       attention=args.attention)
    started = perf_counter()
    outputs = []
    images = [dataset / row["images"][0] for row in rows for _ in range(k)]
    for start in range(0, len(images), args.batch_size):
        outputs.extend(engine.generate(images[start:start + args.batch_size], temperature=args.temperature))
    elapsed = perf_counter() - started
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    return [outputs[i:i + k] for i in range(0, len(outputs), k)], elapsed


def summarize(candidates):
    scores = [result.score for result in candidates]
    valid = [result.poem.lines for result in candidates if result.poem.complete]
    motifs = Counter(line for lines in valid for line in lines)
    return {
        "n": len(scores), "format_rate": mean(s.complete for s in scores),
        "first_verse_format_rate": mean(Poem(result.poem.title, result.poem.lines[:8]).complete
                                        for result in candidates),
        "titled_rate": mean(bool(result.poem.title) for result in candidates),
        "strict_rhyme_rate": mean(s.rhyme == 1.0 for s in scores),
        "titled_and_strict_rhyme_rate": mean(bool(result.poem.title) and result.score.rhyme == 1.0
                                            for result in candidates),
        "mean_rhyme": mean(s.rhyme for s in scores), "mean_tone_key_positions": mean(s.tone for s in scores),
        "mean_rule_reward": mean(s.total for s in scores),
        "uncertain_positions_per_valid": mean(s.uncertain_positions for s in scores if s.complete) if valid else None,
        "repeated_line_rate_given_valid": mean(len(set(lines)) < 8 for lines in valid) if valid else None,
        "distinct_valid_poem_rate": len(set(valid)) / len(valid) if valid else None,
        "most_frequent_lines": motifs.most_common(5),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/base")
    parser.add_argument("--dataset", type=Path, default=Path("data/moonseeker-v1"))
    parser.add_argument("--sft-model", default="models/sft-v1", help="Merged SFT model and GRPO reference")
    parser.add_argument("--sft", type=Path, help="Evaluate an unmerged SFT LoRA on --model instead")
    parser.add_argument("--grpo", type=Path)
    parser.add_argument("--base-baseline", action="store_true")
    parser.add_argument("--single-only", action="store_true", help="Sample one poem per image for every model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-tiles", type=int, default=4)
    parser.add_argument("--attention", default="eager")
    parser.add_argument("--temperature", type=float, default=0.85)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    dataset = args.dataset.resolve(strict=True)
    rows = list(read_jsonl(dataset / f"grpo_{args.split}.jsonl"))
    rng.shuffle(rows)
    rows = rows[:args.limit]
    if not rows:
        parser.error("No evaluation rows")
    args.output.mkdir(parents=True, exist_ok=False)

    sft_count = 1 if args.single_only else 4
    sft, sft_time = generate(dataset, args.model if args.sft else args.sft_model, args.sft, rows, sft_count, args)
    outputs = {"sft_single": [group[0] for group in sft]}
    elapsed = {"sft_single" if args.single_only else "sft_four_candidates": sft_time}
    if not args.single_only:
        outputs["sft_best_of_4"] = [best(group) for group in sft]
    if args.grpo:
        grpo, elapsed["grpo_single"] = generate(dataset, args.sft_model, args.grpo, rows, 1, args)
        outputs["grpo_single"] = [group[0] for group in grpo]
    if args.base_baseline:
        base, elapsed["base_single"] = generate(dataset, args.model, None, rows, 1, args)
        outputs["base_single"] = [group[0] for group in base]

    metrics = {name: summarize(results) for name, results in outputs.items()}
    write_json(args.output / "metrics.json", {
        "split": args.split, "seed": args.seed, "temperature": args.temperature,
        "n": len(rows), "image_tiles": args.image_tiles, "batch_size": args.batch_size,
        "max_output_tokens": 128, "single_only": args.single_only,
        "elapsed_seconds": elapsed, "variants": metrics,
    })
    write_jsonl(args.output / "predictions.jsonl", (
        {"image_id": row["image_id"], "image": row["images"][0],
         "sft_all_candidates": [asdict(candidate) for candidate in sft[index]],
         "variants": {name: asdict(results[index]) for name, results in outputs.items()}}
        for index, row in enumerate(rows)
    ))
    blinded, keys = [], []
    for index, row in enumerate(rows):
        alternatives = list(outputs)
        rng.shuffle(alternatives)
        labels = {chr(65 + i): name for i, name in enumerate(alternatives)}
        image = row["images"][0]
        blinded.append({"id": index + 1, "image": image,
                        "poems": {label: outputs[name][index].text for label, name in labels.items()}})
        keys.append({"id": index + 1, "variants": labels})
    write_jsonl(args.output / "blind.jsonl", blinded)
    write_jsonl(args.output / "blind-key.jsonl", keys)
    print(args.output / "metrics.json")


if __name__ == "__main__":
    main()
