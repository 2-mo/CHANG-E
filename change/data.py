"""Build split-safe SFT and GRPO image datasets from the MoonSeeker archive."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from .rules import Prosody, parse

PROMPT = (
    "请根据图像写一首五言律诗。描写图中可见的景物，表达探月或航天探索之意。"
    "题目用《》括起并单独成行，正文四联八句，每句五字，偶数句押同一平声韵。"
    "直接给出题目和正文。"
)
LEXICON = Path(__file__).resolve().parent / "assets" / "pingshui.json"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, records):
    with Path(path).open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def messages(answer=None):
    history = [{"role": "user", "content": "<image>\n" + PROMPT}]
    return history if answer is None else [*history, {"role": "assistant", "content": answer}]


@dataclass(frozen=True)
class Picture:
    digest: str
    visual_hash: int
    aspect: float
    source: Path


def inspect_image(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
        visual_hash = 0
        for row in range(8):
            for column in range(8):
                offset = 9 * row + column
                visual_hash = (visual_hash << 1) | (pixels[offset] > pixels[offset + 1])
        return Picture(sha256(path.read_bytes()).hexdigest(), visual_hash, image.width / image.height, path)


def group_images(pictures):
    """Connect near duplicates and use the smallest content hash as the group ID."""
    keys = sorted(pictures)
    parent = {key: key for key in keys}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for end, key in enumerate(keys):
        first = pictures[key]
        for other in keys[:end]:
            second = pictures[other]
            if abs(first.aspect - second.aspect) > 0.12 * max(first.aspect, second.aspect):
                continue
            if (first.visual_hash ^ second.visual_hash).bit_count() <= 4:
                left, right = sorted((root(key), root(other)))
                parent[right] = left
    return {key: root(key) for key in keys}


def make_splits(group_ids, seed):
    groups = sorted(set(group_ids))
    if len(groups) < 3:
        raise ValueError("Need at least three distinct image groups")
    random.Random(seed).shuffle(groups)
    heldout = max(1, len(groups) // 10)
    return {group: "test" if i < heldout else "val" if i < 2 * heldout else "train"
            for i, group in enumerate(groups)}


def build(images, archive, output, seed, keep):
    if output.exists():
        raise FileExistsError(f"Choose a new dataset directory: {output}")
    prosody = Prosody(LEXICON)
    rows = list(read_jsonl(archive))
    stats = Counter(archive_rows=len(rows))
    pictures = {}
    candidates = defaultdict(dict)
    sources = defaultdict(list)
    for row in rows:
        name = Path(row["image_path"]).name
        picture = inspect_image(images / name)
        key = picture.digest
        pictures.setdefault(key, picture)
        sources[key].append(name)
        for index, record in row.items():
            if not index.isdecimal():
                continue
            stats["candidate_poems"] += 1
            poem = parse(record[1], archive=True)
            if not poem.complete or len(set(poem.lines)) != 8:
                continue
            stats["eligible_poems"] += 1
            score = prosody.score(poem)
            content = poem.render() if poem.title else f"《咏图》\n{poem.render()}"
            candidates[key].setdefault(poem.lines, (score.total, content, name, int(index)))

    group_for = group_images(pictures)
    splits = make_splits(group_for.values(), seed)
    stats.update(unique_images=len(pictures), image_groups=len(splits))
    split_records = defaultdict(list)
    grpo_records = defaultdict(list)
    used_poems = set()
    seen_grpo_groups = set()
    manifest = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".prepare-") as temporary:
        staging = Path(temporary) / "dataset"
        (staging / "images").mkdir(parents=True)
        for key, picture in sorted(pictures.items()):
            group = group_for[key]
            split = splits[group]
            relative = Path("images") / f"{key[:24]}{picture.source.suffix.lower()}"
            shutil.copyfile(picture.source, staging / relative)
            item = {"images": [relative.as_posix()], "image_id": key, "group_id": group}
            ranked = sorted(candidates[key].items(), key=lambda pair: (-pair[1][0], pair[1][2], pair[1][3]))
            selected = []
            for lines, (score, content, name, index) in ranked:
                if lines in used_poems:
                    continue
                used_poems.add(lines)
                split_records[split].append({**item, "messages": messages(content)})
                selected.append({"source": name, "candidate": index, "score": round(score, 4)})
                if len(selected) == (keep if split == "train" else 1):
                    break
            if group not in seen_grpo_groups:
                grpo_records[split].append({**item, "messages": messages()})
                seen_grpo_groups.add(group)
            manifest.append({**item, "split": split, "sources": sources[key], "selected": selected})

        for split in ("train", "val", "test"):
            write_jsonl(staging / f"sft_{split}.jsonl", split_records[split])
            write_jsonl(staging / f"grpo_{split}.jsonl", grpo_records[split])
        write_jsonl(staging / "manifest.jsonl", manifest)
        summary = {
            "schema_version": 1, "seed": seed, "max_train_poems_per_image": keep,
            "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
            "lexicon_sha256": sha256(LEXICON.read_bytes()).hexdigest(),
            "counts": dict(stats),
            "sft_rows": {key: len(value) for key, value in split_records.items()},
            "grpo_rows": {key: len(value) for key, value in grpo_records.items()},
        }
        write_json(staging / "summary.json", summary)
        staging.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/moonseeker-v1"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep", type=int, choices=range(1, 4), default=2)
    args = parser.parse_args()
    print(json.dumps(build(args.images, args.archive, args.output, args.seed, args.keep), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
