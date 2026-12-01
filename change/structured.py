"""Build and parse model-authored planning, verse and notes."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from os.path import relpath
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .data import read_jsonl, write_json, write_jsonl
from .rules import ANNOTATION, Poem, parse

PROMPT = (
    "请根据图像写一首五言律诗。描写图中可见的景物，表达探月或航天探索之意。"
    "先在<think>和</think>之间简述创作构思，再写《标题》和四联八句正文，"
    "最后在<note>和</note>之间写一段诗句或意象的备注。"
)
RESPONSE = re.compile(r"^<think>\s*(.*?)\s*</think>\s*(.*?)\s*<note>\s*(.*?)\s*</note>\s*$", re.S)
SENTENCES = re.compile(r"[^。！？]+[。！？]?")


@dataclass(frozen=True)
class Composition:
    thought: str
    poem: Poem
    note: str

    @property
    def complete(self):
        return (self.poem.complete and bool(self.poem.title and self.thought and self.note)
                and not parse(self.thought).complete and not parse(self.note).complete)


def decode(text):
    text = text.strip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
    match = RESPONSE.fullmatch(text)
    if match is None:
        return Composition("", parse(text), "")
    thought, verse, note = match.groups()
    return Composition(thought, parse(verse), note)


def messages(answer=None):
    request = [{"role": "user", "content": "<image>\n" + PROMPT}]
    return request if answer is None else [*request, {"role": "assistant", "content": answer}]


def clip_prose(text, limit):
    text = " ".join(text.split()).replace("**", "")
    if len(text) <= limit:
        return text
    boundary = max(text.rfind(mark, 0, limit) for mark in "。！？；，")
    return text[:boundary].rstrip() + "。" if boundary >= limit // 2 else text[:limit].rstrip() + "…"


def archived_composition(record):
    thought, answer = record
    poem = parse(answer, archive=True)
    note = ANNOTATION.search(answer)
    if not poem.complete or not poem.title or not thought.strip() or not note:
        return None
    paragraphs = thought.replace("<think>", "").strip().split("\n\n")
    sentences = [sentence.strip() for paragraph in paragraphs for sentence in SENTENCES.findall(paragraph)]
    visual = next((sentence for sentence in sentences
                   if re.match(r"(?:图[中像片]|画面|背景|图里的)", sentence) and len(sentence) > 13), "")
    plan = next((sentence for sentence in sentences
                 if re.search(r"首联|起句|诗句|用.+意象", sentence) and len(sentence) > 13), "")
    excerpt = "".join(dict.fromkeys(filter(None, (visual, plan)))) or paragraphs[0]
    return f"<think>\n{clip_prose(excerpt, 120)}\n</think>\n{poem.render()}\n<note>\n{clip_prose(answer[note.end():], 128)}\n</note>"


def build(dataset, archive, output):
    if output.exists():
        raise FileExistsError(f"Choose a new dataset directory: {output}")
    source = json.loads((dataset / "summary.json").read_text(encoding="utf-8"))
    if sha256(archive.read_bytes()).hexdigest() != source["archive_sha256"]:
        raise ValueError("The archive must match the dataset manifest")
    references = {Path(row["image_path"]).name: row for row in read_jsonl(archive)}
    records = {split: [] for split in ("train", "val", "test")}
    for row in read_jsonl(dataset / "manifest.jsonl"):
        for selected in row["selected"]:
            raw = references[selected["source"]][str(selected["candidate"])]
            answer = archived_composition(raw)
            if answer:
                records[row["split"]].append({
                    "images": row["images"], "group_id": row["group_id"], "messages": messages(answer),
                })
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".structured-", dir=output.parent) as folder:
        staging = Path(folder) / "dataset"
        staging.mkdir()
        (staging / "images").symlink_to(relpath((dataset / "images").resolve(strict=True), output.resolve()),
                                          target_is_directory=True)
        for split, rows in records.items():
            write_jsonl(staging / f"sft_{split}.jsonl", rows)
        summary = {"source": source, "sft_rows": {key: len(value) for key, value in records.items()}}
        write_json(staging / "summary.json", summary)
        staging.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/moonseeker-v1"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/moonseeker-structured-v1"))
    args = parser.parse_args()
    print(json.dumps(build(args.dataset, args.archive, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
