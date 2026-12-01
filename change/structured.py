"""Build and parse model-authored planning, verse and notes."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import read_jsonl, write_json, write_jsonl
from .rules import ANNOTATION, Poem, parse

PROMPT = (
    "请根据图像写一首五言律诗。描写图中可见的景物，表达探月或航天探索之意。"
    "先在<think>和</think>之间写出逐联构思、用词取舍、押韵和对仗的推敲，再写《标题》和四联八句正文，"
    "最后在<note>和</note>之间写一段诗句或意象的备注。"
)
SECTIONS = ((None, "<think>"), ("thought", "</think>"), ("verse", "<note>"), ("note", "</note>"))


@dataclass(frozen=True)
class Composition:
    thought: str
    poem: Poem
    note: str
    closed: bool = True

    @property
    def complete(self):
        return (self.closed and self.poem.complete and bool(self.poem.title and self.thought and self.note)
                and not parse(self.thought).complete and not parse(self.note).complete)


def decode(text):
    text = text.strip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
    if not text.startswith("<think>"):
        return Composition("", parse(text), "", closed=False)
    thought, _, answer = text.removeprefix("<think>").partition("</think>")
    verse, _, notes = answer.partition("<note>")
    note, closing, rest = notes.partition("</note>")
    return Composition(thought.strip(), parse(verse), note.strip(), closed=bool(closing) and not rest.strip())


class CompositionStream:
    def __init__(self):
        self.chunks = []
        self.pending = ""
        self.part = 0

    def feed(self, chunk):
        self.chunks.append(chunk)
        self.pending += chunk
        while self.part < len(SECTIONS):
            section, marker = SECTIONS[self.part]
            index = self.pending.find(marker)
            if index >= 0:
                text = self.pending[:index]
                self.pending = self.pending[index + len(marker):]
                self.part += 1
            else:
                tail = next((size for size in range(len(marker) - 1, 0, -1)
                             if self.pending.endswith(marker[:size])), 0)
                end = len(self.pending) - tail
                text, self.pending = self.pending[:end], self.pending[end:]
            if section and text:
                yield {"type": "delta", "section": section, "text": text}
            if index < 0:
                break
        else:
            self.pending = ""

    def finish(self):
        return decode("".join(self.chunks))


def messages(answer=None):
    request = [{"role": "user", "content": "<image>\n" + PROMPT}]
    return request if answer is None else [*request, {"role": "assistant", "content": answer}]


def archived_composition(record):
    thought, answer = record
    thought = thought.strip().removeprefix("<think>").strip()
    poem = parse(answer, archive=True)
    note = ANNOTATION.search(answer)
    if not poem.complete or not poem.title or not thought or not note:
        return None
    remarks = answer[note.end():].strip()
    return f"<think>\n{thought}\n</think>\n{poem.render()}\n<note>\n{remarks}\n</note>" if remarks else None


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
        summary = {"source": source, "reasoning": "full_archive", "sft_rows": {key: len(value) for key, value in records.items()}}
        write_json(staging / "summary.json", summary)
        staging.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/moonseeker-v1"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/moonseeker-structured-v2"))
    args = parser.parse_args()
    print(json.dumps(build(args.dataset, args.archive, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
