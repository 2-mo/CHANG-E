"""Convert a pinned Wikisource Pingshui transcription to the CHANG-E lexicon."""

import argparse
import json
from pathlib import Path
import re

from opencc import OpenCC

RHYME = re.compile(r"(?m)^((?:[上下]平|[上去入])聲[一二三四五六七八九十]+)\{\{\+\+\|([^}]+)\}\}[ \t]*$")
HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Raw Wikisource revision 8264804")
    parser.add_argument("output", type=Path, nargs="?", default=Path("change/assets/pingshui.json"))
    args = parser.parse_args()
    text = args.source.read_text(encoding="utf-8")
    converter = OpenCC("t2s")
    headings = list(RHYME.finditer(text))
    groups = {}
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        body = text[heading.end():end]
        characters = set()
        for line in body.splitlines():
            line = line.strip()
            if not line or not HAN.match(line):
                continue
            line = re.sub(r"<ref\b[^>]*>.*?</ref>|<[^>]+>|\{\{[^{}]*\}\}", "", line)
            characters.update(HAN.findall(line))
        for character in tuple(characters):
            simplified = converter.convert(character)
            if HAN.fullmatch(simplified) and len(simplified) == 1:
                characters.add(simplified)
        name = converter.convert(heading[1] + heading[2]).replace("声", "")
        groups[name] = {"tone": "P" if "平" in name else "Z", "characters": "".join(sorted(characters))}
    if len(groups) != 106 or any(not entry["characters"] for entry in groups.values()):
        raise ValueError(f"Expected 106 populated groups, found {len(groups)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(groups, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
