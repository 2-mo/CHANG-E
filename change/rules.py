"""Score the observable parts of five-character regulated verse."""

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]+")
TITLE = re.compile(r"^《([^《》\n]{1,40})》[ \t]*(?:\n|$)")
ANNOTATION = re.compile(r"(?m)^\s*(?:注(?:释)?|赏析|解析|诗意|说明)[：:]")
SPLIT = re.compile(r"[，,。！？!?；;、\n]+")
RHYMING = (1, 3, 5, 7)

LINE_PATTERNS = {"A": "PPZZP", "B": "ZZPPZ", "C": "ZZZPP", "D": "PPPZZ"}
PATTERNS = {
    "平起首句不入韵": "DCBADCBA",
    "平起首句入韵": "ACBADCBA",
    "仄起首句不入韵": "BADCBADC",
    "仄起首句入韵": "CADCBADC",
}


@dataclass(frozen=True)
class Poem:
    title: str
    lines: tuple[str, ...]

    @property
    def complete(self):
        return len(self.lines) == 8 and all(
            len(line) == 5 and HAN.fullmatch(line) for line in self.lines
        )

    def render(self):
        if not self.complete:
            raise ValueError("Only an eight-line, five-character poem can be rendered")
        couplets = [f"{first}，{second}。" for first, second in zip(self.lines[::2], self.lines[1::2])]
        return "\n".join([f"《{self.title}》", *couplets] if self.title else couplets)


def parse(text: str, *, archive: bool = False) -> Poem:
    text = unicodedata.normalize("NFC", text).strip().replace("\r\n", "\n")
    text = text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>").rstrip()
    if archive:
        text = text.rsplit("</think>", 1)[-1].strip()
        text = ANNOTATION.split(text.replace("**", ""), maxsplit=1)[0].strip()
    match = TITLE.match(text)
    title, body = (match[1], text[match.end():]) if match else ("", text)
    return Poem(title, tuple(line.strip() for line in SPLIT.split(body) if line.strip()))


@dataclass(frozen=True)
class Score:
    total: float
    form: float
    rhyme: float
    tone: float
    variety: float
    rhyme_group: str | None
    pattern: str | None
    uncertain_positions: int
    repeated_endings: int
    complete: bool


class Prosody:
    """Read historical rhyme groups, including the checked-tone groups."""

    def __init__(self, path: Path):
        groups = json.loads(path.read_text(encoding="utf-8"))
        if len(groups) != 106 or sum(entry["tone"] == "P" for entry in groups.values()) != 30:
            raise ValueError(f"Expected all 106 Pingshui rhyme groups in {path}")
        self.groups = groups
        self.readings: dict[str, set[str]] = {}
        for name, entry in groups.items():
            for character in entry["characters"]:
                self.readings.setdefault(character, set()).add(name)

    def score(self, poem: Poem) -> Score:
        good = sum(len(line) == 5 and bool(HAN.fullmatch(line)) for line in poem.lines)
        form = good / max(8, len(poem.lines))
        if not poem.complete:
            return Score(0.15 * form, form, 0, 0, 0, None, None, 0, 0, False)

        endings = [poem.lines[index][-1] for index in RHYMING]
        repeated_endings = len(endings) - len(set(endings))
        rhyme_group, rhyme = max(
            ((name, self._rhyme_score(endings, name)) for name, info in self.groups.items() if info["tone"] == "P"),
            key=lambda item: item[1],
        )
        rhyme = max(0.0, rhyme - 0.25 * repeated_endings)

        tones = [[self._tones(character) for character in line] for line in poem.lines]
        uncertain = sum(len(line[pos]) != 1 for line in tones for pos in (1, 3, 4))
        pattern, tone = max(
            ((name, self._pattern_score(names, tones, poem.lines[0][-1], rhyme_group))
             for name, names in PATTERNS.items()),
            key=lambda item: item[1],
        )
        variety = (len(set(poem.lines)) - 1) / 7
        total = 0.15 * form + 0.35 * rhyme + 0.35 * tone + 0.15 * variety
        return Score(total, form, rhyme, tone, variety, rhyme_group if rhyme else None,
                     pattern, uncertain, repeated_endings, True)

    def _rhyme_score(self, endings: list[str], group: str) -> float:
        matches = sum(self._match(self.readings.get(char, set()), group) for char in endings)
        return max(0.0, (matches - 1) / 3)

    def _tones(self, character: str) -> set[str]:
        return {self.groups[name]["tone"] for name in self.readings.get(character, ())}

    def _pattern_score(self, states, tones, first_ending, rhyme_group):
        score = sum(
            self._match(line[pos], LINE_PATTERNS[state][pos])
            for line, state in zip(tones, states)
            for pos in (1, 3, 4)
        )
        if states[0] in "AC":
            score -= 1 - self._match(self.readings.get(first_ending, set()), rhyme_group)
        return max(score / 24, 0)

    @staticmethod
    def _match(choices, expected):
        return (1.0 if len(choices) == 1 else 0.5) if expected in choices else 0.0
