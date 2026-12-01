"""Generate and score poems from local images using the base model or a LoRA checkpoint."""

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re

from .data import LEXICON, messages
from .rules import Poem, Prosody, Score, parse

NOTE_HEADING = re.compile(
    r"(?m)^[ \t]*(构思|创作构思|创作思路|主体|画面|说明|备注|词意|注释|解释|题解|释义)[：:][ \t]*"
)


def parse_explanation(text):
    text = text.strip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>").replace("**", "")
    headings = list(NOTE_HEADING.finditer(text))
    fields = {}
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        value = text[heading.end():end].strip()
        if value and not parse(value).complete:
            fields[heading[1]] = value
    idea = next((fields[name] for name in ("构思", "创作构思", "创作思路", "说明", "画面", "主体")
                 if name in fields), "")
    note = next((fields[name] for name in ("备注", "词意", "注释", "解释", "题解", "释义") if name in fields), "")
    return idea, note


@dataclass(frozen=True)
class Candidate:
    text: str
    poem: Poem
    score: Score


class Generator:
    def __init__(self, model, adapter=None, *, batch_size=4, image_tiles=4, attention="eager"):
        import torch
        from swift.llm import InferRequest, PtEngine, RequestConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CHANG-E inference requires a CUDA GPU")
        os.environ["MAX_NUM"] = str(image_tiles)
        adapters = [str(Path(adapter).resolve(strict=True))] if adapter else []
        self.engine = PtEngine(str(model), adapters=adapters, model_type="internvl2",
                               torch_dtype=torch.bfloat16, attn_impl=attention, max_batch_size=batch_size)
        self.request = InferRequest
        self.config = RequestConfig
        self.prosody = Prosody(LEXICON)

    def generate(self, images, *, temperature=0.85, max_tokens=128):
        requests = [self.request(messages=messages(), images=[str(Path(path).resolve(strict=True))]) for path in images]
        responses = self.engine.infer(
            requests, self.config(temperature=temperature, top_p=0.9, max_tokens=max_tokens), use_tqdm=False,
        )
        candidates = []
        for response in responses:
            text = response.choices[0].message.content or ""
            poem = parse(text)
            candidates.append(Candidate(text, poem, self.prosody.score(poem)))
        return candidates

    def explain(self, image, poem):
        prompt = (
            "你是诗歌编辑。为下面这首已经写完的诗补充两段简洁的白话说明。"
            "按这两个字段输出，每个字段不超过50字。\n"
            "构思：指出可见的主体，说明它如何写进诗的一个意象。\n"
            "备注：解释诗中一个较难懂的词或意象。\n"
            "只写两个字段，勿续写诗。诗稿如下：\n" + poem.render()
        )
        request = self.request(messages=[{"role": "user", "content": "<image>\n" + prompt}],
                               images=[str(Path(image).resolve(strict=True))])
        response = self.engine.infer([request], self.config(temperature=0, max_tokens=150), use_tqdm=False)[0]
        return parse_explanation(response.choices[0].message.content or "")


def best(candidates):
    return max(candidates, key=lambda candidate: candidate.score.total)


def add_model_arguments(parser):
    parser.add_argument("--model", default="models/base")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--image-tiles", type=int, default=4)
    parser.add_argument("--attention", default="eager")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("image", type=Path)
    parser.add_argument("--candidates", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    generator = Generator(args.model, args.adapter, image_tiles=args.image_tiles, attention=args.attention)
    result = best(generator.generate([args.image] * args.candidates, temperature=args.temperature))
    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    else:
        print(result.poem.render() if result.poem.complete else result.text)


if __name__ == "__main__":
    main()
