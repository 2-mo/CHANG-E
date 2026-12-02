"""Generate and score poems from local images using the base model or a LoRA checkpoint."""

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path

from .data import LEXICON, messages
from .rules import Poem, Prosody, Score, parse
from .structured import Composition, decode, messages as structured_messages


@dataclass(frozen=True)
class Candidate:
    text: str
    poem: Poem
    score: Score


@dataclass(frozen=True)
class StructuredCandidate:
    composition: Composition
    score: Score


class Generator:
    def __init__(self, model, adapter=None, *, batch_size=4, image_tiles=4, attention="eager", backend="pt",
                 gpu_memory_utilization=0.35):
        import torch
        from swift.llm import InferRequest, PtEngine, RequestConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CHANG-E inference requires a CUDA GPU")
        os.environ["MAX_NUM"] = str(image_tiles)
        if backend == "vllm":
            from swift.llm import VllmEngine

            if adapter:
                raise ValueError("Merge the adapter before serving with vLLM")
            self.engine = VllmEngine(str(model), model_type="internvl2", torch_dtype=torch.bfloat16,
                                     gpu_memory_utilization=gpu_memory_utilization, max_model_len=4096,
                                     max_num_seqs=batch_size, limit_mm_per_prompt={"image": 1},
                                     enable_prefix_caching=False)
        else:
            adapters = [str(Path(adapter).resolve(strict=True))] if adapter else []
            self.engine = PtEngine(str(model), adapters=adapters, model_type="internvl2",
                                   torch_dtype=torch.bfloat16, attn_impl=attention, max_batch_size=batch_size)
        self.request = InferRequest
        self.config = RequestConfig
        self.prosody = Prosody(LEXICON)

    def _generate_text(self, images, make_messages, temperature, max_tokens):
        requests = [self.request(messages=make_messages(), images=[str(Path(path).resolve(strict=True))]) for path in images]
        responses = self.engine.infer(
            requests, self.config(temperature=temperature, top_p=0.9, max_tokens=max_tokens), use_tqdm=False,
        )
        return [response.choices[0].message.content or "" for response in responses]

    def generate(self, images, *, temperature=0.85, max_tokens=128):
        candidates = []
        for text in self._generate_text(images, messages, temperature, max_tokens):
            poem = parse(text)
            candidates.append(Candidate(text, poem, self.prosody.score(poem)))
        return candidates

    def generate_structured(self, images, *, temperature=0.75, max_tokens=2304):
        replies = self._generate_text(images, structured_messages, temperature, max_tokens)
        compositions = [decode(reply) for reply in replies]
        return [StructuredCandidate(item, self.prosody.score(item.poem)) for item in compositions]

    def stream_structured(self, image):
        request = self.request(messages=structured_messages(), images=[str(Path(image).resolve(strict=True))])
        config = self.config(stream=True, temperature=0.75, top_p=0.9, max_tokens=2304)
        stream = self.engine.infer([request], config, use_tqdm=False)[0]
        for response in stream:
            text = response.choices[0].delta.content
            if text:
                yield text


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
