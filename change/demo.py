"""Launch the local CHANG-E image-to-poem Flask demo."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from flask import Flask, Response, abort, jsonify, render_template, request, send_file
from PIL import Image, UnidentifiedImageError
from pypinyin import Style, pinyin
from werkzeug.exceptions import BadRequest, UnsupportedMediaType

from .inference import Generator, StructuredCandidate, add_model_arguments, best
from .model import link_model_for_vllm
from .rules import RHYMING, parse
from .structured import CompositionStream

STREAM_ATTEMPTS = 3


def compose(generator, image, candidates):
    drafts = generator.generate_structured([image] * candidates)
    result = best([draft for draft in drafts if draft.composition.complete] or drafts)
    return result_payload(result, drafts)


def pronunciations(text):
    hints = []
    syllables = pinyin(text, style=Style.TONE, errors=list)
    for index, (character, readings) in enumerate(zip(text, syllables, strict=True)):
        if readings[0] == character:
            continue
        # GB2312 level one is a practical common-character list for selective annotations.
        encoded = character.encode("gb2312", errors="ignore")
        if not encoded or encoded[0] >= 0xD8:
            hints.append((index, readings[0]))
    return hints


def result_payload(result, drafts):
    composition, score = result.composition, result.score
    poem = composition.poem
    selected = drafts.index(result) + 1
    draft_scores = [{"number": i, "score": round(draft.score.total, 2), "complete": draft.composition.complete}
                    for i, draft in enumerate(drafts, 1)]
    lines = poem.render().splitlines()[1 if poem.title else 0:] if poem.complete else poem.lines
    body = "\n".join(lines)
    return {
        "title": poem.title, "poem": body, "thought": composition.thought, "note": composition.note,
        "pronunciations": {"title": pronunciations(poem.title), "poem": pronunciations(body)},
        "review": {"form_complete": score.complete, "tone_percent": round(score.tone * 100) if score.complete else None},
        "endings": [poem.lines[i][-1] for i in RHYMING] if poem.complete else [], "rhyme": score.rhyme_group,
        "selected": selected, "drafts": draft_scores,
        "status": "" if composition.complete else "本次输出不完整，可以重新生成。",
    }


def stream_line(event):
    return json.dumps(event, ensure_ascii=False) + "\n"


def stream_composition(generator, image):
    parser = CompositionStream()
    verse = []
    poem = None
    chunks = generator.stream_structured(image)
    try:
        for chunk in chunks:
            for event in parser.feed(chunk):
                section = event["section"]
                if section == "thought":
                    yield stream_line(event)
                elif section == "verse":
                    verse.append(event["text"])
                else:
                    if poem is None:
                        poem = parse("".join(verse))
                        if poem.complete and poem.title:
                            yield stream_line({"type": "delta", "section": "verse", "text": poem.render()})
                    if poem.complete and poem.title:
                        yield stream_line(event)
    finally:
        # Finish the backend iterator before releasing its inference lock on disconnect.
        for _ in chunks:
            pass
    return parser.finish()


def request_image(examples):
    upload = request.files.get("image")
    if upload and upload.filename:
        temporary = TemporaryDirectory(prefix="change-image-")
        try:
            image = Path(temporary.name) / "upload"
            upload.save(image)
            try:
                with Image.open(image) as source:
                    if source.format not in {"JPEG", "PNG", "WEBP"}:
                        raise UnsupportedMediaType("请选择 JPG、PNG 或 WebP 图片。")
                    image_format = source.format.lower()
                    source.verify()
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as error:
                raise BadRequest("这张图片无法读取，请换一张再试。") from error
            return image.rename(image.with_suffix(f".{image_format}")), temporary
        except Exception:
            temporary.cleanup()
            raise
    index = request.form.get("example", type=int)
    if index is not None and 0 <= index < len(examples):
        return examples[index], None
    raise BadRequest("请先上传或选择一张图片。")


def create_app(generator, examples, candidates):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    examples = tuple(Path(path).resolve(strict=True) for path in examples)
    cropped_examples = {index for index, path in enumerate(examples)
                        if path.name == "bf9542f1b616b4bf6554f489.jpg"}
    inference_lock = Lock()

    @app.get("/")
    def index():
        return render_template("demo.html", examples=range(len(examples)), cropped_examples=cropped_examples)

    @app.get("/examples/<int:index>")
    def example_file(index):
        if index >= len(examples):
            abort(404)
        return send_file(examples[index])

    @app.post("/api/poem")
    def generate_poem():
        image, temporary = request_image(examples)
        try:
            with inference_lock:
                return jsonify(compose(generator, image, candidates))
        finally:
            if temporary:
                temporary.cleanup()

    @app.post("/api/poem/stream")
    def stream_poem():
        image, temporary = request_image(examples)

        def reply():
            try:
                for attempt in range(STREAM_ATTEMPTS):
                    if attempt:
                        yield '{"type":"retry"}\n'
                    with inference_lock:
                        composition = yield from stream_composition(generator, image)
                    if composition.complete:
                        draft = StructuredCandidate(composition, generator.prosody.score(composition.poem))
                        result = result_payload(draft, [draft])
                        yield stream_line({"type": "result", "result": result})
                        return
                yield '{"type":"error","error":"这次未生成完整的五言律诗，可以再试一次。"}\n'
            except Exception:
                app.logger.exception("Poem stream failed")
                yield '{"type":"error","error":"赋诗中断，可以重新生成。"}\n'

        response = Response(reply(), mimetype="application/x-ndjson",
                            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        if temporary:
            response.call_on_close(temporary.cleanup)
        return response

    @app.errorhandler(BadRequest)
    @app.errorhandler(UnsupportedMediaType)
    def invalid_image(error):
        return jsonify(error=error.description), error.code

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify(error="图片需小于 16 MB。"), 413

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--example", type=Path, action="append", default=[])
    parser.add_argument("--candidates", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--backend", choices=("pt", "vllm"), default="pt")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.35, help="vLLM GPU memory fraction")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.backend == "vllm" and args.adapter:
        parser.error("vLLM requires merged weights from python -m change.model --merge-sft")
    with ExitStack() as stack:
        model = args.model
        if args.backend == "vllm":
            directory = stack.enter_context(TemporaryDirectory(prefix="change-vllm-"))
            model = link_model_for_vllm(model, directory, args.image_tiles)
        generator = Generator(model, args.adapter, image_tiles=args.image_tiles, attention=args.attention,
                              backend=args.backend, gpu_memory_utilization=args.gpu_memory_utilization)
        create_app(generator, args.example, args.candidates).run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
