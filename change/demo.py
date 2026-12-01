"""Launch the local CHANG-E image-to-poem Flask demo."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image, UnidentifiedImageError

from .inference import Generator, add_model_arguments, best
from .rules import RHYMING


def compose(generator, image, candidates):
    drafts = generator.generate_structured([image] * candidates)
    result = best([draft for draft in drafts if draft.composition.complete] or drafts)
    composition, score = result.composition, result.score
    poem = composition.poem
    selected = drafts.index(result) + 1
    draft_scores = [{"number": i, "score": round(draft.score.total, 2), "complete": draft.composition.complete}
                    for i, draft in enumerate(drafts, 1)]
    body = poem.render().splitlines()[1 if poem.title else 0:] if poem.complete else poem.lines
    return {
        "title": poem.title, "poem": "\n".join(body), "thought": composition.thought, "note": composition.note,
        "endings": [poem.lines[i][-1] for i in RHYMING] if poem.complete else [], "rhyme": score.rhyme_group,
        "selected": selected, "drafts": draft_scores,
        "status": "" if composition.complete else "本次输出不完整，可以重新生成。",
    }


def create_app(generator, examples, candidates):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    examples = tuple(Path(path).resolve(strict=True) for path in examples)
    inference_lock = Lock()

    @app.get("/")
    def index():
        return render_template("demo.html", examples=range(len(examples)))

    @app.get("/examples/<int:index>")
    def example_file(index):
        if index >= len(examples):
            abort(404)
        return send_file(examples[index])

    def generate(path):
        with inference_lock:
            return jsonify(compose(generator, path, candidates))

    @app.post("/api/poem")
    def generate_poem():
        upload = request.files.get("image")
        if upload and upload.filename:
            with TemporaryDirectory(prefix="change-image-") as folder:
                image = Path(folder) / "upload"
                upload.save(image)
                try:
                    with Image.open(image) as source:
                        if source.format not in {"JPEG", "PNG", "WEBP"}:
                            return jsonify(error="请选择 JPG、PNG 或 WebP 图片。"), 415
                        image_format = source.format.lower()
                        source.verify()
                except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError):
                    return jsonify(error="这张图片无法读取，请换一张再试。"), 400
                return generate(image.rename(image.with_suffix(f".{image_format}")))

        index = request.form.get("example", type=int)
        if index is not None and 0 <= index < len(examples):
            return generate(examples[index])
        return jsonify(error="请先上传或选择一张图片。"), 400

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify(error="图片需小于 16 MB。"), 413

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--example", type=Path, action="append", default=[])
    parser.add_argument("--candidates", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    generator = Generator(args.model, args.adapter, image_tiles=args.image_tiles, attention=args.attention)
    create_app(generator, args.example, args.candidates).run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
