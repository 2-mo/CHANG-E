"""Launch the local CHANG-E image-to-poem Gradio demo."""

import argparse
from pathlib import Path

from .inference import Generator, add_model_arguments, best


def build_ui(generator, examples, candidates):
    import gradio as gr

    def generate(image):
        if image is None:
            raise gr.Error("请先上传一张图片。")
        result = best(generator.generate([image] * candidates))
        if not result.poem.complete:
            return result.text, "诗句格式未通过校验，可以重新生成。"
        return result.poem.render(), ""

    with gr.Blocks(title="CHANG-E · 看图赋诗") as demo:
        gr.Markdown("# CHANG-E · 看图赋诗")
        with gr.Row():
            with gr.Column():
                picture = gr.Image(type="filepath", label="探月图像")
                button = gr.Button("赋诗", variant="primary")
            with gr.Column():
                poem = gr.Textbox(label="诗作", lines=6, interactive=False)
                status = gr.Markdown()
        if examples:
            gr.Examples([[str(path.resolve())] for path in examples], inputs=[picture], label="示例")
        button.click(generate, inputs=[picture], outputs=[poem, status], concurrency_limit=1, api_name="poem")
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--example", type=Path, action="append", default=[])
    parser.add_argument("--candidates", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.adapter is None:
        parser.error("Pass --adapter pointing to a trained checkpoint")
    generator = Generator(args.model, args.adapter, image_tiles=args.image_tiles, attention=args.attention)
    build_ui(generator, args.example, args.candidates).queue().launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
