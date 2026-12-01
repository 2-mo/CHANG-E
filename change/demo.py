"""Launch the local CHANG-E image-to-poem Gradio demo."""

import argparse
from pathlib import Path

from .inference import Generator, add_model_arguments, best
from .rules import RHYMING


def build_ui(generator, annotator, examples, candidates):
    import gradio as gr

    def generate(image):
        if image is None:
            raise gr.Error("请先上传一张图片。")
        drafts = generator.generate([image] * candidates)
        result = best(drafts)
        poem, score = result.poem, result.score
        draft_scores = "、".join(f"第 {i} 首 {draft.score.total:.2f}" for i, draft in enumerate(drafts, 1))
        trace = [f"共生成 {len(drafts)} 首，选用第 {drafts.index(result) + 1} 首。", f"格律分：{draft_scores}。"]
        title = f"《{poem.title}》" if poem.title else ""
        if not poem.complete:
            return title, result.text, "\n".join(trace), "", "诗句格式未通过校验，可以重新生成。"
        idea, note = annotator.explain(image, poem)
        if idea:
            trace.insert(0, f"创作构思：{idea}")
        body = "\n".join(poem.render().splitlines()[1 if title else 0:])
        endings = "、".join(poem.lines[i][-1] for i in RHYMING)
        checks = [f"第 2、4、6、8 句韵脚：{endings}。"]
        if score.rhyme_group:
            checks.append(f"最接近的平水韵部：{score.rhyme_group}。")
        if note:
            checks.insert(0, note)
        return title, body, "\n".join(trace), "\n".join(checks), ""

    with gr.Blocks(title="CHANG-E · 看图赋诗") as demo:
        gr.Markdown("# CHANG-E · 看图赋诗")
        with gr.Row():
            with gr.Column():
                picture = gr.Image(value=str(examples[0].resolve()) if examples else None,
                                   type="filepath", label="探月图像")
                button = gr.Button("赋诗", variant="primary")
            with gr.Column():
                title = gr.Textbox(label="标题", interactive=False)
                poem = gr.Textbox(label="诗作", lines=4, interactive=False)
                status = gr.Markdown()
        with gr.Row():
            process = gr.Textbox(label="思维链（创作构思与选稿）", lines=4, interactive=False)
            notes = gr.Textbox(label="备注", lines=4, interactive=False)
        outputs = [title, poem, process, notes, status]
        if examples:
            gr.Examples([[str(path.resolve())] for path in examples], inputs=[picture], label="示例")
            demo.load(generate, inputs=[picture], outputs=outputs, concurrency_id="generate", api_name=False)
        button.click(generate, inputs=[picture], outputs=outputs, concurrency_id="generate", api_name="poem")
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--notes-model", help="Optional model for the prose explanations")
    parser.add_argument("--example", type=Path, action="append", default=[])
    parser.add_argument("--candidates", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    generator = Generator(args.model, args.adapter, image_tiles=args.image_tiles, attention=args.attention)
    annotator = (Generator(args.notes_model, batch_size=1, image_tiles=args.image_tiles, attention=args.attention)
                 if args.notes_model else generator)
    build_ui(generator, annotator, args.example, args.candidates).queue().launch(
        server_name=args.host, server_port=args.port,
    )


if __name__ == "__main__":
    main()
