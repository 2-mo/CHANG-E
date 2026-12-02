from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from change.data import LEXICON
from change.demo import create_app
from change.inference import StructuredCandidate
from change.rules import Prosody, parse
from change.structured import Composition


class DemoTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.example = Path(directory) / "example.png"
        Image.new("RGB", (8, 8)).save(self.example)
        self.poem = parse("《渡荆门送别》\n渡远荆门外，来从楚国游。\n山随平野尽，江入大荒流。\n"
                          "月下飞天镜，云生结海楼。\n仍怜故乡水，万里送行舟。")
        composition = Composition("从江面写起。", self.poem, "飞天镜指水中月影。")
        self.prosody = Prosody(LEXICON)
        self.candidate = StructuredCandidate(composition, self.prosody.score(self.poem))
        self.images = []
        self.stream_finished = False
        self.client = create_app(self, [self.example], 4).test_client()

    def generate_structured(self, images):
        self.images = images
        self.assertTrue(all(Path(image).is_file() for image in images))
        return [self.candidate for _ in images]

    def stream_structured(self, image):
        self.images = [image]
        yield "<thi"
        yield "nk>从江面"
        yield f"写起。</think>\n{self.poem.render()}\n<note>飞天镜指水中月影。</note>"
        self.assertTrue(image.is_file())
        self.stream_finished = True

    def test_examples_and_all_result_fields(self):
        page = self.client.get("/").get_data(as_text=True)
        for label in ("诗作", "思维链", "备注"):
            self.assertIn(label, page)
        self.assertNotIn(">标题<", page)
        self.assertEqual(self.client.get("/examples/0", buffered=True).mimetype, "image/png")
        self.assertEqual(self.client.get("/examples/1").status_code, 404)
        response = self.client.post("/api/poem", data={"example": "0"})
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["title"], self.poem.title)
        self.assertEqual(parse(result["poem"]).lines, self.poem.lines)
        self.assertEqual(result["thought"], "从江面写起。")
        self.assertEqual(result["note"], "飞天镜指水中月影。")
        self.assertEqual(result["endings"], list("游流楼舟"))
        self.assertTrue(result["review"]["form_complete"])
        self.assertEqual(result["review"]["tone_percent"], round(self.candidate.score.tone * 100))
        self.assertEqual(len(result["drafts"]), 4)

    def test_rare_character_hints_and_incomplete_prosody(self):
        poem = parse("《星躔》\n银汉望星躔，长风过月宫。")
        composition = Composition("从星空写起。", poem, "躔指星辰运行的轨迹。")
        self.candidate = StructuredCandidate(composition, self.prosody.score(poem))
        result = self.client.post("/api/poem", data={"example": "0"}).get_json()
        self.assertEqual(result["pronunciations"]["title"], [[1, "chán"]])
        self.assertEqual(result["pronunciations"]["poem"], [[4, "chán"]])
        self.assertEqual(result["review"], {"form_complete": False, "tone_percent": None})

    def test_upload_is_verified_and_cleaned_up(self):
        image_data = BytesIO(self.example.read_bytes())
        response = self.client.post("/api/poem", data={"image": (image_data, "another-name.png")})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(self.images[0].exists())
        response = self.client.post("/api/poem", data={"image": (BytesIO(b"plain text"), "not-a-photo.png")})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.post("/api/poem", data={"example": "-1"}).status_code, 400)

    def test_upload_stream_sends_thought_before_generation_finishes(self):
        data = {"image": (BytesIO(self.example.read_bytes()), "upload.png")}
        with self.client.post("/api/poem/stream", data=data, buffered=False) as response:
            self.assertEqual(response.mimetype, "application/x-ndjson")
            stream = iter(response.response)
            self.assertEqual(json.loads(next(stream)), {"type": "delta", "section": "thought", "text": "从江面"})
            self.assertFalse(self.stream_finished)
            self.assertTrue(self.images[0].is_file())
            remaining = list(map(json.loads, stream))
            self.assertEqual(remaining[-1]["result"]["thought"], "从江面写起。")
            self.assertEqual(remaining[-1]["result"]["note"], "飞天镜指水中月影。")
            self.assertTrue(self.stream_finished)
        self.assertFalse(self.images[0].exists())

    def test_stream_retries_overlong_verse_and_publishes_four_couplets(self):
        overlong = f"<think>第一次构思。</think>\n{self.poem.render()}\n山风吹古渡，海月上高楼。\n"
        overlong += "天阔星河转，江清夜色浮。\n<note>第一次备注。</note>"
        valid = f"<think>第二次构思。</think>\n{self.poem.render()}\n<note>第二次备注。</note>"
        with patch.object(self, "stream_structured", side_effect=[iter([overlong]), iter([valid])]):
            response = self.client.post("/api/poem/stream", data={"example": "0"})
            events = list(map(json.loads, response.get_data(as_text=True).splitlines()))
        self.assertEqual(events[:2], [{"type": "delta", "section": "thought", "text": "第一次构思。"},
                                      {"type": "retry"}])
        verses = [event["text"] for event in events if event.get("section") == "verse"]
        self.assertEqual(verses, [self.poem.render()])
        self.assertEqual(events[-1]["result"]["thought"], "第二次构思。")
        self.assertEqual(events[-1]["result"]["note"], "第二次备注。")
        self.assertEqual(len(events[-1]["result"]["poem"].splitlines()), 4)

    def test_stream_stops_retries_without_publishing_invalid_verse(self):
        incomplete = "<think>从月面写起。</think>《月夜》\n星光照月明。<note>月色很美。</note>"
        with patch.object(self, "stream_structured", side_effect=lambda _: iter([incomplete])) as generate:
            response = self.client.post("/api/poem/stream", data={"example": "0"})
            events = list(map(json.loads, response.get_data(as_text=True).splitlines()))
        self.assertEqual(generate.call_count, 3)
        self.assertEqual([event["type"] for event in events].count("retry"), 2)
        self.assertEqual(events[-1]["type"], "error")
        self.assertTrue(all(event.get("section") == "thought" for event in events if event["type"] == "delta"))
