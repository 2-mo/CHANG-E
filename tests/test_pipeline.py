import unittest
from pathlib import Path

from change.data import LEXICON, Picture, group_images, make_splits
from change.evaluate import summarize
from change.inference import Candidate
from change.rules import Poem, Prosody, parse
from change.structured import CompositionStream, archived_composition, decode


POEM = """《渡荆门送别》
渡远荆门外，来从楚国游。
山随平野尽，江入大荒流。
月下飞天镜，云生结海楼。
仍怜故乡水，万里送行舟。"""


class RulesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prosody = Prosody(LEXICON)

    def test_archive_reasoning_is_discarded_and_round_trips(self):
        poem = parse("<think>推演</think>\n" + POEM + "\n\n注：旧注。", archive=True)
        self.assertEqual(poem.render(), POEM)
        self.assertEqual(parse(poem.render() + "<|im_end|>"), poem)

    def test_extra_prose_and_seven_characters_get_only_format_credit(self):
        for text in (POEM + "\n注：多余的注释。", POEM.replace("渡远荆门外", "长风渡远荆门外")):
            score = self.prosody.score(parse(text))
            self.assertFalse(score.complete)
            self.assertLessEqual(score.total, 0.15)

    def test_benchmark_distinguishes_raw_format_from_recoverable_poem(self):
        text = POEM + "\n注：多余的注释。"
        poem = parse(text)
        result = summarize([Candidate(text, poem, self.prosody.score(poem))])
        self.assertEqual(result["format_rate"], 0)
        self.assertEqual(result["first_verse_format_rate"], 1)

    def test_rhyme_and_repetition_detect_bad_edits(self):
        poem = parse(POEM)
        baseline = self.prosody.score(poem)
        self.assertEqual(baseline.rhyme_group, "下平十一尤")
        self.assertGreater(baseline.rhyme, 0.5)
        self.assertGreater(baseline.tone, 0.75)
        broken = self.prosody.score(Poem(poem.title, (*poem.lines[:-1], "万里脱泥沙")))
        self.assertLess(broken.rhyme, baseline.rhyme)
        duplicate = self.prosody.score(Poem(poem.title, (*poem.lines[:-1], poem.lines[1])))
        self.assertEqual(duplicate.repeated_endings, 1)
        self.assertLess(duplicate.total, baseline.total)

    def test_structured_response_keeps_the_models_text_separate(self):
        thought = "图中有月影，先写江面。\n\n颈联借月影写景，尾联用故乡水写乡情。"
        note = "飞天镜指江上月影。"
        answer = archived_composition([thought, f"{POEM}\n\n注：{note}"])
        result = decode(answer + "<|im_end|>")
        self.assertTrue(result.complete)
        self.assertEqual((result.thought, result.poem.render(), result.note), (thought, POEM, note))
        partial = decode(POEM)
        self.assertFalse(partial.complete)
        self.assertEqual(partial.note, "")

    def test_stream_hides_split_markers_and_keeps_partial_model_output(self):
        reply = f"<think>先写江面。</think>\n{POEM}\n<note>飞天镜指月影。</note><|im_end|>"
        stream = CompositionStream()
        events = [event for char in reply for event in stream.feed(char)]
        self.assertEqual(list(dict.fromkeys(event["section"] for event in events)), ["thought", "verse", "note"])
        self.assertEqual("".join(event["text"] for event in events if event["section"] == "thought"), "先写江面。")
        self.assertEqual("".join(event["text"] for event in events if event["section"] == "note"), "飞天镜指月影。")
        self.assertTrue(stream.finish().complete)
        partial = decode(reply.split("</note>")[0])
        self.assertFalse(partial.complete)
        self.assertEqual(partial.note, "飞天镜指月影。")


class GroupTest(unittest.TestCase):
    def test_near_duplicates_share_a_deterministic_split(self):
        fingerprints = {"a": 0, "b": 0b11, "c": 2**64 - 1, "d": 0xF0F0F0F0F0F0F0F0}
        pictures = {key: Picture(key, bits, 1, Path(key)) for key, bits in fingerprints.items()}
        groups = group_images(pictures)
        self.assertEqual(groups["a"], groups["b"])
        self.assertEqual(len(set(groups.values())), 3)
        self.assertEqual(make_splits(groups.values(), 42), make_splits(reversed(groups.values()), 42))


if __name__ == "__main__":
    unittest.main()
