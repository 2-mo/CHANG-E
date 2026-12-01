import unittest
from pathlib import Path

from change.data import LEXICON, Picture, group_images, make_splits
from change.inference import parse_explanation
from change.rules import Poem, Prosody, parse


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

    def test_explanation_extracts_prose_and_drops_a_rewritten_poem(self):
        self.assertEqual(parse_explanation(f"构思：\n{POEM}\n备注：星槎指航行的船。<|im_end|>"),
                         ("", "星槎指航行的船。"))
        self.assertEqual(parse_explanation("主体：火箭\n说明：诗中写成银箭。\n词意：揽月指探月。"),
                         ("诗中写成银箭。", "揽月指探月。"))
        self.assertEqual(parse_explanation("**创作构思：**用红旗点题。\n**解释：**赤旌指红旗。"),
                         ("用红旗点题。", "赤旌指红旗。"))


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
