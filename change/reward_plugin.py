"""ms-swift plugin exposing the CHANG-E prosody reward."""

from swift.plugin import ORM, orms

from change.data import LEXICON
from change.rules import Prosody, parse


class FiveCharacterReward(ORM):
    def __init__(self):
        self.prosody = Prosody(LEXICON)

    def __call__(self, completions, **kwargs):
        return [self.prosody.score(parse(text)).total for text in completions]


orms["change_prosody"] = FiveCharacterReward
