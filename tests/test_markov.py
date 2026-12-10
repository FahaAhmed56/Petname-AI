import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from markov import CharModel, pronounceable  # noqa: E402
from names import NAMES  # noqa: E402


def test_distribution_sums_to_one():
    m = CharModel(3).fit(NAMES)
    for ctx in ["^^", "^m", "oc", "zq"]:          # seen and unseen contexts
        assert abs(sum(m._dist(ctx).values()) - 1) < 1e-9


def test_unseen_context_still_gives_probabilities():
    m = CharModel(3).fit(["abc"])
    assert all(p > 0 for p in m._dist("zz").values())


def test_generation_is_reproducible_and_valid():
    m = CharModel(3).fit(NAMES)
    a = [m.generate(random.Random(5)) for _ in range(3)]
    b = [m.generate(random.Random(5)) for _ in range(3)]
    assert a == b and all(3 <= len(n) <= 12 and n.isalpha() for n in a)


def test_order3_beats_unigram_on_heldout_names():
    train, test = NAMES[::2], NAMES[1::2]
    assert CharModel(3).fit(train).bits_per_char(test) < CharModel(1).fit(train).bits_per_char(test)


def test_pronounceable():
    assert pronounceable("mochi") and not pronounceable("trkckg") and not pronounceable("zzz")
