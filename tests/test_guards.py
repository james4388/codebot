from codebot.agent.guards import GibberishThrottle, is_gibberish_or_loop


def test_punctuation_flood():
    assert is_gibberish_or_loop("GOGOGO!!!!!!!!!!!!")[0] is True


def test_chanting_loop():
    assert is_gibberish_or_loop("a la carte " * 40)[0] is True


def test_letter_salad():
    assert is_gibberish_or_loop("l A l d o n e L P B U S O N E C v r i p " * 5)[0] is True


def test_normal_text_passes():
    ok, _ = is_gibberish_or_loop(
        "This is a perfectly normal sentence about carefully solving the problem step by step.")
    assert ok is False


def test_throttle_only_checks_past_step():
    t = GibberishThrottle(step=500, min_len=200)
    assert t.check("x" * 100) == (False, "")   # below min_len -> skipped
    hit, _ = t.check("!" * 300)                 # crosses min_len -> real scan
    assert hit is True
