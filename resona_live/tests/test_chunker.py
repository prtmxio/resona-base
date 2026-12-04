from resona_live.chunker import chunk

LONG = "Well, I think we should go to the market today, and then we can cook dinner together, if you like."


def test_comma_split():
    out = chunk(LONG, 20)
    assert len(out) > 1
    assert out[0].endswith(",")


def test_numbers_not_split():
    assert chunk("It costs 5,000 rupees and that is quite a lot of money", 5) == [
        "It costs 5,000 rupees and that is quite a lot of money"
    ]
    s = "The total was 1,00,000 rupees in the end for everything we bought"
    assert chunk(s, 5) == [s]


def test_danda_split():
    for mark in "।॥":
        s = f"मैं आज बाजार जा रहा हूँ{mark} फिर हम साथ में खाना बनाएंगे और खाएंगे"
        out = chunk(s, 10)
        assert len(out) == 2
        assert out[0].endswith(mark)


def test_no_clause_stays_whole():
    s = "this sentence has no clause boundary at all but is fairly long"
    assert chunk(s, 5) == [s]


def test_min_words():
    out = chunk(LONG, 5)
    assert len(out) > 1
    assert all(len(c.split()) >= 6 for c in out)


def test_short_remainder_merges_into_previous():
    out = chunk("one two three four five six seven, eight nine", 5)
    assert out == ["one two three four five six seven, eight nine"]


def test_only_chunk_kept_even_if_short():
    assert chunk("hi, there", 100) == ["hi, there"]


def test_join_invariant():
    for s in (LONG, "  spaced   out,   text  here,\tand more words, to go ", "a; b: c, d"):
        for target in (1, 10, 40, 500):
            assert " ".join(chunk(s, target)) == " ".join(s.split())


def test_empty():
    assert chunk("", 10) == []
    assert chunk("   \n ", 10) == []


def test_long_run_on_without_punctuation_is_cut_on_words():
    s = " ".join(["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"] * 10)
    out = chunk(s, 80)
    assert len(out) > 3
    assert " ".join(out) == s
    assert all(len(o.split()) >= 6 for o in out)
    assert max(len(o) for o in out) < 120


def test_under_max_chars_stays_whole():
    s = " ".join(["word"] * 40)
    assert len(s) <= 240 and chunk(s, 80) == [s]
