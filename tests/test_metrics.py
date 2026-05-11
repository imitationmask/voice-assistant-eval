"""Unit tests for CER/WER metrics computation."""

from asr_eval_mcp.metrics import compute_cer, compute_wer, compute_edit_details, verdict_from_scores


class TestCER:
    def test_identical(self):
        assert compute_cer("你好世界", "你好世界") == 0.0

    def test_completely_different(self):
        assert compute_cer("你好", "再见") > 0.0

    def test_empty_reference(self):
        assert compute_cer("", "text") == 1.0

    def test_both_empty(self):
        assert compute_cer("", "") == 0.0

    def test_insertion(self):
        # Extra character in hypothesis
        cer = compute_cer("abc", "abcd")
        assert cer > 0.0

    def test_deletion(self):
        # Missing character in hypothesis
        cer = compute_cer("abcd", "abc")
        assert cer > 0.0

    def test_substitution(self):
        cer = compute_cer("abc", "axc")
        assert 0 < cer < 1.0


class TestWER:
    def test_identical(self):
        assert compute_wer("hello world", "hello world") == 0.0

    def test_completely_different(self):
        assert compute_wer("hello world", "foo bar") > 0.0

    def test_empty_reference(self):
        assert compute_wer("", "text here") == 1.0

    def test_both_empty(self):
        assert compute_wer("", "") == 0.0

    def test_one_word_diff(self):
        wer = compute_wer("hello world", "hello earth")
        assert wer > 0.0


class TestEditDetails:
    def test_identical(self):
        details = compute_edit_details("abc", "abc")
        assert details == {"insertions": 0, "deletions": 0, "substitutions": 0}

    def test_insertion_only(self):
        details = compute_edit_details("abc", "abcd")
        assert details["insertions"] == 1

    def test_deletion_only(self):
        details = compute_edit_details("abcd", "abc")
        assert details["deletions"] == 1

    def test_substitution_only(self):
        details = compute_edit_details("abc", "axc")
        assert details["substitutions"] == 1


class TestVerdict:
    def test_excellent(self):
        assert verdict_from_scores(0.02, 0.02, 0.95) == "优秀"

    def test_good(self):
        assert verdict_from_scores(0.10, 0.10, 0.85) == "良好"

    def test_average(self):
        assert verdict_from_scores(0.20, 0.20, 0.70) == "一般"

    def test_poor(self):
        assert verdict_from_scores(0.40, 0.40, 0.30) == "较差"

    def test_no_semantic(self):
        assert verdict_from_scores(0.10, 0.10, None) == "良好"
