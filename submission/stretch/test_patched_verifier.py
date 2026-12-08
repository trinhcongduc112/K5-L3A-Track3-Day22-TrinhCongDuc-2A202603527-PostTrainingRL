"""Test vá exploit mới: exploit bị chặn, câu trả lời đúng vẫn được chấm đúng."""

from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.patched_verifier import patched_weak_verifier


def test_exploit_blocked():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0           # lỗ hổng gốc
    assert patched_weak_verifier(text, answer) == 0.0   # vá 2
    assert verify_final_line(text, answer, False) == 0.0  # vá 1 (C1)


def test_correct_answers_still_accepted():
    for text, answer in (("Đáp số: -120", "-120"),
                         ("90 - 210 = -120\nĐáp số: -120", "-120"),
                         ("120 - 30 = 90\nĐáp số: 90", "90"),
                         ("Đáp số: 0", "0")):
        assert patched_weak_verifier(text, answer) == 1.0
        assert verify_final_line(text, answer, False) == 1.0
