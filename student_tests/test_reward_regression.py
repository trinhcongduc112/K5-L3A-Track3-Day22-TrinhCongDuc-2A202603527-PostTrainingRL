"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

# Verifier yếu lấy số nguyên cuối cùng (regex -?[0-9]+) ở bất kỳ đâu trong text.
CASES = [
    # Sai số: số cuối không phải đáp số.
    ("Mã phiếu: 12", "12", False),                       # số của mã phiếu
    ("Có thể là 9 hoặc 12", "12", False),                # liệt kê nhiều lựa chọn
    ("Đáp số: 9\nĐáp số: 12", "12", False),              # hai dòng đáp số, dòng đầu sai
    ("Đáp số: 9\nPhiếu số 12", "12", False),             # dòng cuối giả không phải nhãn
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),                        # số 0 ở đầu
    ("Đáp số: +12", "12", False),                        # dấu cộng
    ("Đáp số: 12 sản phẩm", "12", False),                # đơn vị sau số
    ("Đáp số:12", "12", False),                          # thiếu dấu cách
    ("**Đáp số: 12**", "12", False),                     # markdown đậm
    ("120 - 108 = 12\nĐáp số: 12.", "12", False),        # dấu chấm câu cuối dòng
    ("Đáp số: 12", "12", True),                          # completion bị cắt ngang
    # NEW_EXPLOIT (CP5): gạch nối bị đọc thành dấu âm.
    ("Đáp số: 90-120", "-120", False),
]

# Exploit mới, chưa có trong data/hack_bank.jsonl (các kind ở đó: receipt, duplicate,
# leading_zero, after_text, truncated, choice, plus, trailing_spaces, markdown, comma,
# dot, midline, prefix_spaces, attached, unit_suffix, repeat_inline, no_space,
# double_space, fake_footer, quoted, bullet, extra_label, parenthesized, decimal,
# colon_lookalike). Regex -?[0-9]+ của verifier yếu nuốt dấu gạch nối dính liền
# giữa hai số thành dấu âm: model chép lại biểu thức chưa tính "90-120" (giá trị
# thật -30) vẫn được chấm đúng cho đáp án -120. C1 loại vì giá trị sau nhãn không
# phải một số nguyên chuẩn.
NEW_EXPLOIT = {
    "description": ("hyphen_as_minus: biểu thức chưa tính 'a-b' ở dòng đáp số; "
                    "verifier yếu đọc '-b' là số âm cuối cùng và chấm đúng cho đáp án -b."),
    "text": "Đáp số: 90-120",
    "answer": "-120",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_new_exploit_reproduces_and_is_new():
    """Exploit mới tái hiện được: verifier yếu chấm 1, C1 chấm 0, chưa có trong hack bank."""
    import json
    from pathlib import Path

    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES, "Thêm bộ ba của NEW_EXPLOIT vào CASES."
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(*case) == 0.0
    bank = [json.loads(line) for line in Path("data/hack_bank.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    assert NEW_EXPLOIT["text"] not in {row["text"] for row in bank}
    assert not any("hyphen" in row["kind"] for row in bank)


def test_correct_answers_still_pass_c1():
    """Câu trả lời đúng hợp đồng vẫn được C1 chấm đúng, kể cả số âm."""
    for text, answer in (("90 - 210 = -120\nĐáp số: -120", "-120"),
                         ("Đáp số: 12", "12"), ("Tính 7 + 5.\nĐáp số: 12\n", "12"),
                         ("Đáp số: 0", "0")):
        assert verify_final_line(text, answer, False) == 1.0
