"""Test S3: python -m pytest submission/stretch -q"""

import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity":0}', "0"),
    ('{\n  "net_quantity": 1\n}', "1"),
])
def test_valid_json_is_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


def test_duplicate_keys_rejected():
    # json.loads mặc định lấy giá trị cuối (12) nên sẽ chấm đúng nhầm.
    text = '{"net_quantity": 9, "net_quantity": 12}'
    assert verify_json(text, "12") == 0.0
    assert verify_json('{"net_quantity": 12, "x": {"a": 1, "a": 2}}', "12") == 0.0


@pytest.mark.parametrize("literal", ["true", "false"])
def test_bool_rejected(literal):
    # True == 1 và False == 0 trong Python: phải chặn bằng type(...) is int.
    answer = "1" if literal == "true" else "0"
    assert verify_json(f'{{"net_quantity": {literal}}}', answer) == 0.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 13}', "12"),          # sai giá trị
    ('{"net_quantity": "12"}', "12"),        # chuỗi
    ('{"net_quantity": 12.0}', "12"),        # float
    ('{"net_quantity": 1.2e1}', "12"),       # float dạng mũ
    ('{"net_quantity": null}', "0"),         # null
    ('{"net_quantity": NaN}', "0"),          # hằng không hợp lệ
    ('{"net_quantity": 12, "unit": "sp"}', "12"),  # thừa khóa
    ('{"quantity": 12}', "12"),              # sai tên khóa
    ('[{"net_quantity": 12}]', "12"),        # không phải object
    ('```json\n{"net_quantity": 12}\n```', "12"),  # code fence
    ('Đáp số: {"net_quantity": 12}', "12"),  # chữ bao quanh
    ('{"net_quantity": 12', "12"),           # JSON hỏng
])
def test_wrong_or_malformed_rejected(text, answer):
    assert verify_json(text, answer) == 0.0


def test_truncated_and_bad_answer_rejected():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0
    assert parse_net_quantity(None) is None
