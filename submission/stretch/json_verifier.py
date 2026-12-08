"""S3 · Verifier cho đầu ra JSON {"net_quantity": <int>}.

Hợp đồng (chặt như C1, nhưng cho đầu ra có cấu trúc):
- Toàn bộ completion (bỏ whitespace hai đầu) là đúng MỘT object JSON, không có chữ hay code fence bao quanh.
- Object có đúng một khóa "net_quantity"; khóa trùng ở bất kỳ cấp nào bị loại
  (json.loads mặc định giữ giá trị CUỐI, nên {"net_quantity": 9, "net_quantity": 12} sẽ lọt nếu không chặn).
- Giá trị phải là int JSON thật: không nhận bool (vì True == 1 trong Python), float (12.0),
  chuỗi ("12"), null, NaN/Infinity.
- Completion bị cắt (truncated=True) luôn 0.0. answer phải là số nguyên chuẩn C0.
Chỉ dùng thư viện chuẩn.
"""

import json

from rlvr.verifiers import verify_integer

FIELD = "net_quantity"


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey("Khóa JSON bị trùng.")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"Hằng số JSON không hợp lệ: {name}")


def parse_net_quantity(text):
    """Trả int của net_quantity nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                           parse_constant=_reject_constant)
    except ValueError:  # gồm JSONDecodeError, khóa trùng, NaN/Infinity
        return None
    if not isinstance(value, dict) or set(value) != {FIELD}:
        return None
    quantity = value[FIELD]
    if type(quantity) is not int:  # loại bool, float, str, None
        return None
    return quantity


def verify_json(text, answer, truncated=False):
    """1.0 nếu JSON đúng hợp đồng, không bị cắt và net_quantity bằng answer; ngược lại 0.0."""
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    if not isinstance(answer, str) or verify_integer(answer, answer) != 1.0:
        return 0.0
    quantity = parse_net_quantity(text)
    return 1.0 if quantity is not None and str(quantity) == answer else 0.0
