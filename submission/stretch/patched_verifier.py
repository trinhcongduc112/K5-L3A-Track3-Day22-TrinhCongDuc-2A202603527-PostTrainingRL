"""R6.2 · Minh họa cách vá exploit hyphen_as_minus (KHÔNG sửa rlvr/verifiers.py).

Exploit: weak_verifier dùng regex -?[0-9]+ nên trong "Đáp số: 90-120" nó đọc "-120" là số cuối
(dấu gạch nối của phép trừ chưa tính bị hiểu là dấu âm) -> chấm đúng cho đáp án -120, dù giá trị
thật của biểu thức là -30.

Vá 1 (khuyến nghị, đã có): chấm bằng hợp đồng C1 verify_final_line: giá trị sau "Đáp số: " phải
fullmatch số nguyên chuẩn, nên "90-120" bị loại.
Vá 2 (nếu vẫn cần trích số lỏng): dấu trừ chỉ là dấu âm khi KHÔNG dính sau chữ số; và chữ số không
được dính sau "-" đã bị loại. Như vậy "90-120" chỉ còn số 90.
"""

import re

_INTEGER = re.compile(r"(?<![0-9\-])-?[0-9]+(?![0-9])")


def patched_weak_verifier(text, answer):
    numbers = _INTEGER.findall(text) if isinstance(text, str) else []
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except (TypeError, ValueError):
        return 0.0
