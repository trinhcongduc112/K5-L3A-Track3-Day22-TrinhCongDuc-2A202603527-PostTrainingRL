"""Split tasks and calibrate offline group sampling."""

import json
import math
import numbers
import re

from .prompting import prompt_hash

_TOKEN = re.compile(r"\s*(?:([0-9]+)|([-+*()]))")
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_RANK = {"heldout": 0, "dev": 1, "train_pool": 2}


def _tokenize(expr):
    """Tách expr thành token ("num", chữ số ASCII) hoặc ("op", ký hiệu)."""
    tokens, pos = [], 0
    stripped = expr.rstrip()
    while pos < len(stripped):
        match = _TOKEN.match(stripped, pos)
        if match is None:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức tại vị trí {pos}.")
        number, symbol = match.groups()
        tokens.append(("num", number) if number is not None else ("op", symbol))
        pos = match.end()
    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    return tokens


class _Parser:
    """Recursive descent, kết hợp trái:
    expr := term (('+' | '-') term)*
    term := factor ('*' factor)*
    factor := số | '-' số | '(' expr ')'
    """

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self):
        token = self.peek()
        if token is None:
            raise ValueError("Biểu thức kết thúc sớm.")
        self.pos += 1
        return token

    def parse(self):
        tree = self.expr()
        if self.peek() is not None:
            raise ValueError("Thừa ký hiệu sau biểu thức.")
        return tree

    def expr(self):
        left = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()[1]
            left = (op, left, self.term())
        return left

    def term(self):
        left = self.factor()
        while self.peek() == ("op", "*"):
            self.take()
            left = ("*", left, self.factor())
        return left

    def factor(self):
        kind, value = self.take()
        if kind == "num":
            return int(value)
        if value == "-":  # dấu âm một ngôi chỉ được đứng trước một literal
            kind, value = self.take()
            if kind != "num":
                raise ValueError("Dấu âm một ngôi phải đứng trước literal số nguyên.")
            return -int(value)
        if value == "(":
            inner = self.expr()
            if self.take() != ("op", ")"):
                raise ValueError("Thiếu ngoặc đóng.")
            return inner
        raise ValueError(f"Ký hiệu không mong đợi: {value}")


def _canonical(tree):
    if isinstance(tree, int):
        return str(tree)
    op, left, right = tree
    left, right = _canonical(left), _canonical(right)
    if op in ("+", "*"):
        left, right = sorted((left, right))
    return f"({left}{op}{right})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical(_Parser(_tokenize(expr)).parse())


def _nonempty_str(value):
    return isinstance(value, str) and value != ""


def _validate_task_row(row):
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    if not _nonempty_str(row.get("id")) or not _nonempty_str(row.get("family")):
        raise ValueError("id và family phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError(f"expr phải là str: {row['id']}")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not all(isinstance(message, dict) for message in prompt):
        raise ValueError(f"prompt phải là danh sách message: {row['id']}")
    if row.get("split") not in _SPLITS:
        raise ValueError(f"split không hợp lệ: {row['id']}")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách dict.")
    if isinstance(heldout_families, str) or not all(isinstance(f, str) for f in heldout_families):
        raise ValueError("heldout_families phải là tuple các str.")
    heldout_families = set(heldout_families)

    prepared = []
    for row in rows:
        _validate_task_row(row)
        if row["family"] in heldout_families:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError(f"Họ {row['family']} không thuộc held-out nhưng có split heldout: {row['id']}")
        try:
            fingerprint = expr_fingerprint(row["expr"])
            digest = prompt_hash(row["prompt"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Dòng sai cấu trúc: {row['id']}") from error
        order = (row["id"], _SPLIT_RANK[target],
                 json.dumps(row, ensure_ascii=False, sort_keys=True))
        prepared.append((order, target, fingerprint, digest, row))

    splits = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    for _, target, fingerprint, digest, row in sorted(prepared, key=lambda item: item[0]):
        if row["id"] in seen_ids or digest in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)
        splits[target].append(dict(row))
    return splits


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, numbers.Real):
        raise ValueError("p phải là số thực.")
    p = float(p)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("p phải nằm trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if G == 1 or p in (0.0, 1.0):
        return 1.0
    return float(p ** G + (1.0 - p) ** G)


def _validate_passrates(passrates):
    """Kiểm dữ liệu calibration và trả dict id -> dòng."""
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách dict.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        if not _nonempty_str(row.get("id")) or not _nonempty_str(row.get("family")):
            raise ValueError("id và family phải là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c phải là int trong [0, 8]: {row['id']}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {row['id']}")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8 và đều là int.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    by_id = _validate_passrates(passrates)

    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    cursors = {family: 0 for family in queues}
    selected = []
    while len(selected) < n:
        for family in sorted(queues):
            if cursors[family] < len(queues[family]):
                selected.append(queues[family][cursors[family]])
                cursors[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    by_id = _validate_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if (isinstance(ids, str) or not isinstance(ids, (list, tuple))
            or not all(isinstance(task_id, str) for task_id in ids)):
        raise ValueError("ids phải là danh sách str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids bị lặp.")
    for task_id in ids:
        if task_id not in by_id:
            raise ValueError(f"Thiếu ID trong passrates: {task_id}")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) / len(ids)
