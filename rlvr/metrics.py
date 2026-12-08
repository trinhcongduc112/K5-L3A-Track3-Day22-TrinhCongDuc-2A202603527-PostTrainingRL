"""Pass-at-k and paired, family-stratified intervals."""

import math
import numbers
import random


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


def _nonempty_str(value):
    return isinstance(value, str) and value != ""


def _validate_eval_row(row):
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    if not all(_nonempty_str(row.get(key)) for key in ("checkpoint", "family", "id")):
        raise ValueError("checkpoint, family, id phải là str khác rỗng.")
    if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
        raise ValueError("sample_idx phải là int không âm.")
    if not all(isinstance(row.get(key), bool) for key in ("greedy", "formatted", "truncated")):
        raise ValueError("greedy, formatted, truncated phải là bool.")
    if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1.")
    if not _is_int(row.get("length")) or row["length"] < 0:
        raise ValueError("length phải là int không âm.")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not all(_is_int(value) for value in (n, c, k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    for data in (a, b, families):
        if not isinstance(data, dict) or not data:
            raise ValueError("a, b, families phải là dict khác rỗng.")
    if not set(a) == set(b) == set(families):
        raise ValueError("a, b, families phải có cùng tập ID.")
    if not all(_nonempty_str(task_id) for task_id in a):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_finite(a[i]) and _is_finite(b[i]) for i in a):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(_nonempty_str(family) for family in families.values()):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters <= 0 or not _is_int(seed):
        raise ValueError("iters phải là int dương, seed phải là int.")

    by_family = {}
    for task_id in sorted(a):
        by_family.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    strata = [by_family[family] for family in sorted(by_family)]
    ordered = [delta for stratum in strata for delta in stratum]
    total = len(ordered)
    estimate = sum(ordered) / total

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = 0.0
        for stratum in strata:
            m = len(stratum)
            for _ in range(m):
                drawn += stratum[rng.randrange(m)]
        means.append(drawn / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    return estimate, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if (isinstance(k_list, (str, bytes)) or not all(_is_int(k) and k > 0 for k in k_list)
            or len(set(k_list)) != len(k_list) or not k_list):
        raise ValueError("k_list phải là dãy int dương không trùng.")
    k_list = list(k_list)
    pairs = {}
    for row in rows:
        _validate_eval_row(row)
        pair = pairs.setdefault((row["checkpoint"], row["id"]),
                                {"family": row["family"], "samples": set(), "rows": []})
        if pair["family"] != row["family"]:
            raise ValueError(f"ID thuộc hai họ: {row['id']}")
        if row["sample_idx"] in pair["samples"]:
            raise ValueError(f"Trùng sample_idx: {row['checkpoint']}/{row['id']}")
        pair["samples"].add(row["sample_idx"])
        pair["rows"].append(row)
    for (checkpoint, task_id), pair in pairs.items():
        greedy = sum(1 for row in pair["rows"] if row["greedy"])
        sampled = len(pair["rows"]) - greedy
        if greedy != 1 or sampled < 1:
            raise ValueError(f"Cần đúng một greedy và ít nhất một mẫu thường: {checkpoint}/{task_id}")
        if max(k_list) > sampled:
            raise ValueError(f"k lớn hơn số mẫu thường: {checkpoint}/{task_id}")
    if not rows:
        return {}

    def block(selected):
        sampled_by_id = {}
        for (_, task_id), pair in selected:
            sampled = [row for row in pair["rows"] if not row["greedy"]]
            sampled_by_id[task_id] = (len(sampled), sum(row["correct"] for row in sampled))
        every = [row for _, pair in selected for row in pair["rows"]]
        greedy = [row for row in every if row["greedy"]]
        result = {f"pass_at_{k}": sum(pass_at_k(n, c, k) for n, c in sampled_by_id.values())
                  / len(sampled_by_id) for k in k_list}
        result["greedy_accuracy"] = sum(row["correct"] for row in greedy) / len(greedy)
        result["format_rate"] = sum(row["formatted"] for row in every) / len(every)
        result["truncation_rate"] = sum(row["truncated"] for row in every) / len(every)
        result["mean_length"] = sum(row["length"] for row in every) / len(every)
        return result

    summary = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        selected = sorted((key, pair) for key, pair in pairs.items() if key[0] == checkpoint)
        overall = block(selected)
        overall["by_family"] = {
            family: block([(key, pair) for key, pair in selected if pair["family"] == family])
            for family in sorted({pair["family"] for _, pair in selected})
        }
        summary[checkpoint] = overall
    return summary
