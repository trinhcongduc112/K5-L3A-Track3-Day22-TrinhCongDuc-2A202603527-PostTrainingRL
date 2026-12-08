"""S4 · Biến thể objective: Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training").

Dr. GRPO bỏ hai chuẩn hóa gây thiên lệch của GRPO:
1. Advantage chỉ trừ trung bình nhóm, KHÔNG chia std (std nhỏ ở bài quá dễ/khó làm phóng đại cập nhật).
   Dùng lại rlvr.objectives.group_advantages(..., scale="none").
2. Gộp loss: tổng loss các token được giữ chia cho HẰNG SỐ (số completion x max_completion_length),
   không chia cho độ dài từng completion. GRPO chia cho |o_i| nên completion SAI mà DÀI bị phạt nhẹ
   hơn trên mỗi token -> khuyến khích trả lời dài khi sai (length bias).

Ví dụ tính tay (cùng toy của CP2): per_token [[-1], [1, 1, 1, 5]], mask [[1], [1, 1, 1, 0]], L_max = 4
  GRPO   : mean(-1) = -1 ; mean(1,1,1) = 1 ; (-1 + 1)/2          = 0.0
  DAPO   : (-1 + 1 + 1 + 1) / 4 token                            = 0.5
  Dr.GRPO: (-1 + 1 + 1 + 1) / (2 completion x 4)                 = 0.25
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_aggregate(per_token, mask, max_completion_length):
    """Tổng loss token mask=1 chia cho len(per_token) * max_completion_length (0.0 nếu batch rỗng)."""
    if not isinstance(max_completion_length, int) or isinstance(max_completion_length, bool) \
            or max_completion_length <= 0:
        raise ValueError("max_completion_length phải là int dương.")
    # Tái dùng kiểm tra hình dạng/mask của aggregate_loss.
    aggregate_loss(per_token, mask, "dapo")
    if any(len(row) > max_completion_length for row in per_token):
        raise ValueError("Completion dài hơn max_completion_length.")
    if not per_token:
        return 0.0
    total = sum(value for row, flags in zip(per_token, mask)
                for value, flag in zip(row, flags) if flag == 1)
    return total / (len(per_token) * max_completion_length)


def dr_grpo_advantages(rewards, G):
    """Advantage Dr. GRPO = r - mean nhóm (không chia std)."""
    return group_advantages(rewards, G, scale="none")


def per_token_weight(lengths, loss_type, max_completion_length=None):
    """Trọng số mỗi token của completion i trong loss gộp, để thấy length bias."""
    n = len(lengths)
    if loss_type == "grpo":
        return [1 / (n * length) for length in lengths]
    if loss_type == "dapo":
        return [1 / sum(lengths)] * n
    if loss_type == "dr_grpo":
        return [1 / (n * max_completion_length)] * n
    raise ValueError("loss_type không hợp lệ.")


def sequence_ratio(token_log_ratios):
    """GSPO (sequence-level IS): ratio của cả chuỗi = exp(trung bình log-ratio từng token)."""
    if not token_log_ratios:
        raise ValueError("Cần ít nhất một token.")
    return math.exp(sum(token_log_ratios) / len(token_log_ratios))
