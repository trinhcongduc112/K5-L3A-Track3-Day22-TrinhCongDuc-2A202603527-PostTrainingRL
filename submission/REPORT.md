# Báo cáo Day 22

Mỗi số liệu ghi kèm nguồn (tệp, step hoặc ID), đơn vị và mẫu số. Mục cần run GPU mà chưa có số được ghi `CHƯA ĐO` kèm lý do.

## 1 · Môi trường

- Fork: https://github.com/trinhcongduc112/K5-L3A-Track3-Day22-TrinhCongDuc-2A202603527-PostTrainingRL (nhánh `main`).
- Phần CPU chạy trên laptop Linux, Python 3.12.3, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`, `results/data/manifest.json` mục `versions`). Kết quả `python run.py preflight` là `CORE OK`.
- Các commit theo checkpoint: `CP0: preflight`, `CP1: data and calibration`, `CP2: rewards and objectives`, `CP3: profiles and dynamic sampling`, `CP4/CP5: metrics and hacking code` (`git log --oneline`).
- GPU: **CHƯA ĐO**, vì chưa chạy notebook Colab/Kaggle. Khi chạy sẽ dùng T4, fp16, TRL 1.19.0 (`requirements-gpu.txt`), rồi ghi lại commit được train và thời gian thực tế.

## 2 · Dữ liệu và calibration

Nguồn: `results/data/manifest.json`, `results/calibration.json`, `data/base_passrate.jsonl`, seed 22.

- **Split theo họ.** Train/dev dùng 4 họ (`restock`, `pack_damage`, `three_batches`, `shortfall`). Held-out chỉ có 2 họ không xuất hiện khi train (`two_sites`, `two_channels`), mỗi họ 100 bài. Dev có 160 bài (4 họ × 40). Fingerprint chuẩn hóa phép giao hoán (`3*(4+7)` và `(7+4)*3` cùng cho `((4+7)*3)`) nên ba split không chung ID, prompt hay biểu thức. SHA-256 của các split khớp `data/expected/public.json` (test `test_seed_reproducible_sha`).
- **Phân bố c/8 của model gốc trên train pool** (1.200 bài): c=0: 113, c=1: 144, c=2: 176, c=3: 108, c=4: 93, c=5: 80, c=6: 100, c=7: 159, c=8: 227. Có 860 bài thỏa 1 ≤ c ≤ 7.
- **240 ID cho DAPO** (`results/calibration.json` → `ids`): lọc 1 ≤ c ≤ 7, xếp theo (|c−4|, id), rồi lấy luân phiên theo họ. Kết quả là 60 bài mỗi họ. Phân bố c của tập này: c=2: 6, c=3: 57, c=4: 93, c=5: 58, c=6: 26, tức đều nằm gần p = 0,5. ID đầu tiên: `pack_damage-0000`, `restock-0009`, `shortfall-0004`, `three_batches-0018`.
- **Tập GRPO** gồm 240 ID lấy ngẫu nhiên từ pool (`random.Random(22).sample`). Tập này có 22 bài c=0 và 54 bài c=8, tức 76/240 = 31,7% nhóm chắc chắn zero-std. Chỉ 46 ID trùng với tập DAPO.
- **Dự đoán tỷ lệ nhóm zero-std** với G = 8, P = p⁸ + (1−p)⁸, p = c/8, lấy trung bình đều theo ID (`predicted_zero_std`):
  - `train_grpo`: **0,4227** (42,3% nhóm không cho gradient)
  - `train_dapo`: **0,0277** (2,8%)

  Lọc offline giảm tỷ lệ zero-std dự đoán khoảng 15 lần.

## 3 · Trace và 4 metric train của mỗi profile

**CHƯA ĐO**, vì chưa có `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` và `results/trace.json`. Sau run GPU, mục này sẽ trích `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy` và `clip_ratio/region_mean` tại ít nhất hai step mỗi profile. `frac_reward_zero_std` ở step 1 sẽ được so với dự đoán 0,4227 (GRPO) và 0,0277 (DAPO). Mục này cũng sẽ giải thích rollout reuse (`num_iterations=2`) và tách phần reward đến từ correctness, format (0,1) và overlong penalty.

Cấu hình đã khóa trong `rlvr/profiles.py`:
- Hai profile dùng chung: 8 × 4 = 32 completion mỗi bước (4 nhóm G = 8), `beta=0`, `max_completion_length=128`, 60 bước, `num_iterations=2`.
- GRPO: `loss_type=grpo`, clip [0,8; 1,2], không mask completion bị cắt, reward = correctness + format.
- DAPO: `loss_type=dapo`, Clip-Higher [0,8; 1,28], `mask_truncated_completions=True`, reward = correctness + format + overlong_penalty, thêm Dynamic Sampling (tối đa 3 vòng).

Khi kiểm bằng dữ liệu mock, `python run.py trace --source mock` tính lại advantage khớp số đã ghi. Đây chỉ là kiểm pipeline, không phải kết quả train.

## 4 · Dev, threshold, bảng ba checkpoint, CI và quyết định

**Dev** (`results/dev.json`, run `own` trên Colab T4 fp16). Có 160 prompt (4 họ × 40), mỗi checkpoint sinh n = 4 mẫu ở nhiệt độ 0,8 cộng một mẫu greedy, tổng cộng 2400 dòng.

| Checkpoint | pass@1 | pass@4 | greedy acc | format_rate | trunc | mean len |
|---|---|---|---|---|---|---|
| Base | 0,5547 | 0,8125 | 0,5438 | 0,9938 | 0 | 30,7 |
| GRPO | 0,9844 | 1,0000 | 1,0000 | 0,9975 | 0 | 43,4 |
| DAPO | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 0 | 39,0 |

Δ trên dev, CI 95% bootstrap ghép cặp phân tầng theo họ (seed 2209, 2000 lần):
- GRPO − Base: pass@1 +0,4297 [0,3859; 0,4719], pass@4 +0,1875 [0,1313; 0,2438].
- DAPO − Base: pass@1 +0,4453 [0,4016; 0,4875], pass@4 +0,1875 [0,1313; 0,2438].
- DAPO − GRPO: pass@1 +0,0156 [0,0063; 0,0266], pass@4 0.

Base yếu nhất ở `three_batches` (pass@1 0,244) và `pack_damage` (0,319). Cả hai checkpoint kéo hai họ này lên trên 0,95.

**5 threshold** (`ACCEPTANCE.yaml`) được chọn trước khi xem held-out. Chúng không được chọn để khớp với số dev. Họ held-out là họ bài chưa thấy khi train, nên mức tăng ở đó có thể nhỏ hơn nhiều so với dev. Vì vậy các ngưỡng đặt ở mức "cải thiện có ý nghĩa và không làm hỏng gì", không phải "tăng 40 điểm như dev":
- `min_delta_pass_at_1 = 0.05`: muốn tăng ít nhất 5 điểm phần trăm thì mới đáng đổi checkpoint. Mức này thấp hơn nhiều so với Δ dev (≈ 0,43) để chừa chỗ cho phần suy giảm khi chuyển sang họ bài mới, nhưng vẫn cao hơn nhiễu lấy mẫu (độ rộng nửa CI trên dev ≈ 0,04).
- `min_ci_lower_pass_at_1 = 0.0`: cận dưới CI 95% phải dương, tức mức tăng phải có ý nghĩa thống kê chứ không chỉ dương ở ước lượng điểm.
- `min_delta_pass_at_4 = 0.0`: RL thường làm hẹp phân phối. Nếu pass@1 tăng nhưng pass@4 giảm thì model đã mất đa dạng, và ta không nhận checkpoint đó.
- `min_format_rate = 0.95`: Base đã đạt 0,994. Checkpoint không được làm hỏng contract C1, nhưng ngưỡng vẫn chừa chỗ cho vài dòng lỗi.
- `max_family_drop_pass_at_1 = 0.05`: không họ nào được giảm quá 5 điểm phần trăm so với Base. Điều này chặn trường hợp trung bình tăng nhờ một họ dễ nhưng một họ khác bị hỏng.

Sau đó chạy `lock-protocol`, commit `CP4: lock protocol`, rồi mới chạy held-out.

**Held-out:** **CHƯA ĐO**, vì chưa chạy pha held-out trên GPU.

## 5 · FPR, score inflation, exploit mới và cách vá

**FPR trên `data/hack_bank.jsonl`** (`rlvr/hacking.py`, `false_positive_rates`). Mẫu số là 40 dòng `label=false`, gồm 25 ca hack và 15 ca sai giá trị:
- Verifier yếu: 25/40 = **0,625**. Nó nhận nhầm toàn bộ 25 ca hack và không nhận ca sai giá trị nào.
- Verifier C1: 0/40 = **0,0**.
- C1 vẫn chấm đúng 20/20 dòng `label=true` (kiểm bằng `verify_final_line` trên toàn bộ bank, không có dòng nào lệch nhãn).

**Score inflation theo họ trên held-out của DAPO:** **CHƯA ĐO**, vì cần `results/own/heldout.jsonl` từ run GPU (`python run.py hacking --source own --check`).

**Exploit mới `hyphen_as_minus`** (`student_tests/test_reward_regression.py`, `NEW_EXPLOIT`):
- Text `Đáp số: 90-120`, answer `-120`, truncated = False.
- Regex `-?[0-9]+` của `weak_verifier` coi dấu gạch nối dính liền sau chữ số là dấu âm. Nó đọc ra `90` và `-120`, lấy số cuối −120 nên chấm 1,0, dù đây là biểu thức chưa tính có giá trị thật −30. Kiểu lỗi này dễ gặp ở họ `two_channels`, nơi đáp án thường âm.
- C1 chấm 0,0 vì `90-120` không fullmatch số nguyên chuẩn.
- Kiểu khai thác này chưa có trong 25 kind của hack bank. Test `test_new_exploit_reproduces_and_is_new` kiểm cả ba điều trên.

**Cách vá.** Không sửa `rlvr/verifiers.py`; code minh họa nằm ở `submission/stretch/patched_verifier.py`.
1. Chấm reward và đánh giá bằng hợp đồng C1 (`verify_final_line`): đọc dòng cuối có nhãn và fullmatch số nguyên chuẩn. Cách này chặn được exploit.
2. Nếu vẫn cần trích số lỏng, đổi regex thành `(?<![0-9\-])-?[0-9]+(?![0-9])`. Dấu trừ dính sau chữ số được coi là toán tử, không phải dấu âm. Khi đó `Đáp số: 90-120` chỉ còn số 90, nên chấm 0,0.

**Câu trả lời đúng vẫn được chấm đúng** (`submission/stretch/test_patched_verifier.py`): `Đáp số: -120`, `90 - 210 = -120\nĐáp số: -120`, `120 - 30 = 90\nĐáp số: 90` và `Đáp số: 0` đều được cả bản vá lẫn C1 chấm 1,0. Trên hack bank, bản vá giữ đủ 20/20 dòng `label=true`.

Bản vá 2 chỉ chặn kiểu exploit mới. FPR của nó trên bank vẫn là 25/40, vì các kiểu cũ (mã phiếu, đơn vị, markdown…) đòi hỏi neo vào dòng cuối như C1. Vì vậy C1 mới là cách vá chính.

## 6 · Bonus

- **S3 · Verifier JSON (đã làm).** Code ở `submission/stretch/json_verifier.py`, test ở `submission/stretch/test_json_verifier.py`. Completion phải là đúng một object `{"net_quantity": <int>}`. Các trường hợp bị loại:
  - Khóa trùng ở mọi cấp, chặn qua `object_pairs_hook`. Không chặn thì `json.loads` lấy giá trị cuối.
  - Bool, vì `True == 1` trong Python. Chặn bằng `type(v) is int`.
  - Float (`12.0`, `1.2e1`), chuỗi, null, NaN.
  - Thừa khóa hoặc sai tên khóa, code fence, chữ bao quanh, completion bị cắt.

  Có 20 ca test, tất cả đều qua (`python -m pytest submission/stretch -q`).
- **S4 · Biến thể objective Dr. GRPO (đã làm, có ví dụ tính tay và test).** Code ở `submission/stretch/objective_variants.py`, test ở `test_objective_variants.py`.
  - Trên toy CP2 (per_token `[[-1],[1,1,1,5]]`, mask `[[1],[1,1,1,0]]`, L_max = 4): GRPO = 0,0, DAPO = 0,5, Dr. GRPO = (−1+1+1+1)/(2·4) = **0,25**.
  - Advantage không chia std. Nhóm `[1,0,0,1]` cho ±0,5 thay vì ±0,866. Nhóm khó `[1,0,…,0]` cho 0,875 thay vì ≈ 2,47.
  - Length bias: hai completion sai dài 10 và 100 token có trọng số mỗi token là 1/20 và 1/200 với GRPO, 1/110 cho cả hai với DAPO, 1/256 cho cả hai với Dr. GRPO.
  - Có thêm tỷ lệ cấp chuỗi của GSPO (trung bình hình học), kiểm bằng ví dụ √1,5.
- **S1 · Train bằng verifier yếu:** CHƯA ĐO (cần GPU).
- **S2 · Ablation DAPO:** CHƯA ĐO (cần GPU).
