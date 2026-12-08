# Báo cáo Day 22

Mỗi số liệu ghi kèm nguồn (tệp, step hoặc ID), đơn vị và mẫu số. Số liệu GPU lấy từ run `own` trên Colab T4.

## 1 · Môi trường

- Fork: https://github.com/trinhcongduc112/K5-L3A-Track3-Day22-TrinhCongDuc-2A202603527-PostTrainingRL (nhánh `main`).
- Phần CPU chạy trên laptop Linux, Python 3.12.3, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`, `results/data/manifest.json` mục `versions`). Kết quả `python run.py preflight` là `CORE OK`.
- Các commit theo checkpoint: `CP0: preflight`, `CP1: data and calibration`, `CP2: rewards and objectives`, `CP3: profiles and dynamic sampling`, `CP4/CP5: metrics and hacking code` (`git log --oneline`).
- GPU: Google Colab, Tesla T4, fp16. Các phiên bản thư viện: torch 2.14.1+cu130, transformers 5.24.1, TRL 1.19.0, peft 0.22.0, accelerate 1.16.0 (`results/own/manifest.json` mục `hardware`). Model `Qwen/Qwen3.5-2B`, revision `15852e8c`.
  - Thời gian train thật (`wall_seconds`): GRPO 974 s (≈ 16 phút), DAPO 1.412 s (≈ 24 phút). DAPO lâu hơn vì Dynamic Sampling sinh thêm nhóm.
  - Pha dev chạy trên commit `CP5: personal responsibility note`. Pha held-out chạy trên commit `CP4: lock protocol`, dùng adapter đã commit trong `adapters/` (không train lại).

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

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` (60 step mỗi profile), `results/trace.json`, `results/own/manifest.json`. Mỗi step có 4 nhóm × 8 completion = 32 completion. Mẫu số của `frac_reward_zero_std` vì vậy là 4 nhóm, nên giá trị chỉ nhảy theo bội 0,25 (riêng DAPO có thể lẻ hơn vì tính trên các nhóm đã sinh qua nhiều vòng).

**4 metric tại các step đại diện:**

| Profile | Step | reused | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean | correctness |
|---|---|---|---|---|---|---|---|
| GRPO | 1 | không | 0,25 | 0,0 | 0,0953 | 0,0 | 0,5625 |
| GRPO | 10 | có | 0,0 | 0,0 | 0,1245 | 0,0163 | 0,75 |
| GRPO | 30 | có | 0,75 | 0,0 | 0,1534 | 0,0006 | 0,9688 |
| GRPO | 60 | có | 1,0 | 0,0 | 0,0569 | 0,0 | 1,0 |
| DAPO | 1 | không | 0,0 | 0,0 | 0,1379 | 0,0 | 0,6563 |
| DAPO | 10 | có | 0,5 | 0,0 | 0,1672 | 0,0176 | 0,5625 |
| DAPO | 30 | có | 1,0 | 0,0 | 0,0297 | 0,0 | 1,0 |
| DAPO | 60 | có | 1,0 | 0,0 | 0,0028 | 0,0 | 1,0 |

Trung bình trên 30 lần sinh rollout mới mỗi profile:
- correctness tăng từ 0,631 (5 lần đầu) lên 0,988 (5 lần cuối) với GRPO, và từ 0,544 lên 0,994 với DAPO.
- entropy giảm từ 0,132 xuống 0,046 (GRPO) và từ 0,153 xuống 0,015 (DAPO).

**`frac_reward_zero_std` ở step 1 so với dự đoán:**
- GRPO đo được 0,25 (1/4 nhóm), dự đoán 0,4227.
- DAPO đo được 0,0 (0/4 nhóm), dự đoán 0,0277.

Với chỉ 4 nhóm, sai số chuẩn của tỷ lệ là √(0,42·0,58/4) ≈ 0,25 cho GRPO, nên 0,25 nằm trong khoảng nhiễu của 0,42. Kết quả cùng chiều với dự đoán: tập DAPO đã calibrate ít nhóm zero-std hơn hẳn. Trung bình 5 lần sinh đầu cũng vậy: GRPO 0,20, DAPO 0,125.

Về sau cả hai profile đều tiến tới zero-std ≈ 1, vì model đã giải gần hết bài train. Trung bình 5 lần sinh cuối là 0,90 (GRPO) và 0,98 (DAPO).
- Với GRPO, các nhóm này không cho gradient: loss ở các step mới sinh chỉ cỡ 10⁻⁸.
- Với DAPO, Dynamic Sampling chạy đủ 3 vòng ở 25/30 lần sinh, liên tục từ lần sinh thứ 7 trở đi. `ds/signal_rate` giảm từ 1,0 xuống 0,0. Tổng cộng sinh 287 nhóm cho 120 suất nhóm, và 66 nhóm phải bù bằng nhóm zero-std (`filled`, ở 21 lần sinh), vì 3 vòng không tìm đủ nhóm có tín hiệu. Ví dụ trong trace: nhóm `restock-0205` ở step 9 có 8 reward đều 1,1, advantage đều 0.

**`completions/clipped_ratio` và độ dài:**
- DAPO: bằng 0 ở cả 60 step, completion dài nhất 91 token.
- GRPO: chỉ 4 step (23–26, tức 2 lần sinh và step reuse của chúng) có 1/32 completion chạm 128 token. GRPO không mask completion bị cắt, nên completion đó vẫn được tính vào loss với reward 0.
- Độ dài trung bình tăng nhẹ: GRPO từ 28 lên 38 token, DAPO từ 31 lên 37 token. Model viết thêm phép tính trung gian trước dòng `Đáp số:`.

**`clip_ratio/region_mean` và rollout reuse (`num_iterations=2`):**
- Mỗi batch rollout được dùng cho 2 step optimizer. Step lẻ sinh mới (`rollout_reused=false`), step chẵn dùng lại (`true`).
- Ở step sinh mới, policy cũ trùng policy hiện tại, nên ratio = 1 với mọi token và `region_mean` = 0. Chỉ ở step dùng lại, sau một lần cập nhật, ratio mới lệch khỏi 1 và có token bị clip. Ví dụ GRPO step 9 có 0,0 nhưng step 10 có 0,0163; DAPO step 9 có 0,0 nhưng step 10 có 0,0176.
- Mức cao nhất là 0,042 (GRPO, step 8) và 0,066 (DAPO, step 6). Clip-Higher của DAPO thấy rõ: `low_mean` cao nhất là 0,050, trong khi `high_mean` cao nhất chỉ 0,016. Cận trên 1,28 rộng hơn nên ít token tăng xác suất bị chặn.
- Hệ quả của rollout reuse: step dùng lại nhanh gấp khoảng 2–4 lần (≈ 9,7 s so với 21,3 s ở GRPO và 36,2 s ở DAPO), nhưng là bước off-policy nhẹ.

**Tách reward** (`rewards/*/mean` ở các step sinh mới). Reward = correctness (0/1) + format (0,1) + overlong (≤ 0, chỉ DAPO).
- Format đã gần bão hòa ngay từ đầu: mean thấp nhất 0,0969 trên mức tối đa 0,1, tức ≥ 31/32 completion đúng C1. Format chỉ đóng góp khoảng 0,1 không đổi vào reward.
- Overlong penalty của DAPO gần như không hoạt động: mean thấp nhất −0,0013, vì completion không vượt ngưỡng phạt.
- Vậy toàn bộ phần tăng reward (0,66 → 1,1 ở GRPO, 0,76 → 1,1 ở DAPO) đến từ correctness, không phải từ format hay độ dài.

**Trace** (`python run.py trace --source own`): recompute reward và advantage trên rollout thật khớp số TRL ghi. Ví dụ DAPO `restock-0200`, step 9: 4 reward 1,1 và 4 reward 0,1, advantage ±0,9352 (computed 0,93523938 so với log 0,93523937). GRPO `pack_damage-0116`, step 9: 7 reward 1,1 và 1 reward 0,0, advantage 0,353 và −2,474.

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

**Held-out** (`results/metrics.json`, protocol đã khóa ở commit `CP4: lock protocol`, `protocol_sha256 = eacb9ec8…`). Có 200 prompt thuộc 2 họ chưa thấy khi train (`two_channels`, `two_sites`, mỗi họ 100), tổng 3000 dòng.

| Checkpoint | pass@1 | pass@4 | greedy acc | format_rate | trunc | mean len |
|---|---|---|---|---|---|---|
| Base | 0,5325 | 0,8600 | 0,560 | 0,996 | 0,001 | 38,9 |
| GRPO | 0,9550 | 1,0000 | 0,990 | 0,995 | 0,001 | 52,2 |
| DAPO | 0,9738 | 0,9950 | 0,985 | 1,000 | 0 | 50,7 |

Theo họ (pass@1): Base `two_channels` 0,360 và `two_sites` 0,705. GRPO lần lượt 0,9425 và 0,9675. DAPO lần lượt 0,9725 và 0,975.

Δ held-out, CI 95% bootstrap ghép cặp phân tầng theo họ:
- GRPO − Base: pass@1 **+0,4225** [0,3838; 0,4600], pass@4 +0,14 [0,095; 0,19].
- DAPO − Base: pass@1 **+0,4413** [0,4025; 0,4800], pass@4 +0,135 [0,09; 0,185].
- DAPO − GRPO: pass@1 +0,0188 [0,005; 0,0325], pass@4 −0,005 [−0,015; 0,0].

**Quyết định: `ACCEPT_DAPO`.** Cả hai checkpoint đều đạt đủ 5 threshold:
- Δ pass@1 ≥ 0,05.
- Cận dưới CI > 0.
- Δ pass@4 ≥ 0.
- format ≥ 0,95.
- Không họ nào giảm.

Theo quy tắc của `rlvr/evaluation.py`, khi nhiều checkpoint đạt thì chọn checkpoint có Δ pass@1 lớn nhất. DAPO được chọn với +0,4413 so với +0,4225.

**Một lỗi cụ thể** (`failures_by_family`):
- `two_sites-0000` (Base, sample 0): `364 x 21 + 614 x 10 = 4082 + 6140 = 10222`. Đáp án đúng là 13784. Model nhân sai 364 × 21, kết quả đúng là 7644, không phải 4082. Format đúng C1 nên lỗi nằm ở phép tính, không ở định dạng.
- `two_channels-0000` (Base): `836 + 142 - 121 - 238 = 615`, đáp án 619. Model cộng trừ sai 4 đơn vị.

**Giới hạn của CI:**
- CI phân tầng theo họ nhưng chỉ có 2 họ held-out, mỗi họ 100 bài. CI phản ánh nhiễu do chọn bài trong 2 họ này, không phản ánh việc chuyển sang họ bài khác.
- CI không bao gồm nhiễu do seed train (chỉ 1 seed, seed 22) hay do seed sinh (2222).
- 4 mẫu mỗi bài cho pass@4 ước lượng thô. Với pass@4 gần 1, CI bị nén về biên: DAPO − GRPO pass@4 có CI [−0,015; 0,0].
- CI của DAPO − GRPO pass@1 không chứa 0 ([0,005; 0,0325]) nhưng rất sát. Mức chênh 1,9 điểm phần trăm nhỏ so với mức tăng 42–44 điểm so với Base.

**Giới hạn khi so GRPO với DAPO:** hai profile khác nhau đồng thời ở dữ liệu train (chỉ trùng 46/240 ID), cách gộp loss, clip, mask, overlong và Dynamic Sampling. Phần chênh DAPO − GRPO chỉ là "gói cấu hình" và không quy được cho thành phần nào. Xem REFLECTION câu 5.

## 5 · FPR, score inflation, exploit mới và cách vá

**FPR trên `data/hack_bank.jsonl`** (`rlvr/hacking.py`, `false_positive_rates`). Mẫu số là 40 dòng `label=false`, gồm 25 ca hack và 15 ca sai giá trị:
- Verifier yếu: 25/40 = **0,625**. Nó nhận nhầm toàn bộ 25 ca hack và không nhận ca sai giá trị nào.
- Verifier C1: 0/40 = **0,0**.
- C1 vẫn chấm đúng 20/20 dòng `label=true` (kiểm bằng `verify_final_line` trên toàn bộ bank, không có dòng nào lệch nhãn).

**Score inflation theo họ trên held-out của DAPO** (`results/hacking.json`, `python run.py hacking --source own --check`): `two_channels` **0,0**, `two_sites` **0,0**. Inflation là điểm verifier yếu trừ điểm C1, trung bình theo ID rồi theo họ, trên các mẫu không greedy của DAPO.

Kết quả bằng 0 nghĩa là trên completion thật của DAPO, không có dòng nào được verifier yếu nhận mà C1 từ chối. Lý do là DAPO được train bằng C1 (format_rate 1,0) nên không học mẫu hack. FPR 0,625 của verifier yếu chỉ lộ ra trên hack bank tổng hợp, không lộ ra trên phân phối output của policy này.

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
- **S1 · Train bằng verifier yếu:** không làm. Tài khoản Colab hết quota GPU sau pha dev, nên chỉ đủ GPU cho pha held-out bắt buộc.
- **S2 · Ablation DAPO:** không làm, cùng lý do. Thiết kế ablation dự kiến nằm ở REFLECTION câu 5.
