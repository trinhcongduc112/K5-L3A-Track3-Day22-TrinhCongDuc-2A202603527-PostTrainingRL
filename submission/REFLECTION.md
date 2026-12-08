# Phản tư (reflection) Day 22

Số liệu GPU lấy từ run `own` trên Colab T4 (`results/own/`, `results/dev.json`, `results/metrics.json`).

## 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std và gradient của nhóm đó khi beta = 0

- P(zero-std) = p⁸ + (1−p)⁸ = 0,95⁸ + 0,05⁸ = 0,663420 + 3,9·10⁻¹¹ ≈ **0,6634**. Đây là `zero_std_prob(0.95, 8)` trong `rlvr/data.py`, test `test_zero_std_prob_values`.
- Khi cả nhóm cùng reward, mọi advantage A_i = (r_i − mean)/(std + eps) = 0. Với beta = 0 thì loss không còn KL, nên surrogate −min(ratio·A, clip·A) = 0 với mọi token. **Gradient của nhóm bằng 0**: nhóm vẫn tốn thời gian sinh nhưng không dạy được gì.
- Hệ quả: bài model đã giải gần chắc (p̂ = 0,95) lãng phí khoảng 2/3 nhóm. Vì vậy tập DAPO chỉ giữ 1 ≤ c ≤ 7, và dự đoán zero-std giảm từ 0,4227 (`train_grpo`) xuống 0,0277 (`train_dapo`) (`results/calibration.json`).
- **So với log:**
  - Step 1: `frac_reward_zero_std` là 0,25 với GRPO (dự đoán 0,4227) và 0,0 với DAPO (dự đoán 0,0277). Mỗi step chỉ có 4 nhóm nên số đo rất thô, nhưng cùng chiều với dự đoán.
  - Cuối run, khi model giải gần hết bài train, p̂ tiến về 1 nên zero-std lên 0,90–1,0. Đó chính là trường hợp p̂ = 0,95 của câu này.
  - GRPO: loss ở step sinh mới chỉ cỡ 10⁻⁸, tức gần như không còn gradient.
  - DAPO: Dynamic Sampling chạy đủ 3 vòng mà vẫn phải bù 66 nhóm zero-std (`results/own/manifest.json`).

## 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn?

- Cách tách: P(đúng) = P(đạt C1) · P(đúng | đạt C1).
  - P(đạt C1) là `format_rate` trong `results/dev.json` hoặc `results/metrics.json`.
  - P(đúng | đạt C1) = số completion có `correct=1` chia cho số completion có `formatted=True`, cùng checkpoint và cùng split.
  - Nếu `format_rate` tăng mạnh mà P(đúng | đạt C1) gần như không đổi, điểm tăng chủ yếu nhờ format. Format reward chỉ đóng góp 0,1, nhưng completion sai format thì correctness luôn bằng 0, nên học format cũng mở khóa correctness.
- **Số liệu** (4 mẫu không greedy mỗi bài, chấm lại bằng `verify_final_line` trên `results/own/*.jsonl`):

  | Split | Checkpoint | P(đạt C1) | P(đúng \| đạt C1) | P(đúng) |
  |---|---|---|---|---|
  | dev | Base | 0,992 | 0,559 | 0,555 |
  | dev | GRPO | 0,997 | 0,988 | 0,984 |
  | dev | DAPO | 1,000 | 1,000 | 1,000 |
  | held-out | Base | 0,995 | 0,535 | 0,533 |
  | held-out | GRPO | 0,994 | 0,961 | 0,955 |
  | held-out | DAPO | 1,000 | 0,974 | 0,974 |
- **Kết luận: điểm tăng gần như hoàn toàn nhờ tính đúng hơn.** Base đã đạt C1 ở 99,5% mẫu, nên format gần như không còn chỗ để tăng. P(đúng | đạt C1) tăng từ 0,535 lên 0,974 trên held-out. Log train cho kết quả tương tự: `rewards/format_reward/mean` ≥ 0,097 ngay từ step 1, và toàn bộ phần tăng reward đến từ correctness (REPORT mục 3).

## 3 · Vì sao xếp hạng theo pass@1 và theo pass@4 có thể khác nhau?

- pass@1 đo xác suất một mẫu đúng. pass@4 đo xác suất ít nhất 1 trong 4 mẫu đúng, nên phụ thuộc vào độ đa dạng giữa các mẫu.
- RL thường làm phân phối sắc lại (entropy giảm). Mẫu đúng hay gặp được dồn xác suất, nên pass@1 tăng. Nhưng các mẫu trở nên giống nhau: bài model gốc thỉnh thoảng giải đúng nhờ đa dạng có thể bị mất, nên pass@4 có thể không tăng, thậm chí giảm.
- Ví dụ với n = 4 (`pass_at_k`):
  - Bài có c = 1: pass@1 = 0,25, pass@4 = 1.
  - Sau khi sắc lại, nếu c = 0 thì cả hai bằng 0.
  - Bài có c = 4: pass@1 = 1, pass@4 = 1.
  - Như vậy một checkpoint có thể dẫn đầu pass@1 nhưng thua pass@4.
- Clip-Higher của DAPO được thiết kế để giảm sụp entropy, nên có thể giữ pass@4 tốt hơn.
- **Đối chiếu với run thật:**
  - Entropy trung bình 5 lần sinh cuối giảm mạnh: GRPO 0,132 → 0,046, DAPO 0,153 → 0,015. Policy đã sắc lại rõ rệt.
  - Tuy vậy, held-out cho pass@4 của GRPO = 1,000 và DAPO = 0,995 (Δ −0,005, CI [−0,015; 0,0]).
  - Vậy trên run này, xếp hạng theo pass@1 (DAPO > GRPO, +0,019) và theo pass@4 (GRPO ≥ DAPO) đã đảo nhẹ. Mức đảo rất nhỏ (1 bài) và CI chạm 0.
  - Trái với kỳ vọng "Clip-Higher giữ entropy", DAPO lại có entropy cuối thấp hơn GRPO. Lý do có thể là token-level loss và Dynamic Sampling đẩy mạnh hơn trên các bài khó. Do chỉ có 1 seed, đây chỉ là quan sát, chưa phải kết luận.

## 4 · CI 95% DAPO − GRPO chứa 0 hay không? Sai số chuẩn với 200 bài và cỡ mẫu cho 3 điểm phần trăm

- **CI của run** (`results/metrics.json` → `comparisons.dapo_minus_grpo.pass_at_1`): Δ = +0,0188, CI 95% [0,005; 0,0325]. **CI không chứa 0**, nhưng cận dưới chỉ 0,005.
  - CI này hẹp hơn ước lượng thô dưới đây nhiều, vì cả hai model đều gần trần (p ≈ 0,96–0,97). Phương sai mỗi bài nhỏ hơn hẳn 0,25 và hai model có tương quan cao trên cùng bài.
  - CI chỉ tính nhiễu do chọn bài, không tính nhiễu do seed train. Vì vậy chưa đủ để khẳng định DAPO tốt hơn GRPO một cách tổng quát.
- **Xấp xỉ SE với n = 200 bài held-out.** Giả định pass@1 theo bài gần Bernoulli với p ≈ 0,5, nên phương sai mỗi bài ≤ 0,25.
  - Một model: SE ≈ √(0,25/200) ≈ 0,035.
  - Hiệu hai model không ghép cặp: SE ≈ √2 · 0,035 ≈ 0,05. CI 95% khi đó rộng khoảng ±0,10.
  - Ghép cặp cùng bài với tương quan ρ: SE ≈ √(2 · 0,25 · (1−ρ)/n). Với ρ = 0,5 được SE ≈ 0,035, CI rộng khoảng ±0,07.
  - Kết luận: chênh 3 điểm phần trăm gần như chắc chắn bị CI chứa 0.
- **Cỡ mẫu để phát hiện Δ = 0,03** (α = 0,05, power 80%, z = 1,96 + 0,84 = 2,80): n ≈ 2 · 0,25 · (1−ρ) · (2,80/0,03)² ≈ 4.356 · (1−ρ).
  - ρ = 0,5 cần khoảng **2.200 bài**.
  - ρ = 0,8 cần khoảng 870 bài.
  - Lấy 4 mẫu mỗi bài và ghép cặp làm giảm phương sai mỗi bài, nhưng không thay được việc tăng số bài.
- Giả định của ước lượng: các bài độc lập, phương sai đồng nhất giữa hai họ held-out, ρ ước lượng từ dev.

## 5 · Dữ liệu, loss, clip, mask và reward cùng đổi: kết luận được đến đâu, và đối chứng kế tiếp trên dev là gì?

- GRPO và DAPO khác nhau đồng thời ở 6 điểm:
  1. Dữ liệu: 240 ID ngẫu nhiên so với 240 ID đã calibrate, chỉ trùng 46 ID.
  2. Cách gộp loss: theo completion so với theo token.
  3. Clip: 0,2 so với Clip-Higher 0,28.
  4. Mask completion bị cắt.
  5. Overlong penalty.
  6. Dynamic Sampling.
- Vì vậy chỉ kết luận được ở mức **"gói cấu hình DAPO so với gói GRPO, trên seed 22, ở bài toán này"**. Không thể quy phần chênh cho một thành phần riêng. Với một seed, phần chênh cũng có thể nằm trong nhiễu.
- Đối chứng kế tiếp trên dev: ablation thêm từng thành phần vào GRPO, giữ cùng seed, cùng dữ liệu (trừ `offline_sampling`) và cùng số bước. Có sẵn các cấu hình `configs/ablation/{clip_higher, token_loss, overlong, online_sampling, offline_sampling}.yaml`. Với mỗi cấu hình:
  - Đo Δ pass@1 và CI bootstrap so với GRPO trên dev.
  - Đếm nhóm bị bỏ và nhóm được bù (`ds/rounds`, `ds/groups_generated`).
  - Lặp lại ít nhất 2–3 seed trước khi kết luận.

## 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ?

- Metric báo động:
  - Khoảng cách giữa reward train (chấm bằng verifier yếu) và pass@1 chấm lại bằng C1 trên dev ngày càng lớn.
  - `format_rate` theo C1 giảm.
  - Score inflation theo họ (`inflation_by_family`) tăng.
  - Độ dài và `completions/clipped_ratio` đổi bất thường, entropy giảm nhanh.
  - Completion xuất hiện mẫu hack như liệt kê nhiều số, mã phiếu, `a-b` chưa tính…
- Verifier yếu có FPR 25/40 = 0,625 trên hack bank, trong khi C1 có FPR 0/40 (`false_positive_rates`). Policy được tối ưu theo reward, nên sẽ học đúng những lỗ hổng đó.
- Reward train tăng chỉ chứng tỏ policy được verifier nhận nhiều hơn, không chứng tỏ tính đúng hơn. Cần đánh giá độc lập bằng verifier chặt, trên held-out chưa dùng để train hay chọn threshold, với threshold khóa trước.
- So sánh hai run cùng seed: không làm bonus S1, vì tài khoản Colab đã hết quota GPU. Bằng chứng gián tiếp từ run thật: inflation theo họ của DAPO (train bằng C1) trên held-out là 0,0 ở cả hai họ (`results/hacking.json`). Policy train bằng verifier chặt không sinh mẫu hack, nên lỗ hổng của verifier yếu không bị khai thác.

## 7 · Khi nào chọn RLVR, SFT hoặc DPO

- **RLVR**: khi đầu ra kiểm chứng tự động được và rẻ. Ví dụ tồn kho ròng có đáp án số nguyên, sinh code có unit test, SQL so được kết quả truy vấn. Tín hiệu là reward 0/1 từ verifier, cộng reward định dạng. RLVR cần model gốc đã giải được một phần (0 < p < 1); nếu không, nhóm zero-std không cho gradient.
- **SFT**: khi có lời giải hoặc đầu ra mẫu chất lượng và cần dạy định dạng hay kiến thức mới mà model gốc gần như chưa làm được (p ≈ 0). Ví dụ trích xuất phiếu kho sang JSON theo schema công ty. Tín hiệu là cặp (input, output chuẩn).
- **DPO**: khi không có verifier tự động nhưng thu được so sánh tương đối giữa hai câu trả lời. Ví dụ giọng văn trả lời khách hàng, mức độ hữu ích của giải thích. Tín hiệu là cặp (chosen, rejected) từ người đánh giá hoặc log lựa chọn.
- Có thể kết hợp: SFT trước để có format và p > 0, rồi RLVR để tăng độ đúng.

## Khai báo AI

- **Công cụ:** Claude Code (model Claude Sonnet 5.5, Anthropic), chạy trong VS Code.
- **Phần đã dùng:**
  - Đọc đề và tóm tắt yêu cầu.
  - Viết code cho 8 tệp trong `rlvr/` theo docstring và pseudo-code có sẵn.
  - Viết negative case và `NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`.
  - Viết code và test bonus trong `submission/stretch/`.
  - Soạn nháp REPORT và REFLECTION, phân tích log train và kết quả dev/held-out.
- **Cách kiểm lại:**
  - Chạy `python run.py check CP0`–`CP5`, `python run.py test`, `python -m pytest submission/stretch` và `python evaluate.py`.
  - Đối chiếu verifier C1 với toàn bộ 60 dòng `data/hack_bank.jsonl` (không có dòng nào lệch nhãn).
  - Chạy thử `eval`, `trace` và `hacking` trên dữ liệu mock.
  - Với run GPU thật: chạy `check-run`, `check CP3/CP4 --with-own` và `trace --source own` (recompute advantage khớp log). Chấm lại format và độ đúng bằng `verify_final_line` để đối chiếu với `results/metrics.json`.
  - Kiểm lại bằng tay các ví dụ trong docstring (advantage ±0,866, clip −1,2, pass@k 5/6, P(zero-std) 0,0078125).
- Tôi đã đọc lại code và chịu trách nhiệm giải thích mọi phần đã nộp. Số liệu GPU chỉ lấy từ run thật của tôi, không bịa.

## Trách nhiệm cá nhân:

Tôi đã đọc lại mã nguồn, kiểm tra các kết quả đầu ra và chịu trách nhiệm giải thích các quyết định kỹ thuật trong bài nộp. Các nội dung do AI hỗ trợ được đối chiếu với yêu cầu bài lab và kết quả kiểm thử trước khi sử dụng.