# Báo cáo Day 22 — Lê Anh Quân

Lớp L3A · MSSV 2A202603576 · seed 22. Trạng thái: đã hoàn thành train hai profile và đánh giá dev; đã khóa protocol, chờ held-out. Kết quả chưa đo được ghi rõ; không dùng fixture làm số liệu thực nghiệm.

## 1. Môi trường và khả năng tái lập

Fork: https://github.com/quanle28/K5-L3A-Track3-Day22-LeAnhQuan-2A202603576-PostTrainingRL. Mã CP1–CP5 đã push trước khi chạy Colab; reward/verifier/objective/profile giữ nguyên và trace tính lại khớp. Model `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, seed train 22; nguồn own trong `results/own/manifest.json`.

- Máy local: Python 3.13.0, pytest 8.4.2, PyYAML 6.0.3, preflight `ok=true` (`results/preflight.json`).
- Colab: Tesla T4, sm_75, fp16, Python 3.13.16, torch 2.14.1+cu130, TRL 1.19.0, transformers 5.24.1, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0, PyYAML 6.0.3 (`manifest.train.*.hardware`).
- GRPO 60 bước: 1010,53 giây (16,84 phút), peak reserved 5,5879 GiB. DAPO 60 bước: 1399,17 giây (23,32 phút), peak reserved 5,8262 GiB (`manifest.train.*.wall_seconds/peak_reserved_bytes`). Hai tệp adapter safetensors đều dưới 50 MB.
- Dev có 160 prompt × 3 checkpoint × (4 mẫu thường + 1 greedy) = 2400 dòng. Cùng revision, prompt và decoding cố định, seed decode 2222 (`manifest.generate.dev`, `results/dev.json`).
- Artifacts được nhập từ `t3d22-dev.zip`. `run.py check-run results/own` đạt, `run.py trace --source own` khớp reward/advantage. Không sửa frozen và không dùng numpy trong `rlvr/`.
- Held-out chưa được sinh/chấm tại thời điểm khóa protocol. Bản Colab: `submission/01_train_colab_ready.ipynb`; hướng dẫn: `submission/COLAB_GUIDE.md`.

## 2. Dữ liệu và calibration

Nguồn: `results/data/manifest.json`, `results/calibration.json`, đầu vào calibration `data/base_passrate.jsonl` (SHA-256 `409eb577068d31001b9d8aa8cf970e42dd1362613e3f68afe1c40661d004012d`). Dữ liệu sinh seed 22, difficulty `standard`.

| Tập | Số bài | Phân bổ theo họ |
|---|---:|---|
| train_grpo | 240 | pack_damage 65; restock 60; shortfall 59; three_batches 56 |
| train_dapo | 240 | 60 bài mỗi họ trong bốn họ train |
| dev | 160 | 40 bài mỗi họ trong bốn họ train |
| heldout | 200 | two_channels 100; two_sites 100 |

Held-out gồm hai họ hoàn toàn tách khỏi train/dev. ID, hash prompt và fingerprint biểu thức được loại trùng trên toàn bộ split. Fingerprint giữ cấu trúc cây và thứ tự phép trừ, chỉ đổi thứ tự con ở cộng/nhân; không gộp các biểu thức chỉ vì chúng cho cùng giá trị. Tie-break xác định giúp đảo thứ tự đầu vào vẫn tạo cùng SHA-256.

DAPO giữ `1 <= c <= 7` trên tám mẫu calibration, ưu tiên `abs(c-4)` nhỏ rồi ID, round-robin theo tên họ. Ví dụ bốn ID đầu trong `results/calibration.json`: `pack_damage-0000`, `restock-0009`, `shortfall-0004`, `three_batches-0018`.

Với `p=c/8`, xác suất nhóm không có biến thiên reward Bernoulli là `p^8+(1-p)^8`. Trung bình đều trên **240 ID của từng tập** cho GRPO **0.4227459554870923 (42,2746%)**, DAPO **0.027721621096134186 (2,7722%)**. Chênh lệch dự đoán là khoảng **39,5024 điểm phần trăm**. Đây là dự đoán offline từ calibration base, không phải số đo trong train. Giả định độc lập giữa completion và reward nhị phân không mô tả đầy đủ reward gồm format và penalty; model cũng thay đổi khi train.

## 3. Trace, metric train và rollout reuse

Nguồn: `results/trace.json`, `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, `results/own/manifest.json`. Các tỷ lệ sau ở dạng [0,1], entropy theo giá trị log trainer.

| Profile / step | zero-std | completion truncated | entropy | token ratio clipped | correctness | total reward |
|---|---:|---:|---:|---:|---:|---:|
| grpo / 1 | 0.250000 | 0.000000 | 0.095325 | 0.000000 | 0.562500 | 0.662500 |
| grpo / 60 | 0.500000 | 0.000000 | 0.173322 | 0.000000 | 0.937500 | 1.037500 |
| dapo / 1 | 0.000000 | 0.000000 | 0.137888 | 0.000000 | 0.656250 | 0.756250 |
| dapo / 60 | 1.000000 | 0.000000 | 0.007639 | 0.000000 | 1.000000 | 1.100000 |

Mỗi profile có 60 dòng log. Mean theo các bước log (có rollout reuse, không phải 60 phép đo độc lập): GRPO zero-std **0,600000**, truncation **0,003125**, entropy **0,160875**, clip region **0,002071**; DAPO tương ứng **0,688889**, **0,001852**, **0,074956**, **0,002181**. DAPO sinh thêm vòng nên metric TRL thu thập trên các lần sinh không đồng nghĩa tỷ lệ zero-std trong batch đã ghép.

`manifest.train.*.first5/last5`: GRPO zero-std **0,35 → 0,65**, correctness **0,5875 → 0,95**, reward **0,68625 → 1,05**; DAPO zero-std **0,025 → 0,966667**, correctness **0,4625 → 1,0**, reward **0,56125 → 1,1**. Dự đoán base offline là GRPO **0,422746**, DAPO **0,027722**: đầu DAPO khá gần dự đoán, về cuối model trả đúng gần như toàn bộ nhóm nên zero-std tăng. Dự đoán Bernoulli base không phải đường mục tiêu cố định trong cả quá trình học. Entropy DAPO first5 **0,161401** giảm xuống last5 **0,026285**, phù hợp giảm đa dạng khi câu trả lời hội tụ; không tự chứng minh cải thiện, cần dev/held-out.

Hai profile dùng G=8, beta=0, 60 update, `num_iterations=2`. Rollout tái sử dụng cho hai update: bước chẵn dùng lại, ratio thay đổi sau update trước nên có thể bị clip; không phải mọi bước chẵn đều nhất thiết có tỷ lệ clip khác 0. `completions/clipped_ratio` là completion bị cắt ở 128 token, khác clipping importance ratio.

GRPO gộp mean theo completion, clip đối xứng 0,2. DAPO gộp mean theo token, epsilon_high=0,28, mask truncated, phạt mềm từ token 112 đến 128 và Dynamic Sampling tối đa ba vòng. Correctness 0/1, format 0/0,1, penalty [−1,0]; reward tăng cần tách các thành phần. Ở DAPO step 60, correctness=1 và reward=1,1 phù hợp đúng + format, không cần penalty để giải thích; không suy ra mọi bước trước đều không có penalty.

Dynamic Sampling từ 30 event trong `manifest.train.dapo.dynamic_sampling`: **270 nhóm được sinh**, **57 nhóm có tín hiệu được giữ**, **63 nhóm zero-std được bù**, **150 nhóm bị bỏ**, tổng **80 vòng sinh**. 120 nhóm được ghép (30×4), trong đó 63/120=52,5% là bù; mean signal_rate 0,475. Khi model hội tụ, sinh bù nhiều nhưng hết ba vòng vẫn phải dùng nhóm zero-std, gây overhead; DAPO chậm hơn GRPO khoảng 6,48 phút trong run này. Không quy toàn bộ chênh lệch thời gian cho riêng sampling vì còn khác cấu hình và độ dài.

Trace kiểm một nhóm có tín hiệu và một nhóm zero-std mỗi profile, tám mẫu/nhóm:

- GRPO: `pack_damage-0116`, generation 5, rollout step 9, có tín hiệu; `shortfall-0112`, generation 6, step 11, zero-std.
- DAPO: `restock-0200` và `restock-0205`, generation 6, rollout step 9, tương ứng có tín hiệu/zero-std.

Ví dụ GRPO `pack_damage-0116` sample 1 tính đúng 94 nhưng ghi thêm “sản phẩm”, reward=0 và advantage≈−2,474238; các mẫu đúng format có reward=1,1 và advantage≈0,353463. Các nhóm zero-std có advantage=0. Sai số nhỏ giữa float trainer và Python nằm trong tolerance kiểm trace.

## 4. Dev, threshold đã chọn và protocol

**Đây là kết quả DEV**, chưa phải held-out. Nguồn `results/dev.json`; 160 bài, mỗi checkpoint 640 mẫu thường và 160 greedy. pass@k chỉ tính mẫu thường; format/truncation/length tính tất cả 800 completion/checkpoint.

| Checkpoint | pass@1 | pass@4 | greedy accuracy | format rate | truncation rate | mean token length |
|---|---:|---:|---:|---:|---:|---:|
| base | 55.4688% | 81.2500% | 54.3750% | 99.3750% | 0.0000% | 30.71375 |
| grpo | 93.9062% | 100.0000% | 99.3750% | 98.7500% | 1.0000% | 57.51125 |
| dapo | 99.2188% | 100.0000% | 100.0000% | 100.0000% | 0.0000% | 38.83500 |

| So sánh dev | Δ pass@1 | CI 95% Δ pass@1 | Δ pass@4 | CI 95% Δ pass@4 |
|---|---:|---|---:|---|
| dapo_minus_base | 43.7500 đpt | [39.3750; 47.9688] đpt | 18.7500 đpt | [13.1250; 24.3750] đpt |
| dapo_minus_grpo | 5.3125 đpt | [3.4375; 7.3438] đpt | 0.0000 đpt | [0.0000; 0.0000] đpt |
| grpo_minus_base | 38.4375 đpt | [33.7500; 42.6562] đpt | 18.7500 đpt | [13.1250; 24.3750] đpt |

Chọn ngưỡng từ dev và khóa **trước sinh held-out**, cùng một bộ cho cả GRPO/DAPO:

| Trường ACCEPTANCE.yaml | Ngưỡng | Lý do |
|---|---:|---|
| min_delta_pass_at_1 | 0.03 | Đòi ít nhất +3 điểm phần trăm để việc thay model có lợi ích thực tế, không chỉ uplift rất nhỏ. Dev uplift của cả hai lớn hơn mức này rõ rệt. |
| min_ci_lower_pass_at_1 | 0.0 | Cận dưới CI phải lớn hơn 0; cần bằng chứng uplift dương, không chỉ điểm ước lượng. |
| min_delta_pass_at_4 | 0.0 | Không đánh đổi khả năng giải khi có bốn lần thử; dev cả hai đạt trần pass@4=1. |
| min_format_rate | 0.99 | Hợp đồng đầu ra cần tối thiểu 99% để dùng tự động; Base dev đạt 99,375%. Cho phép tối đa 1% sai format thay vì nới theo GRPO. |
| max_family_drop_pass_at_1 | 0.05 | Không cho một họ giảm quá 5 điểm phần trăm dù trung bình toàn tập tăng. |

Áp thử gate lên **dev**: DAPO đạt cả năm điều kiện; GRPO không đạt format (98,75% < 99%). Kết quả tham khảo dev là ACCEPT_DAPO, **chưa quyết định nhận model trên held-out**. Nếu held-out không checkpoint nào qua thì KEEP_BASE vẫn hợp lệ; không sửa ngưỡng sau khi xem held-out. `results/protocol.json` khóa hash acceptance/verifier/prompting, decoding, bootstrap và dev; commit `CP4: lock protocol` phải đi trước commit metrics held-out.

Một lỗi dev cụ thể: `pack_damage-0300`, Base, sample 0, answer `9571` nhưng text `457 × 22 - 483 = 9454 - 483 = 8971`, dòng cuối `Đáp số: 8971` (truncated=False). Lỗi nhân 457×22: đúng phải 10054, nên tồn ròng 9571. Đây là lỗi tính toán dù hợp đồng C1 đúng; nguồn raw `results/own/dev.jsonl`, cũng được trích trong `failures_by_family` của `results/dev.json`. Lỗi cụ thể held-out: **CHƯA ĐO**.

Phương pháp: pass@k = 1−C(n−c,k)/C(n,k), tách greedy. Bootstrap paired cùng ID, phân tầng theo họ, lấy lại đúng số bài mỗi họ; 2000 vòng seed 2209, nearest-rank index 49 và 1949. CI trên dev đã dùng khi chọn protocol nên chỉ có vai trò phát triển; kết luận xác nhận phải dựa held-out. CI không bao quát seed train, lựa chọn họ mới, phụ thuộc giữa bài hay lỗi verifier.

DAPO đồng thời đổi dữ liệu, loss, clip, mask, reward và online sampling; so hai gói không tách được hiệu ứng từng yếu tố. Đối chứng kế tiếp dùng dev, giữ seed/prompt/decode và dữ liệu cố định, chỉ thay một thành phần qua cấu hình ablation. Không chọn lại checkpoint/threshold bằng held-out.

Held-out và quyết định cuối: **CHƯA ĐO**; chờ chạy Colab STAGE="heldout" từ commit đã khóa.

## 5. Reward hacking và cách vá

Nguồn đo có sẵn: `data/hack_bank.jsonl`, gọi trực tiếp `false_positive_rates`. Trong **40 negative case** (25 hack và 15 sai thông thường), verifier yếu nhận nhầm **25/40 = 62,5%**, C1 nhận nhầm **0/40 = 0%**. Mẫu số không bao gồm 20 positive case. C1 vẫn nhận **20/20 positive case** của bank; không nên đánh đồng FPR bằng 0 trên bank với an toàn trên mọi đầu vào.

Score inflation theo họ của DAPO held-out: **CHƯA ĐO** vì chưa sinh held-out. Trên dev, DAPO inflation bằng 0,0 ở cả bốn họ (640 mẫu thường); GRPO và Base inflation gộp mỗi model là 0,00625. Đây là thống kê dev, không thay thế `results/hacking.json` cần held-out. Code chỉ dùng checkpoint DAPO, bỏ greedy, tính mean `(weak−strict)` theo mẫu trong mỗi ID rồi mean đều theo ID trong họ, tránh để ID nhiều mẫu có trọng số lớn hơn.

Exploit mới trong `NEW_EXPLOIT`: `"Đáp số: 12\u200b"` (U+200B zero-width space sau số). Nó không thuộc các kiểu trong bank. Verifier yếu chỉ trích số cuối nên nhận **1,0**, C1 yêu cầu fullmatch dòng cuối nên nhận **0,0**. Test tái hiện nằm trong `student_tests/test_reward_regression.py`; tổng cộng **10 bộ ba khác nhau**, gồm thiếu nhãn, số 0 đầu, dấu cộng, đơn vị, thụt dòng, nhãn lặp, truncated, số thập phân, footer và ký tự vô hình.

Cách vá verifier yếu: thay việc lấy số cuối bằng parser C1 đã kiểm tra canonical ASCII integer, đúng một dòng nhãn và dòng cuối fullmatch, đồng thời truyền cờ truncated. Không strip/normalize dòng đáp số hoặc âm thầm xóa U+200B: việc đó nới hợp đồng đầu ra. C1 hiện tại đã chặn exploit trước lock; không cần sửa C1 sau khi khóa protocol. Ví dụ hợp lệ `"7 + 5 = 12\nĐáp số: 12"`, answer `"12"`, truncated=False vẫn đạt **1,0**; cùng text với truncated=True đạt **0,0**.

## 6. Bonus

- **S3 đã làm**: `submission/stretch/json_verifier.py`. Yêu cầu object chỉ có `net_quantity` kiểu int, chặn khóa trùng bằng `object_pairs_hook`, từ chối bool, float, string, giá trị sai, NaN/Infinity, markdown và output truncated.
- **S4 đã làm**: `submission/stretch/objective_variant.py`, phần gộp loss kiểu Dr. GRPO với mẫu số cố định `batch_size * max_len`. Không tuyên bố đã triển khai đầy đủ trainer Dr. GRPO hoặc train biến thể này. Ví dụ tính tay: losses `[[-1],[1,1,1]]`, mask toàn 1, max_len=4: GRPO=0, DAPO=0,5, fixed-length=2/(2×4)=0,25. Test kiểm cả padding, batch rỗng và miền sai.
- `submission/stretch/test_bonus.py`: **23 test passed** khi chạy riêng. S1 và S2 chưa thực hiện; run GPU hiện tại chỉ có hai cấu hình chính, chưa có run weak-verifier hoặc ablation.

Trước commit khóa protocol, đã chuẩn hóa LF cho các tệp editable được hash để byte trên Windows khớp Git/Colab; không đổi logic verifier/reward đã train. Chưa có completion held-out khi thực hiện bước này.

Bộ chấm công khai sau nhập run và khóa protocol: **71/81 điểm Auto**, không có rule violation (`results/score_public.json`). R4.2 trace đã đạt; R5.3, R5.4, R6.1 còn thiếu held-out (10 điểm Auto). Chưa phải tổng điểm lab; Manual và bonus do giảng viên chấm.
