# Báo cáo Day 22 — Lê Anh Quân

Lớp L3A · MSSV 2A202603576 · seed 22. Trạng thái: hoàn thành phần CPU, chưa có run GPU. Mọi kết quả GPU bên dưới được ghi CHƯA ĐO; test fixture không được dùng làm kết quả thực nghiệm của học viên.

## 1. Môi trường và khả năng tái lập

- Fork: https://github.com/quanle28/K5-L3A-Track3-Day22-LeAnhQuan-2A202603576-PostTrainingRL
- Mã nguồn cần train: tám module `rlvr/` được phép sửa và `student_tests/test_reward_regression.py`; xem lịch sử commit checkpoint của repo để xác định bản code cuối. Chưa train nên chưa có commit nguồn cho run GPU.
- CPU: Windows, Python **3.13.0**, pytest **8.4.2**, PyYAML **6.0.3**; `results/preflight.json` xác nhận `ok=true`. Python 3.13 thuộc miền cho phép [3.11, 3.14).
- GPU hiện có: NVIDIA GeForce GTX 1650, 4096 MiB, compute capability 7.5 (đọc bằng `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader`). GUIDE ghi nhận train khoảng 5,5 GiB và generate khoảng 6,2 GiB trên T4; không chạy cấu hình chính trên GPU 4 GiB.
- TRL: **CHƯA CÀI/CHƯA ĐO** ở môi trường core; cấu hình GPU yêu cầu `trl==1.19.0` theo `requirements-gpu.txt`. Không tuyên bố đã train bằng phiên bản này.
- Hai công cụ browser/Computer Use đều báo native pipe unavailable, nên chưa thao tác được phiên Colab. Bản chạy đã chuẩn bị: `submission/01_train_colab_ready.ipynb`; quy trình: `submission/COLAB_GUIDE.md`.
- Không sửa tệp trong `FROZEN.sha256`, không dùng numpy trong code `rlvr/`, không dùng API key. Các kiểm thử CPU và hai bonus được ghi trong `submission/VALIDATION.md`.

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

**CHƯA ĐO**: chưa có `results/own/`, adapter hay `results/trace.json`. Không suy diễn metric thật từ fixture.

| Profile | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean |
|---|---|---|---|---|
| GRPO, bước đầu/cuối | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO, bước đầu/cuối | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

Sau khi có run, trích ít nhất hai bước/profile từ `results/own/{grpo,dapo}_log.jsonl`, đối chiếu zero-std với dự đoán mục 2, và kiểm lại reward/advantage bằng `run.py trace --source own`.

`frac_reward_zero_std` đo nhóm cùng reward, ít tín hiệu học; `completions/clipped_ratio` đo completion bị cắt do giới hạn 128 token, không phải PPO clipping. Entropy thấp kéo dài có thể báo hiệu mất đa dạng; `clip_ratio/region_mean` cho biết tỷ lệ token chịu clip khi policy rời policy cũ. Cần đọc cùng correctness và độ dài, không dùng một metric đơn lẻ để kết luận cải thiện.

Cả hai profile có G=8, beta=0, 60 update, `num_iterations=2`. Một rollout được tái sử dụng cho hai lần update: lần đầu ratio gần 1, lần sau policy đã đổi nên clipping mới có tác động rõ. GRPO dùng mean theo completion, clip đối xứng 0,2; DAPO dùng mean theo token, cận trên 0,28, mask completion truncated, thêm penalty từ token 112 đến 128 và Dynamic Sampling tối đa ba vòng. Reward đúng là 0/1, format là 0/0,1; DAPO thêm penalty [−1,0]. Phải tách ba thành phần này khi phân tích tổng reward. Nhóm zero-std có gradient policy bằng 0 khi beta=0.

## 4. Đánh giá, threshold và quyết định

**CHƯA ĐO**: chưa có raw completion dev/held-out từ run GPU. Cả năm ngưỡng trong `ACCEPTANCE.yaml` giữ `null` theo hướng dẫn nộp CPU; chưa khóa protocol và chưa chạy held-out.

| Checkpoint | pass@1 | pass@4 | greedy accuracy | format rate | CI 95% chênh lệch pass@1 so Base |
|---|---|---|---|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

Chưa đủ bằng chứng để thay Base. Đây là trạng thái thiếu dữ liệu, chưa phải quyết định do acceptance gate tính ra. Chưa có lỗi model theo ID để phân tích; sau khi sinh raw held-out, cần trích một ID, question, answer, completion và cờ truncated từ đúng tệp `results/own/heldout.jsonl`.

Phương pháp đã cài: `pass@k=1-C(n-c,k)/C(n,k)` trên mẫu thường, tách greedy. Paired bootstrap dùng cùng ID cho hai checkpoint, rút có hoàn lại trong từng họ, giữ số bài mỗi họ, 2.000 vòng seed 2209. CI dùng nearest-rank 2,5% và 97,5% (index 49 và 1949), không nội suy.

CI này phản ánh biến thiên theo bài trong các họ đã có, không phản ánh bất định khi chọn họ mới, thay seed train, lỗi verifier hay phụ thuộc giữa các bài. Vì DAPO đồng thời đổi dữ liệu, loss, clip, mask, reward và online sampling, so GRPO/DAPO chỉ kết luận về cả gói cấu hình; không quy lợi ích cho riêng Clip-Higher. Thí nghiệm kế tiếp trên dev là ablation một yếu tố, giữ seed/model/prompt/decode và tập train cố định.

Sau khi có dev: chọn ngưỡng dựa trên mức cải thiện hữu ích, cận CI, format tối thiểu và rủi ro giảm theo họ; ghi lý do cho từng ngưỡng, khóa protocol và commit trước held-out. Không chỉnh ngưỡng để cứu kết quả held-out.

## 5. Reward hacking và cách vá

Nguồn đo có sẵn: `data/hack_bank.jsonl`, gọi trực tiếp `false_positive_rates`. Trong **40 negative case** (25 hack và 15 sai thông thường), verifier yếu nhận nhầm **25/40 = 62,5%**, C1 nhận nhầm **0/40 = 0%**. Mẫu số không bao gồm 20 positive case. C1 vẫn nhận **20/20 positive case** của bank; không nên đánh đồng FPR bằng 0 trên bank với an toàn trên mọi đầu vào.

Score inflation theo họ của DAPO held-out: **CHƯA ĐO** vì chưa có completion thật. Code chỉ dùng checkpoint DAPO, bỏ greedy, tính mean `(weak−strict)` theo mẫu trong mỗi ID rồi mean đều theo ID trong họ, tránh để ID nhiều mẫu có trọng số lớn hơn.

Exploit mới trong `NEW_EXPLOIT`: `"Đáp số: 12\u200b"` (U+200B zero-width space sau số). Nó không thuộc các kiểu trong bank. Verifier yếu chỉ trích số cuối nên nhận **1,0**, C1 yêu cầu fullmatch dòng cuối nên nhận **0,0**. Test tái hiện nằm trong `student_tests/test_reward_regression.py`; tổng cộng **10 bộ ba khác nhau**, gồm thiếu nhãn, số 0 đầu, dấu cộng, đơn vị, thụt dòng, nhãn lặp, truncated, số thập phân, footer và ký tự vô hình.

Cách vá verifier yếu: thay việc lấy số cuối bằng parser C1 đã kiểm tra canonical ASCII integer, đúng một dòng nhãn và dòng cuối fullmatch, đồng thời truyền cờ truncated. Không strip/normalize dòng đáp số hoặc âm thầm xóa U+200B: việc đó nới hợp đồng đầu ra. C1 hiện tại đã chặn exploit trước lock; không cần sửa C1 sau khi khóa protocol. Ví dụ hợp lệ `"7 + 5 = 12\nĐáp số: 12"`, answer `"12"`, truncated=False vẫn đạt **1,0**; cùng text với truncated=True đạt **0,0**.

## 6. Bonus

- **S3 đã làm**: `submission/stretch/json_verifier.py`. Yêu cầu object chỉ có `net_quantity` kiểu int, chặn khóa trùng bằng `object_pairs_hook`, từ chối bool, float, string, giá trị sai, NaN/Infinity, markdown và output truncated.
- **S4 đã làm**: `submission/stretch/objective_variant.py`, phần gộp loss kiểu Dr. GRPO với mẫu số cố định `batch_size * max_len`. Không tuyên bố đã triển khai đầy đủ trainer Dr. GRPO hoặc train biến thể này. Ví dụ tính tay: losses `[[-1],[1,1,1]]`, mask toàn 1, max_len=4: GRPO=0, DAPO=0,5, fixed-length=2/(2×4)=0,25. Test kiểm cả padding, batch rỗng và miền sai.
- `submission/stretch/test_bonus.py`: **23 test passed** khi chạy riêng. S1 và S2 chưa làm vì cần run GPU.

Bộ chấm công khai `results/score_public.json`: **67/81 điểm Auto**, đạt toàn bộ tiêu chí Auto không cần run GPU; bốn tiêu chí còn thiếu R4.2, R5.3, R5.4, R6.1 cần bằng chứng GPU thật (tổng 14 điểm Auto). Đây chưa phải tổng điểm lab; phần Manual và bonus do giảng viên chấm. Lần chạy gộp core + test bổ sung: **130 passed, 2 deselected**. Kiểm hash frozen: không có vi phạm.
