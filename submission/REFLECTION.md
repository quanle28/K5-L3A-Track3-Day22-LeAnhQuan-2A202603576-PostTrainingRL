# Phản tư Day 22 — Lê Anh Quân

Các câu trả lời dùng số liệu train/dev thật trong results/own/ và results/dev.json. Held-out chưa sinh tại thời điểm khóa protocol; không dùng fixture thay số đo model.

## 1. p̂=0,95, G=8 và gradient nhóm zero-std

`0,95^8 + 0,05^8 = 0,6634204313281248`, khoảng **66,3420%** (tính bằng `rlvr.data.zero_std_prob`). Khi mọi reward trong nhóm bằng nhau, trừ mean cho advantage bằng 0; beta=0 nên không có gradient từ policy objective hay KL của nhóm này. Đây không có nghĩa tổng gradient batch bằng 0 khi batch còn nhóm khác có tín hiệu.

Giả định các mẫu Bernoulli độc lập và cùng p; format/length penalty có thể làm reward khác nhau ngay cả khi cùng correctness. Calibration 240 ID/profile dự đoán GRPO 42,2746%, DAPO 2,7722% (`results/calibration.json`). Log thật (`manifest.train.*.first5/last5`) cho GRPO zero-std 35% → 65%, DAPO 2,5% → 96,6667%. DAPO đầu gần dự đoán base, cuối tăng vì correctness hội tụ về 1; không thể áp p base bất biến suốt train. 63/120 nhóm trong batch DAPO phải bù zero-std khi hết vòng sampling. Đây là các mẫu số khác với metric TRL tính qua các vòng sinh.

## 2. Cải thiện format hay tính toán?

Nguồn raw `results/own/dev.jsonl`, dùng **640 mẫu thường/checkpoint**, không trộn greedy. Format nghĩa là parse được C1, correctness vẫn xử lý truncated.

| Checkpoint | Số đúng strict | Số đạt format C1 | Accuracy khi đạt C1 | pass@1 trên 640 mẫu |
|---|---:|---:|---:|---:|
| Base | 355 | 635 | 55,9055% | 55,4688% |
| GRPO | 601 | 630 | 95,3968% | 93,9063% |
| DAPO | 635 | 640 | 99,2188% | 99,2188% |

Số đúng trong bảng được đếm trên tập đạt C1. Các tỷ lệ này cho thấy uplift không chỉ đến từ format: GRPO có ít mẫu đạt format hơn Base nhưng accuracy có điều kiện tăng khoảng 39,49 điểm phần trăm; DAPO tăng cả hai. Tuy vậy tập được điều kiện hóa khác nhau, nên vẫn phải xem paired ID và các completion cụ thể. Ví dụ Base dev `pack_damage-0300` sai phép nhân nhưng đúng C1, xác nhận tồn tại lỗi tính toán thực sự. Format rate trong bảng summary chính tính cả greedy nên khác tỷ lệ 630/640 của mẫu thường. Chưa có kết quả điều kiện trên held-out.

## 3. Vì sao pass@1 và pass@4 có thể xếp hạng khác?

Hai metric thưởng hai tính chất khác nhau: độ tin cậy mỗi lần và cơ hội có ít nhất một lời giải đúng khi thử nhiều lần. Với n=4, model A có hai bài c=[4,0] cho pass@1=0,5 và pass@4=0,5; B có c=[1,1] cho pass@1=0,25 nhưng pass@4=1. Ví dụ này là phép tính minh họa, không phải kết quả model. Greedy không nằm trong bốn mẫu dùng cho estimator.

Entropy cao có thể giúp đa dạng lời giải và pass@4, nhưng không bảo đảm tăng correctness; entropy quá thấp có thể lặp lỗi. Cần xem entropy cùng phân bố số đúng theo bài. Trên dev thật (`results/dev.json`), DAPO pass@1 99,21875% > GRPO 93,90625%, còn pass@4 đều 100% nên hòa. Log entropy DAPO first5 0,161401 → last5 0,026285; GRPO 0,122368 → 0,122475 (`results/own/manifest.json`). Run này DAPO giảm entropy nhưng accuracy dev vẫn tăng, cho thấy quan hệ entropy/chất lượng không đơn điệu.

## 4. CI, sai số chuẩn và cỡ mẫu

Trên **dev**, CI 95% DAPO−GRPO của pass@1 là [0,034375; 0,0734375], delta=0,053125; không chứa 0. CI pass@4 là [0;0] vì cả hai đều đạt 1. Nguồn `results/dev.json`, bootstrap 2000 vòng seed 2209. Đây là bằng chứng phát triển model; CI held-out **CHƯA ĐO**. Nếu một CI chứa 0, điều đó không chứng minh hai model tương đương.

Với **200 bài độc lập**, accuracy Bernoulli p≈0,5 có `SE=sqrt(p(1−p)/200)≈0,03536` (3,54 điểm phần trăm); nửa độ rộng CI chuẩn 95% khoảng 6,93 điểm phần trăm. Với hai accuracy độc lập, mỗi model 200 bài và cùng p≈0,5, SE chênh lệch khoảng 0,05. So sánh paired phải dùng `D_i=score_A(i)−score_B(i)`, `SE=sd(D)/sqrt(200)`; tương quan dương thường giảm phương sai. pass@1 dựa bốn completion là score trong [0,1] theo bài, không nhất thiết Bernoulli.

Để nửa độ rộng CI 95% của một tỷ lệ khoảng **0,03**, xấp xỉ bảo thủ `n≈1,96²×0,25/0,03²≈1068` bài độc lập. Điều đó khác với power phát hiện uplift 3 điểm phần trăm. Với paired delta và mục tiêu power 80%, alpha hai phía 5%, công thức gần đúng `n≈(1,96+0,84)²×Var(D)/0,03²`; dùng giả định minh họa Var(D)=0,5 thì cần khoảng **4356 bài**. Cần ước lượng Var(D) từ dev/pilot, không dùng held-out để điều chỉnh threshold. Phân tầng theo họ, phụ thuộc giữa bài, kiểm nhiều checkpoint và seed train đều ảnh hưởng độ tin cậy/cỡ mẫu.

Từ 160 paired ID dev thực tế, sample Var(D)≈0.01524175, SE không phân tầng≈0.00976017; nếu tạm giả định cùng phương sai ở 200 bài thì SE≈0.00872976. Cỡ mẫu power 80% theo công thức trên với phương sai pilot này khoảng 133 bài. Đây chỉ là ước lượng pilot để lập thí nghiệm tương lai, chưa tính dịch chuyển sang hai họ held-out mới, không thay cho CI bootstrap phân tầng và không dùng để thay protocol sau lock.

## 5. Nhiều yếu tố cùng đổi thì kết luận đến đâu?

Chỉ có thể kết luận về gói DAPO so với gói GRPO dưới cùng protocol. Không thể gán hiệu quả cho clipping khi đồng thời thay offline sampling, loss normalization, truncation mask, overlong reward và online Dynamic Sampling.

Đối chứng kế tiếp trên **dev**: cùng seed, dữ liệu và decode của GRPO, chỉ tăng epsilon_high từ 0,2 lên 0,28 (`configs/ablation/clip_higher.yaml`); các yếu tố còn lại giữ nguyên. Tiếp theo mới thử token loss, penalty và sampling từng yếu tố, tốt hơn nữa là nhiều seed và kiểm tương tác. Theo dõi cả số nhóm bỏ/bù, token sinh, thời gian GPU và correctness để so công bằng chi phí.

## 6. Dấu hiệu train bằng verifier yếu bị khai thác

Báo động khi reward train/weak pass tăng trong khi strict pass đứng yên hoặc giảm, FPR tăng, inflation weak−strict tăng, format C1 giảm, completion chứa nhãn lặp/footer/số thừa, hoặc model tối ưu độ dài mà không tính đúng hơn. Entropy giảm và zero-std tăng có thể là dấu phụ trợ nhưng không tự chứng minh hacking.

Trên bank, weak FPR 25/40=62,5% và strict FPR 0/40=0% (`data/hack_bank.jsonl`, `rlvr.hacking.false_positive_rates`). Reward train chỉ đo khả năng tối ưu tín hiệu được cung cấp; verifier có lỗ hổng thì tối ưu reward càng tốt có thể càng sai mục tiêu. Phải chấm cùng raw completion bằng strict verifier và đọc các ca bất đồng. Chưa train S1 nên chưa có bằng chứng model đã học khai thác thực sự.

## 7. Khi nào dùng RLVR, SFT, DPO?

- **RLVR**: bài có kiểm chứng tự động đáng tin, như tồn kho số nguyên với dữ liệu chuẩn, unit test cho code hay bài toán có đáp số. Tín hiệu là đúng/sai, hợp đồng output, giới hạn độ dài; cần chống reward hacking và tránh nhóm toàn cùng reward.
- **SFT**: có lời giải/mẫu trả lời chất lượng; phù hợp học quy trình chuẩn hoặc format từ cặp input−output do chuyên gia kiểm. Tín hiệu là target token. Có thể dùng SFT trước để model tạo được lời giải hợp lệ rồi mới RLVR.
- **DPO**: chất lượng khó quy thành đáp án tự động, nhưng người dùng/chuyên gia so được hai câu trả lời, như độ rõ ràng của hướng dẫn hoặc cách viết báo cáo. Tín hiệu là cặp chosen/rejected trên cùng prompt; cần quản lý thiên lệch annotator và dữ liệu preference.

Căn cứ chọn là chất lượng tín hiệu thu được và cách kiểm định ngoài tập train. Tồn kho thật còn cần xác minh dữ liệu nguồn, quyền truy cập và ràng buộc nghiệp vụ; đúng phép tính chưa đủ để xác nhận đúng toàn bộ quy trình.

## Khai báo AI

Đã dùng **OpenAI Codex** để đọc đề/quy định, triển khai các hàm CP1–CP5, thêm regression test và bonus S3/S4, chạy kiểm thử/chấm công khai, soạn báo cáo/phản tư/notebook, kiểm artifacts train, phân tích dev và chọn/khóa acceptance protocol. Học viên trực tiếp chạy notebook trên Colab và tải artifacts về; Codex kiểm tra bằng chứng và push các commit theo yêu cầu. Đây là phần trợ giúp viết code và nội dung trực tiếp, không chỉ giải thích tài liệu. Kiểm lại bằng test công khai, test bổ sung, hash frozen, dữ liệu calibration sinh từ seed 22 và các lệnh trong `submission/VALIDATION.md`. Đã có run GPU do học viên chạy, chưa sinh held-out khi khóa protocol; chưa xác nhận kiến thức cá nhân của học viên; học viên cần đọc, hiểu và tự giải thích mọi phần trước khi nộp. Không tạo số liệu huấn luyện hay completion giả.
