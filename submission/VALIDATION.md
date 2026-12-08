# Kiểm tra đã thực hiện

Ngày làm việc: 08/12/2026 (GMT+7, theo ngày của phiên người dùng).

- Core local: Python 3.13.0, pytest 8.4.2, PyYAML 6.0.3; cài bằng requirements.lock có hash; preflight CORE OK.
- CP0–CP4 đã qua kiểm thử CPU. Bộ test gộp: 130 passed, 2 deselected; JUnit ở `submission/validation/tests.xml`. Trong đó 82 test core và 48 test bổ sung/bonus; S3/S4 có 23 test riêng.
- Nhập `t3d22-dev.zip` từ Downloads; kiểm tra đường dẫn trước giải nén, chỉ nhận `results/own/` và `adapters/`.
- `run.py check-run results/own`: ĐẠT, hai model đủ 60 bước, đúng seed/config/model revision; hai adapter dưới 50 MB.
- `run.py trace --source own`: reward/advantage khớp; `run.py check CP3 --with-own`: ĐẠT.
- `run.py eval --source own --split dev`: 160 prompt, 2400 completion; kết quả `results/dev.json`.
- Điền năm threshold trong ACCEPTANCE.yaml từ dev; tạo results/protocol.json trước sinh/chấm held-out. Chuẩn hóa LF cho byte hash Windows/Git/Colab trước commit khóa, không đổi logic code train.
- Train: Tesla T4 fp16, Python 3.13.16, TRL 1.19.0, torch 2.14.1+cu130; phiên bản chi tiết trong results/own/manifest.json.
- Nhập t3d22-heldout.zip; mọi artifact train/dev/adapter trùng hash cũ, manifest chỉ bổ sung pha held-out. Đánh giá 200 prompt/3000 completion; kết quả own ở results/metrics.json và results/hacking.json.
- Commit protocol `1e0bc5b` nằm trước commit metrics `1fcd759` (CP4: evaluate heldout). Không đổi ACCEPTANCE.yaml/verifier/prompting sau khóa.
- `run.py check CP4 --with-own`: ĐẠT, chấm lại held-out khớp. Chạy lại bộ gộp cuối: 130 passed, 2 deselected.
- `run.py hacking --source own --check`: đạt, FPR weak=0.625, strict=0; inflation DAPO held-out bằng 0 ở cả hai họ.
- Frozen không có vi phạm. Năm threshold đã khóa không được chỉnh sau khi chạy held-out.

Để tái kiểm tra, dùng các lệnh trong `submission/COLAB_GUIDE.md`. Nếu thư mục Temp bị chặn, đặt TEMP/TMP vào `.work/tmp` như hướng dẫn; không sửa test hoặc hạ tầng frozen.

Bộ chấm cuối `results/score_public.json`: **81/81 điểm Auto**, tất cả tiêu chí pass, không có rule violation. Manual và bonus do giảng viên chấm, chưa cộng vào điểm Auto. Quyết định cuối: ACCEPT_DAPO theo đúng protocol; không điều chỉnh ngưỡng sau held-out.

Kiểm tra cuối: `run.py check CP5 --with-own` và `run.py submit-check` đều báo **SẴN SÀNG NỘP (không phải điểm chính thức)**. Không có lỗi frozen hoặc placeholder báo cáo.
