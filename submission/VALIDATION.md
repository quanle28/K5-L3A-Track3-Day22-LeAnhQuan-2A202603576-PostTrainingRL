# Kiểm tra đã thực hiện

Ngày làm việc: 08/12/2026 (GMT+7, theo ngày của phiên người dùng).

- Môi trường `.venv`: Python 3.13.0; pytest 8.4.2; PyYAML 6.0.3; cài bằng `pip install --require-hashes -r requirements.lock`.
- `run.py preflight`: CORE OK.
- `run.py make-data --seed 22`: đủ split và calibration 240 ID DAPO.
- `run.py check CP0`, `CP1`, `CP2`, `CP3`, `CP4`: đều ĐẠT ở chế độ CPU. Chưa chạy tùy chọn `--with-own`.
- `run.py test`: 82 passed, 2 deselected (GPU/CPU trainer smoke không thuộc bộ core).
- `python -m pytest submission/stretch -q`: 48 passed, gồm 23 test bonus S3/S4 và 25 test hợp đồng/biên bổ sung.
- Báo cáo JUnit của lần chạy gộp: `submission/validation/tests.xml`.
- Không train GPU, chưa có LoRA/raw completion/protocol/metrics own. Bản notebook đã cấu hình nằm ở `submission/01_train_colab_ready.ipynb`.
- `ACCEPTANCE.yaml` vẫn giữ năm giá trị null theo quy định bài nộp CPU.

Nếu pytest không ghi được thư mục Temp của tài khoản Windows, đặt TEMP và TMP vào `.work/tmp` như `submission/COLAB_GUIDE.md`. Đây là cấu hình phiên shell, không thay test hay hạ tầng frozen.

Bộ chấm công khai `results/score_public.json`: **67/81 điểm Auto**, đạt toàn bộ tiêu chí Auto không cần run GPU; bốn tiêu chí còn thiếu R4.2, R5.3, R5.4, R6.1 cần bằng chứng GPU thật (tổng 14 điểm Auto). Đây chưa phải tổng điểm lab; phần Manual và bonus do giảng viên chấm. Lần chạy gộp core + test bổ sung: **130 passed, 2 deselected**. Kiểm hash frozen: không có vi phạm.
