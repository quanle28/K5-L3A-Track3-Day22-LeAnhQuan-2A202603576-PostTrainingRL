# Chạy tiếp phần GPU trên Colab

Code CPU đã hoàn thiện. Máy hiện tại có GTX 1650 4 GB; bài tham chiếu cần khoảng 5,5–6,2 GB VRAM, nên dùng T4 Colab. Công cụ điều khiển giao diện của phiên làm việc hiện báo native pipe unavailable; các bước trong Colab cần thực hiện khi truy cập được trình duyệt.

## 1. Đưa bản code hiện tại lên fork

Kiểm tra `git status`, commit các thay đổi và push lên nhánh main của fork. Không commit `.venv`, `.work`, zip hay token. URL notebook đã điền đúng fork của Lê Anh Quân. Không chạy notebook với code starter chưa được push.

Bản dùng để upload: [01_train_colab_ready.ipynb](01_train_colab_ready.ipynb). Mở https://colab.research.google.com/ → File → Upload notebook → chọn tệp này; chọn Runtime → Change runtime type → T4 GPU. Notebook gốc `notebooks/01_train_colab.ipynb` vẫn nguyên hash. Bản sao được lưu trong `submission/`, nơi đề cho phép thêm tệp.

## 2. Pha dev

Giữ `STAGE = "dev"`, chạy các ô theo thứ tự, cho phép mount Drive khi Colab yêu cầu. Notebook kiểm CP1–CP4 trước khi bắt đầu train, rồi smoke, train GRPO 60 bước, DAPO 60 bước, check-run và sinh dev cho Base/GRPO/DAPO. Thời gian tham khảo T4 nằm trong `GUIDE.md`; đây không phải thời gian đã đo trong bài nộp này.

Kết quả zip nằm trong `MyDrive/t3d22/t3d22-dev.zip`. Sau khi tải về và đặt vào thư mục repo trên máy, chạy PowerShell:

```powershell
Expand-Archive -LiteralPath t3d22-dev.zip -DestinationPath . -Force
.\.venv\Scripts\python.exe run.py check-run results/own
.\.venv\Scripts\python.exe run.py trace --source own
.\.venv\Scripts\python.exe run.py check CP3 --with-own
.\.venv\Scripts\python.exe run.py eval --source own --split dev
```

Đọc `results/dev.json`. Điền năm ngưỡng trong `ACCEPTANCE.yaml` dựa trên dev và yêu cầu nghiệp vụ, ghi từng lý do trong REPORT. **Chưa sinh held-out trước khi hoàn thành bước này.** Sau đó:

```powershell
.\.venv\Scripts\python.exe run.py lock-protocol --source own
git add ACCEPTANCE.yaml results adapters submission
git commit -m "CP4: lock protocol"
git push origin main
```

Commit này phải chứa protocol, dev, raw run và hai adapter. Không sửa `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py` sau đó. Cũng không thay reward/objective/profile đã dùng để train vì trace sẽ tính lại khác.

## 3. Pha held-out

Đổi `STAGE = "heldout"` trong bản Colab, chạy lại từ đầu. Notebook lấy đúng fork đã push và dùng adapter đã commit, không train lại. Tải `MyDrive/t3d22/t3d22-heldout.zip` rồi:

```powershell
Expand-Archive -LiteralPath t3d22-heldout.zip -DestinationPath . -Force
.\.venv\Scripts\python.exe run.py eval --source own --split heldout --protocol results/protocol.json
git add results/own results/metrics.json
git commit -m "CP4: evaluate heldout"
.\.venv\Scripts\python.exe run.py check CP4 --with-own
.\.venv\Scripts\python.exe run.py hacking --source own --check
```

Commit metrics trước `check CP4 --with-own` vì lệnh kiểm yêu cầu bằng chứng đã commit. Cập nhật REPORT với bảng ba checkpoint, CI, quyết định, một lỗi theo ID; trích ít nhất hai bước/profile và cả bốn metric từ log. Cập nhật REFLECTION với số liệu thật và khai báo mọi run. Không đổi threshold sau khi đọc held-out.

```powershell
.\.venv\Scripts\python.exe evaluate.py --out results/score_public.json
.\.venv\Scripts\python.exe run.py check CP5 --with-own
.\.venv\Scripts\python.exe run.py submit-check
git add results submission
git commit -m "CP5: report"
git push origin main
```

Học viên tự nộp link fork lên LMS theo `SUBMISSION.md`. Nếu chỉ nộp CPU, giữ threshold `null` và dùng `run.py submit-check --cpu-only`.

## 4. Chạy kiểm thử trên Windows nếu thư mục tạm bị chặn

Không sửa code frozen để xử lý thư mục Temp. Đặt TEMP/TMP riêng cho phiên PowerShell:

```powershell
New-Item -ItemType Directory -Force .work/tmp | Out-Null
$env:TEMP = (Resolve-Path .work/tmp).Path
$env:TMP = $env:TEMP
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe run.py test
.\.venv\Scripts\python.exe -m pytest submission/stretch -q
```

Nếu Git báo dubious ownership do chạy trong sandbox tài khoản khác, dùng `git -c safe.directory="<đường dẫn tuyệt đối repo>" ...` riêng cho lệnh; không cần thay cấu hình global. Chạy Git từ tài khoản chủ repo thường không gặp lỗi này.
