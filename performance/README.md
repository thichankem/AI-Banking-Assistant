# Đo hiệu suất A-Bank bằng dòng lệnh

Module `performance` chạy riêng với backend. Công cụ đọc số liệu hệ điều hành qua `psutil` và gửi yêu cầu tới API chat. Có thể theo dõi tài nguyên riêng, đo tải theo nhiều mức người dùng đồng thời hoặc so sánh hai lần đo.

## Cài đặt và chạy

Chạy từ thư mục gốc dự án. Nếu môi trường Python của dự án đã có `psutil` và `httpx`, dùng `python -m performance`. Để dùng môi trường riêng với uv:

```text
uv run --no-project --with-requirements performance/requirements.txt python -m performance --help
```

Các ví dụ dưới đây dùng `python -m performance`. Chạy backend hoặc môi trường demo trước khi dùng `load`. Lấy PID của tiến trình chạy Uvicorn hoặc PID tiến trình cha nếu dùng nhiều worker. Trên Linux, dùng `pgrep -af 'main.py|uvicorn'` để tìm, sau đó kiểm tra đúng tiến trình cần đo. Trên Windows, dùng Task Manager, mục **Details**, để xem PID.

### 1. Theo dõi tài nguyên

```text
python -m performance monitor --pid 12345 --interval 1 --duration 120
```

`12345` là PID ví dụ. Có thể lặp `--pid` để đo cả API và Qdrant nếu chạy thành các tiến trình riêng trên cùng máy. Công cụ cộng số liệu của cây tiến trình và loại trùng khi các cây giao nhau. Bỏ `--pid` để chỉ đo toàn máy. Bỏ `--duration` để theo dõi tới khi nhấn Ctrl+C hoặc khi các PID gốc đã thoát.

### 2. Đo tải theo số người dùng đồng thời

```text
python -m performance load --base-url http://127.0.0.1:8000 --pid 12345 --users 1,5,10 --baseline 5 --warmup 5 --duration 30 --think-time 2 --timeout 90
```

Mỗi mức chạy lần lượt và có quãng làm nóng riêng. Mỗi người dùng ảo giữ tối đa một yêu cầu đang chờ. Hết thời lượng của mức đó, công cụ dừng bắt đầu lượt mới và chờ các lượt đang xử lý kết thúc hoặc hết timeout. Dùng `--max-requests` để giới hạn số lượt gọi trong cả lần đo, kể cả phần làm nóng. Báo cáo ghi thời lượng thực tế và mức nào đã được đo. Nên dùng bản demo hoặc staging có kho tri thức và lịch sử chat riêng vì benchmark tạo các phiên chat.

`--mode stream` dùng API SSE như giao diện chat và đo thời gian tới token nội dung đầu tiên. `--mode chat` dùng API JSON. Theo mặc định, công cụ kiểm tra `/api/ready` trước lượt đo. Nếu đích là máy khác, chạy `monitor` trên máy đó để lấy tài nguyên backend và đối chiếu các mốc UTC.

### Hội thoại và tài khoản mẫu

Thêm `--scenario performance/scenarios.example.json` để dùng tệp mẫu bên dưới hoặc truyền tệp của bạn. Các câu hỏi trong cùng kịch bản dùng chung một phiên để đo hội thoại nhiều lượt. Lặp lại kịch bản sẽ tạo phiên mới. Khi app yêu cầu xác nhận hoặc hỏi thêm, công cụ ghi nhận trạng thái chờ và chuyển sang phiên tiếp theo.

```json
[
  {
    "name": "tra-bieu-phi",
    "messages": [
      "Biểu phí chuyển tiền trong bộ tài liệu mẫu là bao nhiêu?",
      "Nêu rõ mức phí áp dụng cho chuyển tiền liên ngân hàng."
    ]
  },
  {
    "name": "quy-trinh",
    "messages": ["Trước khi xác nhận chuyển tiền cần kiểm tra những thông tin gì?"]
  }
]
```

Dùng biến môi trường `ABANK_PERF_BEARER_TOKEN` cho Bearer hoặc cặp `ABANK_PERF_USERNAME` và `ABANK_PERF_PASSWORD` cho Basic. Để phân tải qua nhiều tài khoản thật, truyền `--accounts accounts.json` và đặt mật khẩu trong các biến được liệt kê trong tệp.

```json
[
  {"username": "perf1", "password_env": "ABANK_PERF_PASS_1"},
  {"username": "perf2", "password_env": "ABANK_PERF_PASS_2"}
]
```

Người dùng ảo được phân lần lượt qua danh sách tài khoản. Khi số người dùng ảo lớn hơn số tài khoản, một tài khoản có thể giữ nhiều phiên. Ghi nhận cấu hình này khi đối chiếu năng lực theo tài khoản.

### Ngưỡng đạt

Các ngưỡng tùy chọn gồm `--max-p95-ms`, `--max-ttft-ms`, `--max-error-pct`, `--min-completion-pct`, `--min-completions`, `--min-rps`, `--max-rss-mib` và `--max-cpu-pct`. Ví dụ:

```text
python -m performance load --users 1,5,10 --pid 12345 --duration 30 --max-p95-ms 10000 --max-error-pct 5 --min-completion-pct 95 --min-completions 10 --max-rss-mib 4096
```

CLI in mức đồng thời cao nhất đạt các ngưỡng trong số mức đã đo. Nên đặt số lượt hoàn tất tối thiểu đủ lớn để diễn giải p95. Mã thoát là `0` khi đo thành công và các ngưỡng đã đặt đều đạt, `1` khi có mức chưa đo, trượt ngưỡng hoặc thiếu lượt hoàn tất, `2` khi cấu hình hoặc preflight lỗi và `130` khi dừng bằng Ctrl+C. Nếu ngân sách request kết thúc sớm, báo cáo ghi `stop_reason` và `unmeasured_users`.

### 3. So hai lần đo

```text
python -m performance compare <thu_muc_baseline> <thu_muc_candidate> --output agent_banking/outputs/performance/compare.json
```

Bảng so sánh ghép các mức có cùng số người dùng. Nó hiển thị chênh lệch p95, số lượt hoàn tất mỗi giây, tỷ lệ lỗi theo điểm phần trăm và đỉnh RSS. Tệp JSON còn có TTFT, CPU trung bình và tỷ lệ hoàn tất. Giữ cùng kịch bản, thời lượng, cách xác thực, chế độ cache và cấu hình cloud khi so hai phiên bản.

## Kết quả

Mỗi lần đo tạo thư mục mới dưới `agent_banking/outputs/performance/`, hoặc thư mục được chỉ định bằng `--output`.

| Tệp | Nội dung |
| --- | --- |
| `summary.json` | Tổng hợp số lượt, p50/p95/p99, thông lượng, tỷ lệ lỗi, thời gian tới token đầu và CPU/RAM của từng mức. |
| `resources.csv` | Chuỗi mẫu theo UTC với CPU, RAM, số tiến trình, số luồng, I/O đĩa và lưu lượng mạng tại máy đo. |
| `requests.jsonl` | Một dòng cho mỗi lượt gọi của `load`, gồm mức tải, kịch bản, số thứ tự lượt, mã HTTP và kết quả. Nội dung câu hỏi, câu trả lời, mã phiên và thông tin đăng nhập không được ghi vào báo cáo. |

- CPU backend cộng theo cây tiến trình, với 100% tương đương một core logic. Tốc độ CPU và I/O được tính từ các tiến trình có mặt ở hai mẫu liền nhau. Báo cáo đánh dấu mẫu thiếu PID gốc hoặc có tiến trình không đọc được.
- RAM backend dùng tổng RSS. Các trang chia sẻ có thể xuất hiện trong RSS của nhiều worker. Cột RAM trống của máy dùng RAM khả dụng theo hệ điều hành. Dữ liệu I/O và mạng toàn máy có thể bao gồm dịch vụ khác chạy cùng máy.
- p50/p95/p99 và TTFT dùng các lượt hoàn tất. Tỷ lệ lỗi kỹ thuật có timeout, HTTP lỗi, giới hạn tần suất và stream thiếu sự kiện kết thúc. Lượt chờ người dùng, bị chặn và đã hủy được đếm riêng và ảnh hưởng tới tỷ lệ hoàn tất. Thông lượng tính trên thời gian đo gồm cả phần chờ các lượt cuối.
- TTFT đo token mà API gửi tới client. Pipeline hiện gửi tiến độ trước khi phát nội dung, vì vậy thời gian này phản ánh trải nghiệm API. Chỉ số đóng góp của model cloud nằm trong độ trễ, còn CPU/RAM là của máy được lấy mẫu.

Chạy kiểm thử riêng bằng `python -m pytest -q performance/performance_check.py`. Bộ kiểm thử dùng HTTP fixture cục bộ và kịch bản giả lập.
