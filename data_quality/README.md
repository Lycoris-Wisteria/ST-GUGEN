# Đánh giá chất lượng dữ liệu Yelp

Đo chất lượng dữ liệu Yelp gốc cho mô hình gợi ý POI kế tiếp ST-GUGEN (đồ án DS317) theo 6 khía cạnh của Báo cáo đo lường CLDL: Đầy đủ, Duy nhất, Nhất quán, Kịp thời, Hợp lệ, Chính xác. Kết quả cho biết lỗi nằm ở bảng nào, nặng đến đâu, có ảnh hưởng tới dữ liệu mô hình dùng không, và có dùng được dữ liệu để huấn luyện hay không. Hiện chỉ đo bộ dữ liệu thô, chưa đo bộ đã xử lý.

## Tính năng

- Kiểm từng ô theo 61 quy tắc của Báo cáo CLDL, mỗi ô trả True / False / N/A; điểm và xếp hạng Tốt / Chú ý / Tệ theo Bảng A.1.
- Chỉ ra lỗi nào chạm tới đầu vào của ST-GUGEN và bao nhiêu % bản ghi check-in bị dính (độ phơi nhiễm).
- Lưu lịch sử mỗi lần đo, tự so với lần trước, cảnh báo khi dữ liệu tệ đi hoặc đổi cấu trúc.
- Cổng chất lượng: báo có nên dùng dữ liệu này để huấn luyện lại mô hình không.
- Kiểm tra code bằng dữ liệu giả lập có lỗi biết trước.

## Cấu trúc thư mục

```
DS317-Project/
├── DanhGia_CLDL.ipynb     <- File chính: giải thích + code ngắn, kết quả hiện ngay bên dưới
├── dq/                    <- code 
│   ├── quy_tac.yaml       <- danh mục quy tắc, ngưỡng, ánh xạ cột -> đầu vào mô hình (thêm/sửa quy tắc ở đây)
│   ├── kiem_tra.py        <- các loại kiểm tra: True / False / N/A
│   ├── do_luong.py        <- đọc dữ liệu, chạy quy tắc, tính điểm, độ phơi nhiễm, bảng và biểu đồ
│   ├── giam_sat.py        <- lịch sử đo, so với lần trước, cổng chất lượng
│   └── kiem_gia_lap.py    <- dữ liệu giả lập có lỗi biết trước để chứng minh code đếm đúng
├── lich_su_cldl.csv       <- sinh ra khi chạy: mỗi lần đo ghi thêm, dùng để so các lần đo
├── PHUONG_PHAP.md         <- phương pháp: quy trình, độ đo, ảnh hưởng mô hình, đo định kỳ, cách đọc biểu đồ
├── README.md
└── requirements.txt
```

## Cài đặt

Python 3.10 trở lên.

```bash
pip install -r requirements.txt
```

Dữ liệu (`business`, `checkin_events`, `review`, `tip`, `user` dạng `.parquet`) nằm ngoài repo.

## Chạy

Mở `DanhGia_CLDL.ipynb`, kiểm tra ô **0. Tham số** (`DATA_DIR`, `SNAPSHOT`), rồi **Kernel → Restart & Run All**. Luôn chạy từ đầu, không chạy lẻ ô giữa chừng.

### Đo lại theo chu kỳ

Khi có snapshot mới, chạy notebook không cần mở bằng biến môi trường (PowerShell); kết quả lưu thành một notebook riêng cho lần đo đó:

```powershell
$env:CLDL_DATA_DIR = "D:\UIT code\ds317\archive_2022-07"       # thư mục snapshot mới
$env:CLDL_SNAPSHOT = "2022-07-19"                              # ngày xuất snapshot mới
$env:CLDL_STRICT = "1"                                         # cổng KHÔNG ĐẠT thì lệnh trả lỗi
jupyter nbconvert --to notebook --execute DanhGia_CLDL.ipynb --output BaoCao_CLDL_2022-07-19.ipynb --ExecutePreprocessor.timeout=-1
```

Lệnh trả mã khác 0 khi cổng chất lượng KHÔNG ĐẠT (lịch sử vẫn được ghi trước bước cổng); lịch chạy (Task Scheduler, cron...) dựa vào mã này để quyết định có huấn luyện lại mô hình không.

## Kết quả

| Mục notebook | Nội dung |
| --- | --- |
| 2 | Danh mục quy tắc; khi nào một ô là True / False / N/A |
| 3 | Từng bảng: bảng quy tắc, biểu đồ điểm 6 khía cạnh, biểu đồ số ô vi phạm |
| 4 | Bảng nhiệt điểm bảng × khía cạnh và điểm cả bộ dữ liệu |
| 5 | Ảnh hưởng tới mô hình: độ phơi nhiễm theo đầu vào và theo quy tắc |
| 6, 7 | So với lần đo trước, biểu đồ xu hướng, lưu lịch sử |
| 8 | Cổng chất lượng |
| 9 | Quy tắc cần xử lý kèm hướng xử lý, ô lỗi mẫu |
| 10 | Kiểm tra bằng dữ liệu giả lập có lỗi |

Cách đọc từng biểu đồ và định nghĩa các độ đo: xem `PHUONG_PHAP.md`.

## Tùy chỉnh

Mọi tham số nằm trong `dq/quy_tac.yaml`, không cần sửa code:

- `tables:` thêm, bớt quy tắc; `thresholds:` ngưỡng Tốt / Tệ (Bảng A.1).
- `model:` bảng chứa bản ghi check-in của mô hình (mặc định `review`) và cột nào ứng với đầu vào nào.
- `monitoring:` ngưỡng cảnh báo khi so với lần đo trước.

Đường dẫn Windows trong YAML dùng `/` hoặc nháy đơn.

## Giới hạn

- Khía cạnh Chính xác không đo vì không có nguồn tham chiếu độc lập; S6–S8 chỉ đối chiếu chéo giữa các bảng.
- Độ phơi nhiễm cho biết bao nhiêu bản ghi bị ảnh hưởng, chưa cho biết ACC@K, MRR giảm bao nhiêu; con số đó cần thí nghiệm cố ý đưa lỗi vào bộ đã xử lý rồi đo lại mô hình.
- Tham số do nhóm/công cụ đặt, cần xác nhận: `T_start` = 2005-02-16; cận dưới 2004-07-01 của T2; S5b (`min_total`, `share_min`); khung 24 tháng của T4; mục `monitoring:`.
- Điểm làm tròn 6 chữ số: với quy tắc ★ đọc cột số ô vi phạm.

## Tài liệu

- Nhóm 11 - DS317: [Báo cáo đo lường CLDL](https://drive.google.com/file/d/17KML3ZHCrJvv1qT7ef96spEZov9sV2pS/view?usp=drive_link) (Phần A, Phụ lục F).
- Nguyen, T., Nguyen, H.-T., & Nguyen-Hoang, T.-A. (2027). TEMPO-DQ framework. *Information Processing & Management, 64*, 105175. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0306457326005650)
- Nguyễn Thị Anh Thư. Notebook *DS317_C4 – Đo lường và giám sát chất lượng dữ liệu*. [Colab](https://colab.research.google.com/drive/1s4iwqlD7ojVKbU7Bij-iKLTJ8vWEpua9)
