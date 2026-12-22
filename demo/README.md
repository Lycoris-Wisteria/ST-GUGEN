# Travel BI (đồ án DS317)

App Streamlit gợi ý điểm đến tiếp theo cho khách du lịch và diễn giải kết quả cho nhân viên bán tour.

| Trang | Dùng để làm gì | Dữ liệu hiện tại |
|---|---|---|
| Gợi ý điểm đến | nạp dữ liệu, tiền xử lý, chạy mô hình, danh sách khách nên gọi kèm lý do | Yelp thật, khu Philadelphia. Mô hình ST-GUGEN, **phải tải trọng số riêng** (mục 1) |
| Độ tin cậy mô hình | ACC@K, MAP@K, MRR, so sánh các mô hình, chấm lại tại chỗ | ST-GUGEN đã có số, các baseline còn **để trống** |
| Sales, Travel Consultant, Sales Manager | dashboard theo vai trò | **giả lập toàn bộ** |

Mục lục: [Cài và chạy](#1-cài-và-chạy) | [Cây thư mục](#2-cây-thư-mục) | [Nối dữ liệu](#3-nối-dữ-liệu-ai-đưa-gì-bỏ-vào-đâu) | [Kịch bản demo](#4-kịch-bản-demo) | [Quy ước](#5-quy-ước)

## 1. Cài và chạy

Cần Python 3.10 tới 3.13, không cần GPU. Mở terminal ngay trong thư mục `demo`:

```bash
python -m venv .venv
.venv\Scripts\activate            # Mac, Linux: source .venv/bin/activate
python -X utf8 -m pip install -r requirements.txt
curl.exe -L -o tep_mo_hinh/st_gugen/weights.pt https://github.com/Lycoris-Wisteria/ST-GUGEN/releases/download/st-gugen-weights-v1/weights.pt
python kiem_tra.py                # xem mọi thứ đã nối đúng chưa
streamlit run app.py              # mở http://localhost:8501
```

- `-X utf8`: `requirements.txt` có chú thích tiếng Việt, thiếu cờ này thì pip trên Windows có thể báo `UnicodeDecodeError`.
- Dòng `curl.exe` tải trọng số ST-GUGEN (224 MB). Tệp này quá giới hạn 100 MB của GitHub nên không nằm trong git mà để ở
  [Release st-gugen-weights-v1](https://github.com/Lycoris-Wisteria/ST-GUGEN/releases/tag/st-gugen-weights-v1).
  Mac, Linux thì bỏ đuôi `.exe`. Tải bằng trình duyệt rồi bỏ vào `tep_mo_hinh/st_gugen/` cũng được.
- Thiếu `weights.pt` thì app vẫn mở nhưng chạy mô hình tạm CAGNN, đầu trang có dòng nhắc tải, và `kiem_tra.py` báo lỗi.

Vào thẳng một trang: thêm `?trang=goi_y`, `do_tin_cay`, `sales`, `consultant` hoặc `manager` vào sau địa chỉ.

## 2. Cây thư mục

`[SỬA]` là chỗ người nối dữ liệu cần đụng tới. Các tệp còn lại không cần mở.

```text
demo/
├── app.py                        điểm vào, thanh điều hướng
├── kiem_tra.py                   chạy sau khi nối, báo thiếu gì sai gì
├── data.py                       [SỬA] số liệu của ba trang dashboard
├── theme.py                      màu, CSS, hàm vẽ biểu đồ và bản đồ
├── requirements.txt              thư viện, đã ghim phiên bản
├── README.md
│
├── views/                        mỗi trang một tệp
│   ├── goi_y.py                  Gợi ý điểm đến
│   ├── do_tin_cay.py             Độ tin cậy mô hình
│   ├── sales.py
│   ├── consultant.py
│   └── manager.py
│
├── mo_hinh/                      phần chạy phía sau
│   ├── cong.py                   ổ cắm mô hình: lớp STGUGEN và lớp CAGNN_ (mô hình tạm)
│   ├── tien_xu_ly.py             6 bước kiểm tra và tiền xử lý
│   ├── dien_giai.py              lý do gợi ý, xếp ưu tiên khách, câu mở lời
│   ├── nhom_loai_hinh.py         gom loại hình Yelp thành 7 nhóm tiếng Việt
│   ├── chuan_bi_du_lieu_st_gugen.py  tạo lại du_lieu/ theo đúng phép chia của ST-GUGEN (bản đang dùng)
│   ├── xuat_st_gugen.py          xuất một checkpoint của models/ sang tep_mo_hinh/st_gugen/
│   ├── st_gugen/                 code ST-GUGEN chép nguyên từ models/ST-GUGEN/v2, không sửa ở đây
│   ├── chuan_bi_du_lieu.py       bản cũ, tạo du_lieu/ cho CAGNN
│   ├── huan_luyen_cagnn.py       huấn luyện lại CAGNN
│   └── cagnn/                    code CAGNN của nhóm (data, model, metrics)
│
├── tep_mo_hinh/
│   ├── metrics.csv               [SỬA] số của mọi mô hình
│   ├── st_gugen/                 weights.pt (tải riêng, mục 1), do_thi.pt, maps.json, info.json
│   └── cagnn/                    mô hình tạm: weights.pt, maps.json, info.json
│
├── du_lieu/                      sinh tự động, không sửa tay
│   ├── dia_diem.parquet          17.819 địa điểm: tên, nhóm, toạ độ, còn mở cửa
│   ├── lich_su.parquet           lịch sử ghé trước lúc bắt đầu tập kiểm thử
│   ├── di_tiep.parquet           từ điểm A có bao nhiêu khách đi tiếp tới B
│   ├── mau_kiem_thu.parquet      5.648 chuỗi kiểm thử để chấm lại
│   ├── dap_an.parquet            điểm cuối của 40 khách mẫu, đã giấu khỏi tệp mẫu
│   ├── khach_mau_40.csv          tệp nạp trên lớp
│   ├── khach_mau_co_loi.csv      tệp cố ý có lỗi để thử bước kiểm tra
│   └── goi_tour_gia_lap.json     10 gói tour giả lập từ địa điểm thật
│
└── .streamlit/config.toml        màu chủ đạo
```

## 3. Nối dữ liệu: ai đưa gì, bỏ vào đâu

| Phần | Ai đưa | Đưa cái gì | Bỏ vào đâu | Có rồi thì hiện ở |
|---|---|---|---|---|
| **A** | người chạy baseline | 7 con số cho mỗi mô hình | `tep_mo_hinh/metrics.csv` | Độ tin cậy mô hình |
| **B** | người làm ST-GUGEN | **đã nối**. Đổi checkpoint thì chạy `mo_hinh/xuat_st_gugen.py` | `tep_mo_hinh/st_gugen/` | Gợi ý điểm đến, nút Chấm lại |
| **C** | người xử lý dữ liệu | **đã làm**. Chỉ làm lại khi bộ huấn luyện đổi | chạy `mo_hinh/chuan_bi_du_lieu_st_gugen.py` | Gợi ý điểm đến |
| **D** | người làm dashboard | 3 bảng bán hàng | `data.py` | Sales, Travel Consultant, Sales Manager |

Bốn phần độc lập, làm phần nào trước cũng được. Chưa nối thì app vẫn chạy và để trống chỗ đó.
**Nối xong phần nào cũng chạy `python kiem_tra.py`**, có chữ `LỖI` thì sửa theo dòng đó.

### A. Số của các mô hình

Mở `tep_mo_hinh/metrics.csv` bằng VS Code hoặc Notepad. Đừng mở bằng Excel, máy để tiếng Việt sẽ đổi dấu chấm thành dấu phẩy.

```csv
mo_hinh,ghi_chu,ACC@5,ACC@10,ACC@20,MAP@5,MAP@10,MAP@20,MRR
ST-GUGEN,đề xuất,,,,,,,
GUGEN,TMC 2024,,,,,,,
```

- Mỗi mô hình một dòng, dòng đầu là mô hình đề xuất. Thêm bớt mô hình thì thêm bớt dòng.
- Ghi dạng tỷ lệ từ 0 tới 1, 4 chữ số lẻ, dấu chấm. Ví dụ 3,12% thì ghi `0.0312`.
- Mọi mô hình phải đo trên **cùng một tập kiểm thử** và cùng công thức:

| Độ đo | Công thức, với `hang` là thứ hạng của điểm khách đi thật |
|---|---|
| ACC@K | tỷ lệ mẫu có `hang <= K` |
| MAP@K | trung bình trên mọi mẫu của `1/hang` nếu `hang <= K`, ngược lại là 0 |
| MRR | trung bình trên mọi mẫu của `1/hang` |

> Code `metrics.py` của CAGNN mặc định `map_formula="group"`, tức chia thêm cho K. Gọi với `map_formula="standard"` để ra đúng công thức ở trên.

### B. ST-GUGEN

Đã nối. Checkpoint đang dùng là `ST-GUGEN_a0.4_gd2_seed44`, huấn luyện lại theo đúng cấu hình bản tốt nhất của nhóm
(giai đoạn 2: học trên train + val, α = 0,4, seed 44, 6 epoch, batch 256) và đo trên 5.648 mẫu của tập test:

| | MRR | ACC@5 | ACC@10 | ACC@20 |
|---|---|---|---|---|
| bản trong demo | 0,0101 | 0,0103 | 0,0198 | 0,0338 |
| bản trong báo cáo của nhóm | 0,0104 | 0,0115 | 0,0200 | 0,0347 |

Hai bản cùng dữ liệu, cùng code, chỉ lệch do GPU tính không hoàn toàn tất định. `metrics.csv` ghi số của bản trong demo để nút Chấm lại khớp.

`tep_mo_hinh/st_gugen/` có 4 tệp, đều do `mo_hinh/xuat_st_gugen.py` tạo ra:

| Tệp | Bên trong | Trong git |
|---|---|---|
| `weights.pt` | tham số mô hình (state_dict), 224 MB | không, tải ở Release (mục 1) |
| `do_thi.pt` | đồ thị toàn cục, đồ thị từng khách, tần suất ghé, chỉ gồm tensor nên app không cần `torch_geometric` | có |
| `maps.json` | mã điểm và mã khách Yelp theo số thứ tự của mô hình | có |
| `info.json` | cấu hình, seed, epoch, dấu vân tay dữ liệu, độ đo trên tập test | có |

Đổi sang checkpoint khác, ví dụ bản gốc của nhóm, thì đứng ở `demo/` và chạy bằng môi trường của `models/`
(cần `torch_geometric`, và đã chạy `prepare_data.py` để có `models/processed/`):

```bash
..\models\.venv\Scripts\python.exe mo_hinh\xuat_st_gugen.py duong_dan\ST-GUGEN_a0.4_gd2_seed44.model.pt
```

Script dừng lại nếu `models/processed/` dựng từ dữ liệu khác với dữ liệu đã huấn luyện checkpoint (so dấu vân tay `nguon`). Xuất xong thì:

1. chép khối `test` trong `info.json` sang dòng ST-GUGEN của `metrics.csv`;
2. đưa `weights.pt` mới lên một Release mới, rồi sửa link ở mục 1 và hằng `TAI_ST_GUGEN` trong `mo_hinh/cong.py`.

Có `weights.pt` là app tự chuyển sang ST-GUGEN: nhãn cam "Mô hình tạm" mất đi, phần đối chiếu với điểm khách đi thật và nút Chấm lại tự mở.

### C. Dữ liệu của trang Gợi ý

`du_lieu/` hiện dựng từ bộ Yelp-PA-Processed, đúng bộ ST-GUGEN đã học. Chỉ làm lại khi bộ huấn luyện đổi. Cần 4 đầu vào
(đường dẫn tính từ `demo/`, các tệp này không có trên GitHub, xem `data/README.md` ở thư mục gốc):

| Đầu vào | Cột bắt buộc | Đang nằm ở |
|---|---|---|
| bộ dữ liệu đã chia | thư mục có `train/`, `val/`, `test/checkins.parquet` | `../models/data/Yelp-PA-Processed` |
| cảm xúc từng lượt ghé | `user_id, business_id, date, sentiment` (0 hoặc 1) | `../data/demo/demo_data.parquet` |
| địa điểm của khu vực | `business_id, categories, longitude, latitude` | `../data/processed/final/PA/poi.parquet` |
| bộ gốc Yelp | `business_id, name, city, is_open` | `../data/processed/parquet/business.parquet` |

```bash
python mo_hinh/chuan_bi_du_lieu_st_gugen.py ../models/data/Yelp-PA-Processed ../data/demo/demo_data.parquet ../data/processed/final/PA/poi.parquet ../data/processed/parquet/business.parquet
```

Lệnh này không chia lại mà dùng nguyên train/val/test của bộ dữ liệu, nên tập kiểm thử **trùng** với tập ST-GUGEN đã đo.
Seed cố định, chạy lại ra đúng `du_lieu/` cũ. `kiem_tra.py` có kiểm chỗ khớp này.
`mo_hinh/chuan_bi_du_lieu.py` là bản cũ, tự lọc và chia lại cho CAGNN, không dùng cùng ST-GUGEN được.

Tệp người dùng tự tải lên trong app chỉ cần `user_id, business_id, date`, có thêm `sentiment` thì lý do đầy đủ hơn.

### D. Ba trang dashboard

Yelp không có thông tin bán hàng, nên cần 3 bảng này (giả lập cũng được, nhưng phải cố định seed và ghi rõ là giả lập):

| Bảng | Cột |
|---|---|
| khách hàng | `customer_id, name, sales, status, last_contact` |
| tour đã chào và đã bán | `tour_id, customer_id, sales, offered_at, booked_at, revenue_m, from_suggestion`. Chưa mua thì để trống `booked_at` |
| gói tour mẫu | `package, price_m, business_ids` |

`status` chỉ nhận 6 giá trị: Chưa tư vấn, Chờ tour riêng, Đã có tour riêng, Đã tư vấn, Đã đặt tour, Đã đi xong.
`customer_id` nên dùng luôn `user_id` của Yelp để nối được với lịch sử ghé và gợi ý của mô hình.

Mở `data.py`, thay phần sinh số trong từng hàm, **giữ nguyên tên hàm và tên cột trả về**. Không phải sửa tệp nào khác.

| Hàm | Cột trả về | Tính từ |
|---|---|---|
| `customers(days)` | `customer_id, name, sales, status, last_contact, need_contact, reason, n_visits, like_rate` | bảng khách. `n_visits` đếm lượt ghé, `like_rate` trung bình của `sentiment` |
| `vi_tri(id)` | `(lat, lon)` | toạ độ điểm khách ghé gần nhất |
| `category_profile(id)` | `category, n_visits` | lượt ghé của khách theo nhóm loại hình |
| `recommendations(id, k)` | `rank, poi_name, category, lat, lon, distance_km, reason` | top K của mô hình, có thể gọi `goi_y()` trong `mo_hinh/dien_giai.py` |
| `waiting_queue()` | `customer_id, name, sales, days_waiting, note, n_visits` | khách có `status` là Chờ tour riêng |
| `top_groups()` | `category, n_customers` | số khách có nhóm đó trong top 20 |
| `tour_packages()` | `package, price_m, n_points, n_hot_points, coverage` | bảng gói tour. `coverage = n_hot_points / n_points` |
| `sales_performance()` | `sales, n_customers, n_advised, n_sold, close_rate, revenue_m` | gộp theo Sales. `close_rate = n_sold / n_advised` |
| `monthly_trend()` | `month, close_rate, revenue_m, n_sold` | gộp theo tháng, 6 tháng gần nhất |
| `sales_monthly(sales)` | `month, n_sold, close_rate` | như trên, của một Sales |
| `suggestion_effect()` | `group, n_offers, n_booked, close_rate` | tour có và không có điểm gợi ý |

## 4. Kịch bản demo

Cả lượt dưới 3 phút. Bốn phần cô bắt buộc nằm ở bước 2 tới 5.

**Trước giờ lên lớp**

- [ ] `python kiem_tra.py` không còn chữ `LỖI`
- [ ] mở app, bấm thử mỗi trang một lần. Lần đầu mất thêm vài giây để nạp mô hình
- [ ] phóng trình duyệt toàn màn hình, thu phóng 100% hoặc 110%
- [ ] có sẵn video quay màn hình cả lượt demo để dự phòng

**Trình diễn**

| Lúc | Thao tác | Nói gì | Trên màn hình phải thấy |
|---|---|---|---|
| 0:00 | 1. Đứng ở trang **Gợi ý điểm đến** | "Mỗi ngày Sales chỉ gọi được vài khách. App này trả lời hai câu: gọi ai trước, và mời họ đi đâu." | trang chưa chạy, khung kết quả còn trống |
| 0:15 | 2. Tệp mẫu, chọn **Tệp có lỗi** | "Dữ liệu thật ít khi sạch. App kiểm tra đúng các bước đã làm lúc huấn luyện và báo rõ đã bỏ gì." | bỏ 1 dòng thiếu, 3 dòng trùng, 4 mã lạ, 1 khách mới, còn 8 khách chạy được |
| 0:40 | 3. Chọn lại **40 khách kiểm thử**, bấm **Chạy mô hình** | "Đây là 40 khách lấy ngẫu nhiên từ tập kiểm thử, điểm cuối đã được giấu. Mô hình đang chạy thật, không phải kết quả lưu sẵn." | chữ Đã chạy xong 40 khách kèm số giây |
| 1:00 | 4. Bấm một khách trong nhóm **Gọi hôm nay** | "Khách này được xếp đầu vì có nhiều điểm gợi ý nằm sẵn trong một gói tour. Bên phải là 10 điểm, lý do của từng điểm, và câu để Sales mở lời." | danh sách điểm, bản đồ, khung Gợi ý mở lời |
| 1:30 | Chọn **Nhập tay**, để người xem chọn 2 điểm, bấm chạy | "Đổi nơi vừa ghé thì gợi ý đổi theo." | danh sách mới khác danh sách cũ |
| 1:55 | 5. Trang **Độ tin cậy mô hình**, bấm **Chấm lại** với Tất cả | "Số trong bảng đo trên tập kiểm thử. Em cho chấm lại ngay tại đây để kiểm chứng." | nhãn Khớp hoàn toàn |
| 2:25 | 6. Trang **Sales**, bấm một khách trong bảng | "Kết quả này đi vào công việc hằng ngày của từng vai trò. Số bán hàng ở đây là giả lập." | bản đồ đổi theo khách |
| 2:45 | Kết | "Tóm lại, mô hình chọn điểm đến, app biến nó thành việc cần làm hôm nay." | |

**Có sự cố thì**

| Chuyện xảy ra | Làm gì |
|---|---|
| Mất mạng | cứ chạy tiếp. Mô hình không cần mạng, bản đồ chỉ mất hình đường phố, các điểm vẫn còn |
| Số khách đi đúng trong 40 khách thấp | nói thẳng: 40 khách là mẫu nhỏ, số đáng tin nằm ở trang Độ tin cậy, đo trên toàn bộ tập kiểm thử |
| Chấm lại báo Lệch | thường do `metrics.csv` và mô hình không cùng một lần huấn luyện. Chạy `kiem_tra.py` trước giờ lên lớp để tránh |
| App treo | bấm F5. Vẫn không được thì chuyển sang video |

> Thiếu `weights.pt` thì app chạy mô hình tạm và bước 5 bị khoá. Đừng đem kết quả của mô hình tạm đi báo cáo.

## 5. Quy ước

- Seed: huấn luyện ST-GUGEN 44, tạo dữ liệu mẫu 2026. 40 khách mẫu lấy ngẫu nhiên, không chọn theo kết quả.
- Lịch sử dùng để viết lý do chỉ lấy tới trước lúc bắt đầu tập kiểm thử, nên không lộ đáp án.
- Lý do gợi ý đếm từ dữ liệu, không phải mô hình tự giải thích.
- Mã khách của Yelp không hiện lên màn hình, app chỉ hiện dạng "Khách 0190".
- Khách được xếp theo số điểm gợi ý khớp gói tour, ngang nhau thì xét độ chắc của mô hình.
- Nền bản đồ là OpenStreetMap do trình duyệt tự tải, không cần khoá API.
