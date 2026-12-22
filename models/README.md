# ST-GUGEN: gợi ý địa điểm tiếp theo có dùng cảm xúc và khoảng cách – thời gian

Đồ án môn DS317. ST-GUGEN mở rộng [GUGEN](https://github.com/CQRhinoZ/GUGEN) theo hai hướng: tần suất ghé thăm chỉ đếm check-in có cảm xúc tích cực, và đồ thị khoảng cách được thay bằng đồ thị khoảng cách – thời gian với trọng số α.

- **RQ1**: dùng cảm xúc có giúp gợi ý tốt hơn không (GUGEN+S so với GUGEN)?
- **RQ2**: α nào tốt nhất trong 11 giá trị 0; 0,1; …; 1?

## Kết quả

MRR trên tập test, trung bình ± độ lệch chuẩn của 3 seed 42, 43, 44. ST-GUGEN dùng α\* chọn trên val: 0,9 / 0,1 / 0,4. Bảng đủ 7 độ đo (ACC@K, MAP@K với K = 5, 10, 20, và MRR): [results/TONG_HOP.md](results/TONG_HOP.md).

| Model | Foursqure-NYC | Yelp-PA | Yelp-PA-Processed |
|---|---|---|---|
| GUGEN | 0.4040 ± 0.0020 | 0.0093 ± 0.0007 | 0.0105 ± 0.0004 |
| ST-GUGEN | 0.4014 ± 0.0039 | 0.0092 ± 0.0007 | 0.0104 ± 0.0003 |
| AGRAN | 0.3358 ± 0.0016 | 0.0153 ± 0.0003 | 0.0151 ± 0.0004 |
| GETNext | 0.3681 ± 0.0043 | 0.0115 ± 0.0017 | 0.0110 ± 0.0007 |
| HGARN | 0.3604 ± 0.0020 | 0.0093 ± 0.0002 | 0.0097 ± 0.0009 |
| SNPM | 0.3858 ± 0.0073 | 0.0146 ± 0.0003 | 0.0132 ± 0.0005 |
| RNN | 0.3925 ± 0.0004 | 0.0102 ± 0.0005 | 0.0102 ± 0.0006 |
| LSTM | 0.3847 ± 0.0049 | 0.0109 ± 0.0011 | 0.0106 ± 0.0001 |
| GRU | 0.3947 ± 0.0067 | 0.0104 ± 0.0006 | 0.0105 ± 0.0005 |
| GUGEN+S | – | 0.0092 ± 0.0006 | 0.0103 ± 0.0002 |

Theo khoảng tin cậy 95% của MRR:

- **RQ1**: chưa thấy lợi ích của cảm xúc trên cả hai bộ Yelp.
- **RQ2**: chưa kết luận được α nào tốt hơn. Chênh lệch MRR val giữa các α không khác mức ngẫu nhiên trên cả 3 bộ (kiểm định hoán vị, p = 0,43 / 0,30 / 0,28; xem [results/results_analysis.ipynb](results/results_analysis.ipynb)).
- **ST-GUGEN so với GUGEN**: chưa phân biệt được trên cả 3 bộ.
- **ST-GUGEN so với các model khác**: trên Foursqure-NYC cao hơn AGRAN, GETNext, HGARN, SNPM, RNN, LSTM và chưa phân biệt được với GRU. Trên hai bộ Yelp thấp hơn AGRAN và SNPM, chưa phân biệt được với các model còn lại.

GUGEN, GUGEN+S và ST-GUGEN chạy với **batch 256 thay vì 32** như kịch bản, để kịp thời gian. Foursqure-NYC không có nhãn cảm xúc nên không có GUGEN+S.

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| `prepare_data.py` | Bước 1: dựng đầu vào từ `data/` vào `processed/` |
| `run_experiments.py` | Bước 2: chạy mọi model, lập bảng kết quả |
| `CAU-HINH.md` | Cấu hình của mọi model, chỗ khác với code gốc, giới hạn |
| `Experiments/` | Giao thức train và đánh giá chung, phần nối từng model vào giao thức |
| `Graph/` | Tạo đồ thị cho GUGEN và ST-GUGEN |
| `ST-GUGEN/v2/` | Model đề xuất, bản dùng cho kết quả ở trên |
| `ST-GUGEN/v1 (theo model mới)/` | Bản đầu, chỉ có phần cảm xúc; không dùng cho kết quả ở trên |
| `Basics models/` | RNN, LSTM, GRU |
| `GUGEN-main/`, `AGRAN-master/`, `GETNext-master/`, `HGARN-master/`, `SNPM-main/` | Code của các tác giả |
| `results/` | Bảng tổng hợp, `runs.csv` (264 lần chạy), nhật ký, cấu hình thật của từng lần chạy trong `<bộ>/runs/*.json` |

## Cài đặt

Python 3.11, GPU NVIDIA (kết quả chạy với PyTorch 2.14.1, CUDA 12.6).

```
pip install -r requirements.txt
```

## Dữ liệu

Repo **không kèm dữ liệu**: [điều khoản của Yelp](https://business.yelp.com/data/resources/open-dataset/) không cho chia sẻ lại. Model đã train cũng không kèm vì quá lớn.

- Yelp: tải từ [Yelp Open Dataset](https://business.yelp.com/data/resources/open-dataset/).
- Foursquare NYC: tải từ [trang của Dingqi Yang](https://sites.google.com/site/yangdingqi/home/foursquare-dataset).

Sau khi tiền xử lý, đặt vào `data/` như sau (ý nghĩa các cột: [Graph/README.md](Graph/README.md)). Code tiền xử lý từ dữ liệu gốc và gán nhãn cảm xúc không nằm trong repo này.

```
data/
  sentiment.parquet            nhãn cảm xúc 0/1 của Yelp: user_id, business_id, date, sentiment
  Yelp-PA/
    poi.parquet
    train/checkins.parquet
    val/checkins.parquet
    test/checkins.parquet
  Yelp-PA-Processed/           như trên
  Foursqure-NYC/               như trên
```

Thiếu `data/sentiment.parquet` thì không chạy được GUGEN+S, và ST-GUGEN không có phần cảm xúc.

## Chạy

```
python prepare_data.py
```

Repo có sẵn `results/`, nên hãy đổi tên thư mục này trước khi chạy lại từ đầu. Lệnh bị ngắt thì gõ lại đúng lệnh đó để chạy tiếp.

```
python run_experiments.py --set GUGEN.batch_size=256 GUGEN+S.batch_size=256 ST-GUGEN.batch_size=256
```
```
python run_experiments.py --model basics
```

GPU 24 GB thì thêm `--parallel 3`. Xem trước thời gian chạy bằng `--estimate`.

Kiểm thử trên dữ liệu giả, không cần `data/` (file thứ hai cần GPU):

```
python "ST-GUGEN/v2/test_v2.py"
```
```
python Experiments/test_experiments.py
```

## Nguồn của các model so sánh

| Model | Bài báo | Code gốc |
|---|---|---|
| GUGEN | IEEE TMC 2024, [DOI](https://doi.org/10.1109/TMC.2024.3455107) | [CQRhinoZ/GUGEN](https://github.com/CQRhinoZ/GUGEN) |
| AGRAN | Adaptive Graph Representation Learning for Next POI Recommendation, SIGIR 2023 | [wangzb11/AGRAN](https://github.com/wangzb11/AGRAN) |
| GETNext | GETNext: Trajectory Flow Map Enhanced Transformer for Next POI Recommendation | [songyangco/GETNext](https://github.com/songyangco/GETNext) |
| HGARN | Activity-aware human mobility prediction with hierarchical graph attention recurrent network, IEEE TITS 2024 | [YihongT/HGARN](https://github.com/YihongT/HGARN) |
| SNPM | Next POI Recommendation with Dynamic Graph and Explicit Dependency, AAAI 2023 | Tác giả Shirley-YFY, giấy phép MIT trong `SNPM-main/LICENSE` |

Bản quyền code trong năm thư mục này thuộc về các tác giả. Các chỗ đã sửa được ghi trong [CAU-HINH.md](CAU-HINH.md) và [Graph/README.md](Graph/README.md).
