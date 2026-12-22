# data/

Thư mục dữ liệu của dự án. **Trên GitHub chỉ có README này và 3 file code** (`yelp-raw/processing.ipynb`, `Foursquare-NYC/processing.ipynb`, `Foursquare-NYC/ultis.py`). Dữ liệu không được đưa lên vì:

- [điều khoản của Yelp](https://business.yelp.com/data/resources/open-dataset/) không cho chia sẻ lại bộ dữ liệu;
- cả thư mục khoảng 25 GB, nhiều file vượt giới hạn 100 MB một file của GitHub (`review.json` 5 GB, `cache/before_filter/checkins.parquet` 2,7 GB).

Để có lại dữ liệu: tải dữ liệu gốc (bảng ở mục 3 của [README chính](../README.md#3-dữ-liệu)) rồi chạy các bước ở [mục 4](../README.md#4-hướng-dẫn-chạy). Bước nào tạo ra thư mục nào được ghi ngay trong cây bên dưới.

## 1. Cây thư mục

```text
data/
├── README.md
│
├── raw/                                  dữ liệu gốc Yelp, tự tải về
│   └── yelp_academic_dataset_{business,checkin,review,tip,user}.json
│
├── processed/                            pipeline chính (data preprocessing/v2)
│   ├── parquet/                          bước 1: 5 bảng Yelp dạng Parquet
│   ├── cleaned/                          business, review, tip, user làm sạch theo bản v1 (data preprocessing/v1). Chỉ để tham khảo
│   ├── cache/
│   │   ├── before_filter/                bước 2: poi, checkins của toàn bộ Yelp trước khi lọc bang
│   │   ├── closed_business.csv           bước 2: POI đã đóng cửa nằm trong tập cuối
│   │   ├── dup_history_business.csv      bước 2: các business trùng đã được gộp
│   │   ├── ne_50m_admin_1_states_provinces.geojson   ranh giới bang, chỉ để vẽ bản đồ
│   │   └── sentiment/                    bước 4: xác suất của SiEBERT và DistilBERT, lưu lại để chạy lại không phải tính
│   ├── final/                            bước 2: poi, checkins, sequences của toàn bộ Yelp
│   │   ├── PA/                           bước 3: bang Pennsylvania, nguồn của Yelp-PA-Processed
│   │   └── LA/                           bước 3: bang Louisiana
│   ├── labeling/                         bước 4: annotator_1.csv … annotator_4.csv, nhãn tay của 4 người
│   └── final-sentiment/                  bước 4: checkins.parquet của toàn bộ Yelp, có cột sentiment
│
├── all/                                  train/, val/, test/ của toàn bộ Yelp (xem chú thích dưới cây)
│
├── yelp-raw/                             nhánh tiền xử lý cơ bản, nguồn của Yelp-PA
│   ├── processing.ipynb
│   ├── raw/                              5 bảng Parquet (giống processed/parquet/), đầu vào của notebook
│   ├── checkin_dedup.parquet             check-in đã bỏ bản ghi trùng, bảng trung gian
│   ├── data/                             train/, val/, test/ của toàn bộ Yelp
│   └── data_PA/                          train/, val/, test/ của bang PA → Yelp-PA
│
└── Foursquare-NYC/                       nguồn của Foursqure-NYC
    ├── processing.ipynb, ultis.py
    ├── dataset_TSMC2014_NYC.csv          dữ liệu gốc, tự tải về
    └── data/                             poi, checkins, sequences và train/, val/, test/
```

**Về `all/`:** đây là kết quả của `data preprocessing/v2/split_data.py` khi script còn đọc `processed/final/` (toàn bộ Yelp). Bản hiện tại của script đọc `processed/final/PA/` và ghi ra `data/train/`, `data/val/`, `data/test/`; ba thư mục này chính là Yelp-PA-Processed.

## 2. Bộ nào dùng cho model

Chép vào `models/data/` theo đúng tên ở cột đầu (xem [Bước 6](../README.md#bước-6-chạy-model) của README chính):

| Tên trong `models/data/` | Chép từ | Số check-in |
|---|---|---|
| `Yelp-PA` | `yelp-raw/data_PA/` | 173.272 |
| `Yelp-PA-Processed` | `train/`, `val/`, `test/` (tạo bằng `split_data.py` từ `processed/final/PA/`) | 171.735 |
| `Foursqure-NYC` | `Foursquare-NYC/data/` | 81.653 |
| `sentiment.parquet` | `processed/final-sentiment/checkins.parquet` | 704.989 |

Nhãn cảm xúc được gán cho toàn bộ Yelp, rồi ghép vào từng bộ theo `user_id`, `business_id`, `date`. Foursquare không có nhãn cảm xúc.

## 3. Cột của các file chính

Một **chuỗi** (sequence) là các check-in của một user trong cùng 24 giờ. `seq_idx` là thứ tự của chuỗi trong các chuỗi của user đó, `pos` là vị trí của check-in trong chuỗi. Cặp `(sequence_id, pos)` xác định duy nhất một check-in.

| File | Cột |
|---|---|
| `{train,val,test}/checkins.parquet` của Yelp | `user_id`, `sequence_id`, `seq_idx`, `pos`, `business_id`, `categories`, `longitude`, `latitude`, `date`, `text` |
| `Foursquare-NYC/data/{train,val,test}/checkins.parquet` | `sequence_id`, `user_id`, `seq_idx`, `pos`, `business_id`, `date`, `text`, `split`. Tọa độ và category nằm ở `Foursquare-NYC/data/poi.parquet` |
| `processed/final-sentiment/checkins.parquet` | `sequence_id`, `user_id`, `seq_idx`, `pos`, `business_id`, `date`, `sentiment` (1 tích cực, 0 không) |

Ý nghĩa các cột của dữ liệu Yelp gốc: [yelp_data_dictionary.md](../yelp_data_dictionary.md).
