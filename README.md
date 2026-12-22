# ST-GUGEN: gợi ý địa điểm du lịch cá nhân hoá (DS317)

**ST-GUGEN** (Spatio-Temporal Global User Graph Enhanced Network) gợi ý điểm đến (POI) tiếp theo cho từng khách du lịch. Mô hình mở rộng [GUGEN](https://github.com/CQRhinoZ/GUGEN) theo hai hướng: tần suất ghé thăm chỉ đếm check-in có cảm xúc tích cực, và đồ thị khoảng cách được thay bằng đồ thị khoảng cách – thời gian.

- Phạm vi: gợi ý cá nhân hoá
- Lĩnh vực: du lịch
- Dữ liệu: [Yelp Open Dataset](https://business.yelp.com/data/resources/open-dataset/) (bang Pennsylvania) và [Foursquare NYC](https://sites.google.com/site/yangdingqi/home/foursquare-dataset)

Mục lục: [Tổ chức thư mục](#1-tổ-chức-thư-mục) | [Cài đặt](#2-cài-đặt) | [Dữ liệu](#3-dữ-liệu) | [Hướng dẫn chạy](#4-hướng-dẫn-chạy) | [Kết quả](#5-kết-quả)

**Danh sách thành viên nhóm thực hiện**
| STT | Họ và Tên | MSSV | 
|---|---|---|
| 1 | Phan Thị Thùy Trang	| 24521820 |
| 2 | Võ Kiều Oanh | 24521286 |
| 3 | Nguyễn Phi Nhung | 24521282 |
| 4 | Đào Nguyễn Minh Thư | 24521723 |
| 5 | Nguyễn Thanh Tuyền	| 24521960 |


## 1. Tổ chức thư mục

Thứ tự các thư mục bên dưới cũng là thứ tự chạy, từ dữ liệu gốc tới app demo.

```text
.
├── README.md
├── requirements.txt                thư viện cho phần dữ liệu, EDA, gán nhãn
├── yelp_data_dictionary.md         từ điển dữ liệu Yelp: ý nghĩa từng bảng, từng cột
│
├── data/                           KHÔNG có trên GitHub, trừ README và 3 file code dưới đây (xem mục 3)
│   ├── README.md                   mô tả từng thư mục, file và bước nào tạo ra
│   ├── Foursquare-NYC/
│   │   ├── processing.ipynb        tiền xử lý Foursquare NYC, chia train/val/test
│   │   └── ultis.py
│   └── yelp-raw/
│       └── processing.ipynb        tiền xử lý cơ bản Yelp, lọc bang PA, chia train/val/test
│
├── EDA/                            phân tích khám phá từng bảng Yelp gốc
│   ├── EDA_business.ipynb
│   ├── EDA_checkin.ipynb
│   ├── EDA_poi.ipynb
│   ├── EDA_review.ipynb
│   ├── EDA_tip.ipynb, EDA_tip_v2.ipynb
│   └── EDA_user.ipynb
│
├── data preprocessing/
│   ├── yelp_json_to_parquet.py     bước 1: JSON gốc của Yelp → Parquet
│   ├── v1/                         bản làm sạch đầu tiên, theo từng bảng. Chỉ để tham khảo
│   └── v2/                         bản đang dùng
│       ├── processing_Yelp.ipynb   bước 2: làm sạch, dựng POI, check-in, chuỗi
│       ├── region_filter.ipynb     bước 3: lọc theo bang (PA, LA)
│       ├── split_data.py           bước 5: chia train/val/test
│       ├── ultis.py                hàm dùng chung cho các notebook v2
│       └── category.txt            cây category 2 cấp để gom nhóm loại hình
│
├── data enrichment/                bước 4: gán nhãn cảm xúc cho từng check-in
│   ├── manual_annotation.ipynb     lấy 820 mẫu cho 4 người gán tay, đo độ đồng thuận
│   ├── sentiment_labeling.ipynb    gán nhãn tự động bằng SiEBERT, kiểm tra trên tập gán tay
│   ├── sentiment_labeling.run.ipynb  bản đã chạy, có sẵn output
│   └── analysis.ipynb              EDA dữ liệu sau khi gán nhãn
│
├── models/                         bước 6: ST-GUGEN và các model so sánh, xem models/README.md
│   ├── prepare_data.py, run_experiments.py
│   ├── ST-GUGEN/, Graph/, Experiments/, Basics models/
│   ├── GUGEN-main/, AGRAN-master/, GETNext-master/, HGARN-master/, SNPM-main/   code của các tác giả
│   └── results/                    kết quả 264 lần chạy, bảng tổng hợp
│
└── demo/                           bước 7: app Streamlit cho nhân viên bán tour, xem demo/README.md
```

Phần nằm ở nhánh khác của repo:

| Nhánh | Nội dung |
|---|---|
| `model` | code CAGNN và BIST-POI (`model/`) |
| `dq-evaluation` | đánh giá chất lượng dữ liệu (`data_quality/`) |
| `Thuyết-minh-đề-tài` | thuyết minh đề tài |

## 2. Cài đặt

Mỗi phần có môi trường riêng, vì phiên bản thư viện khác nhau:

| Phần | Python | Cài |
|---|---|---|
| Dữ liệu, EDA, gán nhãn | 3.11 trở lên (nhóm chạy 3.14) | `pip install -r requirements.txt` |
| `models/` | 3.11, GPU NVIDIA | `pip install -r models/requirements.txt` |
| `demo/` | 3.10 tới 3.13, không cần GPU | `python -X utf8 -m pip install -r demo/requirements.txt` |

Cài cho phần dữ liệu, chạy ở thư mục gốc của repo:

```bash
python -m venv .venv
.venv\Scripts\activate                 # Mac, Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install torch transformers tqdm    # chỉ cần cho data enrichment/sentiment_labeling.ipynb
```

## 3. Dữ liệu

Repo **không kèm dữ liệu**. [Điều khoản của Yelp](https://business.yelp.com/data/resources/open-dataset/) không cho chia sẻ lại, và cả thư mục `data/` nặng khoảng 25 GB. Tự tải về rồi đặt như sau:

| Bộ | Tải ở đâu | Đặt vào |
|---|---|---|
| Yelp | [Yelp Open Dataset](https://business.yelp.com/data/resources/open-dataset/) | 5 file `yelp_academic_dataset_*.json` vào `data/raw/` |
| Foursquare NYC | [trang của Dingqi Yang](https://sites.google.com/site/yangdingqi/home/foursquare-dataset) | `dataset_TSMC2014_NYC.csv` vào `data/Foursquare-NYC/` |

Chạy xong các bước ở mục 4, `data/` có dạng như dưới. Bản đầy đủ, có cột của từng file và số check-in của từng bộ: [data/README.md](data/README.md).

```text
data/
├── raw/                          5 file JSON gốc của Yelp
├── processed/
│   ├── parquet/                  bước 1: business, checkin_events, review, tip, user
│   ├── cache/                    bước 2: before_filter/ (trước khi lọc bang), các bảng phụ
│   ├── final/                    bước 2: poi, checkins, sequences của toàn bộ Yelp
│   │   ├── PA/                   bước 3: chỉ bang Pennsylvania
│   │   └── LA/                   bước 3: chỉ bang Louisiana
│   ├── labeling/                 bước 4: annotator_1.csv … annotator_4.csv (nhãn tay)
│   └── final-sentiment/          bước 4: checkins.parquet có cột sentiment (0/1)
├── train/, val/, test/           bước 5: checkins.parquet của bang PA
├── yelp-raw/                     bản tiền xử lý cơ bản, ra data_PA/{train,val,test}/
└── Foursquare-NYC/               ra Foursquare-NYC/data/{train,val,test}/
```

## 4. Hướng dẫn chạy

> **Sửa đường dẫn trước khi chạy.** Nhiều notebook đang ghi cứng `E:\DS317 - Dữ liệu`. Clone repo vào chỗ khác thì sửa ở ô code đầu tiên của các file sau:
>
> | File | Biến cần sửa |
> |---|---|
> | `data preprocessing/v2/processing_Yelp.ipynb` | `business_path`, `review_path`, `tip_path`, `user_path`, `BEFORE_FILTER_DIR`, `EXPORT_DIR` và các đường dẫn ghi file `.csv` vào `cache/` |
> | `data preprocessing/v2/region_filter.ipynb` | `ROOT` |
> | `data enrichment/manual_annotation.ipynb` | `CHECKINS_PATH`, `LABEL_DIR` |
> | `data enrichment/sentiment_labeling.ipynb` | `ROOT = Path.cwd().resolve().parents[1]`: đúng khi chạy từ `data preprocessing/v2`. Mở notebook ngay trong `data enrichment/` thì đổi thành `Path.cwd().resolve().parent` |
> | `data/yelp-raw/processing.ipynb` | `business_path`, `review_path`, `tip_path`, `user_path`, `DATA_OUT_PA` |
> | `EDA/*.ipynb`, `data preprocessing/v1/*.ipynb` | `file_path` |

### Bước 1. Chuyển JSON sang Parquet

```bash
python "data preprocessing/yelp_json_to_parquet.py" --input-dir data/raw --output-dir data/processed/parquet
```

Ra 5 file trong `data/processed/parquet/`. Script đọc theo từng phần nên `review.json` (5 GB) vẫn chạy được trên máy RAM ít. Cột `user.name` bị bỏ vì là dữ liệu cá nhân, thêm `--keep-user-name` nếu cần giữ. Chỉ chuyển vài bảng thì thêm `--tables business review`.

Sau bước này có thể mở các notebook trong `EDA/` để xem phân tích từng bảng. Bước này không bắt buộc.

### Bước 2. Làm sạch, dựng POI, check-in và chuỗi

Mở `data preprocessing/v2/processing_Yelp.ipynb` **từ thư mục `data preprocessing/v2`** (notebook import `ultis.py` và đọc `category.txt` theo đường dẫn tương đối), rồi chạy hết (Run All).

Notebook loại bản ghi trùng, gom category theo `category.txt`, tạo check-in từ review và tip, cắt thành chuỗi 24 giờ. Sau đó bỏ POI dưới 10 check-in, user dưới 10 check-in, chuỗi dưới 3 POI và user dưới 4 chuỗi. Kết quả ghi vào `data/processed/final/` và `data/processed/cache/before_filter/`.

### Bước 3. Lọc theo bang

Chạy `data preprocessing/v2/region_filter.ipynb`. Notebook lọc dữ liệu ở `cache/before_filter/` theo `STATES = ["PA", "LA"]`, áp lại các ngưỡng của bước 2 rồi ghi vào `data/processed/final/PA/` và `final/LA/`.

### Bước 4. Gán nhãn cảm xúc

1. `data enrichment/manual_annotation.ipynb`: chạy mục A tới C để lấy 820 mẫu và chia thành 4 file `data/processed/labeling/annotator_{1..4}.csv`, trong đó 100 mẫu chung cho cả 4 người để đo độ đồng thuận. Mỗi người điền cột `sentiment` (1 tích cực, 0 không), xong thì chạy mục D và E.
2. `data enrichment/sentiment_labeling.ipynb`: gán nhãn mọi check-in bằng SiEBERT (`siebert/sentiment-roberta-large-english`), so với nhãn tay, đối chiếu thêm DistilBERT. Có GPU sẽ nhanh hơn nhiều, không có thì tự chạy trên CPU. Ra `data/processed/final-sentiment/checkins.parquet`, giống `final/checkins.parquet` nhưng cột `text` được thay bằng `sentiment`.
3. `data enrichment/analysis.ipynb`: phân tích phân phối nhãn theo user, POI, category, thời gian. Bước này không bắt buộc.

### Bước 5. Chia train/val/test

```bash
python "data preprocessing/v2/split_data.py"
```

Đọc `data/processed/final/PA/`, ghi `data/{train,val,test}/checkins.parquet`. Chia 80/10/10 theo thời gian của từng user, đơn vị chia là cả chuỗi. Không có ngẫu nhiên, chạy lại luôn ra cùng một phép chia. Nếu có check-in val/test nằm trước check-in train của cùng user thì script dừng và không ghi file.

**Hai bộ còn lại** được dựng riêng, cùng ngưỡng lọc và cùng cách chia:

- **Foursquare NYC**: mở `data/Foursquare-NYC/processing.ipynb` từ chính thư mục đó, ra `data/Foursquare-NYC/data/`.
- **Yelp-PA** (chỉ tiền xử lý cơ bản, không qua bước 2 tới 4): chạy `data/yelp-raw/processing.ipynb`, ra `data/yelp-raw/data_PA/`.

### Bước 6. Chạy model

Chép dữ liệu đã chia vào `models/data/` theo đúng tên bộ mà code dùng:

```text
models/data/
├── sentiment.parquet        chép từ data/processed/final-sentiment/checkins.parquet
├── Yelp-PA/                 chép từ data/yelp-raw/data_PA/
├── Yelp-PA-Processed/       chép từ data/train, data/val, data/test
└── Foursqure-NYC/           chép từ data/Foursquare-NYC/data/ (giữ nguyên tên viết sai "Foursqure")
```

Mỗi bộ cần `train/`, `val/`, `test/` có `checkins.parquet`. Các cột bắt buộc ghi trong [models/Graph/README.md](models/Graph/README.md). Sau đó:

```bash
cd models
pip install -r requirements.txt
python prepare_data.py
python run_experiments.py --set GUGEN.batch_size=256 GUGEN+S.batch_size=256 ST-GUGEN.batch_size=256
python run_experiments.py --model basics
```

`prepare_data.py` dựng đồ thị vào `models/processed/`. `run_experiments.py` chạy mọi model với 3 seed và ghi kết quả vào `models/results/`. Lệnh bị ngắt thì gõ lại đúng lệnh đó để chạy tiếp. Xem trước thời gian chạy bằng `--estimate`, GPU 24 GB thì thêm `--parallel 3`. Cấu hình và chỗ đã sửa so với code gốc: [models/README.md](models/README.md), [models/CAU-HINH.md](models/CAU-HINH.md).

### Bước 7. Chạy demo

```bash
cd demo
python -X utf8 -m pip install -r requirements.txt
curl.exe -L -o tep_mo_hinh/st_gugen/weights.pt https://github.com/Lycoris-Wisteria/ST-GUGEN/releases/download/st-gugen-weights-v1/weights.pt
python kiem_tra.py
streamlit run app.py
```

Demo không cần tải thư mục `data/` hay chạy các bước trước: mọi thứ app cần đã có trong `demo/`, trừ trọng số ST-GUGEN (224 MB, quá giới hạn của GitHub) nên phải tải từ [Release st-gugen-weights-v1](https://github.com/Lycoris-Wisteria/ST-GUGEN/releases/tag/st-gugen-weights-v1) bằng dòng `curl.exe` ở trên (Mac, Linux bỏ đuôi `.exe`).

App mở ở `http://localhost:8501`. Cách nối kết quả model vào app và kịch bản demo: [demo/README.md](demo/README.md).

## 5. Kết quả

Bảng MRR của mọi model trên 3 bộ dữ liệu và kết luận cho hai câu hỏi nghiên cứu nằm trong [models/README.md](models/README.md#kết-quả). Bảng đủ 7 độ đo: [models/results/TONG_HOP.md](models/results/TONG_HOP.md).

Code trong `models/GUGEN-main/`, `AGRAN-master/`, `GETNext-master/`, `HGARN-master/`, `SNPM-main/` thuộc bản quyền của các tác giả. Nguồn và giấy phép ghi trong [models/README.md](models/README.md#nguồn-của-các-model-so-sánh).
