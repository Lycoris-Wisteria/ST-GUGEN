# Cấu hình thực nghiệm

Đổi tham số bằng `--set MODEL.tham_số=giá_trị`. Cấu hình thật của từng lần chạy được ghi trong `results/<bộ>/runs/*.json`.

## Chung cho mọi model

| Mục | Giá trị |
|---|---|
| Dữ liệu | Foursqure-NYC, Yelp-PA, Yelp-PA-Processed; chạy độc lập |
| Chia tập | 80/10/10 theo thời gian của từng user, có sẵn trong `data/` |
| Seed | 42, 43, 44 |
| Giai đoạn 1 | Học trên train, chọn epoch theo MRR val, dừng sớm sau 10 epoch không tăng |
| Giai đoạn 2 | Dựng lại đồ thị và học lại từ đầu trên train + val, số epoch = trung vị của giai đoạn 1; đo test một lần |
| Mẫu đánh giá | Check-in cuối của mỗi quỹ đạo, xếp hạng trên toàn bộ POI |
| Độ đo | ACC@K, MAP@K (K = 5, 10, 20), MRR. Hòa điểm lấy hạng xấu nhất |
| So sánh | Paired bootstrap trên MRR test, khoảng tin cậy 95% |

Mỗi mẫu có đúng một POI đúng nên AP@K = 1/hạng nếu hạng ≤ K, ngược lại 0. Công thức trong PDF in 1/k, là lỗi đánh máy.

## GUGEN, GUGEN+S, ST-GUGEN v2 (theo Kịch bản thực nghiệm)

| Mục | Giá trị |
|---|---|
| Tối ưu | Adam, lr 0,001, giảm một nửa mỗi 10 epoch; tối đa 100 epoch; batch 32 theo kịch bản, **nhưng mọi kết quả trong `results/` chạy với batch 256** để kịp thời gian |
| Embedding | user 150, POI 100, category 200, lat 100, lon 100, giờ 24, thứ 7 |
| GCN | 5 / 4 / 3 lớp (G_g / G_d hoặc G_st / G_u), 128 kênh |
| GRU, Transformer | GRU 2 lớp × 128; Transformer 3 lớp, FFN 1024, 4 đầu |
| Hàng xóm | 20 |
| Không có trong kịch bản, lấy từ code gốc | d_model 1024, dropout 0,5 |
| Lưới α (chỉ ST-GUGEN) | 0; 0,1; …; 1. Chọn α\* theo MRR val trung bình 3 seed, hòa thì lấy α nhỏ hơn |

GUGEN+S khác GUGEN ở chỗ `freq` chỉ đếm check-in có cảm xúc tích cực. ST-GUGEN thêm đồ thị khoảng cách – thời gian.

## Baseline (siêu tham số theo code của tác giả)

| | AGRAN (NYC) | AGRAN anchor (Yelp) | GETNext | HGARN | SNPM |
|---|---|---|---|---|---|
| Learning rate | 0,001 | 0,001 | 0,001 | 0,0002, × 0,8 mỗi epoch | 0,01, × 0,2 ở epoch 20, 30, 40, 50 |
| Batch | 128 | 64 | 20 | 64 | 200 |
| Epoch tối đa | 100 | 100 | 100 | 80 | 100 |
| Điều chuẩn | L2 1e-4, dropout 0,3 | L2 1e-3, dropout 0,2 | L2 5e-4, dropout 0,3 | L2 1e-4, dropout 0,1 | L2 1,5e-6 |
| Kích thước | 64, 3 khối, 2 đầu | 64, 2 khối, 1 đầu, 500 anchor | POI, user 128; giờ, category 32; Transformer 2 lớp | POI, category 200; LSTM 600 | 20, nhìn lại 6 trạng thái |
| Đầu vào | 50 check-in gần nhất | 50 check-in gần nhất | Quỹ đạo hiện tại | Mọi check-in trước đó | 20 check-in gần nhất |

## Khác với code gốc của tác giả

- **AGRAN**: dựng lại ma trận chuyển POI cho dữ liệu này; file gốc có 5 hàng NaN. Yelp dùng bản anchor vì bản đầy đủ không vừa GPU.
- **GETNext**: attention gốc chạy giữa các quỹ đạo trong batch thay vì theo thời gian, và embedding POI bị lệch thứ tự; cả hai đã sửa.
- **HGARN**: attention gốc không nằm trong danh sách tham số nên không được học; đã sửa. Chỉ tính trên các cạnh có thật, cùng kết quả.
- **SNPM**: giữ mọi user (bản gốc bỏ user dưới 101 check-in). Phần cần faiss, scipy được viết lại bằng PyTorch.

Các phần viết lại được so với code gốc trên cùng trọng số trong `Experiments/test_experiments.py`.

## Giới hạn cần ghi trong báo cáo

- NFARec, CAGNN, BIST-POI có trong kịch bản nhưng dự án không có code của chúng.
- `Foursqure-NYC` không có nhãn cảm xúc nên RQ1 chỉ chạy trên hai bộ Yelp.
- Nhãn cảm xúc của Yelp được ghép từ file riêng. 1.622 check-in của Yelp-PA (0,94%) và 149 của Yelp-PA-Processed (0,09%) không có nhãn, không được tính là tích cực.
- Bảng 1.1 trong PDF không còn khớp với dữ liệu hiện tại.
