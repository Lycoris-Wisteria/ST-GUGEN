# Graph: tạo đồ thị đầu vào cho GUGEN và ST-GUGEN

Folder này đọc check-in đã chia train/val/test, dựng các đồ thị rồi ghi vào `processed/`. GUGEN và ST-GUGEN chỉ đọc `processed/`, không đọc dữ liệu gốc.

```
data/<bộ> (parquet)  →  Graph/build_all.py  →  processed/<bộ>/     →  GUGEN
                                            →  processed/<bộ>_ST/  →  ST-GUGEN
```

## 1. Chạy nhanh

Mọi lệnh chạy ở thư mục gốc của repo. Để chạy thực nghiệm chỉ cần một lệnh, dựng đủ mọi bộ trong `data/`, từ train và từ train + val:

```powershell
python prepare_data.py
```

Muốn dựng và kiểm tra riêng một bộ:

```powershell
python Graph/build_all.py --data_name Yelp-PA --alpha 0.5
```
```powershell
python Graph/check_graphs.py --data_name Yelp-PA
```

## 2. Các file

| File | Việc làm |
|---|---|
| `build_all.py` | Chạy tất cả. Thường chỉ cần file này |
| `build_global_graph.py` | `G_g`: đồ thị di chuyển của mọi user |
| `build_distance_graph.py` | `G_d` và hàng xóm `N` của GUGEN (khoảng cách Euclid) |
| `build_st_graph.py` | `G_st` của ST-GUGEN (khoảng cách + thời gian). Chạy riêng được để đổi α |
| `build_user_graph.py` | `G_u`: mỗi user một đồ thị |
| `build_tky_from_release.py` | Dựng lại bộ TKY từ dữ liệu tác giả GUGEN phát hành |
| `check_graphs.py` | Đếm lại từ quỹ đạo train và so với đồ thị: sai định dạng hoặc rò rỉ val/test thì báo LỖI |
| `common.py` | Phần dùng chung |

## 3. Input

**Check-in**: `<data_root>/{train,val,test}/checkins.parquet`, mỗi dòng một check-in. Mặc định `data_root` là `data/<data_name>`, đổi bằng `--data_root`.

| Cột | Ý nghĩa |
|---|---|
| `user_id`, `business_id` | user và POI |
| `sequence_id`, `pos` | quỹ đạo, và thứ tự check-in trong quỹ đạo |
| `categories` | category của POI. POI có nhiều nhãn thì lấy nhãn cụ thể nhất (nhãn có ít POI nhất) |
| `longitude`, `latitude` | tọa độ POI |
| `date` | thời điểm check-in |

Nếu `checkins.parquet` không có `categories`, `longitude`, `latitude` (Foursquare) thì ba cột này được lấy từ `<data_root>/poi.parquet` theo `business_id`.

**Cảm xúc**: `data/sentiment.parquet`, có `sentiment` (0/1) và 3 cột để ghép: `user_id`, `business_id`, `date`. Dữ liệu không có cảm xúc thì truyền `--sentiment none`.

| Dữ liệu | Check-in | User | POI | Quỹ đạo train / val / test |
|---|---|---|---|---|
| Yelp-PA | 173.272 | 4.063 | 18.049 | 29.377 / 3.326 / 5.704 |
| Yelp-PA-Processed | 171.735 | 4.033 | 17.819 | 29.127 / 3.294 / 5.648 |
| Foursqure-NYC | 81.653 | 868 | 4.917 | 13.116 / 1.821 / 1.821 |

## 4. Output

Mọi id đánh số từ 1, số 0 dành cho ô đệm. Trong đồ thị toàn cục, nút `i` là POI có id `i + 1`.

| File trong `processed/<data_name>/` | Nội dung |
|---|---|
| `poi_data/{train,val,test}_data.pkl` | Danh sách quỹ đạo, mỗi quỹ đạo là mảng (L, 5): user, POI, category, giờ, thứ |
| `poi_data/poi_neighbor_20.pkl` | `N` của GUGEN: `{POI: mảng (20, 2) gồm POI gần nhất và khoảng cách}` |
| `global_graph_data.pkl` | `G_g`: `x` = [POI, category, freq, mã lat, mã lon], `edge_index` |
| `global_graph_weight_data.pkl` | Số lần di chuyển trên từng cạnh của `G_g` |
| `global_dist_data.pkl` | `G_d` hoặc `G_st`: `x` = [POI_1, dis_1, ..., POI_20, dis_20], `edge_index` |
| `global_dist_weight_data.pkl` | Khoảng cách trên từng cạnh |
| `users/<u>_user_graph_data.pkl` | `G_u` của user `u`: `x` có 5 cột như `G_g`, `edge_index` là số hàng trong `x` |
| `users/<u>_user_graph_weight_data.pkl` | [thứ tự cạnh, số lần di chuyển] |
| `checkin_train.csv` | user, poi, sentiment của phần dùng để học; ST-GUGEN đếm `freq` từ đây |
| `f_st.pkl` (chỉ ở `_ST`) | dis\*, int\* của mọi cặp POI, để đổi α mà không phải tính lại |

`_ST` chỉ khác ở hai file `global_dist_*` và `f_st.pkl`. Các file còn lại là hard link sang thư mục GUGEN nên không tốn thêm ổ đĩa.

### Hai model nhận đồ thị khác nhau ở đâu

| | GUGEN | ST-GUGEN |
|---|---|---|
| `G_g`, `G_u`: nút và cạnh | Từ các lần di chuyển trong train | Giống GUGEN |
| `freq` | Đếm mọi check-in | Chỉ đếm check-in có `sentiment = 1` |
| Đồ thị khoảng cách | `G_d`: Euclid trên (lon, lat) | `G_st`: `STdis = (1 − α)·dis* + α·int*` |
| Hàng xóm `N` | 20 POI gần nhất trong mọi POI | Tối đa 20 nút kề có `STdis` nhỏ nhất, thiếu thì đệm 0 |

`dis` là khoảng cách Haversine (km). `int` là khoảng thời gian nhỏ nhất giữa hai check-in liên tiếp ở hai POI đó. Dấu \* là chuẩn hóa min-max về [0, 1]. Hai check-in chỉ được coi là một lần di chuyển khi liền nhau trong **cùng một quỹ đạo**.

Mọi đồ thị chỉ dùng tập train (hoặc train + val nếu `--fit_on trainval`), không bao giờ dùng test.

## 5. GUGEN chạy như thế nào

```powershell
python GUGEN-main/train_model.py --data_name Yelp-PA --seed 42
```

Với mỗi quỹ đạo `p_1 → p_2 → ... → p_n`, model đọc các check-in trừ cái cuối và đoán POI kế tiếp ở từng bước:

1. **Sở thích ngắn hạn**: hai GRU song song đọc chuỗi (user, POI, giờ, thứ) và chuỗi (user, category, giờ, thứ), cho điểm `Y_s`.
2. **Đặc trưng địa lý**: ba mạng GCN đọc `G_g`, `G_d` và `G_u` của user đó; cộng thêm 20 POI hàng xóm của POI ở từng bước.
3. Bốn đặc trưng được cộng có trọng số rồi qua Transformer, cho điểm `Y_e`.
4. `Y = Y_s + Y_e` là điểm của mọi POI. POI điểm cao nhất là gợi ý đầu tiên.

Quá trình train: học trên train → sau mỗi epoch đo MRR trên val → giữ epoch tốt nhất → đo test đúng một lần. Kết quả (ACC@K, MAP@K, MRR) ở `results/Yelp-PA_GUGEN_seed42.json`, model ở `model/`, log ở `run_log/`.

Muốn thử nhanh xem code có chạy không, thêm `--epochs 1 --max_steps 20 --tag thu`.

## 6. ST-GUGEN chạy như thế nào

Các bước giống GUGEN, chỉ thay đầu vào theo bảng ở mục 4: `freq` chỉ đếm lượt ghé thăm có cảm xúc tích cực, `G_d` thay bằng `G_st`, và `N` lấy theo `STdis`.

**Bản v2 (dùng cho thực nghiệm)**: chạy bằng `run_experiments.py`, xem [ST-GUGEN/v2/README.md](../ST-GUGEN/v2/README.md). v2 tự tính `G_st` cho từng α nên không cần dựng lại đồ thị khi đổi α.

**Bản v1**: lệnh đầy đủ được in ở cuối `build_all.py`, dùng `--data_name Yelp-PA_ST`. v1 cần hơn 8 GB GPU với Yelp nên chạy rất chậm trên laptop. Muốn đổi α thì dựng lại `G_st` trước, mất vài giây:

```powershell
python Graph/build_st_graph.py --data_name Yelp-PA --alpha 0.3
```

## 7. Bộ TKY

```powershell
python Graph/build_tky_from_release.py
```

Cần tải `poi_data` của tác giả GUGEN (link trong `GUGEN-main/README.md`) vào `GUGEN-main/poi_data/` trước. Bộ này chỉ chạy được GUGEN. Dữ liệu tác giả phát hành không có thời điểm check-in và tọa độ thật (mã lat/lon không có thứ tự địa lý) nên không tính được `STdis`. Muốn chạy ST-GUGEN trên TKY cần file Foursquare gốc.

Đồ thị tác giả phát hành đếm cả check-in của tập test, nên file này đếm lại chỉ từ train. Vì vậy kết quả có thể thấp hơn số trong paper.

## 8. Lỗi của GUGEN đã sửa

Bản gốc: https://github.com/CQRhinoZ/GUGEN. Chỗ sửa trong code đánh dấu `[Sửa]`.

**Làm code không chạy**
- `utils.py` import file `build_trajectory_map` không có trong repo.
- Nhiều tham số có mặc định là chuỗi rỗng nhưng kiểu số nguyên.
- Gọi `GlobalDistNet`, `TransformerModel`, `UserHistoryNet` thiếu tham số.
- Mặc định dùng GPU số 7.
- Không đọc được đồ thị user trên Windows vì tách đường dẫn theo dấu `/`.
- Lỗi chỉ số khi user id lớn hơn số POI.
- Tràn GPU 8 GB với Yelp (cần 9,7 GB). Nay còn 3,3 GB cho phần đồ thị toàn cục, kết quả không đổi.
- Trên Windows, Python báo lỗi `0xC0000409` lúc thoát dù đã ghi xong kết quả (lỗi của PyTorch). Nay thoát với mã 0.

**Làm sai kết quả**
- Transformer chạy attention dọc theo batch, nên các quỹ đạo trong cùng batch trộn thông tin của nhau. Đã đổi về trục thời gian và che các bước phía sau.
- Chọn model bằng tập test. Nay chọn bằng val.
- Transformer không được bật lại chế độ train sau lần đánh giá đầu tiên.
- Dữ liệu train không được trộn, độ đo tính trung bình theo batch, và lớp đệm 0 cũng được xếp hạng.
- Thỉnh thoảng gradient thành NaN trên PyTorch 2.x. Khi đó mọi mẫu bị tính hạng 1 nên MRR = 1,0. Đã đổi cách tính attention, và báo lỗi nếu còn gặp NaN.

**Giữ nguyên**: kiến trúc của GUGEN, kể cả việc bỏ qua cột `freq`. ST-GUGEN v2 có dùng `freq`.
