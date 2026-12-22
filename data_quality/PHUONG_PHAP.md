# Phương pháp đánh giá chất lượng dữ liệu Yelp

Tài liệu cho người viết báo cáo: quy trình, cách đo, ảnh hưởng tới mô hình, đo lại định kỳ. Cách cài và chạy xem `README.md`.

## 1. Quy trình kiểm tra CLDL

Theo chu trình quản lý CLDL: khảo sát dữ liệu (profiling) → đo → làm sạch → giám sát liên tục (notebook *DS317_C4*, mục 2.7; Taleb et al., 2021). Mỗi bước là một mục của notebook:

| Bước | Mục notebook | Để quyết định gì |
| --- | --- | --- |
| Quy tắc và ngưỡng (Báo cáo CLDL, Bảng A.1) | 2 | Thế nào là dữ liệu đạt |
| Đo từng bảng, tổng hợp điểm | 3, 4 | Lỗi gì, ở bảng nào, nặng đến đâu |
| Chẩn đoán ảnh hưởng tới mô hình | 5 | Lỗi nào cần xử lý trước |
| So với lần đo trước, lưu lịch sử | 6, 7 | Dữ liệu mới có tệ đi không |
| Cổng chất lượng | 8 | Có dùng dữ liệu này để huấn luyện lại không |
| Danh sách cần xử lý, ô lỗi mẫu | 9 | Xử lý từng lỗi thế nào (nhóm tiền xử lý làm) |
| Kiểm tra bằng dữ liệu giả lập có lỗi | 10 | Code có đếm đúng không |

## 2. Ảnh hưởng tới mô hình

Điểm CLDL không tự quy đổi ra độ chính xác mô hình: cùng là điểm thấp, lỗi ở cột mô hình không dùng thì gần như vô hại, lỗi ở cột mô hình dùng thì có hại. Mỗi quy tắc được gắn với đầu vào của ST-GUGEN mà nó kiểm (theo *Định nghĩa bài toán*: POI $p=(v,c,lon,lat)$, check-in $r=(u,p,t,s)$; ánh xạ ở mục `model:` của `dq/quy_tac.yaml`):

| Đầu vào | Cột dữ liệu thô | Dùng ở đâu trong mô hình |
| --- | --- | --- |
| user | `review.user_id`, `user.user_id` | embedding người dùng, đồ thị $\mathcal{G}_u$, chuỗi check-in |
| POI | `review.business_id`, `business.business_id` | nút của $\mathcal{G}_g$, $\mathcal{G}_{st}$, $\mathcal{G}_u$; nhãn cần dự đoán |
| category | `business.categories` | thuộc tính nút; nhánh GRU theo category |
| tọa độ | `business.latitude`, `business.longitude` | Haversine trong $STdis$ ($\mathcal{G}_{st}$); embedding lon/lat |
| thời gian | `review.date` | thứ tự chuỗi, cắt quỹ đạo 24 giờ, $int_{ij}$ trong $STdis$, embedding giờ/thứ |
| sentiment | `review.stars` | nhãn $s$ → $freq_g$, $freq_u$ |

**Độ phơi nhiễm** trả lời câu hỏi: trong toàn bộ bản ghi check-in mô hình dùng, bao nhiêu % dính lỗi của quy tắc này? Ví dụ 1 POI sai tọa độ chỉ là 1 ô sai trong bảng `business`, nhưng nếu POI đó có 5.000 review thì cả 5.000 check-in mang tọa độ sai vào STdis. Ngược lại, `average_stars` lệch làm điểm `user - Nhất quán` thấp nhưng mô hình không dùng cột này, nên độ phơi nhiễm bằng 0.

Độ phơi nhiễm của quy tắc $r$:

$$
E_r=\frac{\lvert\{\,x\in R \mid x \text{ dính lỗi của } r\,\}\rvert}{\lvert R\rvert}
$$

Trong đó: $R$ = tập bản ghi check-in của mô hình (bảng `model.records`). Lỗi ở `business`/`user` tính cho mọi check-in của POI/user đó (nối qua `business_id`/`user_id`); bảng không thuộc dữ liệu mô hình (`checkin_events`, `tip`) không có độ phơi nhiễm.

**Giả định và giới hạn:**

- Bản ghi check-in lấy từ bảng `review` (cần `stars` để ra sentiment). Nhóm dùng bảng khác thì đổi `model.records`.
- Tính trên dữ liệu thô trước khi lọc (POI/user < 10 check-in, chuỗi < 3 POI...), nên là cận trên.
- Độ phơi nhiễm cho biết bao nhiêu bản ghi bị ảnh hưởng, chưa cho biết ACC@K, MRR giảm bao nhiêu. Con số đó cần thí nghiệm cố ý đưa lỗi có kiểm soát vào bộ đã xử lý rồi đo lại mô hình (để sau).

## 3. Độ đo

### 3.1 Ô và True / False / N/A

Đơn vị đếm của mọi khía cạnh là **ô** (một cột tại một dòng). Khóa ghép `(a, b)` là một ô; ô đa trị (`elite`, `friends`, `hours`) sai nếu bất kỳ phần tử nào sai. Mỗi quy tắc $r$ kiểm từng ô:

$$
\mathrm{chk}_r(x)=\begin{cases}\textbf{True} & \text{đạt}\\ \textbf{False} & \text{vi phạm}\\ \textbf{N/A} & \text{không xét (không vào tử số lẫn mẫu số)}\end{cases}
$$

Ô là N/A khi không thể kết luận (đã bị đếm ở quy tắc gốc khác: thiếu → Đầy đủ, sai kiểu → Hợp lệ-`dtype`; hoặc không tra được bản ghi tham chiếu). Nhờ vậy một sai sót chỉ đếm một lần.

### 3.2 Điểm và xếp hạng

$$
S_r = 1-\frac{{False}}{{True}+{False}}\ (1)\qquad S_{t,d}=\frac{1}{|R_{t,d}|}\sum_{r\in R_{t,d}}S_r\ (2)\qquad \mathrm{flag}_{t,d}=\exists r\in R_{t,d}:\ r\ \text{là ★},\ S_r<\theta^\star_{bad}\ (3)
$$

Trong đó: $R_{t,d}$ = quy tắc xếp hạng (★ hoặc thường) của khía cạnh $d$ trong bảng $t$ có ô được xét; quy tắc *chỉ báo cáo* (C7, C8, S6, T4) không vào $R$. Cờ ⚑ báo vấn đề của quy tắc ★ dù điểm trung bình cao.

Xếp hạng theo Bảng A.1: Tốt $S\ge\theta_{good}$; Tệ $S<\theta_{bad}$; còn lại Chú ý. Đổi ở `thresholds:` trong `dq/quy_tac.yaml`.

Ngưỡng của khía cạnh, dùng để xếp hạng $S_{t,d}$:

| Khía cạnh | Tốt ≥ | Tệ < |
| --- | --- | --- |
| Đầy đủ | 0,98 | 0,95 |
| Hợp lệ, Duy nhất, Nhất quán, Kịp thời | 0,99 | 0,95 |
| Chính xác | 0,90 | 0,80 |

Ngưỡng của từng quy tắc, dùng để xếp hạng $S_r$ và bật cờ (3). Quy tắc thường không ghi ở đây thì dùng ngưỡng khía cạnh của nó:

| Quy tắc | Tốt ≥ | Tệ < |
| --- | --- | --- |
| mọi quy tắc ★ | 0,999 | 0,99 |
| U1 (★) | 1,0 | 0,99 |
| S7, S8 (thường) | 0,90 | 0,80 |

### 3.3 Ô vi phạm là gì, hàm trả True/False vì sao

| Khía cạnh | Hàm | True | False | N/A |
| --- | --- | --- | --- | --- |
| **Đầy đủ** | `not_null` | ô có giá trị (không NaN, rỗng, `"None"`) | ô thiếu | - |
| **Hợp lệ** | `dtype` | ép được sang kiểu yêu cầu | có giá trị nhưng không ép được | ô thiếu |
| | `range`, `enum` | số trong miền cho phép | số ngoài miền | thiếu / không phải số |
| | `regex`, `str_type`, `json_object`, `hours_format` | đúng định dạng | sai định dạng | thiếu |
| | `id_list` | `friends` rỗng hoặc mọi phần tử là id 22 ký tự (chuỗi `"['id', ...]"`) | có phần tử sai | thiếu |
| **Duy nhất** | `unique` | khóa xuất hiện lần đầu | bản thứ 2 trở đi (3 review nhân đôi → 3 lỗi, không phải 6) | một thành phần khóa thiếu |
| **Nhất quán** | `fk` | khóa có ở bảng cha | không có ở bảng cha | thiếu |
| | `date_ge_lookup` | ngày ≥ ngày tra cứu (vd. `date ≥ yelping_since`) | sớm hơn | thiếu / không tra được |
| | `elite_years` | mọi năm `elite` ∈ [năm `yelping_since`; năm `T_ref`] | có năm ngoài khoảng | rỗng |
| | `ref_compare` | khớp số tính lại từ chính dữ liệu (S3, S6, S7, S8) | lệch quá dung sai | thiếu giá trị / tham chiếu |
| | `city_spelling` | đúng cách viết phổ biến nhất của city | cách viết khác | thiếu |
| | `city_state` | cặp (city, state) không hiếm | cặp hiếm | thiếu / city quá ít dòng |
| **Kịp thời** | `in_window` | mốc ∈ [`T_start`; hết ngày `T_ref`] | ngoài khung | thiếu / sai kiểu |
| | `activity_rate` | (T4, báo cáo) POI mở có hoạt động trong 24 tháng | mở nhưng không hoạt động | POI đóng |
| **Chính xác** | - | **không đo**: không có nguồn tham chiếu độc lập; S7/S8 là đối chiếu nội bộ nên xếp Nhất quán | | |

Kịp thời: dữ liệu là snapshot cố định nên "kịp thời" = đúng khung thời gian snapshot. T3 (checkin) chỉ xét cận trên; T2 (user) dùng cận dưới 2004-07-01 (Yelp thành lập 07/2004). Bảng nào không có cột thời gian/không áp dụng khía cạnh nào thì ghi N/A kèm lý do ở `not_applicable` trong `dq/quy_tac.yaml`. Mô tả đầy đủ True/False/N/A và lý do của từng hàm nằm ngay trong code, trong `dq/kiem_tra.py` (`@rule_type(...)`) và hiện thành bảng ở mục 2 của notebook.

Ví dụ: `review_id = [A, B, B, B, C]` → `A` True, `B` True, `B` False, `B` False, `C` True → $S=1-2/5=0{,}6$. `review_count` `["3","abc","-1","2.5",None]` (số nguyên ≥ 0) → `True, N/A, False, False, N/A`.

### 3.4 Quan hệ với TEMPO-DQ

Eq.(2) Completeness ↔ `not_null`; Eq.(3) Consistency (domain, type, uniqueness, foreign key, logic) ↔ Hợp lệ + Duy nhất + Nhất quán; Eq.(4) Timeliness ↔ `in_window`; Eq.(1) Accuracy ↔ không đo. Khác paper có chủ ý: đơn vị là **ô** (paper tính theo dòng), điểm khía cạnh = trung bình điểm quy tắc, có cờ ★, Kịp thời theo khung snapshot. AccTEMPO (Eq. 5–7) không thuộc phạm vi.

## 4. Đo lại định kỳ (tái lập được)

Mỗi lần đo ghi thêm vào `lich_su_cldl.csv` (mỗi chỉ số một dòng, chỉ ghi thêm, không ghi đè; notebook GV mục 2.7, 7.4): mã lần đo, ngày chạy, snapshot, phiên bản code, mã băm quy tắc, rồi điểm từng quy tắc và khía cạnh, số dòng, danh sách cột, mốc thời gian mới nhất của từng bảng. Lần đo sau tự so với lần gần nhất:

| Mức | Khi nào |
| --- | --- |
| CRITICAL | quy tắc hoặc khía cạnh ở mức Tệ |
| WARNING | mức Chú ý; điểm giảm hơn `monitoring.max_drop` (0,001); xếp hạng xấu đi; số dòng < 99% hoặc > 2 lần lần trước; mất/thêm cột; mốc mới nhất lùi lại; quy tắc bị bỏ qua vì thiếu cột |
| OK | còn lại |

**Cổng chất lượng** là bước kiểm cuối trước khi dùng dữ liệu để huấn luyện mô hình: đạt thì cho dùng, không đạt thì phải xử lý trước (notebook GV mục 7.7). Cổng KHÔNG ĐẠT khi có quy tắc CRITICAL **làm hỏng bản ghi của mô hình** (độ phơi nhiễm > 0). Quy tắc Tệ ở cột mô hình không dùng (vd. `user.S8` lệch `average_stars`) chỉ cảnh báo. Ngưỡng ở `monitoring:` do công cụ đặt (Báo cáo CLDL không quy định), nhóm hoặc doanh nghiệp tự chỉnh.

**Vì sao cần:** hai lần đo chỉ so được khi cùng quy tắc, cùng ngưỡng, cùng cách tính; mã băm quy tắc và phiên bản code trong lịch sử xác nhận điều đó (nếu khác, notebook ghi chú để không nhầm chênh lệch do đổi quy tắc với chênh lệch do dữ liệu). Lịch sử giúp phát hiện snapshot mới hoặc nguồn dữ liệu đổi định dạng làm hỏng dữ liệu, để lại vết cho báo cáo, và cổng chất lượng quyết định có huấn luyện lại mô hình hay không.

## 5. Đọc các biểu đồ trong notebook

| Biểu đồ | Mục | Cách đọc |
| --- | --- | --- |
| Điểm 6 khía cạnh của từng bảng | 3 | Mỗi hàng một khía cạnh; nền chia 3 vùng Tệ / Chú ý / Tốt theo ngưỡng của chính khía cạnh đó; chấm là điểm |
| Số ô vi phạm theo quy tắc | 3 | Thanh ngang thang log, màu theo xếp hạng; thang log để thấy được cả lỗi 7 ô lẫn lỗi hàng chục nghìn ô, vì điểm đều sát 1 nên khó phân biệt |
| Bảng nhiệt bảng × khía cạnh | 4 | Nhìn một lần thấy chỗ nào Tốt / Chú ý / Tệ; ô xám là không đo |
| Tỷ lệ vi phạm × độ phơi nhiễm | 5 | Mỗi chấm một quy tắc có vi phạm. Càng sang phải càng nhiều ô lỗi, càng lên trên càng nhiều bản ghi mô hình dính lỗi. Dải xám dưới cùng (= 0) là lỗi không chạm tới bản ghi nào của mô hình. Cần xử lý trước các chấm ở trên cao |
| Điểm khía cạnh qua các lần đo | 6 | Mỗi bảng một ô, mỗi đường một khía cạnh; chỉ hiện khi lịch sử có từ 2 lần đo. Đường đi xuống là dữ liệu mới tệ hơn |

## Tài liệu tham khảo

- Nguyen, T., Nguyen, H.-T., & Nguyen-Hoang, T.-A. (2027). TEMPO-DQ framework. *Information Processing & Management, 64*, 105175. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0306457326005650)
- Nguyễn Thị Anh Thư. *DS317_C4 – Đo lường và giám sát chất lượng dữ liệu* (notebook môn học). [Colab](https://colab.research.google.com/drive/1s4iwqlD7ojVKbU7Bij-iKLTJ8vWEpua9)
- Taleb, I., Serhani, M. A., Bouhaddioui, C., & Dssouli, R. (2021). Big data quality framework: a holistic approach to continuous quality management. *Journal of Big Data, 8*, 76. [DOI](https://doi.org/10.1186/s40537-021-00468-0)
- Nhóm 11 - DS317: [Báo cáo đo lường CLDL](https://drive.google.com/file/d/17KML3ZHCrJvv1qT7ef96spEZov9sV2pS/view?usp=drive_link) (Phần A, Phụ lục F)