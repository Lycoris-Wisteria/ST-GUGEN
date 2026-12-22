# Từ điển dữ liệu Yelp 

**Nguồn gốc dữ liệu:** [Yelp Open Dataset (số liệu 150.346 doanh nghiệp, 6.990.280 review, 11 vùng đô thị)](https://www.yelp.com/dataset) là tập dữ liệu do Yelp cung cấp phục vụ mục đích giáo dục và nghiên cứu. Dữ liệu chủ yếu được tạo ra từ nội dung do người dùng và doanh nghiệp đóng góp trên nền tảng Yelp. Các chỉ số thống kê tích lũy phản ánh trạng thái dữ liệu tại thời điểm bộ dữ liệu được trích xuất

## Bảng business

Danh mục doanh nghiệp/địa điểm (POI) trên Yelp: 150.346 bản ghi thuộc 11 vùng đô thị. Mỗi dòng là một địa điểm; đây là bảng chiều (dimension) cung cấp tọa độ và danh mục cho POI. Thông tin do doanh nghiệp, cộng đồng Yelp nhập/chỉnh sửa; riêng stars và review_count do Yelp tổng hợp.

| Trường | Kiểu dữ liệu | Miền giá trị | Ý nghĩa | Nguồn gốc & ngữ cảnh | Ghi chú |
|---|---|---|---|---|---|
| `business_id` | string | chuỗi 22 ký tự [A-Za-z0-9_-] | Mã định danh duy nhất của doanh nghiệp/POI. | Yelp sinh ra và mã hóa; thay cho tên để nối bảng. Không mang ý nghĩa thứ tự hay địa lý. | PK của business; FK trong review, tip, checkin. |
| `name` | string | chuỗi, độ dài ≥ 1 | Tên doanh nghiệp. | Do doanh nghiệp/cộng đồng nhập trên Yelp. Chuỗi cửa hàng nhiều chi nhánh trùng tên. |  |
| `address` | string | chuỗi (có thể rỗng) | Địa chỉ đường phố đầy đủ. | Người tạo trang/doanh nghiệp khai báo. Chuỗi rỗng xuất hiện khi doanh nghiệp không có địa chỉ cố định (dịch vụ lưu động...). | |
| `city` | string | chuỗi, tập hữu hạn tên thành phố | Thành phố nơi doanh nghiệp đặt trụ sở. | Do người nhập địa chỉ khai báo; có thể có biến thể chính tả của cùng một thành phố. | |
| `state` | string | 2 chữ cái in hoa (PA, FL, ...) | Mã tiểu bang/tỉnh (Mỹ, Canada). | Theo mã viết tắt 2 ký tự của bang/tỉnh nơi doanh nghiệp tọa lạc. | Kiểm tra bằng regex ^[A-Z]{2}$; có thể có ngoại lệ. |
| `postal_code` | string | chuỗi | Mã bưu chính. | Phải giữ dạng chuỗi: mã Mỹ có thể bắt đầu bằng 0, mã Canada có chữ và khoảng trắng (ví dụ H3A 0G4). | Không ép về số. |
| `latitude` | float64 | [27, 54] | Vĩ độ của doanh nghiệp theo độ thập phân. | Tọa độ gắn với địa chỉ do Yelp xác định. Mức chính xác tới địa chỉ/tòa nhà, không phải vị trí cửa ra vào. | |
| `longitude` | float64 | [-121, -74] | Kinh độ của doanh nghiệp theo độ thập phân. | Như latitude. Dữ liệu trải rộng nhiều vùng đô thị cách xa nhau nên phân phối đa đỉnh, bị coi là 'ngoại lai' nếu xét toàn cục. | |
| `stars` | float64 | {1, 1.5, 2, ..., 5} | Điểm sao trung bình của doanh nghiệp, làm tròn đến 0,5. | Do Yelp tổng hợp từ các review, không phải dữ liệu người dùng nhập trực tiếp. Là giá trị tại thời điểm xuất dữ liệu. | Trùng tên với review.stars nhưng ý nghĩa khác (điểm trung bình vs điểm một lần đánh giá).|
| `review_count` | int64 | >= 0 | Tổng số review của doanh nghiệp. | Số đếm do Yelp tổng hợp tại thời điểm xuất dữ liệu. Có thể khác số review có trong file review (tổng 6.745.508 so với 6.990.280). | Chênh lệch có thể do thời điểm chụp hoặc cách Yelp lọc review; cần kiểm chứng. |
| `is_open` | int64 | {0, 1} | Trạng thái hoạt động: 1 mở cửa, 0 đã đóng. | Trạng thái tại thời điểm xuất dữ liệu, không phải tại thời điểm các review được viết. Doanh nghiệp đã đóng vẫn có review lịch sử. | |
| `attributes` | object<string, string> (hoặc null) | object phẳng 1 cấp {tên thuộc tính: giá trị}; khóa là string (PascalCase), giá trị luôn là string | Thuộc tính dịch vụ: chỗ đậu xe, thanh toán thẻ, mang đi... (ví dụ RestaurantsTakeOut, BusinessParking). | Doanh nghiệp/cộng đồng khai báo. Mọi giá trị đều được lưu dưới dạng chuỗi, kể cả boolean, số và dict lồng nhau, nên cần parse riêng theo 4 dạng: (1) boolean-string `"True"`/`"False"` (OutdoorSeating, HappyHour...); (2) số-string `"2"` (RestaurantsPriceRange2); (3) enum-string; (4) dict-string kiểu Python literal, ví dụ `"{'garage': False, 'lot': True}"` (Ambience, GoodForMeal, BusinessParking) với giá trị boolean bên trong. | Mỗi doanh nghiệp có tập khóa khác nhau, rất thưa. Dict-string dùng nháy đơn và `True`/`False` không có nháy nên `json.loads` lỗi; dùng `ast.literal_eval`. |
| `categories` | string | 'nhãn1, nhãn2, ...' hoặc null | Các danh mục kinh doanh (Restaurants, Museums, Hotels...). | Chọn từ phân loại danh mục chuẩn của Yelp (có quan hệ cha-con) nhưng file ghi phẳng, không giữ quan hệ cha-con và không có thứ tự ưu tiên đã được xác nhận. | Một doanh nghiệp nhiều nhãn. |
| `hours` | object<string, string> (hoặc null) | object phẳng 1 cấp {thứ trong tuần: khung giờ}; khóa ∈ {Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday}, giá trị là string 'H:M-H:M' | Giờ mở cửa theo từng ngày trong tuần, dạng 'H:M-H:M'. | Doanh nghiệp khai báo. Giờ theo định dạng 24h, giờ và phút không đệm số 0 (ví dụ '16:0-22:0'). Khung '0:0-0:0' thường gặp, ý nghĩa (mở 24h hay chưa rõ) cần kiểm chứng bằng số đo. | Có thể thiếu một số khóa: ngày đóng cửa/không khai báo thì không có khóa (ví dụ business mẫu không có Tuesday). |

**Ví dụ**: 
```jsonc
"business": {
    "business_id": "aPNXGTDkf-4bjhyMBQxqpQ",
    "name": "Craft Hall",
    "address": "901 N Delaware Ave",
    "city": "Philadelphia",
    "state": "PA",
    "postal_code": "19123",
    "latitude": 39.9625821,
    "longitude": -75.1356571,
    "stars": 3.5,
    "review_count": 65,
    "is_open": 1,
    "attributes": {
        "OutdoorSeating": "True",
        "RestaurantsPriceRange2": "2",
        "BusinessAcceptsCreditCards": "True",
        "DogsAllowed": "True",
        "Ambience": "{'touristy': False, 'hipster': False, 'romantic': False, 'divey': False, 'intimate': False, 'trendy': False, 'upscale': False, 'classy': True, 'casual': False}",
        "HappyHour": "True",
        "GoodForMeal": "{'dessert': False, 'latenight': False, 'lunch': False, 'dinner': False, 'brunch': False, 'breakfast': False}",
        "RestaurantsDelivery": "True",
        "HasTV": "True",
        "BusinessParking": "{'garage': False, 'street': False, 'validated': False, 'lot': True, 'valet': False}",
        "RestaurantsTakeOut": "True",
        "GoodForKids": "True"
    },
    "categories": "Eatertainment, Arts & Entertainment, Brewpubs, American (Traditional), Bakeries, Breweries, Food, Restaurants",
    "hours": {
        "Monday": "0:0-0:0",
        "Wednesday": "16:0-22:0",
        "Thursday": "16:0-22:0",
        "Friday": "16:0-19:0",
        "Saturday": "11:0-23:0",
        "Sunday": "11:0-20:0"
    }
}

```

## Bảng checkin

Dữ liệu check-in gộp theo doanh nghiệp (131.930 bản ghi): mỗi dòng là một doanh nghiệp kèm danh sách mọi thời điểm có người check-in. Không ghi người dùng (ẩn danh) nên không dựng được quỹ đạo người dùng, chỉ dùng đối chiếu mức độ phổ biến theo thời gian.

| Trường | Kiểu dữ liệu | Miền giá trị | Ý nghĩa | Nguồn gốc & ngữ cảnh | Ghi chú |
|---|---|---|---|---|---|
| `business_id` | string | chuỗi 22 ký tự [A-Za-z0-9_-] | Doanh nghiệp được check-in. | Mã Yelp; mỗi doanh nghiệp một dòng. | FK tới business. |
| `date` | string | 'YYYY-MM-DD HH:MM:SS, ...' | Danh sách mọi thời điểm có người check-in tại doanh nghiệp. | Người dùng chủ động bấm check-in trên ứng dụng. Yelp gộp theo doanh nghiệp và bỏ danh tính để bảo vệ quyền riêng tư. | Không phải một mốc thời gian đơn mà là danh sách; số mốc có thể rất lớn. |

**Ví dụ**:
```jsonc
"checkin": {
    "business_id": "--FWWsIwxRwuw9vIMImcQg",
    "date": "2010-09-11 16:28:39, 2010-12-22 21:14:19, 2011-08-03 16:26:33, 2011-11-21 15:06:32, 2011-12-29 18:54:30, 2012-01-21 22:25:52, 2012-09-16 22:21:21"
}
```

## Bảng review

Đánh giá chi tiết của người dùng về doanh nghiệp (6.990.280 bản ghi). Là nội dung do người dùng tự viết (user-generated content), nên thời điểm 'date' là lúc đăng bài chứ không chắc là lúc ghé thăm. Đây là nguồn chính để dựng chuỗi ghé thăm có gắn người dùng.

| Trường | Kiểu dữ liệu | Miền giá trị | Ý nghĩa | Nguồn gốc & ngữ cảnh | Ghi chú |
|---|---|---|---|---|---|
| `review_id` | string | chuỗi 22 ký tự [A-Za-z0-9_-] | Mã định danh duy nhất của review. | Yelp sinh ra. | PK của review.|
| `user_id` | string | chuỗi 22 ký tự [A-Za-z0-9_-] | Người dùng viết review. | Mã ẩn danh do Yelp cấp; nối được sang bảng user. | FK tới user.user_id. |
| `business_id` | string | chuỗi 22 ký tự [A-Za-z0-9_-] | Doanh nghiệp được đánh giá. | Mã Yelp; nối sang bảng business để lấy tọa độ, danh mục. | FK tới business.business_id. |
| `stars` | int64 | {1, 2, 3, 4, 5} | Điểm sao người dùng cho riêng lần đánh giá này. | Do người dùng tự chọn từ 1 đến 5 sao khi viết review, nên mang tính chủ quan. Là nguồn gốc nhãn cảm xúc (tiêu cực/trung tính/tích cực). | Khác với stars của business. |
| `useful` | int64 | >= 0 | Số lượt người dùng khác bình chọn review là 'hữu ích'. | Số phiếu từ người dùng khác, tích lũy đến thời điểm xuất dữ liệu nên review cũ có xu hướng nhiều phiếu hơn. | |
| `funny` | int64 | >= 0 | Số lượt bình chọn 'hài hước'. | Số phiếu từ người dùng khác, tích lũy đến thời điểm xuất dữ liệu nên review cũ có xu hướng nhiều phiếu hơn. | |
| `cool` | int64 | >= 0 | Số lượt bình chọn 'thú vị'. | Số phiếu từ người dùng khác, tích lũy đến thời điểm xuất dữ liệu nên review cũ có xu hướng nhiều phiếu hơn. | |
| `text` | string | chuỗi, độ dài ≥ 1 | Nội dung văn bản của review. | Người dùng tự viết (chủ yếu tiếng Anh). Độ dài rất khác nhau, có thể dùng cho phân tích cảm xúc nâng cao. | |
| `date` | datetime64 | YYYY-MM-DD HH:MM:SS, [2005-02-16, 2022-01-19] | Thời điểm đăng review. | Hệ thống Yelp ghi nhận lúc đăng. Đây chỉ là proxy cho thời điểm ghé thăm vì người dùng có thể viết review muộn. | |

**Ví dụ**:
```jsonc
"review": {
    "review_id": "J-4NdnDZ0pUQaUEEwDI9KQ",
    "user_id": "vrKkXsozqqecF3CW4cGaVQ",
    "business_id": "rjuWz_AD3WfXJc03AhIO_w",
    "stars": 5.0,
    "useful": 2,
    "funny": 2,
    "cool": 2,
    "text": "I thoroughly enjoyed the show.  Chill way to spend a Friday night.",
    "date": "2012-12-04 16:46:20"
}
```

## Bảng tip

Gợi ý/mẹo ngắn (thường một-hai câu) người dùng để lại cho doanh nghiệp (908.915 bản ghi), ngắn hơn review và không có điểm sao. Không có khóa riêng (tip_id) nên khó phân biệt bản ghi trùng.

| Trường | Kiểu dữ liệu | Miền giá trị | Ý nghĩa nghiệp vụ | Nguồn gốc & ngữ cảnh | Lưu ý |
|---|---|---|---|---|---|
| `user_id` | string | chuỗi 22 ký tự [A-Za-z0-9_-] | Người dùng viết tip. | Mã ẩn danh Yelp. | FK tới user.user_id. |
| `business_id` | string | chuỗi 22 ký tự [A-Za-z0-9_-] | Doanh nghiệp được viết tip. | Mã Yelp. | FK tới business.business_id. |
| `text` | string | chuỗi, độ dài ≥ 1 | Nội dung tip, thường ngắn. | Người dùng gõ nhanh (chủ yếu từ ứng dụng di động), mang tính gợi ý/mẹo hơn là đánh giá. | |
| `date` | datetime64 | YYYY-MM-DD HH:MM:SS, [2005-02-16, 2022-01-19] | Thời điểm đăng tip. | Yelp ghi nhận lúc đăng. Tip thường viết khi đang ở địa điểm nên gần thời điểm ghé hơn review (giả thuyết, nên kiểm chứng bằng chênh lệch thời gian review-tip). |  |
| `compliment_count` | int64 | >= 0 | Số lượt khen tip này nhận được. | Tích lũy tại thời điểm xuất dữ liệu. | |

**Ví dụ**:
```jsonc
"tip": {
    "user_id": "sraTrYU-7q_bQ0TxQrLJvQ",
    "business_id": "-WQjN0W4CD5sw2DywN11NQ",
    "text": "Buy One Nova Lox Bagel and get One FREE! Valid through 3/9/18! Make sure you are registered on their website! It is redeemed by phone number!",
    "date": "2018-02-25 18:05:05",
    "compliment_count": 2
}
```

## Bảng user

Hồ sơ người dùng Yelp (1.987.897 bản ghi), gồm số liệu hoạt động, mạng bạn bè và các lời khen nhận được. Các chỉ số tích lũy (review_count, fans, compliment_*...) là ảnh chụp (snapshot) tại thời điểm Yelp xuất dữ liệu, không phải tại thời điểm từng review.

| Trường | Kiểu dữ liệu | Miền giá trị | Ý nghĩa nghiệp vụ | Nguồn gốc & ngữ cảnh | Lưu ý |
|---|---|---|---|---|---|
| `user_id` | string | chuỗi 22 ký tự [A-Za-z0-9_-] | Mã định danh duy nhất của người dùng. | Yelp cấp, ẩn danh. | PK của user. |
| `name` | string | chuỗi, độ dài ≥ 1 | Tên (tên riêng) của người dùng. | Người dùng tự đặt khi đăng ký. Là dữ liệu cá nhân chưa được ẩn danh. | Cần bỏ trước khi chia sẻ dữ liệu đã xử lý. |
| `review_count` | int64 | >= 0 | Tổng số review người dùng đã viết. | Số đếm tích lũy tại thời điểm xuất dữ liệu. Có thể khác số review của người đó thực có trong file review (file là tập con). | |
| `yelping_since` | string | YYYY-MM-DD HH:MM:SS, [2005-02-16, 2022-01-19] | Ngày người dùng tạo tài khoản Yelp. | Hệ thống ghi nhận khi đăng ký. | Dùng làm quy tắc nhất quán: review.date không được trước yelping_since. |
| `useful` | int64 | >= 0 | Số phiếu 'hữu ích' liên quan tới người dùng. | Các nguồn mô tả khác nhau về chiều (nhận được từ review hay đã gửi cho người khác), nên cần đối chiếu lại. | |
| `funny` | int64 | >= 0 | Số phiếu 'hài hước'. | Các nguồn mô tả khác nhau về chiều (nhận được từ review hay đã gửi cho người khác), nên cần đối chiếu lại. | |
| `cool` | int64 | >= 0 | Số phiếu 'thú vị'. | Các nguồn mô tả khác nhau về chiều (nhận được từ review hay đã gửi cho người khác), nên cần đối chiếu lại. | |
| `elite` | string | 'YYYY,YYYY,...' hoặc '' | Các năm người dùng đạt danh hiệu Elite của Yelp. | Yelp xét duyệt cấp danh hiệu theo hoạt động; chuỗi rỗng nghĩa là chưa từng Elite. | Định nghĩa thiếu cần tính cả chuỗi rỗng. Kiểm tra bất thường định dạng năm (ví dụ '20,20'). |
| `friends` | string | 'user_id, user_id, ...' hoặc 'None' | Danh sách bạn bè trên Yelp. | Quan hệ kết bạn do người dùng tạo; giá trị 'None' (chuỗi chữ) khi không có bạn bè, không phải null thật. | Tính tỷ lệ 'None' riêng; số bạn bè trung bình là chỉ số mạng xã hội. |
| `fans` | int64 | >= 0 | Số người theo dõi người dùng. | Tích lũy tại thời điểm xuất dữ liệu. |  |
| `average_stars` | float64 | [1, 5] | Điểm sao trung bình các review người dùng đã viết. | Do Yelp tính từ review của người dùng; thể hiện xu hướng chấm điểm cao/thấp của riêng người đó. | |
| `compliment_hot` | int64 | >= 0 | Số lời khen 'hot' nhận được. | Lời khen do người dùng khác gửi tặng; Yelp tổng hợp số lượng. |  |
| `compliment_more` | int64 | >= 0 | Số lời khen 'more'. | Lời khen do người dùng khác gửi tặng; Yelp tổng hợp số lượng. |  |
| `compliment_profile` | int64 | >= 0 | Số lời khen về hồ sơ. | Lời khen do người dùng khác gửi tặng; Yelp tổng hợp số lượng. |  |
| `compliment_cute` | int64 | >= 0 | Số lời khen 'cute'. | Lời khen do người dùng khác gửi tặng; Yelp tổng hợp số lượng. |  |
| `compliment_list` | int64 | >= 0 | Số lời khen về danh sách (list). | Lời khen do người dùng khác gửi tặng; Yelp tổng hợp số lượng. |  |
| `compliment_note` | int64 | >= 0 | Số lời khen dạng ghi chú (note). | Lời khen do người dùng khác gửi tặng; Yelp tổng hợp số lượng. |  |
| `compliment_plain` | int64 | >= 0 | Số lời khen 'plain'. | Lời khen do người dùng khác gửi tặng; Yelp tổng hợp số lượng. | |
| `compliment_cool` | int64 | >= 0 | Số lời khen 'cool'. | Lời khen do người dùng khác gửi tặng; Yelp tổng hợp số lượng. | |
| `compliment_funny` | int64 | >= 0 | Số lời khen 'funny'. | Lời khen do người dùng khác gửi tặng; Yelp tổng hợp số lượng. | |
| `compliment_writer` | int64 | >= 0 | Số lời khen khả năng viết. | Lời khen do người dùng khác gửi tặng; Yelp tổng hợp số lượng. | |
| `compliment_photos` | int64 | >= 0 | Số lời khen về ảnh. | Lời khen do người dùng khác gửi tặng; Yelp tổng hợp số lượng. | |

**Ví dụ**:
```jsonc
"user": {
    "user_id": "bNJmIcxc_FRWxftI_vhpbg",
    "name": "Peyman",
    "review_count": 58,
    "yelping_since": "2009-04-04 04:32:03",
    "useful": 28,
    "funny": 8,
    "cool": 5,
    "elite": "",
    "friends": "-XaJjvMGQNARPz6zDEviaA, idxYND4JfLwijtONahHY6w",
    "fans": 0,
    "average_stars": 3.06,
    "compliment_hot": 0,
    "compliment_more": 0,
    "compliment_profile": 0,
    "compliment_cute": 0,
    "compliment_list": 0,
    "compliment_note": 0,
    "compliment_plain": 0,
    "compliment_cool": 0,
    "compliment_funny": 0,
    "compliment_writer": 0,
    "compliment_photos": 0
}
```
