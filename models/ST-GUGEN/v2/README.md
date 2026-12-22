# ST-GUGEN v2

Một model dùng chung cho GUGEN, GUGEN+S và ST-GUGEN(α); biến thể chỉ khác nhau ở đồ thị đầu vào.

| File | Việc làm |
|---|---|
| `config.py` | Siêu tham số, seed, lưới α |
| `data.py` | Đọc `processed/`, ghép đồ thị cho từng biến thể |
| `layers.py`, `model.py` | Model |
| `test_v2.py` | Kiểm thử model và đồ thị |

Chạy thực nghiệm, đứng ở thư mục gốc của repo:

```powershell
python run_experiments.py --model GUGEN GUGEN+S ST-GUGEN
```

Cấu hình: [CAU-HINH.md](../../CAU-HINH.md).
