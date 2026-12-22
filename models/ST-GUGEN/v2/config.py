"""Cấu hình chung cho mọi thực nghiệm. Giá trị lấy từ Kịch bản thực nghiệm (KB), mục 3; chỗ KB không nêu thì ghi rõ nguồn."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PROCESSED = PROJECT / 'processed'       # do folder Graph tạo ra
RESULTS = HERE / 'results'

KS = (5, 10, 20)
SEEDS = (42, 43, 44)
ALPHAS = tuple(round(i * 0.1, 1) for i in range(11))    # lưới A = {0, 0.1, ..., 0.9, 1}

# Mỗi biến thể chỉ khác nhau ở đồ thị đầu vào, dùng chung một model
VARIANTS = {
    'GUGEN':    dict(sentiment=False, distance='euclid'),   # freq đếm mọi check-in, G_d và N theo Euclid
    'GUGEN+S':  dict(sentiment=True,  distance='euclid'),   # freq chỉ đếm check-in sentiment = 1
    'ST-GUGEN': dict(sentiment=True,  distance='st'),       # thêm: G_st và N theo STdis(alpha)
}

HYPER = dict(
    d_user=150, d_poi=100, d_cat=200, d_lat=100, d_lon=100, d_hour=24, d_week=7,    # KB 3.2
    layers_g=5, layers_d=4, layers_u=3, channel=128,                                # KB 3.3
    gru_layers=2, gru_hidden=128,                                                   # KB 3.4
    tran_layers=3, tran_ffn=1024, tran_heads=4,                                     # KB 3.5
    neighbors=20,                                                                   # KB 3.6
    d_model=1024, dropout=0.5,                                                      # code gốc GUGEN
)
TRAIN = dict(
    lr=1e-3, lr_step=10, lr_gamma=0.5, batch_size=32, epochs=100,                   # KB 3.1
    patience=10,        # Early Stopping (Algorithm 1) nhưng tài liệu không cho số cụ thể; 0 = tắt
)
