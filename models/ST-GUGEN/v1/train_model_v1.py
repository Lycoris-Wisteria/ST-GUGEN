"""train_model_v1.py: train + đánh giá cho RQ1 (khai thác cảm xúc ở Global Pattern và User Pattern).

Sửa từ train_model.py gốc của GUGEN để chạy với Model_v1_x.py và utils_v1.py.
Chưa đụng đến STdis: G_st (global_dist_*) và tập hàng xóm N dùng đúng dữ liệu đã tiền xử lý.

Quy trình: train trên tập train -> chọn epoch tốt nhất theo MRR trên tập VAL -> nạp lại checkpoint tốt nhất
-> đo test MỘT lần với K = {5, 10, 20} -> ghi kết quả ra ./results/*.json.

Cách chạy chính:
    --model_file Model_v1_1|Model_v1_2|Model_v1_3   chọn phiên bản model (v1.1 = g+u, v1.2 = chỉ u, v1.3 = chỉ g)
    --s_value 1    freq_g, freq_u chỉ đếm check-in có sentiment = 1 (mặc định)
    --s_value -1   mốc v0': đếm TẤT CẢ check-in (để so sánh công bằng)
    --no_freq      không ghi đè cột 2 (dùng cho model GUGEN gốc: --model_file Model_gugen_goc --no_freq)

[Sửa 15/12/2026] run_batch lấy hàng xóm N theo POI ở TỪNG bước (trước đây dùng hàng xóm của POI cuối cho mọi bước,
nên khi train bước áp chót thấy hàng xóm của chính nhãn cần đoán). Model phải trả embed_neighbor dạng (B, L, ...) và
TransformerModel phải chạy đúng trục (xem Model_v1_x.py). GUGEN gốc đã vá sẵn ở Model_gugen_goc.py; file model chưa vá sẽ bị run_batch báo lỗi.
Bản trước khi sửa: ../v1 (bản gốc trước khi sửa)/
"""
import os
import sys
import json
import torch
import pickle
import random
import logging
import argparse
import importlib
import numpy as np
import torch.nn as nn
import torch.utils.data as data
from utils_v1 import PoiDataset, collate_fn, load_freq, fill_global_freq


parser = argparse.ArgumentParser(description='Parameters for ST-GUGEN v1 (RQ1)')
# Các tham số phụ thuộc bộ dữ liệu / kiến trúc: bắt buộc truyền (bản gốc để default='' nên thực tế cũng bắt buộc)
REQUIRED_INT = [
    ('poi_len', 'Số POI (bằng số node của global graph)'),
    ('user_len', 'Số user'),
    ('cat_len', 'Số category'),
    ('lat_len', 'Kích thước embedding vĩ độ'),
    ('long_len', 'Kích thước embedding kinh độ'),
    ('cat_dim', 'Chiều embedding category'),
    ('poi_dim', 'Chiều embedding POI (GlobalGraphNet, UserGraphNet)'),
    ('gps_dim', 'Chiều embedding GPS'),
    ('gcn_channel', 'Số channel GCN'),
    ('graph_out_dim', 'Chiều đầu ra của 3 mạng đồ thị, PHẢI bằng 1024 (embed_dim của Transformer)'),
    ('global_graph_layers', 'Số lớp GCN trong GlobalGraphNet'),
    ('global_dist_layers', 'Số lớp GCN trong GlobalDistNet'),
    ('user_graph_layers', 'Số lớp GCN trong UserGraphNet'),
    ('embed_size_user', 'Chiều embedding user trong UserHistoryNet'),
    ('embed_size_poi', 'Chiều embedding POI trong UserHistoryNet, PHẢI bằng 100 (Transformer cố định in_dim = 100 * neighbor_len)'),
    ('embed_size_cat', 'Chiều embedding category trong UserHistoryNet'),
    ('embed_size_hour', 'Chiều embedding giờ trong UserHistoryNet'),
    ('hid_dim', 'Hidden size của GRU/LSTM trong UserHistoryNet'),
    ('lstm_layers', 'Số lớp GRU/LSTM trong UserHistoryNet'),
]
for _name, _help in REQUIRED_INT:
    parser.add_argument('--' + _name, type=int, required=True, help=_help)
# Tự suy ra từ dữ liệu nếu không truyền
parser.add_argument('--node_len', type=int, default=None, help='Số node (đã pad) của đồ thị user; mặc định lấy từ dataset')
parser.add_argument('--global_dist_features', type=int, default=None, help='Số cột của global_dist.x; mặc định lấy từ dữ liệu')
parser.add_argument('--neighbor_len', type=int, default=None, help='Số hàng xóm của p_last; mặc định = global_dist_features // 2')
parser.add_argument('--attention_layers', type=int, default=1, help='Truyền vào TransformerModel (class hiện không dùng giá trị này)')
# Các tham số cũ được giữ lại để lệnh chạy cũ không lỗi, script không dùng
parser.add_argument('--user_dim', type=int, default=None, help='(không dùng)')
parser.add_argument('--history_out_dim', type=int, default=None, help='(không dùng, history_out_dim = poi_len + 1)')
parser.add_argument('--hidden_size', type=int, default=None, help='(không dùng, dùng hid_dim)')
parser.add_argument('--lr_scheduler_factor', type=float, default=0.1, help='(không dùng, đang dùng StepLR)')
parser.add_argument('--dropout', type=float, default=0.5, help='Dropout của Transformer')
parser.add_argument('--tran_head', type=int, default=4, help='Số head của Transformer')
parser.add_argument('--tran_hid', type=int, default=1024, help='Chiều FFN của Transformer (tài liệu: 1024)')
parser.add_argument('--tran_layers', type=int, default=3, help='Số lớp Transformer')
parser.add_argument('--epochs', type=int, default=100, help='Số epoch')
parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
parser.add_argument('--weight_decay', type=float, default=0, help='Weight decay')
parser.add_argument('--data_name', type=str, default='Yelp', help='Tên bộ dữ liệu')
parser.add_argument('--checkin_path', type=str, default=None,
                    help="CSV check-in TẬP TRAIN (cột user, poi, sentiment); mặc định ./processed/<data_name>/checkin_train.csv")
parser.add_argument('--s_value', type=int, default=1, help='1: chỉ đếm sentiment = 1; -1: đếm tất cả (mốc v0\')')
parser.add_argument('--no_freq', action='store_true', help='Không ghi freq vào cột 2 (dùng cho model GUGEN gốc)')
parser.add_argument('--model_file', type=str, default='Model_v1_1', help='Tên file model (không có .py): Model_v1_1 | Model_v1_2 | Model_v1_3 | file GUGEN gốc')
parser.add_argument('--gpu_num', type=int, default=0, help='GPU dùng để train')
parser.add_argument('--seed', type=int, default=1000, help='Random seed')
parser.add_argument('--tag', type=str, default=None, help='Tên lần chạy dùng đặt tên log/checkpoint/kết quả; mặc định <model_file>_<s>_seed<seed>')

KS = (5, 10, 20)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_data():
    global train_len, val_len, test_len, node_len
    # freq luôn đếm từ CSV TẬP TRAIN (load_freq có cache nên chỉ đọc CSV một lần); --no_freq thì không đụng cột 2
    ck = None if no_freq else checkin_path
    train_dataset = PoiDataset(data_name, data_type='train', checkin_path=ck, s_value=s_value)
    val_dataset = PoiDataset(data_name, data_type='val', checkin_path=ck, s_value=s_value)
    test_dataset = PoiDataset(data_name, data_type='test', checkin_path=ck, s_value=s_value)
    if node_len is None:
        node_len = train_dataset.max_graph_node
    elif node_len != train_dataset.max_graph_node:
        raise ValueError('node_len={} không khớp max_graph_node={} của dataset'.format(node_len, train_dataset.max_graph_node))
    # val/test có thể có max_graph_node khác train -> pad_graph của từng dataset dùng max riêng, phải khớp nhau
    for name, ds in (('val', val_dataset), ('test', test_dataset)):
        if ds.max_graph_node != train_dataset.max_graph_node:
            raise ValueError('max_graph_node của {} ({}) khác train ({})'.format(name, ds.max_graph_node, train_dataset.max_graph_node))
    # Train: shuffle có seed để tái lập được; val/test: giữ nguyên thứ tự
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, generator=g)
    val_loader = data.DataLoader(dataset=val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = data.DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    train_len, val_len, test_len = len(train_loader), len(val_loader), len(test_loader)
    print(train_len, val_len, test_len)
    return train_loader, val_loader, test_loader


def load_global_graph():
    with open('./processed/{}/global_graph_data.pkl'.format(data_name), 'rb') as f:
        graph_data = pickle.load(f)
    with open('./processed/{}/global_dist_data.pkl'.format(data_name), 'rb') as f:
        dist_data = pickle.load(f)
    with open('./processed/{}/global_graph_weight_data.pkl'.format(data_name), 'rb') as f:
        graph_weight_data = pickle.load(f)
    with open('./processed/{}/global_dist_weight_data.pkl'.format(data_name), 'rb') as f:
        dist_weight_data = pickle.load(f)
    # Ghi freq_g (đếm trên tập train, theo s_value) vào cột 2 của đồ thị toàn cục
    if not no_freq:
        _, freq_g = load_freq(checkin_path, s_value)
        graph_data.x = fill_global_freq(graph_data.x, freq_g)
    return graph_data, graph_weight_data.float(), dist_data, dist_weight_data.float()


def check_global_graph(global_graph, global_dist):
    """Kiểm tra kích thước đồ thị khớp tham số; suy ra global_dist_features và neighbor_len nếu chưa truyền"""
    global global_dist_features, neighbor_len
    n_nodes = global_graph.x.shape[0]
    if n_nodes != poi_len:
        raise ValueError('poi_len={} nhưng global graph có {} node'.format(poi_len, n_nodes))
    if global_dist.x.shape[0] != n_nodes:
        raise ValueError('global_dist có {} node, khác global graph ({})'.format(global_dist.x.shape[0], n_nodes))
    if global_dist_features is None:
        global_dist_features = global_dist.x.shape[1]
    elif global_dist_features != global_dist.x.shape[1]:
        raise ValueError('global_dist_features={} nhưng global_dist.x có {} cột'.format(global_dist_features, global_dist.x.shape[1]))
    if neighbor_len is None:
        neighbor_len = global_dist_features // 2
    elif neighbor_len > global_dist_features // 2:
        raise ValueError('neighbor_len={} lớn hơn số hàng xóm trong global_dist ({})'.format(neighbor_len, global_dist_features // 2))


def get_dist_mask(global_dist):
    mask = []
    for i in range(global_dist.x.shape[1] // 2):
        mask.append(True)
        mask.append(False)
    mask = torch.Tensor(mask).reshape(1, -1)
    mask = mask.repeat(global_dist.x.shape[0], 1)
    return mask.bool()


def build_neighbor_table(global_graph, global_dist):
    """Bảng tra POI id -> neighbor_len POI hàng xóm, lấy từ global_dist.x (các cột chẵn là POI id, cột lẻ là khoảng cách).
    Giả định: hàng i của global_dist.x ứng với node i của global_graph, và các hàng xóm đã xếp từ gần đến xa.
    """
    ids = global_graph.x[:, 0].long()
    if int(ids.max()) > poi_len:
        raise ValueError('POI id lớn nhất ({}) vượt poi_len ({})'.format(int(ids.max()), poi_len))
    neighbors = global_dist.x[:, 0::2][:, :neighbor_len].long()
    table = torch.zeros(poi_len + 1, neighbor_len, dtype=torch.long)
    table[ids] = neighbors
    return table


def run_batch(batch, models, graphs, neighbor_table, dist_mask):
    """Forward một batch, dùng chung cho train và đánh giá. Trả về (y_pred, y, lengths)"""
    global_graph_model, global_dist_model, user_graph_model, user_history_model, transformer = models
    global_graph, global_graph_weight, global_dist, global_dist_weight = graphs
    history_feature, y, lengths, user_graph, user_graph_edges, user_graph_weight = batch
    b_len = history_feature.shape[0]
    history_feature = history_feature.to(device)
    y = y.to(device)
    user_graph = user_graph.to(device)
    user_graph_edges = user_graph_edges.to(device)
    user_graph_weight = user_graph_weight.to(device)
    # [Sửa] Hàng xóm của POI hiện tại ở TỪNG bước (cột 1 của history_feature là POI id): bước t chỉ dùng hàng xóm của x_t.
    # Bản cũ dùng hàng xóm của POI cuối cho mọi bước -> khi train, bước áp chót thấy hàng xóm của chính nhãn cần đoán.
    # Vị trí đệm có POI id 0 -> hàng 0 của bảng (toàn 0); không ảnh hưởng vì bị bỏ qua khi tính loss và bị mặt nạ nhân quả che.
    neighbor = neighbor_table[history_feature[:, :, 1].long()]
    global_graph_feature = global_graph_model(global_graph, global_graph_weight)
    global_dist_feature = global_dist_model(global_dist, dist_mask, global_dist_weight)
    user_graph_feature = user_graph_model(user_graph, user_graph_edges, user_graph_weight)
    user_history_feature, embed_neighbor = user_history_model(history_feature, neighbor)
    if embed_neighbor.shape[1] != history_feature.shape[1]:
        raise RuntimeError('UserHistoryNet chưa hỗ trợ hàng xóm theo từng bước (cần embed_neighbor dạng (B, L, ...)). '
                           'Với GUGEN gốc hãy dùng Model_gugen_goc.py (đã vá); file model khác thì sửa UserHistoryNet.forward và TransformerModel.forward giống Model_v1_x.py')
    seq_len = user_history_feature.shape[1]
    global_graph_feature = global_graph_feature.repeat(b_len, seq_len, 1)
    global_dist_feature = global_dist_feature.repeat(b_len, seq_len, 1)
    user_graph_feature = user_graph_feature.reshape(b_len, 1, -1).repeat(1, seq_len, 1)
    # TransformerModel.forward không dùng src_mask nên truyền None
    y_pred = transformer(user_history_feature, global_graph_feature, global_dist_feature, user_graph_feature, None, embed_neighbor)
    return y_pred, y, lengths


def train():
    if embed_size_poi != 100:
        raise ValueError('embed_size_poi phải bằng 100 vì TransformerModel cố định in_dim = 100 * neighbor_len')
    if graph_out_dim != 1024:
        raise ValueError('graph_out_dim phải bằng 1024 (embed_dim của Transformer)')
    train_loader, val_loader, test_loader = load_data()
    global_graph, global_graph_weight, global_dist, global_dist_weight = load_global_graph()
    check_global_graph(global_graph, global_dist)
    dist_mask = get_dist_mask(global_dist).to(device)
    neighbor_table = build_neighbor_table(global_graph, global_dist).to(device)
    global_graph = global_graph.to(device)
    global_graph_weight = global_graph_weight.to(device)
    global_dist = global_dist.to(device)
    global_dist_weight = global_dist_weight.to(device)
    graphs = (global_graph, global_graph_weight, global_dist, global_dist_weight)

    global_graph_model = GlobalGraphNet(cat_len=cat_len + 1, poi_len=poi_len + 1, cat_dim=cat_dim, poi_dim=poi_dim, gps_dim=gps_dim,
                                        gcn_channel=gcn_channel, gcn_layers=global_graph_layers, graph_out_dim=graph_out_dim,
                                        lat_len=lat_len, long_len=long_len)
    global_dist_model = GlobalDistNet(poi_dim=poi_dim // 2, poi_len=poi_len + 1, graph_features=global_dist_features,
                                      gcn_channel=gcn_channel, gcn_layers=global_dist_layers, graph_out_dim=graph_out_dim)
    user_graph_model = UserGraphNet(cat_len=cat_len + 1, poi_len=poi_len + 1, node_len=node_len, cat_dim=cat_dim, poi_dim=poi_dim,
                                    gps_dim=gps_dim, gcn_channel=gcn_channel, gcn_layers=user_graph_layers, graph_out_dim=graph_out_dim,
                                    lat_len=lat_len, long_len=long_len)
    user_history_model = UserHistoryNet(cat_len=cat_len + 1, poi_len=poi_len + 1, user_len=user_len + 1, embed_size_user=embed_size_user,
                                        embed_size_poi=embed_size_poi, embed_size_cat=embed_size_cat, embed_size_hour=embed_size_hour,
                                        hidden_size=hid_dim, lstm_layers=lstm_layers, history_out_dim=poi_len + 1)
    # neighobr_len: đúng chính tả tên tham số trong model
    transformer = TransformerModel(embed_dim=1024, dropout=dropout, tran_head=tran_head, tran_hid=tran_hid, tran_layers=tran_layers,
                                   poi_len=poi_len + 1, attention_layers=attention_layers, neighobr_len=neighbor_len)
    models = (global_graph_model, global_dist_model, user_graph_model, user_history_model, transformer)
    for m in models:
        m.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam([p for m in models for p in m.parameters()], lr=lr, weight_decay=weight_decay)
    stepLR = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    best_mrr, best_epoch = -1.0, -1
    for epoch in range(epochs):
        # Phải gọi train() lại mỗi epoch vì evaluate() chuyển model sang eval()
        for m in models:
            m.train()
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            y_pred, y, _ = run_batch(batch, models, graphs, neighbor_table, dist_mask)
            loss = criterion(y_pred.transpose(1, 2), y)
            loss.backward()
            optimizer.step()
            sys.stdout.write("\rTRAINDATE:  Epoch:{}\t\t loss:{}\t res train:{}".format(epoch, loss.item(), train_len - step))
        # Chọn epoch theo MRR trên tập VAL (không dùng test để chọn)
        val_res = evaluate('VAL epoch {}'.format(epoch), val_loader, criterion, models, graphs, neighbor_table, dist_mask)
        if val_res['mrr'] > best_mrr:
            best_mrr, best_epoch = val_res['mrr'], epoch
            save_model(models)
        stepLR.step()

    # Nạp lại checkpoint tốt nhất theo val rồi đo test đúng một lần
    load_model(models)
    test_res = evaluate('TEST (best epoch {})'.format(best_epoch), test_loader, criterion, models, graphs, neighbor_table, dist_mask)
    save_results(best_epoch, best_mrr, test_res)


@torch.no_grad()
def evaluate(title, loader, criterion, models, graphs, neighbor_table, dist_mask):
    """ACC@K, MAP@K, MRR ở bước cuối của mỗi chuỗi. Cộng dồn theo mẫu rồi chia tổng số mẫu (không trung bình theo batch).
    Với một POI đích: MAP@K = 1/rank nếu rank <= K, ngược lại 0 (định nghĩa chuẩn của GETNext/GUGEN).
    MRR tính trên toàn bộ danh sách xếp hạng, không cắt ở K.
    """
    for m in models:
        m.eval()
    hits = {k: 0.0 for k in KS}
    ap = {k: 0.0 for k in KS}
    rr, n, loss_sum = 0.0, 0, 0.0
    for batch in loader:
        y_pred, y, lengths = run_batch(batch, models, graphs, neighbor_table, dist_mask)
        b = len(lengths)
        loss_sum += criterion(y_pred.transpose(1, 2), y).item() * b
        idx = torch.arange(b, device=y_pred.device)
        last = (lengths - 1).to(y_pred.device)
        logits = y_pred[idx, last].clone()
        logits[:, 0] = float('-inf')                 # class 0 là padding, không được tham gia xếp hạng
        target = y[idx, last]
        target_score = logits.gather(1, target[:, None])
        rank = (logits > target_score).sum(dim=1) + 1   # hạng 1-based của POI đích
        rank_f = rank.float()
        rr += (1.0 / rank_f).sum().item()
        for k in KS:
            hit = rank <= k
            hits[k] += hit.sum().item()
            ap[k] += (hit.float() / rank_f).sum().item()
        n += b
    res = {'loss': loss_sum / n, 'mrr': rr / n}
    for k in KS:
        res['acc@{}'.format(k)] = hits[k] / n
        res['map@{}'.format(k)] = ap[k] / n
    mess = "\r{}: ".format(title) + "\t".join("{}:{:.4f}".format(k, v) for k, v in res.items())
    print(mess)
    logger.info(str(mess))
    return res


def _ckpt_path(name):
    return os.path.join(model_path, '{}_{}_parameter_{}.pkl'.format(name, data_name, test_key))


MODEL_NAMES = ['global_graph_model', 'global_dist_model', 'user_graph_model', 'user_history_model', 'transformer']


def save_model(models):
    for name, model in zip(MODEL_NAMES, models):
        torch.save(model.state_dict(), _ckpt_path(name))


def load_model(models):
    for name, model in zip(MODEL_NAMES, models):
        model.load_state_dict(torch.load(_ckpt_path(name), map_location=device))


def save_results(best_epoch, best_val_mrr, test_res):
    """Ghi kết quả của một lần chạy ra JSON để tổng hợp theo seed/cấu hình"""
    os.makedirs('./results', exist_ok=True)
    out = {'data_name': data_name, 'model_file': args.model_file, 's_value': args.s_value, 'no_freq': no_freq,
           'seed': seed, 'best_epoch': best_epoch, 'val_mrr': best_val_mrr, 'test': test_res}
    path = './results/{}_{}.json'.format(data_name, test_key)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    logger.info('Đã ghi kết quả: ' + path)
    print('Đã ghi kết quả:', path)


def set_logger():
    global logger
    log_path = './run_log'
    if not os.path.exists(log_path):
        os.makedirs(log_path)
    logger.setLevel(level=logging.INFO)
    handler = logging.FileHandler(os.path.join(log_path, log_save.format(data_name, test_key)))
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)


if __name__ == '__main__':
    train_len = 0
    val_len = 0
    test_len = 0
    log_save = 'run_{}_log_{}.log'
    args = parser.parse_args()
    # Chọn phiên bản model theo --model_file
    _M = importlib.import_module(args.model_file)
    GlobalGraphNet, GlobalDistNet, UserGraphNet = _M.GlobalGraphNet, _M.GlobalDistNet, _M.UserGraphNet
    UserHistoryNet, TransformerModel = _M.UserHistoryNet, _M.TransformerModel
    #  global parameters
    seed = args.seed
    set_seed(seed)
    gpu_num = args.gpu_num
    device = torch.device('cuda', gpu_num) if torch.cuda.is_available() else torch.device('cpu')
    data_name = args.data_name
    # sentiment: s_value = 1 hoặc None = đếm tất cả (mốc v0')
    s_value = None if args.s_value < 0 else args.s_value
    no_freq = args.no_freq
    s_name = 'nofreq' if no_freq else ('all' if s_value is None else 's{}'.format(s_value))
    checkin_path = args.checkin_path or './processed/{}/checkin_train.csv'.format(data_name)
    if not no_freq and not os.path.isfile(checkin_path):
        raise FileNotFoundError('Không thấy CSV check-in tập train: ' + checkin_path)
    # Tên lần chạy: phân biệt theo model, s_value và seed để các lần chạy không ghi đè log/checkpoint/kết quả của nhau
    test_key = args.tag or '{}_{}_seed{}'.format(args.model_file, s_name, seed)
    # model parameters
    cat_len = args.cat_len
    poi_len = args.poi_len
    user_len = args.user_len
    lat_len = args.lat_len
    long_len = args.long_len
    cat_dim = args.cat_dim
    poi_dim = args.poi_dim
    gps_dim = args.gps_dim
    gcn_channel = args.gcn_channel
    graph_out_dim = args.graph_out_dim
    node_len = args.node_len                          # None thì lấy từ dataset trong load_data()
    global_dist_features = args.global_dist_features  # None thì lấy từ dữ liệu trong check_global_graph()
    neighbor_len = args.neighbor_len                  # None thì = global_dist_features // 2
    attention_layers = args.attention_layers
    global_graph_layers = args.global_graph_layers
    global_dist_layers = args.global_dist_layers
    user_graph_layers = args.user_graph_layers
    embed_size_user = args.embed_size_user
    embed_size_poi = args.embed_size_poi
    embed_size_cat = args.embed_size_cat
    embed_size_hour = args.embed_size_hour
    lstm_layers = args.lstm_layers
    hid_dim = args.hid_dim
    dropout = args.dropout
    tran_head = args.tran_head
    tran_hid = args.tran_hid
    tran_layers = args.tran_layers
    # train parameters
    lr = args.lr
    batch_size = args.batch_size
    weight_decay = args.weight_decay
    epochs = args.epochs
    print(args)
    # ----------------------------------------------------------------------------- #
    logger = logging.getLogger(__name__)
    set_logger()
    logger.info(str(args))
    model_path = './model'
    if not os.path.exists(model_path):
        os.makedirs(model_path)
    train()
