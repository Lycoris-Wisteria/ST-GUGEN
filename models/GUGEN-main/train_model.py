"""Huấn luyện và đánh giá GUGEN.

Cách chạy (đứng ở thư mục chứa ./processed, tức là "DS317 - Models"):
    python GUGEN-main/train_model.py --data_name Yelp --seed 1
Siêu tham số mặc định lấy theo paper GUGEN; kích thước dữ liệu (số POI, user, category...) tự suy ra từ ./processed/<data_name>/.
Quy trình: train -> chọn epoch theo MRR trên VAL -> nạp lại checkpoint tốt nhất -> đo TEST một lần -> ghi ./results/*.json.

[Sửa] so với bản gốc (./bản gốc trước khi sửa/train_model.py):
  Lỗi làm code không chạy:
  - Tham số default='' với type=int nên argparse báo lỗi -> đặt mặc định theo paper.
  - GlobalDistNet thiếu gcn_channel; TransformerModel thiếu attention_layers, neighobr_len; UserHistoryNet thiếu neighbor.
  - gpu_num mặc định là 7 -> GPU 0, không có GPU thì chạy CPU.
  Lỗi làm sai kết quả:
  - Chọn model bằng TEST, và điều kiện lưu chỉ xét batch cuối -> chọn theo MRR trên VAL, đo TEST một lần.
  - transformer.train() không được gọi lại sau khi đánh giá nên dropout của Transformer tắt từ epoch thứ 2.
  - Dữ liệu train xếp theo user và không trộn -> trộn theo seed.
  - Độ đo là trung bình của trung bình batch, lớp 0 (padding) cũng được xếp hạng -> tính theo từng mẫu, loại lớp 0.
  - Loss NaN vẫn train tiếp, và khi đầu ra là NaN thì mọi mẫu bị tính hạng 1 (MRR = 1.0) -> dừng và báo lỗi.
  Lỗi làm chậm: bỏ CUDA_LAUNCH_BLOCKING=1 và retain_graph=True; bản trong Model.py không còn tràn GPU 8 GB với Yelp.
"""
import os
import sys
import json
import torch
import ctypes
import random
import logging
import argparse
import numpy as np
import torch.nn as nn
import torch.utils.data as data
from utils import PoiDataset, collate_fn, load_pickle, load_user_graphs
from Model import GlobalGraphNet, GlobalDistNet, UserGraphNet, UserHistoryNet, TransformerModel

KS = (1, 5, 10, 20)
GRAPH_DIM = 1024        # Model.py cố định chiều đặc trưng đồ thị / d_model của Transformer
NEIGHBOR_EMB = 100      # Model.py cố định in_dim = 100 * neighbor_len
ROOT = './processed'

parser = argparse.ArgumentParser(description='GUGEN', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--data_name', type=str, default='Yelp', help='Thư mục con trong ./processed')
parser.add_argument('--neighbor_len', type=int, default=20, help='Số POI hàng xóm, đọc từ poi_data/poi_neighbor_<n>.pkl')
parser.add_argument('--cat_dim', type=int, default=200, help='Chiều embedding category trong đồ thị')
parser.add_argument('--poi_dim', type=int, default=100, help='Chiều embedding POI trong đồ thị')
parser.add_argument('--gps_dim', type=int, default=200, help='Chiều embedding GPS (nửa cho lat, nửa cho lon)')
parser.add_argument('--gcn_channel', type=int, default=128, help='Số kênh GCN')
parser.add_argument('--global_graph_layers', type=int, default=5, help='Số khối GCN của G_g')
parser.add_argument('--global_dist_layers', type=int, default=4, help='Số khối GCN của G_d')
parser.add_argument('--user_graph_layers', type=int, default=3, help='Số khối GCN của G_u')
parser.add_argument('--embed_size_user', type=int, default=150, help='Chiều embedding user trong UserHistoryNet')
parser.add_argument('--embed_size_cat', type=int, default=200, help='Chiều embedding category trong UserHistoryNet')
parser.add_argument('--embed_size_hour', type=int, default=24, help='Chiều embedding giờ trong UserHistoryNet')
parser.add_argument('--hid_dim', type=int, default=128, help='Hidden size của GRU')
parser.add_argument('--lstm_layers', type=int, default=2, help='Số lớp GRU')
parser.add_argument('--dropout', type=float, default=0.5, help='Dropout của Transformer')
parser.add_argument('--tran_head', type=int, default=4, help='Số head của Transformer')
parser.add_argument('--tran_hid', type=int, default=1024, help='Chiều FFN của Transformer')
parser.add_argument('--tran_layers', type=int, default=3, help='Số lớp Transformer')
parser.add_argument('--epochs', type=int, default=100, help='Số epoch')
parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate, giảm một nửa sau mỗi 10 epoch')
parser.add_argument('--weight_decay', type=float, default=0, help='Weight decay')
parser.add_argument('--gpu_num', type=int, default=0, help='GPU dùng để train')
parser.add_argument('--seed', type=int, default=1000, help='Random seed')
parser.add_argument('--tag', type=str, default=None, help='Tên lần chạy; mặc định GUGEN_seed<seed>')
parser.add_argument('--max_steps', type=int, default=0, help='Chỉ chạy tối đa bấy nhiêu batch mỗi lượt train/val/test để thử code; 0 = chạy đủ')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_dist_mask(n_nodes, n_cols):
    """G_d.x xếp xen kẽ (POI, khoảng cách): cột chẵn là POI"""
    return (torch.arange(n_cols) % 2 == 0).repeat(n_nodes, 1)


def build_neighbor_table(neighbors, poi_len, n):
    """{POI: [(POI hàng xóm, khoảng cách), ...] gần -> xa} -> bảng (poi_len + 1, n); hàng 0 dành cho vị trí đệm"""
    table = torch.zeros(poi_len + 1, n, dtype=torch.long)
    for poi, items in neighbors.items():
        ids = [int(i[0]) for i in items[:n]]
        table[int(poi), :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return table


def run_batch(batch, models, graphs):
    """Forward một batch, dùng chung cho train và đánh giá"""
    global_graph_model, global_dist_model, user_graph_model, user_history_model, transformer = models
    global_graph, global_graph_weight, global_dist, global_dist_weight, dist_mask, neighbor_table = graphs
    x, y, lengths, user_graph, user_graph_edges, user_graph_weight = [t.to(device) for t in batch]
    b_len, seq_len = y.shape
    global_graph_feature = global_graph_model(global_graph, global_graph_weight).expand(b_len, seq_len, -1)
    global_dist_feature = global_dist_model(global_dist, dist_mask, global_dist_weight).expand(b_len, seq_len, -1)
    user_graph_feature = user_graph_model(user_graph, user_graph_edges, user_graph_weight).unsqueeze(1).expand(-1, seq_len, -1)
    # Hàng xóm của POI ở từng bước: bước t chỉ dùng x_t, không lộ POI phía sau
    user_history_feature, embed_neighbor = user_history_model(x, neighbor_table[x[:, :, 1]])
    src_mask = transformer.generate_square_subsequent_mask(seq_len).to(device)
    y_pred = transformer(user_history_feature, global_graph_feature, global_dist_feature, user_graph_feature, src_mask, embed_neighbor)
    return y_pred, y, lengths


def limited(loader):
    """--max_steps: cắt bớt số batch khi chỉ thử code"""
    for step, batch in enumerate(loader, 1):
        yield step, batch
        if args.max_steps and step >= args.max_steps:
            return


@torch.no_grad()
def evaluate(title, loader, criterion, models, graphs):
    """ACC@K, MAP@K (= 1/rank nếu rank <= K, ngược lại 0), MRR ở bước cuối mỗi quỹ đạo, trung bình theo mẫu"""
    for m in models:
        m.eval()
    ranks, loss_sum = [], 0.0
    for _, batch in limited(loader):
        y_pred, y, lengths = run_batch(batch, models, graphs)
        loss_sum += criterion(y_pred.transpose(1, 2), y).item() * len(y)
        idx = torch.arange(len(y), device=device)
        logits, target = y_pred[idx, lengths - 1], y[idx, lengths - 1]
        logits[:, 0] = float('-inf')    # lớp 0 là padding
        score = logits.gather(1, target[:, None])
        if not torch.isfinite(score).all():     # so sánh với NaN luôn False -> hạng 1 giả
            raise FloatingPointError('Đầu ra model là NaN/inf khi đánh giá')
        ranks.append((logits > score).sum(1) + 1)
    rank = torch.cat(ranks).double()
    res = {'loss': loss_sum / len(rank), 'mrr': (1 / rank).mean().item()}
    for k in KS:
        res['acc@{}'.format(k)] = (rank <= k).double().mean().item()
        res['map@{}'.format(k)] = ((rank <= k) / rank).mean().item()
    mess = '{}: '.format(title) + '  '.join('{}:{:.4f}'.format(k, v) for k, v in res.items())
    print('\r' + mess)
    logger.info(mess)
    return res


def train():
    user_graphs, node_len = load_user_graphs(ROOT, args.data_name)
    sets = {s: PoiDataset(args.data_name, s, user_graphs, ROOT) for s in ('train', 'val', 'test')}
    empty = [s for s, d in sets.items() if len(d) == 0]
    if empty:
        raise ValueError('Tập {} rỗng: cần đủ train/val/test để chọn epoch theo VAL (xem Graph/README.md)'.format(empty))
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    loaders = {s: data.DataLoader(d, batch_size=args.batch_size, collate_fn=collate_fn, shuffle=s == 'train',
                                  generator=gen if s == 'train' else None) for s, d in sets.items()}

    folder = os.path.join(ROOT, args.data_name)
    global_graph, global_graph_weight, global_dist, global_dist_weight = [
        load_pickle(os.path.join(folder, f + '.pkl')).to(device)
        for f in ('global_graph_data', 'global_graph_weight_data', 'global_dist_data', 'global_dist_weight_data')]
    # Kích thước suy ra từ dữ liệu
    poi_len, dist_cols = global_dist.x.shape
    cat_len, lat_max, long_max = [int(global_graph.x[:, c].max()) for c in (1, 3, 4)]
    user_len = max(user_graphs)
    if global_graph.x.shape[0] != poi_len or int(global_graph.x[:, 0].max()) != poi_len:
        raise ValueError('G_g phải có đủ {} POI, id từ 1 đến {}'.format(poi_len, poi_len))
    neighbors = load_pickle(os.path.join(folder, 'poi_data', 'poi_neighbor_{}.pkl'.format(args.neighbor_len)))
    graphs = (global_graph, global_graph_weight.float(), global_dist, global_dist_weight.float(),
              get_dist_mask(poi_len, dist_cols).to(device), build_neighbor_table(neighbors, poi_len, args.neighbor_len).to(device))
    sizes = dict(poi_len=poi_len, user_len=user_len, cat_len=cat_len, lat_len=lat_max + 1, long_len=long_max + 1, node_len=node_len,
                 **{'n_' + s: len(d) for s, d in sets.items()})
    print(sizes)
    logger.info(str(sizes))

    shared = dict(cat_len=cat_len + 1, poi_len=poi_len + 1, cat_dim=args.cat_dim, poi_dim=args.poi_dim, gps_dim=args.gps_dim,
                  gcn_channel=args.gcn_channel, graph_out_dim=GRAPH_DIM, lat_len=lat_max + 1, long_len=long_max + 1)
    models = (
        GlobalGraphNet(gcn_layers=args.global_graph_layers, **shared),
        GlobalDistNet(poi_dim=args.poi_dim // 2, poi_len=poi_len + 1, graph_features=dist_cols, gcn_channel=args.gcn_channel,
                      gcn_layers=args.global_dist_layers, graph_out_dim=GRAPH_DIM),
        UserGraphNet(gcn_layers=args.user_graph_layers, node_len=node_len, **shared),
        UserHistoryNet(cat_len=cat_len + 1, poi_len=poi_len + 1, user_len=user_len + 1, embed_size_user=args.embed_size_user,
                       embed_size_poi=NEIGHBOR_EMB, embed_size_cat=args.embed_size_cat, embed_size_hour=args.embed_size_hour,
                       hidden_size=args.hid_dim, lstm_layers=args.lstm_layers, history_out_dim=poi_len + 1),
        TransformerModel(embed_dim=GRAPH_DIM, dropout=args.dropout, tran_head=args.tran_head, tran_hid=args.tran_hid,
                         tran_layers=args.tran_layers, poi_len=poi_len + 1, attention_layers=1, neighobr_len=args.neighbor_len))
    for m in models:
        m.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam([p for m in models for p in m.parameters()], lr=args.lr, weight_decay=args.weight_decay)
    step_lr = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    ckpt = os.path.join('./model', '{}_{}.pt'.format(args.data_name, test_key))
    best_mrr, best_epoch = -1.0, -1
    for epoch in range(args.epochs):
        for m in models:    # evaluate() đã chuyển sang eval() nên phải bật lại cả 5 model
            m.train()
        for step, batch in limited(loaders['train']):
            optimizer.zero_grad()
            y_pred, y, _ = run_batch(batch, models, graphs)
            loss = criterion(y_pred.transpose(1, 2), y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Loss là {} ở epoch {}, batch {}'.format(loss.item(), epoch, step))
            loss.backward()
            optimizer.step()
            if step % 20 == 0:
                sys.stdout.write('\rEpoch {}  batch {}/{}  loss {:.4f}'.format(epoch, step, len(loaders['train']), loss.item()))
        val = evaluate('VAL epoch {}'.format(epoch), loaders['val'], criterion, models, graphs)
        if val['mrr'] > best_mrr:
            best_mrr, best_epoch = val['mrr'], epoch
            torch.save([m.state_dict() for m in models], ckpt)
        step_lr.step()

    for m, state in zip(models, torch.load(ckpt, map_location=device)):
        m.load_state_dict(state)
    test = evaluate('TEST (epoch {})'.format(best_epoch), loaders['test'], criterion, models, graphs)
    path = './results/{}_{}.json'.format(args.data_name, test_key)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'sizes': sizes, 'best_epoch': best_epoch, 'val_mrr': best_mrr, 'test': test}, f, indent=2)
    print('Đã ghi kết quả:', path)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    args = parser.parse_args()
    set_seed(args.seed)
    device = torch.device('cuda', args.gpu_num) if torch.cuda.is_available() else torch.device('cpu')
    test_key = args.tag or 'GUGEN_seed{}'.format(args.seed)
    for d in ('./run_log', './model', './results'):
        os.makedirs(d, exist_ok=True)
    logging.basicConfig(filename='./run_log/run_{}_log_{}.log'.format(args.data_name, test_key), level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s', encoding='utf-8')
    logger = logging.getLogger(__name__)
    print(args)
    logger.info(str(args))
    train()
    # PyTorch trên Windows crash lúc thoát (0xC0000409) nếu đã train GRU nhiều lớp có dropout trên GPU, dù kết quả đã ghi xong.
    # Crash nằm ở bước gỡ thư viện CUDA nên phải dừng tiến trình trực tiếp mới có mã thoát 0
    sys.stdout.flush()
    if os.name == 'nt':
        ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(-1), 0)
