"""GCNConv, GATConv, GraphNorm và khối residual, tính bằng ma trận thưa CSR.

Cùng công thức với torch_geometric (test_v2.py so từng giá trị và gradient), nhưng nhanh hơn 2-6 lần và tốn ít hơn 8 lần bộ nhớ
trên đồ thị toàn cục của Yelp, vì không tạo ma trận (số cạnh x số kênh). G_g và G_st phải tính lại ở MỌI bước train nên đây
là phần quyết định thời gian chạy.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Adj:
    """Các cạnh src -> dst (khuyên cũ được thay bằng đúng một khuyên mỗi nút), xếp theo dst để dùng làm CSR"""

    def __init__(self, edge_index, n):
        src, dst = edge_index
        keep, loop = src != dst, torch.arange(n, device=src.device)
        src, dst = torch.cat([src[keep], loop]), torch.cat([dst[keep], loop])
        order = torch.argsort(dst * n + src)
        self.n, self.src, self.dst = n, src[order], dst[order]
        degree = torch.bincount(self.dst, minlength=n)
        self.ptr = F.pad(degree.cumsum(0), (1, 0))
        # Chuyển vị, dùng cho lan truyền ngược
        self.t_order = torch.argsort(self.src * n + self.dst)
        self.t_ptr = F.pad(torch.bincount(self.src, minlength=n).cumsum(0), (1, 0))
        self.t_col = self.dst[self.t_order]
        self.gcn_weight = (degree[self.src] * degree[self.dst]).double().rsqrt()     # chuẩn hóa đối xứng của GCNConv


class Propagate(torch.autograd.Function):
    """out[dst] = tổng value[cạnh] * h[src]"""

    @staticmethod
    def forward(ctx, value, h, adj):
        ctx.adj = adj
        ctx.save_for_backward(value, h)
        return torch.sparse_csr_tensor(adj.ptr, adj.src, value, (adj.n, adj.n)) @ h

    @staticmethod
    def backward(ctx, grad):
        adj, (value, h) = ctx.adj, ctx.saved_tensors
        d_value = d_h = None
        if ctx.needs_input_grad[0]:
            # d_value[cạnh] = grad[dst] . h[src]: chỉ tính tích vô hướng ở đúng các ô có cạnh
            pattern = torch.sparse_csr_tensor(adj.ptr, adj.src, torch.zeros_like(value), (adj.n, adj.n))
            d_value = torch.sparse.sampled_addmm(pattern, grad, h.T, beta=0.0).values()
        if ctx.needs_input_grad[1]:
            d_h = torch.sparse_csr_tensor(adj.t_ptr, adj.t_col, value[adj.t_order], (adj.n, adj.n)) @ grad
        return d_value, d_h, None


class GCNConv(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.bias = nn.Parameter(torch.zeros(d_out))
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, adj):
        return self.propagate(self.lin(x), adj)

    def propagate(self, h, adj):
        return Propagate.apply(adj.gcn_weight.to(h.dtype), h, adj) + self.bias


class GATConv(nn.Module):
    """Một head, giống mặc định của torch_geometric"""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.att_src, self.att_dst = nn.Parameter(torch.empty(1, d_out)), nn.Parameter(torch.empty(1, d_out))
        self.bias = nn.Parameter(torch.zeros(d_out))
        for p in (self.lin.weight, self.att_src, self.att_dst):
            nn.init.xavier_uniform_(p)

    def forward(self, x, adj):
        h = self.lin(x)
        e = F.leaky_relu((h @ self.att_src[0])[adj.src] + (h @ self.att_dst[0])[adj.dst], 0.2)
        # softmax trên các cạnh đi vào cùng một nút
        top = e.new_full((adj.n,), float('-inf')).scatter_reduce(0, adj.dst, e.detach(), 'amax')
        e = (e - top[adj.dst]).exp()
        alpha = e / e.new_zeros(adj.n).index_add(0, adj.dst, e)[adj.dst]
        return Propagate.apply(alpha, h, adj) + self.bias


class NormOneGraph(torch.autograd.Function):
    """GraphNorm khi chỉ có một đồ thị: y = x - s * mean(x), out = w * y / sqrt(mean(y^2) + eps) + b.
    Đạo hàm viết tay để chỉ giữ lại y, thay vì mọi kết quả trung gian"""

    @staticmethod
    def forward(ctx, x, weight, bias, mean_scale, eps):
        mean = x.mean(0)
        y = x - mean * mean_scale
        std = (torch.linalg.vector_norm(y, dim=0).square() / len(x) + eps).sqrt()
        ctx.save_for_backward(y, weight, mean_scale, mean, std)
        return torch.addcmul(bias, y, weight / std)

    @staticmethod
    def backward(ctx, grad):
        y, weight, mean_scale, mean, std = ctx.saved_tensors
        n, d_bias, q = len(y), grad.sum(0), (grad * y).sum(0)
        a, b = weight / std, -q * weight / (n * std ** 3)       # dL/dy = a * grad + b * y
        total = a * d_bias + b * y.sum(0)                       # tổng theo cột của dL/dy
        d_x = torch.addcmul(-mean_scale * total / n, grad, a).addcmul_(y, b)
        return d_x, q / std, d_bias, -mean * total, None


class GraphNorm(nn.Module):
    """Chuẩn hóa theo từng đồ thị; batch = chỉ số đồ thị của mỗi nút, None nếu chỉ có một đồ thị"""

    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight, self.bias, self.mean_scale = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d)), nn.Parameter(torch.ones(d))

    def forward(self, x, batch=None, n_graphs=1):
        if batch is None:
            return NormOneGraph.apply(x, self.weight, self.bias, self.mean_scale, self.eps)
        count = torch.bincount(batch, minlength=n_graphs).clamp(min=1)[:, None]

        def mean(v):
            return (v.new_zeros(n_graphs, v.shape[1]).index_add(0, batch, v) / count)[batch]
        x = x - mean(x) * self.mean_scale
        return self.weight * x / (mean(x * x) + self.eps).sqrt() + self.bias


class ResidualUnit(nn.Module):
    """Khối GCN residual, công thức (13)-(14) của paper GUGEN / (14)-(15) của tài liệu đề xuất"""

    def __init__(self, d):
        super().__init__()
        self.gcn, self.gat = GCNConv(d, d), GATConv(d, d)
        self.norm1, self.norm2 = GraphNorm(d), GraphNorm(d)

    def forward(self, x, adj, batch=None, n_graphs=1):
        h = x + F.leaky_relu(self.norm1(self.gcn(x, adj), batch, n_graphs))
        return x + F.leaky_relu(self.norm2(self.gat(h, adj), batch, n_graphs))
