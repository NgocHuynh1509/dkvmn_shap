"""
Adapter đưa DKVMN-SHAP vào pykt-toolkit.

Quy ước pykt (batch dcur):
    qseqs, cseqs, rseqs, tseqs                     : bước 0 .. L-2
    shft_qseqs, shft_cseqs, shft_rseqs, shft_tseqs : bước 1 .. L-1
    masks  (B,L-1) : vị trí shift hợp lệ
    smasks (B,L-1) : vị trí được tính loss / đánh giá
ID trong pykt bắt đầu từ 0, nên adapter cộng 1 và đặt 0 cho padding.

use_time = False (mặc định): dữ liệu không có timestamp -> khoá nhánh thời gian
(không có người chơi time_gap, không tính thống kê thời gian, không đọc tseqs).
"""
import json

import torch
import torch.nn as nn

from .dkvmn_shap_core import DKVMNSHAP


class DKVMN_SHAP(nn.Module):
    def __init__(self, num_c, num_q, dim_s=64, size_m=20, beta=1.0, lam_rr=0.1,
                 lam_ent=0.01, k_rel=3, n_sel=32, n_coal=8, use_question=True,
                 use_time=False, emb_type="qid", emb_path="", pretrain_dim=768, **kwargs):
        super().__init__()
        self.model_name = "dkvmn_shap"
        self.emb_type = emb_type
        self.use_question = bool(use_question) and num_q > 0
        self.use_time = bool(use_time)
        self.n_item = num_q if self.use_question else num_c
        self.core = DKVMNSHAP(n_q=self.n_item, n_kc=num_c, n_slots=size_m,
                              d_k=dim_s, d_v=dim_s, d_h=dim_s, use_time=self.use_time)
        self.hp = dict(beta=beta, lam_rr=lam_rr, lam_ent=lam_ent,
                       k_rel=k_rel, n_sel=n_sel, n_coal=n_coal)
        self.diff_loaded = False
        self.register_buffer("diff_table", torch.zeros(self.n_item + 1))
        self.register_buffer("t_stats", torch.tensor([0.0, 1.0]))

    # ------------------------------------------------------------------
    @staticmethod
    def _full(dcur, a, b):
        return torch.cat([dcur[a][:, :1], dcur[b]], 1)

    def _has_time(self, dcur):
        """True nếu bật use_time VÀ batch có timestamp thật (không rỗng, không toàn 0)."""
        if not self.use_time:
            return False
        a, b = dcur.get("tseqs"), dcur.get("shft_tseqs")
        return (a is not None and b is not None and a.numel() > 0 and b.numel() > 0
                and a.abs().sum().item() > 0)

    def _prepare(self, dcur):
        m = dcur["masks"].bool()
        valid = torch.cat([m[:, :1], m], 1)                    # (B,L)
        sm = torch.cat([torch.zeros_like(m[:, :1]), dcur["smasks"].bool()], 1)

        c = self._full(dcur, "cseqs", "shft_cseqs").long()
        r = self._full(dcur, "rseqs", "shft_rseqs").float()
        if self.use_question:
            item = self._full(dcur, "qseqs", "shft_qseqs").long()
        else:
            item = c
        item = torch.where(valid, item + 1, torch.zeros_like(item))
        kc = torch.where(valid, c + 1, torch.zeros_like(c)).unsqueeze(-1)
        r = torch.where(valid, r, torch.zeros_like(r)).clamp(0, 1)

        d = self.diff_table[item]
        if self._has_time(dcur):
            ts = self._full(dcur, "tseqs", "shft_tseqs").double()
            gap = torch.zeros_like(ts)
            gap[:, 1:] = (ts[:, 1:] - ts[:, :-1]).clamp(min=0) / 1000.0  # ms -> giây
            dt = ((torch.log1p(gap) - self.t_stats[0]) / self.t_stats[1]).float()
            dt = torch.where(valid, dt, torch.zeros_like(dt))
        else:
            dt = torch.zeros_like(d)  # không dùng khi use_time=False
        return item, kc, r, d, dt, valid, sm

    # ------------------------------------------------------------------
    @torch.no_grad()
    def load_difficulty(self, path, is_correct_rate=True):
        """Nạp độ khó từ JSON {question_id gốc: giá trị}.
        is_correct_rate=True: giá trị là tỉ lệ làm đúng -> độ khó = 1 - giá trị.
        Câu không có trong file nhận 0 (= trung bình sau z-score)."""
        with open(path, encoding="utf-8") as f:
            raw = {int(k): float(v) for k, v in json.load(f).items()}
        dev = self.diff_table.device
        val = torch.full((self.n_item + 1,), float("nan"), device=dev)
        for qid, v in raw.items():
            if 0 <= qid + 1 <= self.n_item:
                val[qid + 1] = 1.0 - v if is_correct_rate else v
        known = ~torch.isnan(val)
        known[0] = False
        x = val[known]
        diff = torch.zeros_like(val)
        diff[known] = (x - x.mean()) / x.std().clamp(min=1e-6)
        self.diff_table.copy_(diff)
        self.diff_loaded = True
        return int(known.sum())

    @torch.no_grad()
    def fit_feature_stats(self, train_loader, prior=5.0):
        """Gọi MỘT LẦN trước khi train: tính bảng độ khó (và thống kê thời gian nếu use_time) từ tập train."""
        dev = self.diff_table.device
        cnt = torch.zeros(self.n_item + 1, device=dev)
        wrong = torch.zeros(self.n_item + 1, device=dev)
        s1 = s2 = n = 0.0
        for data in train_loader:
            dcur = {k: v.to(dev) for k, v in data.items() if torch.is_tensor(v)}
            item, _, r, _, _, valid, _ = self._prepare(dcur)
            it, rr = item[valid], r[valid]
            cnt.index_add_(0, it, torch.ones_like(rr))
            wrong.index_add_(0, it, 1 - rr)
            if self._has_time(dcur):
                ts = self._full(dcur, "tseqs", "shft_tseqs").double()
                gap = (ts[:, 1:] - ts[:, :-1]).clamp(min=0) / 1000.0
                x = torch.log1p(gap)[valid[:, 1:]]
                s1, s2, n = s1 + x.sum().item(), s2 + (x ** 2).sum().item(), n + x.numel()
        base = wrong.sum() / cnt.sum().clamp(min=1)
        diff = (wrong + prior * base) / (cnt + prior)
        diff = (diff - diff[1:].mean()) / diff[1:].std().clamp(min=1e-6)
        diff[0] = 0.0
        self.diff_table.copy_(diff)
        if self.use_time and n > 1:
            mean = s1 / n
            std = max((s2 / n - mean ** 2) ** 0.5, 1e-6)
            self.t_stats.copy_(torch.tensor([mean, std], device=dev))
        elif self.use_time:
            print("[dkvmn_shap] use_time=1 nhưng dữ liệu không có timestamp -> time_gap luôn = 0")

    def train_loss(self, dcur, rr_mask=None):
        """Trả về loss tổng (BCE + SHAP + RR + ENT) và dict các thành phần để log."""
        item, kc, r, d, dt, valid, sm = self._prepare(dcur)
        out = self.core(item, kc, r, d, dt, rr_mask=rr_mask, loss_mask=sm, **self.hp)
        return out["loss"], {k: float(out[k]) for k in ("task", "shap", "rr", "ent")}

    @torch.no_grad()
    def predict(self, dcur):
        """Xác suất cho các vị trí shift (B,L-1), cùng khuôn với DKVMN của pykt."""
        item, kc, r, d, dt, _, _ = self._prepare(dcur)
        _, prob = self.core.explain(item, kc, r, d, dt)
        return prob[:, 1:]

    @torch.no_grad()
    def explain(self, dcur):
        """phi (B,L-1,n) và tên người chơi, dùng để phân tích / vẽ biểu đồ."""
        item, kc, r, d, dt, _, _ = self._prepare(dcur)
        phi, _ = self.core.explain(item, kc, r, d, dt)
        return phi[:, 1:], self.core.player_names

    def forward(self, dcur):
        return self.predict(dcur)
