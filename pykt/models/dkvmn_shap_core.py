"""
DKVMN-SHAP: DKVMN mở rộng thuộc tính (KC, độ khó, thời gian) + đầu dự đoán cộng tính
Shapley (ý tưởng ViaSHAP) + ràng buộc giải thích (RioT/VisFIS right-reason, SHAP entropy).

Loss tổng:
    L = L_BCE + beta * L_SHAP + lam_rr * L_RR + lam_ent * L_ENT

Người chơi (players) của trò chơi Shapley tại mỗi dự đoán r_t:
    - N ô nhớ khái niệm (value memory slot) của DKVMN trước bước t
    - thuộc tính câu hiện tại: question id, KC, độ khó, (khoảng thời gian nếu use_time=True)

use_time=False (mặc định): KHOÁ toàn bộ nhánh thời gian -> không có người chơi
time_gap, dt không đi vào bộ nhớ, L_SHAP / L_RR / L_ENT chỉ tính trên N + 3 người chơi.
Dùng khi dữ liệu không có timestamp.
Baseline khi "loại" người chơi:
    - ô nhớ i  -> M^v_0(i) (trạng thái chưa học) và trọng số liên quan -> 1/N
    - q, KC   -> embedding 0 (PAD)
    - độ khó, thời gian -> 0 (giá trị trung bình sau z-score)

Đầu vào (tensor, B = batch, L = độ dài chuỗi, K = số KC tối đa / câu):
    q   (B,L)   long, 1..n_q, 0 = padding
    kc  (B,L,K) long, 1..n_kc, 0 = padding
    r   (B,L)   0/1
    d   (B,L)   float, độ khó đã z-score (tính trên tập train)
    dt  (B,L)   float, log(1 + Δt) đã z-score (bị bỏ qua khi use_time=False)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DKVMNSHAP(nn.Module):
    def __init__(self, n_q, n_kc, n_slots=20, d_k=64, d_v=64, d_h=64, n_heads=4, use_time=False):
        super().__init__()
        self.n_q, self.n_slots = n_q, n_slots
        self.use_time = bool(use_time)
        feat_names = ["question", "kc", "difficulty"] + (["time_gap"] if self.use_time else [])
        self.n_players = n_slots + len(feat_names)
        self.player_names = [f"slot_{i}" for i in range(n_slots)] + feat_names

        # ---------- DKVMN (mở rộng thuộc tính) ----------
        self.q_emb = nn.Embedding(n_q + 1, d_k, padding_idx=0)
        self.kc_emb = nn.Embedding(n_kc + 1, d_k, padding_idx=0)
        self.qr_emb = nn.Embedding(2 * n_q + 1, d_v, padding_idx=0)
        self.kc_to_v = nn.Linear(d_k, d_v, bias=False)
        self.num_to_v = nn.Linear(2 if self.use_time else 1, d_v, bias=False)
        self.Mk = nn.Parameter(torch.randn(n_slots, d_k) * 0.1)   # key memory (tĩnh)
        self.Mv0 = nn.Parameter(torch.randn(n_slots, d_v) * 0.1)  # value memory ban đầu
        self.erase = nn.Linear(d_v, d_v)
        self.add = nn.Linear(d_v, d_v)

        # ---------- Đầu Shapley cộng tính ----------
        self.p_mem = nn.Linear(d_v + 1, d_h)
        self.p_q = nn.Linear(d_k, d_h)
        self.p_kc = nn.Linear(d_k, d_h)
        self.p_d = nn.Linear(1, d_h)
        self.p_dt = nn.Linear(1, d_h) if self.use_time else None
        self.player_emb = nn.Parameter(torch.randn(self.n_players, d_h) * 0.02)
        layer = nn.TransformerEncoderLayer(d_h, n_heads, 2 * d_h, dropout=0.0, batch_first=True)
        self.mixer = nn.TransformerEncoder(layer, num_layers=1)
        self.phi_out = nn.Linear(d_h, 1)
        self.delta = nn.Parameter(torch.zeros(1))  # bias: logit = delta + sum(phi)

    # ------------------------------------------------------------------
    def _kc_mean(self, kc):
        e = self.kc_emb(kc)                                   # (B,L,K,d)
        m = (kc > 0).float().unsqueeze(-1)
        return (e * m).sum(-2) / m.sum(-2).clamp(min=1.0)

    def encode(self, q, kc, r, d, dt):
        """Chạy bộ nhớ DKVMN, trả về trạng thái nhớ TRƯỚC mỗi bước (không rò rỉ r_t)."""
        B, L = q.shape
        kc_e = self._kc_mean(kc)
        q_e = self.q_emb(q)
        w = F.softmax((q_e + kc_e) @ self.Mk.t(), dim=-1)     # (B,L,N) correlation weight
        qr = torch.where(q > 0, q + self.n_q * r.long(), torch.zeros_like(q))
        num = torch.stack([d, dt], -1) if self.use_time else d.unsqueeze(-1)
        v = self.qr_emb(qr) + self.kc_to_v(kc_e) + self.num_to_v(num)
        e, a = torch.sigmoid(self.erase(v)), torch.tanh(self.add(v))
        valid = (q > 0).float()
        Mv = self.Mv0.unsqueeze(0).expand(B, -1, -1)
        mem = []
        for t in range(L):
            mem.append(Mv)
            wt = (w[:, t] * valid[:, t, None]).unsqueeze(-1)
            Mv = Mv * (1 - wt * e[:, t].unsqueeze(1)) + wt * a[:, t].unsqueeze(1)
        return dict(mem=torch.stack(mem, 1), w=w, q_e=q_e, kc_e=kc_e, d=d, dt=dt)

    def phi(self, mem, w, q_e, kc_e, d, dt, s=None):
        """Giá trị Shapley cho P vị trí. s (P,n): 1 = giữ người chơi, 0 = thay baseline."""
        N = self.n_slots
        if s is not None:
            sm = s[:, :N]
            mem = sm.unsqueeze(-1) * mem + (1 - sm.unsqueeze(-1)) * self.Mv0
            w = sm * w + (1 - sm) / N
            q_e = s[:, N:N + 1] * q_e
            kc_e = s[:, N + 1:N + 2] * kc_e
            d = s[:, N + 2] * d
            if self.use_time:
                dt = s[:, N + 3] * dt
        toks = [
            self.p_mem(torch.cat([mem, w.unsqueeze(-1)], -1)),
            self.p_q(q_e).unsqueeze(1),
            self.p_kc(kc_e).unsqueeze(1),
            self.p_d(d.unsqueeze(-1)).unsqueeze(1),
        ]
        if self.use_time:
            toks.append(self.p_dt(dt.unsqueeze(-1)).unsqueeze(1))
        tok = torch.cat(toks, 1) + self.player_emb
        return self.phi_out(self.mixer(tok)).squeeze(-1)

    def _sample_coalitions(self, m, n_coal, device):
        """Lấy mẫu liên minh theo Shapley kernel, ghép cặp với phần bù để giảm phương sai."""
        n = self.n_players
        k = torch.arange(1, n, device=device, dtype=torch.float)
        p = (n - 1) / (k * (n - k))
        half = (n_coal + 1) // 2
        ks = torch.multinomial(p / p.sum(), m * half, replacement=True) + 1
        rank = torch.rand(m * half, n, device=device).argsort(-1).argsort(-1)
        S = (rank < ks[:, None]).float()
        S = torch.stack([S, 1 - S], 1).reshape(m, 2 * half, n)[:, :n_coal]
        return S.reshape(m * n_coal, n)

    def _flatten(self, enc, q):
        B, L = q.shape
        idx = (q > 0).reshape(-1).nonzero().squeeze(-1)
        keys = ["mem", "w", "q_e", "kc_e", "d", "dt"]
        return idx, [enc[k].reshape(B * L, *enc[k].shape[2:])[idx] for k in keys]

    # ------------------------------------------------------------------
    def forward(self, q, kc, r, d, dt, rr_mask=None, beta=1.0, lam_rr=0.1, lam_ent=0.0,
                k_rel=3, n_sel=32, n_coal=8, loss_mask=None):
        """
        rr_mask   (B,L,n) tuỳ chọn: 1 = người chơi bị đánh dấu "không được dựa vào"
                  (phản hồi kiểu RioT, ví dụ kênh question id khi muốn tránh ghi nhớ câu).
        loss_mask (B,L) bool tuỳ chọn: vị trí được tính loss (mặc định mọi vị trí q > 0).
        """
        B, L = q.shape
        N, n = self.n_slots, self.n_players
        enc = self.encode(q, kc, r, d, dt)
        idx, feats = self._flatten(enc, q)
        if loss_mask is not None:
            keep = loss_mask.reshape(-1)[idx].bool()
            idx = idx[keep]
            feats = [x[keep] for x in feats]
        phi = self.phi(*feats)                                 # (P,n)
        logit = self.delta + phi.sum(-1)
        y = r.reshape(-1)[idx].float()
        l_task = F.binary_cross_entropy_with_logits(logit, y)

        # (1) L_SHAP – ViaSHAP: phi phải là giá trị Shapley của chính mô hình
        # beta = 0 (ablation): vẫn tính để log độ lệch Shapley nhưng không lan truyền gradient
        with torch.set_grad_enabled(torch.is_grad_enabled() and beta > 0):
            P = idx.numel()
            m = min(P, n_sel * B)
            sel = torch.randperm(P, device=q.device)[:m]
            S = self._sample_coalitions(m, n_coal, q.device)
            f_S = self.phi(*[x[sel].repeat_interleave(n_coal, 0) for x in feats], s=S).sum(-1)
            f_0 = self.phi(*[x[sel] for x in feats], s=torch.zeros(m, n, device=q.device)).sum(-1)
            lin = (S * phi[sel].repeat_interleave(n_coal, 0)).sum(-1)
            l_shap = ((f_S - f_0.repeat_interleave(n_coal) - lin) ** 2).mean() + (f_0 ** 2).mean()

        # (2) L_RR – RioT/VisFIS: không dựa vào ô nhớ không liên quan tới câu hiện tại
        irr = torch.ones_like(phi)
        irr[:, :N].scatter_(1, feats[1].detach().topk(k_rel, -1).indices, 0.0)
        irr[:, N:] = 0.0
        if rr_mask is not None:
            irr = torch.maximum(irr, rr_mask.reshape(B * L, -1)[idx, :n].float())
        l_rr = ((phi * irr) ** 2).sum(-1).mean()

        # (3) L_ENT – SHAP-guided: đóng góp tập trung vào ít khái niệm
        pm = phi[:, :N].abs() + 1e-8
        pm = pm / pm.sum(-1, keepdim=True)
        l_ent = -(pm * pm.log()).sum(-1).mean() / math.log(N)

        loss = l_task
        if beta > 0:
            loss = loss + beta * l_shap
        if lam_rr > 0:
            loss = loss + lam_rr * l_rr
        if lam_ent > 0:
            loss = loss + lam_ent * l_ent
        return dict(loss=loss, task=l_task.detach(), shap=l_shap.detach(), rr=l_rr.detach(),
                    ent=l_ent.detach(), logit=logit.detach(), y=y, phi=phi.detach())

    # ------------------------------------------------------------------
    @torch.no_grad()
    def explain(self, q, kc, r, d, dt):
        """Trả về phi (B,L,n) và xác suất (B,L); vị trí padding = 0."""
        B, L = q.shape
        idx, feats = self._flatten(self.encode(q, kc, r, d, dt), q)
        phi = self.phi(*feats)
        out = torch.zeros(B * L, self.n_players, device=q.device)
        prob = torch.zeros(B * L, device=q.device)
        out[idx], prob[idx] = phi, torch.sigmoid(self.delta + phi.sum(-1))
        return out.reshape(B, L, -1), prob.reshape(B, L)

    @torch.no_grad()
    def mc_shapley(self, q, kc, r, d, dt, n_perm=100, max_pos=256):
        """Shapley 'chuẩn' ước lượng bằng hoán vị Monte Carlo trên chính mô hình,
        dùng để đo độ trung thực (faithfulness) của phi học được."""
        idx, feats = self._flatten(self.encode(q, kc, r, d, dt), q)
        feats = [x[:max_pos] for x in feats]
        P, n = feats[0].shape[0], self.n_players
        ar = torch.arange(P, device=q.device)
        est = torch.zeros(P, n, device=q.device)
        f = lambda s: self.phi(*feats, s=s).sum(-1)
        for _ in range(n_perm):
            perm = torch.rand(P, n, device=q.device).argsort(-1)
            s = torch.zeros(P, n, device=q.device)
            prev = f(s)
            for j in range(n):
                s[ar, perm[:, j]] = 1.0
                cur = f(s)
                est[ar, perm[:, j]] += cur - prev
                prev = cur
        return est / n_perm, self.phi(*feats)


# ----------------------------------------------------------------------
# Tiền xử lý thuộc tính (tính thống kê chỉ trên tập train)
# ----------------------------------------------------------------------
def question_difficulty(q_train, r_train, n_q, prior=5.0):
    """Độ khó = tỉ lệ sai có làm trơn Bayes; trả về tensor (n_q+1,) đã z-score."""
    q, r = q_train.reshape(-1), r_train.reshape(-1).float()
    keep = q > 0
    q, r = q[keep], r[keep]
    cnt = torch.zeros(n_q + 1).index_add_(0, q, torch.ones_like(r))
    wrong = torch.zeros(n_q + 1).index_add_(0, q, 1 - r)
    base = wrong.sum() / cnt.sum()
    diff = (wrong + prior * base) / (cnt + prior)
    diff = (diff - diff[1:].mean()) / diff[1:].std().clamp(min=1e-6)
    diff[0] = 0.0
    return diff


def time_gap_feature(timestamps, mean=None, std=None):
    """timestamps (B,L) giây; trả về log(1+Δt) z-score, cùng mean/std để dùng lại cho test."""
    gap = torch.zeros_like(timestamps, dtype=torch.float)
    gap[:, 1:] = (timestamps[:, 1:] - timestamps[:, :-1]).clamp(min=0).float()
    x = torch.log1p(gap)
    if mean is None:
        mean, std = x.mean(), x.std().clamp(min=1e-6)
    return (x - mean) / std, mean, std


# ----------------------------------------------------------------------
# Demo với dữ liệu giả lập
# ----------------------------------------------------------------------
def _synthetic(B=64, L=50, n_q=100, n_kc=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    q2kc = torch.randint(1, n_kc + 1, (n_q + 1, 2), generator=g)
    q2kc[torch.rand(n_q + 1, generator=g) < 0.6, 1] = 0
    qdiff = torch.randn(n_q + 1, generator=g)
    q = torch.randint(1, n_q + 1, (B, L), generator=g)
    kc = q2kc[q]
    skill = torch.randn(B, n_kc + 1, generator=g) * 0.5
    ts = torch.cumsum(torch.randint(10, 5000, (B, L), generator=g), 1)
    r = torch.zeros(B, L)
    for t in range(L):
        k = kc[:, t, 0]
        p = torch.sigmoid(skill[torch.arange(B), k] - qdiff[q[:, t]])
        r[:, t] = (torch.rand(B, generator=g) < p).float()
        skill[torch.arange(B), k] += 0.15 * r[:, t]
    return q, kc, r, ts, n_q, n_kc


if __name__ == "__main__":
    torch.manual_seed(0)
    q, kc, r, ts, n_q, n_kc = _synthetic()
    diff_table = question_difficulty(q, r, n_q)
    d = diff_table[q]
    dt, _, _ = time_gap_feature(ts)

    model = DKVMNSHAP(n_q, n_kc, n_slots=10, d_k=32, d_v=32, d_h=32, use_time=False)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(1, 61):
        out = model(q, kc, r, d, dt, beta=1.0, lam_rr=0.1, lam_ent=0.01, n_sel=8, n_coal=8)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        if step % 20 == 0:
            acc = ((out["logit"] > 0).float() == out["y"]).float().mean()
            print(f"step {step}: loss={out['loss']:.4f} bce={out['task']:.4f} "
                  f"shap={out['shap']:.4f} rr={out['rr']:.4f} ent={out['ent']:.4f} acc={acc:.3f}")

    model.eval()
    est, phi = model.mc_shapley(q[:4], kc[:4], r[:4], d[:4], dt[:4], n_perm=50, max_pos=64)
    cos = F.cosine_similarity(est, phi, dim=-1).mean()
    print(f"Faithfulness: cosine(phi học được, Shapley Monte Carlo) = {cos:.3f}")