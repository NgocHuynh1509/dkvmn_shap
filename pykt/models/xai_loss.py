"""
Loss XAI cho DKVMN: giai thich duoc TINH NGAY TRONG LUC HUAN LUYEN roi dua vao loss.

Attribution: moi tuong tac j trong lich su co mot "cong ghi" m_j in [0,1] (m_j = 1: ghi vao value
memory, 0: bo qua). a_j(t) = dp_t / dm_j la dong gop co dau cua tuong tac j len du doan
(xap xi bac 1 cua viec xoa j: p_t(day du) - p_t(xoa j) ~ a_j). Tinh bang autograd voi
create_graph=True nen loss lan truyen nguoc qua chinh giai thich.

Voi moi chuoi chon 1 concept c*: tuong tac "dung ly do" = cac lan lam bai truoc do cung concept c*;
cac buoc can du doan = cac buoc thuoc c* da co lich su c*. g_j = d(sum_t p_t)/dm_j (t trong buoc can du doan).

3 loss XAI:
  L_rr    (Right-for-the-Right-Reasons): ti le |attribution| roi vao tuong tac KHAC concept
                                         -> du doan phai dua vao lich su dung concept.
  L_sign  (Attribution co dau)         : tuong tac cung concept lam DUNG phai co attribution >= 0,
                                         lam SAI phai co attribution <= 0 (ti le khoi luong sai dau).
  L_faith (Trung thuc/faithfulness)    : tong attribution cua cac tuong tac quan trong phai khop
                                         voi muc thay doi THAT khi xoa chung (forward lan 2).
"""
import torch
import torch.nn.functional as F

EPS = 1e-6


def xai_aux_loss(model, q, r, p, gate, drop_mask, valid, score_mask,
                 lam_rr=0.0, lam_sign=0.0, lam_faith=0.0):
    """
    q, r       (B,L) long  : cung khuon voi model(q, r)
    p          (B,L)       : du doan tu forward co gate (cung do thi voi L_task)
    gate       (B,L)       : tensor requires_grad da truyen vao model qua write_mask
    drop_mask  (B,L,D)|None: mask dropout dung chung giua cac forward (so sanh khong bi nhieu)
    valid      (B,L) bool  : vi tri that;  score_mask (B,L) bool: vi tri cham diem
    Tra ve (aux_loss, parts dict float).
    """
    B, L = q.shape
    zero = p.new_zeros(())

    cand = valid & score_mask
    rnd = torch.rand(B, L, device=q.device).masked_fill(~cand, -1.0)
    c_star = q.gather(1, rnd.argmax(1, keepdim=True))
    imp = (q == c_star) & valid                                   # tuong tac dung ly do
    cnt = imp.long().cumsum(1) - imp.long()
    target = imp & (cnt > 0) & score_mask                         # buoc can giai thich
    unimp = (~imp) & valid
    has = target.any(1)                                           # chuoi co buoc can giai thich
    if not has.any():
        return zero, {}

    # ---- attribution co dau: g_j = d(sum_t p_t)/d m_j (giu do thi de lan truyen nguoc) ----
    score = (p * target.float()).sum()
    g = torch.autograd.grad(score, gate, create_graph=True, retain_graph=True)[0]   # (B,L)
    tot = g.abs().sum(1) + EPS
    parts, aux = {}, zero

    if lam_rr > 0:
        l_rr = ((g.abs() * unimp.float()).sum(1) / tot)[has].mean()
        aux = aux + lam_rr * l_rr
        parts["rr"] = float(l_rr.detach())

    if lam_sign > 0:
        s = 2.0 * r.float() - 1.0                                 # +1 dung, -1 sai
        bad = F.relu(-s * g) * imp.float()                        # attribution sai dau
        l_sign = (bad.sum(1) / tot)[has].mean()
        aux = aux + lam_sign * l_sign
        parts["sign"] = float(l_sign.detach())

    if lam_faith > 0:
        keep = (~imp & valid).float() + (~valid).float()          # xoa chi cac tuong tac quan trong
        p_del = model(q, r, write_mask=keep, drop_mask=drop_mask)
        n_t = target.float().sum(1).clamp(min=1.0)
        actual = ((p_del - p) * target.float()).sum(1)            # thay doi THAT khi xoa
        pred = -(g * imp.float()).sum(1)                          # thay doi do attribution DU DOAN
        l_faith = (((actual - pred) / n_t) ** 2)[has].mean()
        aux = aux + lam_faith * l_faith
        parts["faith"] = float(l_faith.detach())

    return aux, parts
