"""
Ve bieu do sau khi train dkvmn / dkvmn_shap.

Tu dong goi o cuoi wandb_train.py (--plot 1), hoac chay rieng:
    python plot_results.py --ckpt_dir saved_model/xes3g5m_dkvmn_shap_qid_f0_s3407_b16

Anh luu vao <ckpt_dir>/plots/:
    01_training_curves.png       loss (tong + tung thanh phan) va valid AUC/ACC theo epoch
    02_roc.png                   duong ROC tren tap danh gia
    03_calibration.png           do tin cay xac suat (reliability diagram)
  (chi dkvmn_shap)
    04_global_importance.png     mean |phi| tung nguoi choi (thuoc tinh + o nho)
    05_phi_by_response.png       phi trung binh cua tung thuoc tinh, tach theo tra loi dung / sai
    06_difficulty_dependence.png phi_difficulty theo gia tri do kho
    07_student_heatmap.png       phi theo thoi gian cho 1 hoc sinh
    08_faithfulness.png          phi hoc duoc so voi Shapley Monte Carlo
    summary.json                 cac so lieu tom tat
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

DPI = 150
FEATURE_COLORS = {"question": "#4C72B0", "kc": "#55A868", "difficulty": "#C44E52",
                  "time_gap": "#8172B2", "memory": "#DD8452"}


def _save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"[plot] {path}")


# ----------------------------------------------------------------------
# Thu thap du lieu
# ----------------------------------------------------------------------
@torch.no_grad()
def collect(model, loader, max_phi_batches=50):
    """Tra ve y_true, y_prob (moi vi tri smask) va, voi dkvmn_shap, phi + thuoc tinh."""
    device = next(model.parameters()).device
    model.eval()
    ys, ps = [], []
    phis, ds, rs = [], [], []
    sample = None
    for bi, data in enumerate(loader):
        dcur = {k: v.to(device) for k, v in data.items() if torch.is_tensor(v)}
        sm = dcur["smasks"].bool()
        rshft = dcur["shft_rseqs"]
        if model.model_name == "dkvmn_shap":
            item, kc, r, d, dt, valid, _ = model._prepare(dcur)
            phi, prob = model.core.explain(item, kc, r, d, dt)
            phi, prob, d1 = phi[:, 1:], prob[:, 1:], d[:, 1:]
            if bi < max_phi_batches:
                phis.append(phi[sm].cpu())
                ds.append(d1[sm].cpu())
                rs.append(rshft[sm].cpu())
            if sample is None:
                # hoc sinh co chuoi dai nhat trong batch dau
                b = int(sm.sum(1).argmax())
                n = int(sm[b].sum())
                sample = dict(phi=phi[b, :n].cpu().numpy(), r=rshft[b, :n].cpu().numpy(),
                              prob=prob[b, :n].cpu().numpy(), q=item[b, 1:n + 1].cpu().numpy() - 1)
        else:
            c, r = dcur["cseqs"], dcur["rseqs"]
            cc = torch.cat((c[:, 0:1], dcur["shft_cseqs"]), 1)
            cr = torch.cat((r[:, 0:1], rshft), 1)
            prob = model(cc.long(), cr.long())[:, 1:]
        ys.append(rshft[sm].cpu())
        ps.append(prob[sm].cpu())
    out = dict(y=torch.cat(ys).numpy(), p=torch.cat(ps).numpy())
    if phis:
        out.update(phi=torch.cat(phis).numpy(), d=torch.cat(ds).numpy(),
                   r=torch.cat(rs).numpy(), sample=sample)
    return out


# ----------------------------------------------------------------------
# Bieu do chung
# ----------------------------------------------------------------------
def plot_training_curves(history, out_dir):
    if not history:
        return
    ep = [h["epoch"] for h in history]
    parts = [k for k in ("task", "shap", "rr", "ent") if k in history[0]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(ep, [h["train_loss"] for h in history], "k-o", ms=3, label="tổng")
    labels = {"task": "BCE", "shap": "L_SHAP", "rr": "L_RR", "ent": "L_ENT"}
    for k in parts:
        ax[0].plot(ep, [h[k] for h in history], "-o", ms=3, label=labels[k])
    ax[0].set_yscale("log")
    ax[0].set(xlabel="epoch", ylabel="loss (log)", title="Loss huấn luyện")
    ax[0].legend()
    ax[0].grid(alpha=.3)

    auc = [h["valid_auc"] for h in history]
    best = int(np.argmax(auc))
    ax[1].plot(ep, auc, "-o", ms=3, label="valid AUC")
    ax[1].plot(ep, [h["valid_acc"] for h in history], "-s", ms=3, label="valid ACC")
    ax[1].axvline(ep[best], color="gray", ls="--", lw=1)
    ax[1].annotate(f"best AUC {auc[best]:.4f}\n(epoch {ep[best]})", (ep[best], auc[best]),
                   textcoords="offset points", xytext=(8, -28), fontsize=9)
    ax[1].set(xlabel="epoch", title="Kết quả tập validation")
    ax[1].legend()
    ax[1].grid(alpha=.3)
    _save(fig, out_dir, "01_training_curves.png")


def plot_roc(y, p, out_dir, split):
    fpr, tpr, _ = metrics.roc_curve(y, p)
    auc = metrics.auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC ({split})")
    ax.legend(loc="lower right")
    ax.grid(alpha=.3)
    _save(fig, out_dir, "02_roc.png")
    return auc


def plot_calibration(y, p, out_dir, split, n_bins=10, min_count=20):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    mid, frac, cnt = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() >= min_count:  # bo bin qua it mau
            mid.append(p[m].mean())
            frac.append(y[m].mean())
            cnt.append(m.sum())
    ece = float(np.sum(np.array(cnt) * np.abs(np.array(mid) - np.array(frac))) / len(p))
    fig, ax = plt.subplots(2, 1, figsize=(5, 6), gridspec_kw=dict(height_ratios=[3, 1]), sharex=True)
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="hiệu chuẩn hoàn hảo")
    ax[0].plot(mid, frac, "o-", label=f"mô hình (ECE = {ece:.4f})")
    ax[0].set(ylabel="tỉ lệ trả lời đúng thực tế", title=f"Độ tin cậy xác suất ({split})")
    ax[0].legend()
    ax[0].grid(alpha=.3)
    ax[1].hist(p, bins=bins, color="gray")
    ax[1].set(xlabel="xác suất dự đoán", ylabel="số mẫu")
    _save(fig, out_dir, "03_calibration.png")
    return ece


# ----------------------------------------------------------------------
# Bieu do giai thich (dkvmn_shap)
# ----------------------------------------------------------------------
def _split_players(model):
    names = model.core.player_names
    N = model.core.n_slots
    return names, N, names[N:]


def plot_global_importance(model, phi, out_dir):
    names, N, feats = _split_players(model)
    imp = np.abs(phi).mean(0)
    feat_imp = list(imp[N:]) + [np.abs(phi[:, :N].sum(1)).mean()]
    feat_lab = feats + [f"memory (tổng {N} ô)"]
    order = np.argsort(feat_imp)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw=dict(width_ratios=[1, 1.6]))
    cols = [FEATURE_COLORS.get(feat_lab[i].split()[0], "#999") for i in order]
    ax[0].barh([feat_lab[i] for i in order], [feat_imp[i] for i in order], color=cols)
    ax[0].set(xlabel="mean |φ|", title="Mức đóng góp toàn cục")
    ax[0].grid(axis="x", alpha=.3)

    ax[1].bar(range(N), imp[:N], color=FEATURE_COLORS["memory"])
    ax[1].set(xlabel="ô nhớ khái niệm (slot)", ylabel="mean |φ|", title="Mức đóng góp từng ô nhớ")
    ax[1].set_xticks(range(0, N, max(1, N // 20)))
    ax[1].grid(axis="y", alpha=.3)
    _save(fig, out_dir, "04_global_importance.png")
    return {k: float(v) for k, v in zip(feat_lab, feat_imp)}


def plot_phi_by_response(model, phi, r, out_dir):
    _, N, feats = _split_players(model)
    cols = np.concatenate([phi[:, N:], phi[:, :N].sum(1, keepdims=True)], 1)
    labels = feats + ["memory"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, (val, lab, c) in enumerate([(1, "trả lời đúng", "#55A868"), (0, "trả lời sai", "#C44E52")]):
        m = r == val
        if not m.any():
            continue
        mean, sd = cols[m].mean(0), cols[m].std(0)
        ax.bar(x + (k - .5) * .38, mean, .38, yerr=sd, capsize=3, label=lab, color=c, alpha=.85)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set(ylabel="φ trung bình (logit)", title="Đóng góp có dấu theo kết quả trả lời")
    ax.legend()
    ax.grid(axis="y", alpha=.3)
    _save(fig, out_dir, "05_phi_by_response.png")


def plot_difficulty_dependence(model, phi, d, r, out_dir, max_points=20000):
    names, _, _ = _split_players(model)
    j = names.index("difficulty")
    rng = np.random.default_rng(0)
    sel = rng.choice(len(d), min(len(d), max_points), replace=False)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sc = ax.scatter(d[sel], phi[sel, j], c=r[sel], cmap="RdYlGn", s=4, alpha=.4, vmin=0, vmax=1)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("trả lời (0 = sai, 1 = đúng)")
    ax.axhline(0, color="k", lw=.8)
    ax.set(xlabel="độ khó (z-score)", ylabel="φ_difficulty",
           title="Phụ thuộc của φ vào độ khó câu hỏi")
    ax.grid(alpha=.3)
    _save(fig, out_dir, "06_difficulty_dependence.png")


def plot_student_heatmap(model, sample, out_dir, max_steps=60, top_slots=8):
    if sample is None:
        return
    names, N, feats = _split_players(model)
    phi, r, prob = sample["phi"][:max_steps], sample["r"][:max_steps], sample["prob"][:max_steps]
    top = np.argsort(-np.abs(phi[:, :N]).mean(0))[:top_slots]
    rows = np.concatenate([phi[:, N:], phi[:, top]], 1).T
    labels = feats + [f"slot_{i}" for i in top]
    T = rows.shape[1]
    vmax = np.abs(rows).max() + 1e-8

    fig, ax = plt.subplots(2, 1, figsize=(max(8, T * .2), 2 + .35 * len(labels)),
                           gridspec_kw=dict(height_ratios=[1, len(labels) * .35]), sharex=True)
    ax[0].plot(range(T), prob, "k-", lw=1.2, label="P(đúng)")
    ax[0].scatter(range(T), r, c=["#55A868" if v else "#C44E52" for v in r], s=14, zorder=3,
                  label="thực tế")
    ax[0].set(ylim=(-.1, 1.1), ylabel="xác suất", title="Giải thích theo thời gian cho 1 học sinh")
    ax[0].legend(loc="upper right", fontsize=8)
    im = ax[1].imshow(rows, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax[1].set_yticks(range(len(labels)))
    ax[1].set_yticklabels(labels, fontsize=8)
    ax[1].set_xlabel("bước tương tác")
    fig.colorbar(im, ax=ax, label="φ", fraction=.02, pad=.01)
    path = os.path.join(out_dir, "07_student_heatmap.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {path}")


@torch.no_grad()
def plot_faithfulness(model, loader, out_dir, n_perm=30, max_pos=128):
    device = next(model.parameters()).device
    data = next(iter(loader))
    dcur = {k: v.to(device) for k, v in data.items() if torch.is_tensor(v)}
    item, kc, r, d, dt, _, _ = model._prepare(dcur)
    est, phi = model.core.mc_shapley(item, kc, r, d, dt, n_perm=n_perm, max_pos=max_pos)
    est, phi = est.cpu().numpy(), phi.cpu().numpy()
    norm = np.linalg.norm(est, axis=1) * np.linalg.norm(phi, axis=1) + 1e-8
    cos = float(((est * phi).sum(1) / norm).mean())
    corr = float(np.corrcoef(est.ravel(), phi.ravel())[0, 1])
    _, N, _ = _split_players(model)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(est[:, :N].ravel(), phi[:, :N].ravel(), s=5, alpha=.4, c=FEATURE_COLORS["memory"], label="ô nhớ")
    ax.scatter(est[:, N:].ravel(), phi[:, N:].ravel(), s=8, alpha=.7, c="#4C72B0", label="thuộc tính")
    lim = [min(est.min(), phi.min()), max(est.max(), phi.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xlabel=f"Shapley Monte Carlo ({n_perm} hoán vị)", ylabel="φ học được",
           title=f"Độ trung thực: cosine = {cos:.3f}, Pearson = {corr:.3f}")
    ax.legend()
    ax.grid(alpha=.3)
    _save(fig, out_dir, "08_faithfulness.png")
    return cos, corr


# ----------------------------------------------------------------------
def plot_all(model, ckpt_dir, loader, split="test", history=None):
    out_dir = os.path.join(ckpt_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)
    if history is None:
        hp = os.path.join(ckpt_dir, "history.json")
        history = json.load(open(hp)) if os.path.exists(hp) else []
    summary = {"split": split}
    plot_training_curves(history, out_dir)
    res = collect(model, loader)
    summary["auc"] = plot_roc(res["y"], res["p"], out_dir, split)
    summary["ece"] = plot_calibration(res["y"], res["p"], out_dir, split)
    if model.model_name == "dkvmn_shap" and "phi" in res:
        summary["players"] = model.core.player_names[model.core.n_slots:]
        summary["global_importance"] = plot_global_importance(model, res["phi"], out_dir)
        plot_phi_by_response(model, res["phi"], res["r"], out_dir)
        plot_difficulty_dependence(model, res["phi"], res["d"], res["r"], out_dir)
        plot_student_heatmap(model, res["sample"], out_dir)
        summary["faithfulness_cosine"], summary["faithfulness_pearson"] = plot_faithfulness(model, loader, out_dir)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[plot] xong, anh luu trong {out_dir}")
    return summary


def main():
    from pykt.models import init_model
    from pykt.datasets import init_dataset4train, init_test_datasets

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True, help="thu muc chua config.json va <emb_type>_model.ckpt")
    ap.add_argument("--split", choices=["test", "valid"], default="test")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.ckpt_dir, "config.json")))
    params, model_config = cfg["params"], cfg["model_config"]
    conf_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
    data_config = json.load(open(os.path.join(conf_dir, "data_config.json")))
    dname, mname, emb = params["dataset_name"], params["model_name"], params["emb_type"]
    bs = cfg["train_config"]["batch_size"]

    model = init_model(mname, model_config, data_config[dname], emb, dname)
    dev = next(model.parameters()).device
    model.load_state_dict(torch.load(os.path.join(args.ckpt_dir, emb + "_model.ckpt"), map_location=dev))

    loader = init_test_datasets(data_config[dname], mname, bs) if args.split == "test" else None
    split = args.split
    if loader is None:
        _, loader = init_dataset4train(dname, mname, data_config, params["fold"], bs)
        split = "valid"
    plot_all(model, args.ckpt_dir, loader, split)


if __name__ == "__main__":
    main()
