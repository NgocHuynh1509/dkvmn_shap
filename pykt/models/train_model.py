import os
import json
import torch
import numpy as np
from torch.nn.functional import binary_cross_entropy
from torch.nn.utils.clip_grad import clip_grad_norm_
from .evaluate_model import evaluate

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cal_loss(ys, rshft, sm):
    y = torch.masked_select(ys[0], sm)
    t = torch.masked_select(rshft, sm)
    return binary_cross_entropy(y.double(), t.double())


def model_forward(model, data):
    """Tra ve (loss, parts). parts la dict cac thanh phan loss (chi co voi dkvmn_shap)."""
    model_name = model.model_name
    dcur = data

    if model_name == "dkvmn_shap":
        dcur = {k: v.to(device) for k, v in dcur.items() if torch.is_tensor(v)}
        loss, parts = model.train_loss(dcur)  # BCE + SHAP + RR + ENT
        return loss, parts

    if model_name == "dkvmn":
        c, r = dcur["cseqs"].to(device), dcur["rseqs"].to(device)
        cshft, rshft = dcur["shft_cseqs"].to(device), dcur["shft_rseqs"].to(device)
        sm = dcur["smasks"].to(device)
        cc = torch.cat((c[:, 0:1], cshft), dim=1)
        cr = torch.cat((r[:, 0:1], rshft), dim=1)
        y = model(cc.long(), cr.long())
        return cal_loss([y[:, 1:]], rshft, sm), {}

    raise ValueError(f"model {model_name} chua duoc ho tro trong train_model")


def train_model(model, train_loader, valid_loader, num_epochs, opt, ckpt_path,
                test_loader=None, test_window_loader=None, save_model=False,
                data_config=None, fold=None):
    max_auc, best_epoch = 0, -1
    testauc, testacc = -1, -1
    window_testauc, window_testacc = -1, -1
    validauc, validacc = -1, -1
    train_step = 0
    history = []  # log tung epoch -> history.json (dung de ve bieu do)

    if model.model_name == "dkvmn_shap":
        # fit_feature_stats se ghi de diff_table -> giu lai do kho da nap tu JSON
        saved_diff = model.diff_table.clone() if getattr(model, "diff_loaded", False) else None
        model.fit_feature_stats(train_loader)
        if saved_diff is not None:
            model.diff_table.copy_(saved_diff)

    for i in range(1, num_epochs + 1):
        loss_mean = []
        parts_sum, parts_n = {}, 0
        for data in train_loader:
            train_step += 1
            model.train()
            loss, parts = model_forward(model, data)
            opt.zero_grad()
            loss.backward()
            if model.model_name == "dkvmn_shap":
                clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            loss_mean.append(loss.detach().cpu().numpy())
            for k, v in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + v
            parts_n += 1
            if parts and train_step % 100 == 1:
                print(f"[loss parts] step {train_step}: {parts}", flush=True)
        loss_mean = np.mean(loss_mean)
        parts_avg = {k: round(v / max(parts_n, 1), 4) for k, v in parts_sum.items()}

        auc, acc = evaluate(model, valid_loader, model.model_name)
        history.append(dict(epoch=i, train_loss=float(loss_mean), valid_auc=float(auc),
                            valid_acc=float(acc), **parts_avg))
        with open(os.path.join(ckpt_path, "history.json"), "w") as f:
            json.dump(history, f, indent=1)

        if auc > max_auc + 1e-3:
            if save_model:
                torch.save(model.state_dict(), os.path.join(ckpt_path, model.emb_type + "_model.ckpt"))
            max_auc = auc
            best_epoch = i
            validauc, validacc = auc, acc

        print(f"Epoch: {i}, cur_auc: {auc:.4}, cur_acc: {acc:.4}, "
              f"validauc: {validauc:.4}, validacc: {validacc:.4}, best epoch: {best_epoch}, "
              f"best auc: {max_auc:.4}, train loss: {loss_mean}, parts(avg): {parts_avg}, "
              f"emb_type: {model.emb_type}, model: {model.model_name}, save_dir: {ckpt_path}", flush=True)

        if i - best_epoch >= 10:
            break
    return testauc, testacc, window_testauc, window_testacc, validauc, validacc, best_epoch