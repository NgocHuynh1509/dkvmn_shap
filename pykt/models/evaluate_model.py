import numpy as np
import torch
from sklearn import metrics

device = "cpu" if not torch.cuda.is_available() else "cuda"


def evaluate(model, test_loader, model_name, rel=None, save_path=""):
    """Tinh AUC / ACC tren test_loader cho dkvmn va dkvmn_shap."""
    fout = open(save_path, "w", encoding="utf8") if save_path != "" else None
    model.eval()
    y_trues, y_scores = [], []
    with torch.no_grad():
        for data in test_loader:
            dcur = data
            q, c, r = dcur["qseqs"], dcur["cseqs"], dcur["rseqs"]
            qshft, cshft, rshft = dcur["shft_qseqs"], dcur["shft_cseqs"], dcur["shft_rseqs"]
            m, sm = dcur["masks"], dcur["smasks"]
            c, r, cshft, rshft, m, sm = [x.to(device) for x in (c, r, cshft, rshft, m, sm)]

            if model_name == "dkvmn":
                cc = torch.cat((c[:, 0:1], cshft), dim=1)
                cr = torch.cat((r[:, 0:1], rshft), dim=1)
                y = model(cc.long(), cr.long())
                y = y[:, 1:]
            elif model_name == "dkvmn_shap":
                dcur = {k: v.to(device) for k, v in dcur.items() if torch.is_tensor(v)}
                y = model(dcur)  # da la (B, L-1), khong cat [:, 1:]
            else:
                raise ValueError(f"model {model_name} chua duoc ho tro trong evaluate")

            y = torch.masked_select(y, sm).detach().cpu()
            t = torch.masked_select(rshft, sm).detach().cpu()
            y_trues.append(t.numpy())
            y_scores.append(y.numpy())

            if fout is not None:
                for yy, tt in zip(y.tolist(), t.tolist()):
                    fout.write(f"{tt}\t{yy}\n")

    ts = np.concatenate(y_trues, axis=0)
    ps = np.concatenate(y_scores, axis=0)
    print(f"ts.shape: {ts.shape}, ps.shape: {ps.shape}")
    auc = metrics.roc_auc_score(y_true=ts, y_score=ps)
    prelabels = [1 if p >= 0.5 else 0 for p in ps]
    acc = metrics.accuracy_score(ts, prelabels)
    if fout is not None:
        fout.close()
    return auc, acc