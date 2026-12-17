import os
import sys
import json
import copy
import datetime

import torch
from torch.optim import SGD, Adam

# dung pykt trong repo nay (khong dung ban pykt-toolkit cai bang pip)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pykt.models import train_model, init_model, evaluate
from pykt.utils import set_seed
from pykt.datasets import init_dataset4train, init_test_datasets

torch.set_num_threads(4)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:2"

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))

# tham so CLI khong phai la tham so cua model
NON_MODEL_KEYS = ["model_name", "dataset_name", "emb_type", "save_dir", "fold", "seed",
                  "use_wandb", "learning_rate", "add_uuid", "batch_size", "num_epochs",
                  "diff_path", "diff_is_correct_rate", "plot"]


def main(params):
    set_seed(params["seed"])
    model_name, dataset_name, fold = params["model_name"], params["dataset_name"], params["fold"]
    emb_type, save_dir = params["emb_type"], params["save_dir"]

    # ---------- config ----------
    with open(os.path.join(CONFIG_DIR, "kt_config.json")) as f:
        kt_config = json.load(f)
    with open(os.path.join(CONFIG_DIR, "data_config.json")) as f:
        data_config = json.load(f)
    train_config = kt_config["train_config"]
    if model_name == "dkvmn":
        train_config["batch_size"] = 64
    for k in ("batch_size", "num_epochs"):
        if params.get(k) is not None:
            train_config[k] = params[k]
    batch_size, num_epochs, optimizer = train_config["batch_size"], train_config["num_epochs"], train_config["optimizer"]

    # model_config = kt_config[model_name], ghi de bang tham so CLI (bo qua tham so None)
    model_config = {k: v for k, v in kt_config.get(model_name, {}).items() if k != "learning_rate"}
    model_config.update({k: v for k, v in copy.deepcopy(params).items()
                         if k not in NON_MODEL_KEYS and v is not None})
    learning_rate = params["learning_rate"]

    # ---------- data ----------
    print(f"dataset: {dataset_name}, model: {model_name}, fold: {fold}, batch_size: {batch_size}")
    train_loader, valid_loader = init_dataset4train(dataset_name, model_name, data_config, fold, batch_size)

    # ---------- thu muc luu (ten ngan de tranh loi duong dan dai tren Windows) ----------
    run_name = f"{dataset_name}_{model_name}_{emb_type}_f{fold}_s{params['seed']}_b{batch_size}"
    if model_name == "dkvmn_shap":
        # them he so loss vao ten thu muc khi khac mac dinh -> cac ban ablation khong ghi de nhau
        default = kt_config.get(model_name, {})
        loss_keys = [("beta", "beta"), ("lam_rr", "rr"), ("lam_ent", "ent")]
        if any(model_config.get(k) != default.get(k) for k, _ in loss_keys):
            run_name += "_" + "_".join(f"{t}{model_config.get(k):g}" for k, t in loss_keys)
    if model_name == "dkvmn":
        xf = [(k, t) for k, t in (("lam_rr", "rr"), ("lam_sign", "sign"), ("lam_faith", "faith"))
              if model_config.get(k, 0) > 0]
        if xf:  # ablation loss XAI khong ghi de ban DKVMN goc
            run_name += "_xai_" + "_".join(f"{t}{model_config[k]:g}" for k, t in xf)
    ckpt_path = os.path.join(save_dir, run_name)
    os.makedirs(ckpt_path, exist_ok=True)
    with open(os.path.join(ckpt_path, "config.json"), "w") as f:
        json.dump({"train_config": train_config, "model_config": model_config, "params": params}, f)
    print(f"save_dir: {ckpt_path}\nmodel_config: {model_config}\ntrain_config: {train_config}")

    # ---------- model ----------
    model = init_model(model_name, model_config, data_config[dataset_name], emb_type, dataset_name)
    if model_name == "dkvmn_shap":
        print(f"players ({model.core.n_players}): {model.core.player_names[model.core.n_slots:]} + {model.core.n_slots} slot")
        if params.get("diff_path"):
            n = model.load_difficulty(params["diff_path"], bool(params.get("diff_is_correct_rate", 1)))
            print(f"da nap do kho cho {n} cau tu {params['diff_path']}")

    if optimizer == "sgd":
        opt = SGD(model.parameters(), learning_rate, momentum=0.9)
    else:
        opt = Adam(model.parameters(), learning_rate)

    # ---------- train ----------
    print("start train")
    testauc, testacc, window_testauc, window_testacc, validauc, validacc, best_epoch = train_model(
        model, train_loader, valid_loader, num_epochs, opt, ckpt_path, None, None, True)

    # ---------- test voi checkpoint tot nhat ----------
    ckpt_file = os.path.join(ckpt_path, emb_type + "_model.ckpt")
    test_loader = init_test_datasets(data_config[dataset_name], model_name, batch_size)
    if test_loader is not None and os.path.exists(ckpt_file):
        model.load_state_dict(torch.load(ckpt_file, map_location=next(model.parameters()).device))
        testauc, testacc = evaluate(model, test_loader, model_name)

    # ---------- ve bieu do ----------
    if params.get("plot", 1) and os.path.exists(ckpt_file):
        try:
            from plot_results import plot_all
            if test_loader is None:
                model.load_state_dict(torch.load(ckpt_file, map_location=next(model.parameters()).device))
            plot_all(model, ckpt_path, test_loader or valid_loader,
                     "test" if test_loader is not None else "valid")
        except Exception as e:  # loi ve hinh khong lam mat ket qua train
            print(f"[plot] loi khi ve bieu do: {e}")

    print("fold\tmodelname\tembtype\tvalidauc\tvalidacc\ttestauc\ttestacc\tbest_epoch")
    print(f"{fold}\t{model_name}\t{emb_type}\t{validauc}\t{validacc}\t{testauc}\t{testacc}\t{best_epoch}")
    print(f"model: {ckpt_file}")
    print(f"end: {datetime.datetime.now()}")
