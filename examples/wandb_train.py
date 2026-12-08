import os
import json
import copy
import datetime

import torch
from torch.optim import SGD, Adam

from pykt.models import train_model, init_model
from pykt.utils import set_seed
from pykt.datasets import init_dataset4train

torch.set_num_threads(4)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:2"

# tham so CLI khong phai la tham so cua model
NON_MODEL_KEYS = ["model_name", "dataset_name", "emb_type", "save_dir", "fold", "seed",
                  "use_wandb", "learning_rate", "add_uuid", "batch_size", "num_epochs"]


def main(params):
    set_seed(params["seed"])
    model_name, dataset_name, fold = params["model_name"], params["dataset_name"], params["fold"]
    emb_type, save_dir = params["emb_type"], params["save_dir"]

    # ---------- config ----------
    with open("../configs/kt_config.json") as f:
        train_config = json.load(f)["train_config"]
    with open("../configs/data_config.json") as f:
        data_config = json.load(f)
    if model_name == "dkvmn":
        train_config["batch_size"] = 64
    if "batch_size" in params:
        train_config["batch_size"] = params["batch_size"]
    if "num_epochs" in params:
        train_config["num_epochs"] = params["num_epochs"]
    batch_size, num_epochs, optimizer = train_config["batch_size"], train_config["num_epochs"], train_config["optimizer"]

    model_config = {k: v for k, v in copy.deepcopy(params).items() if k not in NON_MODEL_KEYS}
    learning_rate = params["learning_rate"]

    # ---------- data ----------
    print(f"dataset: {dataset_name}, model: {model_name}, fold: {fold}, batch_size: {batch_size}")
    train_loader, valid_loader, *_ = init_dataset4train(dataset_name, model_name, data_config, fold, batch_size)

    # ---------- thu muc luu (ten ngan de tranh loi duong dan dai tren Windows) ----------
    run_name = f"{dataset_name}_{model_name}_{emb_type}_f{fold}_s{params['seed']}_b{batch_size}"
    ckpt_path = os.path.join(save_dir, run_name)
    os.makedirs(ckpt_path, exist_ok=True)
    with open(os.path.join(ckpt_path, "config.json"), "w") as f:
        json.dump({"train_config": train_config, "model_config": model_config, "params": params}, f)
    print(f"save_dir: {ckpt_path}\nmodel_config: {model_config}\ntrain_config: {train_config}")

    # ---------- model ----------
    model = init_model(model_name, model_config, data_config[dataset_name], emb_type, dataset_name)
    if model_name == "dkvmn_shap" and os.environ.get("XES_diff.json"):
        model.load_difficulty(os.environ["XES_diff.json"])
        print(f"da nap do kho tu {os.environ['XES_diff.json']}")

    if optimizer == "sgd":
        opt = SGD(model.parameters(), learning_rate, momentum=0.9)
    else:
        opt = Adam(model.parameters(), learning_rate)

    # ---------- train ----------
    print("start train")
    testauc, testacc, window_testauc, window_testacc, validauc, validacc, best_epoch = train_model(
        model, train_loader, valid_loader, num_epochs, opt, ckpt_path, None, None, True)

    print("fold\tmodelname\tembtype\tvalidauc\tvalidacc\tbest_epoch")
    print(f"{fold}\t{model_name}\t{emb_type}\t{validauc}\t{validacc}\t{best_epoch}")
    print(f"model: {os.path.join(ckpt_path, emb_type + '_model.ckpt')}")
    print(f"end: {datetime.datetime.now()}")