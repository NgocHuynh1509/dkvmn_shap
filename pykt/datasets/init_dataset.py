"""Khởi tạo DataLoader cho dkvmn / dkvmn_shap (dữ liệu không có timestamp)."""
import os

from torch.utils.data import DataLoader

from .data_loader import KTDataset

SUPPORTED_MODELS = ["dkvmn", "dkvmn_shap"]


def _check(model_name):
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"model {model_name} chua duoc ho tro, chi co {SUPPORTED_MODELS}")


def init_dataset4train(dataset_name, model_name, data_config, i, batch_size, **kwargs):
    _check(model_name)
    print(f"dataset_name:{dataset_name}")
    data_config = data_config[dataset_name]
    print(f"data_config:{data_config}")
    all_folds = set(data_config["folds"])
    path = os.path.join(data_config["dpath"], data_config["train_valid_file"])
    curvalid = KTDataset(path, data_config["input_type"], {i})
    curtrain = KTDataset(path, data_config["input_type"], all_folds - {i})
    train_loader = DataLoader(curtrain, batch_size=batch_size)
    valid_loader = DataLoader(curvalid, batch_size=batch_size)
    return train_loader, valid_loader


def init_test_datasets(data_config, model_name, batch_size, **kwargs):
    """Tra ve test_loader (test_sequences.csv); None neu khong co file."""
    _check(model_name)
    path = os.path.join(data_config["dpath"], data_config["test_file"])
    if not os.path.exists(path):
        print(f"khong tim thay {path}, bo qua test")
        return None
    test_dataset = KTDataset(path, data_config["input_type"], {-1})
    return DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
