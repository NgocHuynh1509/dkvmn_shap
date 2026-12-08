import torch
from .dkvmn import DKVMN
from .dkvmn_shap import DKVMN_SHAP

device = "cpu" if not torch.cuda.is_available() else "cuda"

def init_model(model_name, model_config, data_config, emb_type, dataset_name=None):
    if model_name == "dkvmn":
        model = DKVMN(data_config["num_c"], **model_config, emb_type=emb_type).to(device)
    elif model_name == "dkvmn_shap":
        model = DKVMN_SHAP(num_c=data_config["num_c"], num_q=data_config["num_q"],
                           **model_config, emb_type=emb_type).to(device)
    else:
        raise ValueError(f"model {model_name} chua duoc ho tro")
    return model