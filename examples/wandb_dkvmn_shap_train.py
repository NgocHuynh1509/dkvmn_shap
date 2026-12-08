import argparse
from wandb_train import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="xes3g5m")
    parser.add_argument("--model_name", type=str, default="dkvmn_shap")
    parser.add_argument("--emb_type", type=str, default="qid")
    parser.add_argument("--save_dir", type=str, default="saved_model")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--num_epochs", type=int, default=None)   # None -> kt_config.train_config
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--use_wandb", type=int, default=0)
    parser.add_argument("--add_uuid", type=int, default=0)

    # tham so model: None -> lay tu configs/kt_config.json["dkvmn_shap"]
    parser.add_argument("--dim_s", type=int, default=None)
    parser.add_argument("--size_m", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None)      # L_SHAP
    parser.add_argument("--lam_rr", type=float, default=None)    # L_RR
    parser.add_argument("--lam_ent", type=float, default=None)   # L_ENT
    parser.add_argument("--k_rel", type=int, default=None)
    parser.add_argument("--n_sel", type=int, default=None)
    parser.add_argument("--n_coal", type=int, default=None)
    parser.add_argument("--use_question", type=int, default=None)
    # data khong co timestamp -> nhanh thoi gian dang KHOA (use_time=false trong kt_config)
    parser.add_argument("--use_time", type=int, default=None)  # None -> kt_config (false)

    # do kho nap tu file (vd ../XES_diff.json, gia tri = ti le lam dung); rong -> tinh tu tap train
    parser.add_argument("--diff_path", type=str, default="")
    parser.add_argument("--diff_is_correct_rate", type=int, default=1)

    # ve bieu do sau khi train (1 = co, 0 = khong)
    parser.add_argument("--plot", type=int, default=1)

    params = vars(parser.parse_args())
    main(params)
