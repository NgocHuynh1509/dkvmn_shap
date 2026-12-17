import argparse
from wandb_train import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="assist2015")
    parser.add_argument("--model_name", type=str, default="dkvmn")
    parser.add_argument("--emb_type", type=str, default="qid")
    parser.add_argument("--save_dir", type=str, default="saved_model")
    # parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.2)
    
    parser.add_argument("--dim_s", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--size_m", type=int, default=50)
   
    # loss XAI (0 = tat -> DKVMN goc)
    parser.add_argument("--lam_rr", type=float, default=0.0)      # right-for-the-right-reasons
    parser.add_argument("--lam_sign", type=float, default=0.0)    # attribution co dau
    parser.add_argument("--lam_faith", type=float, default=0.0)   # trung thuc voi viec xoa that
    parser.add_argument("--aux_every", type=int, default=1)       # tinh loss XAI moi k buoc

    parser.add_argument("--use_wandb", type=int, default=1)
    parser.add_argument("--add_uuid", type=int, default=1)
    args = parser.parse_args()

    params = vars(args)
    main(params)
