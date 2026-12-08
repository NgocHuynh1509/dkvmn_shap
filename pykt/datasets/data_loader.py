

import os
import sys
import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np

if torch.cuda.is_available():
    from torch.cuda import FloatTensor, LongTensor
else:
    from torch import FloatTensor, LongTensor


class KTDataset(Dataset):
    """
    Dataset for Knowledge Tracing.

    Supports:
        - Train data
        - Validation data
        - Common test data
        - Question-level evaluation

    Input types:
        - questions
        - concepts

    Note:
        This version does not use timestamps or usetimes.
    """

    def __init__(self, file_path, input_type, folds, qtest=False):
        super(KTDataset, self).__init__()

        sequence_path = file_path
        self.input_type = input_type
        self.qtest = qtest

        folds = sorted(list(folds))
        folds_str = "_" + "_".join([str(_) for _ in folds])

        if self.qtest:
            processed_data = file_path + folds_str + "_qtest.pkl"
        else:
            processed_data = file_path + folds_str + ".pkl"

        if not os.path.exists(processed_data):

            print(f"Start preprocessing {file_path} fold: {folds_str}...")

            if self.qtest:
                self.dori, self.dqtest = self.__load_data__(
                    sequence_path, folds
                )
                save_data = [self.dori, self.dqtest]

            else:
                self.dori = self.__load_data__(
                    sequence_path, folds
                )
                save_data = self.dori

            pd.to_pickle(save_data, processed_data)

        else:
            print(f"Read data from processed file: {processed_data}")

            if self.qtest:
                self.dori, self.dqtest = pd.read_pickle(processed_data)

            else:
                self.dori = pd.read_pickle(processed_data)

                for key in self.dori:
                    self.dori[key] = self.dori[key]

        print(
            f"file path: {file_path}, "
            f"qlen: {len(self.dori['qseqs'])}, "
            f"clen: {len(self.dori['cseqs'])}, "
            f"rlen: {len(self.dori['rseqs'])}"
        )

    def __len__(self):
        return len(self.dori["rseqs"])

    def __getitem__(self, index):

        dcur = dict()

        mseqs = self.dori["masks"][index]

        for key in self.dori:

            if key in ["masks", "smasks"]:
                continue

            if len(self.dori[key]) == 0:
                dcur[key] = self.dori[key]
                dcur["shft_" + key] = self.dori[key]
                continue

            seqs = self.dori[key][index][:-1] * mseqs
            shft_seqs = self.dori[key][index][1:] * mseqs

            dcur[key] = seqs
            dcur["shft_" + key] = shft_seqs

        dcur["masks"] = mseqs
        dcur["smasks"] = self.dori["smasks"][index]

        if not self.qtest:
            return dcur

        else:
            dqtest = dict()

            for key in self.dqtest:
                dqtest[key] = self.dqtest[key][index]

            return dcur, dqtest

    def __load_data__(self, sequence_path, folds, pad_val=-1):

        # Khong su dung timestamps va usetimes
        dori = {
            "qseqs": [],
            "cseqs": [],
            "rseqs": [],
            "smasks": []
        }

        df = pd.read_csv(sequence_path)

        # Loc du lieu theo fold (test_sequences.csv co the khong co cot fold -> lay het)
        if "fold" in df.columns:
            df = df[df["fold"].isin(folds)]

        interaction_num = 0

        dqtest = {
            "qidxs": [],
            "rests": [],
            "orirow": []
        }

        for i, row in df.iterrows():

            # Knowledge concept sequence
            if "concepts" in self.input_type:
                dori["cseqs"].append(
                    [int(_) for _ in str(row["concepts"]).split(",")]
                )

            # Question sequence
            if "questions" in self.input_type:
                dori["qseqs"].append(
                    [int(_) for _ in str(row["questions"]).split(",")]
                )

            # Response sequence
            dori["rseqs"].append(
                [int(_) for _ in str(row["responses"]).split(",")]
            )

            # Select masks
            dori["smasks"].append(
                [int(_) for _ in str(row["selectmasks"]).split(",")]
            )

            interaction_num += dori["smasks"][-1].count(1)

            # Question-level evaluation
            if self.qtest:

                dqtest["qidxs"].append(
                    [int(_) for _ in str(row["qidxs"]).split(",")]
                )

                dqtest["rests"].append(
                    [int(_) for _ in str(row["rest"]).split(",")]
                )

                dqtest["orirow"].append(
                    [int(_) for _ in str(row["orirow"]).split(",")]
                )

        # Convert data to Tensor
        for key in dori:

            if key != "rseqs":
                dori[key] = LongTensor(dori[key])

            else:
                dori[key] = FloatTensor(dori[key])

        # Create masks
        mask_seqs = (
            (dori["cseqs"][:, :-1] != pad_val)
            *
            (dori["cseqs"][:, 1:] != pad_val)
        )

        dori["masks"] = mask_seqs

        dori["smasks"] = (
            dori["smasks"][:, 1:] != pad_val
        )

        print(f"interaction_num: {interaction_num}")

        if self.qtest:

            for key in dqtest:
                dqtest[key] = LongTensor(dqtest[key])[:, 1:]

            return dori, dqtest

        return dori
