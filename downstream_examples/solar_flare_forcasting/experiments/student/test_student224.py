"""Test scores of trained students: each run folder's best.pth on test.csv, at the cut-off used on validation.
Run it only for the students chosen on validation (compare_students.py prints their folders).
Saves test_results.json and test_predictions.csv into each run folder.

From downstream_examples/solar_flare_forcasting:
    CUDA_VISIBLE_DEVICES=1 conda run -n suryaenv --no-capture-output python experiments/student/test_student224.py \
        experiments/results_224/students/cnn_logit/<run> experiments/results_224/students/cnn_none/<run>
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher_224"))

from teacher224_lora import Flare224Dataset, round4, scores_at, show
from train_student224 import STUDENTS, predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path, help="student run folders with best.pth and results.json")
    folders = p.parse_args().folders
    cfg = yaml.safe_load(open("config_224.yaml"))
    d = cfg["data"]

    test = Flare224Dataset(d, d["test_flare_data_path"])
    loader = DataLoader(test, batch_size=d["batch_size"], num_workers=d["num_data_workers"])

    for folder in folders:
        valid = json.load(open(folder / "results.json"))
        model = STUDENTS[valid["model"]]().cuda()
        model.load_state_dict(torch.load(folder / "best.pth", map_location="cuda"))
        probs = predict(model, loader)
        result = round4(scores_at(test.labels, probs, valid["threshold"]))
        json.dump(result, open(folder / "test_results.json", "w"), indent=1)
        test.samples.assign(prob=probs, flare=probs >= valid["threshold"])[
            ["timestamp", d["label_column"], "prob", "flare"]].to_csv(folder / "test_predictions.csv", index=False)
        print(f"{folder}\n  test: {show(result)}")


if __name__ == "__main__":
    main()
