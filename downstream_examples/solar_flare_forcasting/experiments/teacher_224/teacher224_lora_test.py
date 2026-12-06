"""Test-set predictions of the finetuned teacher at 224.

Run from downstream_examples/solar_flare_forcasting, after teacher224_lora.py:
    CUDA_VISIBLE_DEVICES=0 /home/rakshyapanta/.conda/envs/suryaenv/bin/python experiments/teacher_224/teacher224_lora_test.py \
    --run_name cosine_lr1.3e-06_wd3.6e-04_pwhalf_1116-144409
"""
    # --run_name sweep_correct_css/warmup_cosine_lr1.2e-06_wd1.1e-04_pwhalf_1114-224416

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from teacher224_lora import Flare224Dataset, add_lora, load_teacher_224, predict, round4, scores_at


def main():
    cfg = yaml.safe_load(open("config_224.yaml"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", default=cfg["run_name"], help="results subfolder with best.pth and results.json")
    d = cfg["data"]
    out = Path(cfg["output_folder"]) / parser.parse_args().run_name

    # 1. Test data
    test = Flare224Dataset(d, d["test_flare_data_path"])
    loader = DataLoader(test, batch_size=d["batch_size"], num_workers=d["num_data_workers"])

    # 2. The finetuned model: teacher at 224 + LoRA, with the weights from best.pth
    model = add_lora(load_teacher_224(cfg), cfg)
    model.load_state_dict(torch.load(out / "best.pth", map_location="cpu"))
    model = model.cuda()

    # 3. Predict, and call a flare when the probability reaches the validation cut-off
    threshold = json.load(open(out / "results.json"))["threshold"]
    probs = predict(model, loader)
    flare = probs >= threshold

    # 4. Test scores at the validation cut-off: ROC-AUC, TSS, HSS, CSS and F1
    result = round4(scores_at(test.labels, probs, threshold))
    print(json.dumps(result, indent=1))

    # 5. Save test_predictions.csv
    json.dump(result, open(out / "test_results.json", "w"), indent=1)
    test.samples.assign(prob=probs, flare=flare)[["timestamp", d["label_column"], "prob", "flare"]].to_csv(
        out / "test_predictions.csv", index=False)
    print(f"saved {out}/test_predictions.csv and test_results.json")


if __name__ == "__main__":
    main()
