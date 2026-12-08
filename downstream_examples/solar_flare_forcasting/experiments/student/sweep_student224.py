"""Create a wandb Bayesian sweep for one student and one distillation method (distillation-plan.txt).
Search space: the teacher's (teacher_224/sweep_css.yaml) plus the teacher weight beta. Each trial runs
train_student224.py; the settings not searched (epochs, patience, ...) come from the `student` section of config_224.yaml.

From downstream_examples/solar_flare_forcasting:
    /home/rakshyapanta/.conda/envs/suryaenv/bin/python experiments/student/sweep_student224.py --model cnn --kd logit
then start an agent per GPU with the `wandb agent <sweep id>` line it prints:
    CUDA_VISIBLE_DEVICES=0 /home/rakshyapanta/.conda/envs/suryaenv/bin/wandb agent --count 20 <sweep id>

--kd none: the labels-only sweep (no beta), the plan's second baseline.
"""

import argparse
import sys

import wandb
import yaml

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["cnn", "tinyvit"], required=True)
p.add_argument("--kd", choices=["none", "logit", "feature", "logit_feature"], required=True)
p.add_argument("--trials", type=int, default=20)
p.add_argument("--teacher_folder", help="passed to every trial; default: student.teacher_folder in config_224.yaml")
p.add_argument("--prefix", default="", help="passed to every trial, e.g. test_CSS_ -> group test_CSS_student_<model>_<kd>")
p.add_argument("--teacher_folder", help="passed to every trial; default: student.teacher_folder in config_224.yaml")
p.add_argument("--prefix", default="", help="passed to every trial, e.g. test_CSS_ -> group test_CSS_student_<model>_<kd>")
args = p.parse_args()
fixed = (["--teacher_folder", args.teacher_folder] if args.teacher_folder else []) + \
        (["--prefix", args.prefix] if args.prefix else [])
fixed = (["--teacher_folder", args.teacher_folder] if args.teacher_folder else []) + \
        (["--prefix", args.prefix] if args.prefix else [])

parameters = {
    "learning_rate": {"distribution": "log_uniform_values", "min": 1e-6, "max": 3e-4},
    "dropout": {"values": [0, 0.1, 0.3, 0.5]},
    "pos_weight": {"values": ["plain", "half", "full"]},        # class weight; plain = no class weight
}
if args.kd == "logit_feature":
    parameters["beta"] = {"value": 1}                       # fixed at 1 for the first round
elif args.kd != "none":
    parameters["beta"] = {"values": [0.5, 1, 2]}

wandb.sweep({
    "name": f"{args.prefix}student_{args.model}_{args.kd}",
    "name": f"{args.prefix}student_{args.model}_{args.kd}",
    "program": "experiments/student/train_student224.py",
    "method": "bayes",
    "metric": {"name": "valid/best_css", "goal": "maximize"},
    "run_cap": args.trials,
    "parameters": parameters,
    "command": [sys.executable, "${program}", "--model", args.model, "--kd", args.kd, *fixed, "${args}"],
    "command": [sys.executable, "${program}", "--model", args.model, "--kd", args.kd, *fixed, "${args}"],
}, project=yaml.safe_load(open("config_224.yaml"))["wandb"]["project"])
