"""Mix a synthetic training pool with oversampled survey pairs.

train = synthetic train + survey train x oversample; val = survey val (checkpoints are selected on survey pairs).
"""
import argparse
import pickle

ap = argparse.ArgumentParser()
ap.add_argument("--synth", default="runs/refiner/reconstructor/pool_synth.pkl")
ap.add_argument("--survey", default="runs/survey_pairs.pkl")
ap.add_argument("--oversample", type=int, default=15)
ap.add_argument("--out", default="runs/refiner/reconstructor/pool.pkl")
a = ap.parse_args()
S = pickle.load(open(a.synth, "rb")); R = pickle.load(open(a.survey, "rb"))
train = S["train"] + R["train"] * a.oversample
val = R["val"]
pickle.dump({"train": train, "val": val, "version": 2}, open(a.out, "wb"))
n_survey = len(R["train"]) * a.oversample
print(f"mixed: train={len(train)} (survey effective share {n_survey/len(train):.1%}) "
      f"val={len(val)} (all survey) -> {a.out}")
