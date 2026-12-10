"""
Step 9: build the side-by-side comparison table (Best Val Loss,
Time-to-Target-Loss, Step Count, Peak VRAM) across AdamW, Muon, and the
custom optimizer, from each optimizer's results/<name>_sweep_summary.json.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from post_adam.train import RESULTS_DIR


def time_to_target(run_json: dict, target_loss: float):
    history = run_json.get("history", [])
    for rec in history:
        if rec["val_loss"] <= target_loss:
            return rec["wall_clock_s"], rec["step"]
    return None, None


SUMMARY_FILENAMES = {
    "adamw": "adamw_sweep_summary.json",
    "muon": "muon_sweep_summary.json",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--custom-variant", default="v1",
                         help="Which custom-optimizer (H3) ablation variant's summary to compare "
                              "(matches scripts/run_sweep.py --custom-variant).")
    parser.add_argument("--h1-variant", default="blend_0.5",
                         help="Which H1 (spectral-blend) alpha point's summary to compare "
                              "(matches scripts/run_sweep.py --h1-variant).")
    parser.add_argument("--target-loss", type=float, default=None,
                         help="Fixed val_loss threshold for time-to-target. If omitted, "
                              "defaults to the midpoint between the model's loss at init "
                              "and the best loss any optimizer reached -- a standard "
                              "'time to halfway-to-best' training-speed metric, not an "
                              "arbitrary multiplier of the worst optimizer's result.")
    args = parser.parse_args()

    def run_name_for(name: str, lr: float) -> str:
        return {"adamw": f"adamw_lr{lr:.0e}",
                "muon": f"muon_lr{lr:.0e}",
                "custom": f"custom_{args.custom_variant}_lr{lr:.0e}",
                "h1": f"h1_{args.h1_variant}_lr{lr:.0e}"}[name]

    filenames = dict(SUMMARY_FILENAMES)
    filenames["custom"] = f"custom_{args.custom_variant}_sweep_summary.json"
    filenames["h1"] = f"h1_{args.h1_variant}_sweep_summary.json"

    summaries = {}
    for name, filename in filenames.items():
        path = os.path.join(RESULTS_DIR, filename)
        if not os.path.exists(path):
            print(f"Missing {path}, skipping {name}")
            continue
        with open(path) as f:
            summaries[name] = json.load(f)

    if args.target_loss is not None:
        target_loss = args.target_loss
    else:
        # Midpoint between the model's loss at initialization and the best
        # loss any optimizer reached: a standard, interpretable "time to
        # halfway progress" metric, computed from data actually in the
        # results rather than an arbitrary multiplier.
        all_best = [s["best_val_loss"] for s in summaries.values() if s["best_val_loss"] is not None]
        init_losses = []
        for name, filename in filenames.items():
            if name not in summaries:
                continue
            best_lr = summaries[name]["best_lr"]
            run_name = run_name_for(name, best_lr)
            run_path = os.path.join(RESULTS_DIR, f"{run_name}.json")
            if os.path.exists(run_path):
                with open(run_path) as f:
                    history = json.load(f).get("history", [])
                if history:
                    init_losses.append(history[0]["val_loss"])
        if all_best and init_losses:
            target_loss = (max(init_losses) + min(all_best)) / 2
        elif all_best:
            target_loss = max(all_best) * 1.02  # fallback if init loss unavailable
        else:
            target_loss = None

    rows = []
    for name, summary in summaries.items():
        best_lr = summary["best_lr"]
        best_point = next(r for r in summary["sweep_results"] if r["lr"] == best_lr)

        run_name = run_name_for(name, best_lr)
        run_path = os.path.join(RESULTS_DIR, f"{run_name}.json")
        ttt_s, ttt_step = (None, None)
        if os.path.exists(run_path) and target_loss is not None:
            with open(run_path) as f:
                run_json = json.load(f)
            ttt_s, ttt_step = time_to_target(run_json, target_loss)

        rows.append({
            "optimizer": name,
            "best_lr": best_lr,
            "best_val_loss": best_point["best_val_loss"],
            "wall_clock_s": best_point["total_wall_clock_s"],
            "peak_vram_mb": best_point["peak_vram_mb"],
            "time_to_target_s": ttt_s,
            "step_at_target": ttt_step,
            "nan_detected": best_point["nan_detected"],
        })

    print(f"\n{'Optimizer':<10} {'BestLR':>8} {'BestValLoss':>12} {'WallClock(s)':>13} "
          f"{'PeakVRAM(MB)':>13} {'TimeToTarget(s)':>16} {'StepAtTarget':>13}")
    for r in rows:
        ttt = f"{r['time_to_target_s']:.1f}" if r["time_to_target_s"] is not None else "n/a"
        step = str(r["step_at_target"]) if r["step_at_target"] is not None else "n/a"
        print(f"{r['optimizer']:<10} {r['best_lr']:>8.0e} {r['best_val_loss']:>12.4f} "
              f"{r['wall_clock_s']:>13.1f} {r['peak_vram_mb']:>13.0f} {ttt:>16} {step:>13}")
    if target_loss is not None:
        print(f"\n(target_loss for time-to-target = {target_loss:.4f})")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "step9_comparison.json"), "w") as f:
        json.dump({"target_loss": target_loss, "rows": rows}, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "step9_comparison.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\nWritten to results/step9_comparison.json / .csv")


if __name__ == "__main__":
    main()
