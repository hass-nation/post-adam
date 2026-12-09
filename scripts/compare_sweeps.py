"""
Step 9: build the side-by-side comparison table (Best Val Loss,
Time-to-Target-Loss, Step Count, Peak VRAM) across AdamW, Muon, and the
custom optimizer, from each optimizer's results/<name>_sweep_summary.json.
"""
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


def main():
    optimizers = ["adamw", "muon", "custom"]
    summaries = {}
    for name in optimizers:
        path = os.path.join(RESULTS_DIR, f"{name}_sweep_summary.json")
        if not os.path.exists(path):
            print(f"Missing {path}, skipping {name}")
            continue
        with open(path) as f:
            summaries[name] = json.load(f)

    # Target loss for time-to-target: slightly above the worst optimizer's
    # best achieved loss, so every optimizer has a chance of reaching it.
    all_best = [s["best_val_loss"] for s in summaries.values() if s["best_val_loss"] is not None]
    target_loss = max(all_best) * 1.02 if all_best else None

    rows = []
    for name, summary in summaries.items():
        best_lr = summary["best_lr"]
        best_point = next(r for r in summary["sweep_results"] if r["lr"] == best_lr)

        run_name = {
            "adamw": f"adamw_lr{best_lr:.0e}",
            "muon": f"muon_lr{best_lr:.0e}",
            "custom": f"custom_v1_lr{best_lr:.0e}",
        }[name]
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
