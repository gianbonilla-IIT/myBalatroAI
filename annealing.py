import copy
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import requests

from benchmark import BalatroClient, run_single_episode
from heuristics import BASE_WEIGHTS

# ==============================================================================
# Simulated Annealing Configuration
# ==============================================================================

# Relative perturbation scales per weight key (roughly +/-12% to 20% of baseline)
PERTURB_SCALES = {
    "w_flat_chips": 2.0,
    "w_flat_mult": 2.5,
    "w_x_mult": 4.0,
    "w_x_mult_ante_scale": 0.04,
    "w_flat_ante_decay": 0.04,
    "w_scaling": 2.5,
    "w_economy": 2.0,
    "w_synergy": 2.0,
    "w_money": 0.25,
    "w_reroll_prior": 1.5,
    "w_planet": 1.5,
    "w_tarot": 1.5,
    "w_skip_threshold": 2.0,
    "w_discard_bias": 0.25,
}

# Reasonable lower/upper bounds so weights stay within sensible Balatro heuristics
WEIGHT_BOUNDS = {
    "w_flat_chips": (1.0, 35.0),
    "w_flat_mult": (2.0, 45.0),
    "w_x_mult": (8.0, 65.0),
    "w_x_mult_ante_scale": (0.0, 0.60),
    "w_flat_ante_decay": (0.0, 0.50),
    "w_scaling": (4.0, 50.0),
    "w_economy": (2.0, 35.0),
    "w_synergy": (2.0, 35.0),
    "w_money": (0.2, 4.0),
    "w_reroll_prior": (0.5, 25.0),
    "w_planet": (1.0, 25.0),
    "w_tarot": (1.0, 25.0),
    "w_skip_threshold": (5.0, 35.0),
    "w_discard_bias": (0.1, 5.0),
}


def perturb_weights(weights: dict, rng: random.Random, num_keys_to_tweak: int = 3) -> dict:
    """Create a neighboring weight vector by perturbing `num_keys_to_tweak` parameters."""
    candidate = copy.deepcopy(weights)
    tunable_keys = [k for k in candidate.keys() if k in PERTURB_SCALES]
    chosen_keys = rng.sample(tunable_keys, k=min(num_keys_to_tweak, len(tunable_keys)))

    for key in chosen_keys:
        scale = PERTURB_SCALES[key]
        delta = rng.gauss(0.0, scale)
        low, high = WEIGHT_BOUNDS.get(key, (0.0, 100.0))
        new_val = max(low, min(high, candidate[key] + delta))
        candidate[key] = round(new_val, 4)

    return candidate


def compute_fitness(stats: dict) -> float:
    """
    Composite fitness score balancing Ante 8 wins, blinds cleared, ante reached,
    and log-scaled chip score to break ties smoothly on early-game losses.
    """
    win_rate = stats["win_rate_pct"] / 100.0
    avg_blinds = stats["avg_blinds_cleared"]
    avg_ante = stats["avg_ante"]
    avg_score = max(1.0, stats["avg_final_score"])

    return (
        (win_rate * 100.0)
        + (avg_blinds * 3.0)
        + (avg_ante * 2.0)
        + (math.log10(avg_score) * 0.5)
    )


def evaluate_candidate(
    client: BalatroClient,
    weights: dict,
    runs_per_eval: int = 3,
    verbose: bool = False,
) -> dict:
    """Run `runs_per_eval` unseeded games and return summary statistics + fitness."""
    wins = 0
    total_ante = 0
    total_blinds = 0
    total_score = 0
    completed = 0

    for run_idx in range(1, runs_per_eval + 1):
        try:
            res = run_single_episode(client, weights, log_decisions=False, verbose=verbose)
        except (requests.exceptions.RequestException, RuntimeError) as exc:
            print(f"    [Eval Run {run_idx}/{runs_per_eval}] RPC error/timeout: {exc}")
            try:
                time.sleep(1.5)
                client.rpc("menu")
            except Exception:
                print("    -> Server unresponsive; check 'balatrobot serve'.")
            continue

        completed += 1
        if res["won"]:
            wins += 1
        total_ante += res["ante_num"]
        total_blinds += res["blinds_cleared"]
        total_score += res["final_score"]
        print(
            f"    Run {run_idx}/{runs_per_eval}: "
            f"Won={str(res['won']):<5} | Ante {res['ante_num']} | "
            f"Blinds {res['blinds_cleared']:2d}/24 | "
            f"Score {res['final_score']:,} | Time {res['duration_sec']}s"
        )

    denom = max(1, completed)
    stats = {
        "completed_runs": completed,
        "wins": wins,
        "win_rate_pct": round((wins / denom) * 100.0, 2),
        "avg_ante": round(total_ante / denom, 2),
        "avg_blinds_cleared": round(total_blinds / denom, 2),
        "avg_final_score": round(total_score / denom, 2),
    }
    stats["fitness"] = round(compute_fitness(stats), 4)
    return stats


def load_latest_checkpoint(save_dir: str = "results/annealing") -> tuple[Path | None, dict | None]:
    """Return the most recently modified valid sa_weights_*.json checkpoint and its data."""
    ckpt_dir = Path(save_dir)
    if not ckpt_dir.exists():
        return None, None
    candidates = sorted(ckpt_dir.glob("sa_weights_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data.get("history"):
                return path, data
        except (OSError, json.JSONDecodeError):
            continue
    return None, None


def run_simulated_annealing(
    iterations: int = 25,
    runs_per_eval: int = 3,
    t_initial: float = 4.0,
    cooling_rate: float = 0.92,
    seed: int = 42,
    save_dir: str = "results/annealing",
    start_weights: dict | None = None,
    start_iteration: int = 0,
    start_temperature: float | None = None,
    resume_data: dict | None = None,
    resume_file: Path | str | None = None,
) -> dict:
    """Optimize BASE_WEIGHTS using Simulated Annealing and checkpoint every step."""
    rng = random.Random(seed)
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_file = Path(resume_file) if resume_file is not None else (out_dir / f"sa_weights_{timestamp}.json")

    client = BalatroClient()

    print("=== Simulated Annealing Optimization ===")
    print(f"Iterations: {iterations} | Runs/Eval: {runs_per_eval} | T0: {t_initial} | Cooling: {cooling_rate}")
    print(f"Checkpoints will be saved to: {checkpoint_file.resolve()}\n")

    def save_checkpoint(temp: float) -> None:
        payload = {
            "timestamp": resume_data.get("timestamp", timestamp) if resume_data else timestamp,
            "current_temperature": round(temp, 4),
            "best_fitness": best_fitness,
            "best_stats": best_stats,
            "best_weights": best_weights,
            "history": history,
        }
        tmp_file = checkpoint_file.with_suffix(".json.tmp")
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        tmp_file.replace(checkpoint_file)

    if resume_data and resume_data.get("history"):
        history = list(resume_data["history"])
        last_entry = history[-1]
        completed_iter = max(start_iteration, int(last_entry.get("iteration", len(history) - 1)))
        current_weights = copy.deepcopy(last_entry.get("weights", start_weights or BASE_WEIGHTS))
        current_stats = copy.deepcopy(last_entry.get("stats", {}))
        current_fitness = float(last_entry.get("fitness", compute_fitness(current_stats)))
        best_weights = copy.deepcopy(resume_data.get("best_weights", current_weights))
        best_stats = copy.deepcopy(resume_data.get("best_stats", current_stats))
        best_fitness = float(resume_data.get("best_fitness", compute_fitness(best_stats)))
        if start_temperature is not None:
            temperature = float(start_temperature)
        else:
            temperature = float(resume_data.get("current_temperature", t_initial)) * cooling_rate
        print(
            f"Resuming from {checkpoint_file.name} after Iter {completed_iter:02d} "
            f"(Best Fitness={best_fitness:.2f}, next T={temperature:.3f})..."
        )
    else:
        completed_iter = 0
        current_weights = copy.deepcopy(start_weights) if start_weights is not None else copy.deepcopy(BASE_WEIGHTS)
        print("[Iter 00] Evaluating initial BASE_WEIGHTS...")
        current_stats = evaluate_candidate(client, current_weights, runs_per_eval=runs_per_eval)
        current_fitness = current_stats["fitness"]

        best_weights = copy.deepcopy(current_weights)
        best_stats = copy.deepcopy(current_stats)
        best_fitness = current_fitness

        history = [
            {
                "iteration": 0,
                "temperature": round(t_initial, 4),
                "accepted": True,
                "fitness": current_fitness,
                "best_fitness": best_fitness,
                "stats": current_stats,
                "weights": current_weights,
            }
        ]
        temperature = t_initial
        save_checkpoint(temperature)

    for step in range(completed_iter + 1, iterations + 1):
        print(
            f"\n[Iter {step:02d}/{iterations:02d}] T={temperature:.3f} | "
            f"Current Best Fitness={best_fitness:.2f} (Avg Ante {best_stats.get('avg_ante', 0.0)})"
        )
        candidate_weights = perturb_weights(current_weights, rng, num_keys_to_tweak=3)
        candidate_stats = evaluate_candidate(client, candidate_weights, runs_per_eval=runs_per_eval)
        candidate_fitness = candidate_stats["fitness"]

        delta = candidate_fitness - current_fitness
        if delta >= 0:
            accepted = True
            accept_prob = 1.0
        else:
            accept_prob = math.exp(delta / max(1e-6, temperature))
            accepted = rng.random() < accept_prob

        if accepted:
            current_weights = candidate_weights
            current_stats = candidate_stats
            current_fitness = candidate_fitness

        if candidate_fitness > best_fitness:
            best_weights = copy.deepcopy(candidate_weights)
            best_stats = copy.deepcopy(candidate_stats)
            best_fitness = candidate_fitness
            print(
                f"  -> NEW BEST! Fitness={best_fitness:.2f} | "
                f"Avg Ante={best_stats['avg_ante']} | Win Rate={best_stats['win_rate_pct']}%"
            )
        else:
            status = f"ACCEPTED (p={accept_prob:.2f})" if accepted else f"REJECTED (p={accept_prob:.2f})"
            print(f"  -> Candidate Fitness={candidate_fitness:.2f} (delta={delta:+.2f}) -> {status}")

        history.append(
            {
                "iteration": step,
                "temperature": round(temperature, 4),
                "accepted": accepted,
                "fitness": candidate_fitness,
                "best_fitness": best_fitness,
                "stats": candidate_stats,
                "weights": candidate_weights,
            }
        )
        save_checkpoint(temperature)
        temperature *= cooling_rate

    print("\n=== Simulated Annealing Complete ===")
    print(f"Best Fitness:     {best_fitness:.2f}")
    print(f"Best Win Rate:    {best_stats.get('win_rate_pct', 0.0)}%")
    print(f"Best Avg Ante:    {best_stats.get('avg_ante', 0.0)}")
    print(f"Best Avg Blinds:  {best_stats.get('avg_blinds_cleared', 0.0)}/24")
    print(f"Saved best weights to: {checkpoint_file.resolve()}")
    return best_weights


if __name__ == "__main__":
    latest_ckpt, prior_data = load_latest_checkpoint("results/annealing")
    if latest_ckpt and prior_data:
        last_iter = int(prior_data["history"][-1].get("iteration", 0))
        next_temp = float(prior_data.get("current_temperature", 4.0)) * 0.92
        run_simulated_annealing(
            iterations=25,
            runs_per_eval=6,
            t_initial=4.0,
            cooling_rate=0.92,
            start_weights=prior_data.get("best_weights"),
            start_iteration=last_iter,
            start_temperature=next_temp,
            resume_data=prior_data,
            resume_file=latest_ckpt,
        )
    else:
        fallback_path = Path("results/annealing/sa_weights_20261215_150212.json")
        fallback_data = None
        if fallback_path.exists():
            with open(fallback_path, "r", encoding="utf-8") as f:
                fallback_data = json.load(f)
        run_simulated_annealing(
            iterations=25,
            runs_per_eval=6,
            t_initial=4.0,
            cooling_rate=0.92,
            start_weights=fallback_data.get("best_weights") if fallback_data else None,
        )