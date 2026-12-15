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
                time.sleep(1.0)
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


def run_simulated_annealing(
    iterations: int = 25,
    runs_per_eval: int = 3,
    t_initial: float = 4.0,
    cooling_rate: float = 0.92,
    seed: int = 42,
    save_dir: str = "results/annealing",
    start_weights: dict | None = None,
) -> dict:
    """Optimize BASE_WEIGHTS using Simulated Annealing and checkpoint every step."""
    rng = random.Random(seed)
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_file = out_dir / f"sa_weights_{timestamp}.json"

    client = BalatroClient()

    print("=== Simulated Annealing Optimization ===")
    print(f"Iterations: {iterations} | Runs/Eval: {runs_per_eval} | T0: {t_initial} | Cooling: {cooling_rate}")
    print(f"Checkpoints will be saved to: {checkpoint_file.resolve()}\n")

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

    def save_checkpoint(temp: float) -> None:
        payload = {
            "timestamp": timestamp,
            "current_temperature": round(temp, 4),
            "best_fitness": best_fitness,
            "best_stats": best_stats,
            "best_weights": best_weights,
            "history": history,
        }
        with open(checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    save_checkpoint(t_initial)

    temperature = t_initial
    for step in range(1, iterations + 1):
        print(f"\n[Iter {step:02d}/{iterations:02d}] T={temperature:.3f} | Current Best Fitness={best_fitness:.2f} (Avg Ante {best_stats['avg_ante']})")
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
            print(f"  -> NEW BEST! Fitness={best_fitness:.2f} | Avg Ante={best_stats['avg_ante']} | Win Rate={best_stats['win_rate_pct']}%")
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
    print(f"Best Win Rate:    {best_stats['win_rate_pct']}%")
    print(f"Best Avg Ante:    {best_stats['avg_ante']}")
    print(f"Best Avg Blinds:  {best_stats['avg_blinds_cleared']}/24")
    print(f"Saved best weights to: {checkpoint_file.resolve()}")
    return best_weights


if __name__ == "__main__":
    checkpoint_path = Path("results/annealing/sa_weights_20261215_150212.json")
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        prior_data = json.load(f)

    run_simulated_annealing(
        iterations=25,
        runs_per_eval=6,
        t_initial=4.0,
        cooling_rate=0.92,
        start_weights=prior_data["best_weights"],
    )