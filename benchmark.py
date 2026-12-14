# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "requests",
# ]
# ///

import csv
import json
import os
import time
import requests
from datetime import datetime
from pathlib import Path

from client import BalatroClient
from heuristics import BASE_WEIGHTS, score_tag
from search import (
    CONSUMABLE_TARGET_COUNTS,
    DESTROY_TARGET_CARDS,
    choose_hand_or_discard,
    handle_booster_pack,
    run_shop_hill_climbing,
)


def run_single_episode(
    client: BalatroClient,
    weights: dict,
    log_decisions: bool = False,
    verbose: bool = False,
) -> dict:
    """
    Play one complete run from Ante 1 Small Blind to Ante 8 Boss Blind (or Game Over).
    Returns metrics and optional decision trace.
    """
    t0 = time.perf_counter()
    client.rpc("menu")
    raw = client.rpc("start", {"deck": "RED", "stake": "WHITE"})
    state = client.get_public_state(raw)

    blinds_cleared = 0
    last_round_chips = 0
    decision_log = []

    while state["state"] != "GAME_OVER":
        phase = state["state"]

        if phase == "BLIND_SELECT":
            current_blind = next(
                (b for b in state["blinds"].values() if b.get("status") == "SELECT"),
                None,
            )
            if verbose and current_blind:
                print(
                    f"  Ante {state['ante_num']} | {current_blind['name']} "
                    f"(Target: {current_blind['score']:,}) | ${state['money']}"
                )

            if (
                current_blind
                and current_blind["type"] in ("SMALL", "BIG")
                and score_tag(current_blind.get("tag_name", ""), state, weights) > weights["w_skip_threshold"]
            ):
                if log_decisions:
                    decision_log.append(("SKIP", current_blind["type"], current_blind.get("tag_name")))
                raw = client.rpc("skip")
            else:
                if log_decisions:
                    decision_log.append(("SELECT", current_blind["type"] if current_blind else "UNKNOWN"))
                raw = client.rpc("select")

        elif phase == "SELECTING_HAND":
            last_round_chips = int(state.get("round", {}).get("chips", 0))

            # Use any held consumable now that hand cards are drawn
            cons_cards = state.get("consumables", {}).get("cards", [])
            hand_cards = state.get("hand", {}).get("cards", [])
            used_consumable = False
            for c_idx, cons in enumerate(cons_cards):
                c_key = cons.get("key", "")
                if c_key in CONSUMABLE_TARGET_COUNTS and len(hand_cards) >= CONSUMABLE_TARGET_COUNTS[c_key]:
                    needed = CONSUMABLE_TARGET_COUNTS[c_key]
                    # Destroy lowest cards with Hanged Man; buff/convert highest cards otherwise
                    ranked = sorted(
                        range(len(hand_cards)),
                        key=lambda idx: hand_cards[idx].get("value", {}).get("nominal", 0),
                        reverse=(c_key not in DESTROY_TARGET_CARDS),
                    )
                    targets = sorted(ranked[:needed])
                    if verbose:
                        print(f"    [HAND] Using consumable {c_key} on targets={targets}")
                    if log_decisions:
                        decision_log.append(("USE_CONSUMABLE", c_key, targets))
                    raw = client.rpc("use", {"consumable": c_idx, "cards": targets})
                    used_consumable = True
                    break

            if used_consumable:
                state = client.get_public_state(raw)
                continue

            action, indices = choose_hand_or_discard(state, weights)
            if verbose:
                cards_str = [state["hand"]["cards"][i]["key"] for i in indices]
                print(f"    -> {action.upper()} {cards_str}")
            if log_decisions:
                decision_log.append((action.upper(), indices))
            raw = client.rpc(action, {"cards": indices})

        elif phase == "ROUND_EVAL":
            blinds_cleared += 1
            last_round_chips = int(raw.get("round", {}).get("chips", last_round_chips))
            raw = client.rpc("cash_out")

        elif phase == "SHOP":
            raw = run_shop_hill_climbing(client, state, weights, decision_log if log_decisions else None, verbose=verbose)

        elif phase == "SMODS_BOOSTER_OPENED":
            raw = handle_booster_pack(client, state, weights, decision_log if log_decisions else None, verbose=verbose)

        else:
            if verbose:
                print(f"    [WAIT] Unhandled phase: {phase}")
            time.sleep(0.2)
            raw = client.rpc("gamestate")

        state = client.get_public_state(raw)

    elapsed_sec = time.perf_counter() - t0
    won = bool(raw.get("won", False))
    ante_reached = int(raw.get("ante_num", 1))
    final_chips = int(raw.get("round", {}).get("chips", last_round_chips))

    return {
        "won": won,
        "ante_num": ante_reached,
        "blinds_cleared": blinds_cleared,
        "final_score": final_chips,
        "duration_sec": round(elapsed_sec, 2),
        "decision_log": decision_log,
    }


def evaluate_weights(
    client: BalatroClient,
    weights: dict,
    num_runs: int = 10,
    label: str = "baseline",
    save_dir: str = "results",
    log_decisions: bool = True,
    verbose: bool = False,
) -> dict:
    """
    Run `num_runs` episodes with `weights`, print live progress, and save summary + per-run CSV/logs.
    """
    out_path = Path(save_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    runs = []
    wins = 0
    total_ante = 0
    total_blinds = 0
    total_score = 0

    print(f"\n=== Benchmarking '{label}' over {num_runs} runs ===")
    for run_idx in range(1, num_runs + 1):
        try:
            res = run_single_episode(client, weights, log_decisions=log_decisions, verbose=verbose)
        except (requests.exceptions.RequestException, RuntimeError) as exc:
            print(f"[Run {run_idx:02d}/{num_runs:02d}] Aborted due to RPC error/timeout: {exc}")
            try:
                time.sleep(1.0)
                client.rpc("menu")
            except Exception:
                print("  -> Server unresponsive; restart 'balatrobot serve' if subsequent runs fail.")
            continue

        if res["won"]:
            wins += 1
        total_ante += res["ante_num"]
        total_blinds += res["blinds_cleared"]
        total_score += res["final_score"]

        win_rate_so_far = (wins / run_idx) * 100.0
        print(
            f"[Run {run_idx:02d}/{num_runs:02d}] "
            f"Won (Ante 8): {str(res['won']):<5} | "
            f"Ante Reached: {res['ante_num']} | "
            f"Blinds Cleared: {res['blinds_cleared']:2d}/24 | "
            f"Final Chips: {res['final_score']:,} | "
            f"Time: {res['duration_sec']}s | "
            f"Win Rate: {win_rate_so_far:.1f}%"
        )

    summary = {
        "label": label,
        "timestamp": timestamp,
        "num_runs": num_runs,
        "win_rate_pct": round((wins / num_runs) * 100.0, 2),
        "wins": wins,
        "avg_ante": round(total_ante / num_runs, 2),
        "avg_blinds_cleared": round(total_blinds / num_runs, 2),
        "avg_final_score": round(total_score / num_runs, 2),
        "weights": weights,
    }

    # Save summary JSON
    summary_file = out_path / f"{label}_summary_{timestamp}.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save per-run CSV table
    csv_file = out_path / f"{label}_runs_{timestamp}.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "won", "ante_num", "blinds_cleared", "final_score", "duration_sec"])
        for idx, r in enumerate(runs, start=1):
            writer.writerow([idx, r["won"], r["ante_num"], r["blinds_cleared"], r["final_score"], r["duration_sec"]])

    # Save decision logs for inspection / presentation
    if log_decisions:
        logs_file = out_path / f"{label}_decisions_{timestamp}.json"
        with open(logs_file, "w", encoding="utf-8") as f:
            json.dump(
                [{"run": idx, "won": r["won"], "ante_num": r["ante_num"], "decisions": r["decision_log"]} for idx, r in enumerate(runs, start=1)],
                f,
                indent=2,
            )

    print(
        f"\n--- Summary ({label}) ---\n"
        f"Win Rate (Ante 8): {summary['win_rate_pct']}% ({wins}/{num_runs})\n"
        f"Avg Ante Reached:  {summary['avg_ante']}\n"
        f"Avg Blinds Cleared:{summary['avg_blinds_cleared']} / 24\n"
        f"Avg Final Score:   {summary['avg_final_score']:,.0f}\n"
        f"Saved results to:  {out_path.resolve()}\n"
    )
    return summary


if __name__ == "__main__":
    client = BalatroClient()
    # Set verbose=True whenever you want live step-by-step telemetry during a presentation
    evaluate_weights(client, BASE_WEIGHTS, num_runs=5, label="baseline", verbose=True)