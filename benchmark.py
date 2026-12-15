# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "requests",
# ]
# ///

import os
import csv
import json
import time
import requests
import random
import string

from datetime import datetime
from pathlib import Path

from client import BalatroClient
from heuristics import BASE_WEIGHTS, get_optimal_joker_order, get_preferred_hand_archetype, score_tag
from scoring import RANK_ORDER, _card_rank, evaluate_poker_hand
from search import (
    CONSUMABLE_TARGET_COUNTS,
    DESTROY_TARGET_CARDS,
    arrange_jokers_for_shop_exit,
    choose_hand_or_discard,
    handle_booster_pack,
    run_shop_hill_climbing,
)

RESULTS_DIR = "results"
SUMMARIES_DIR = os.path.join(RESULTS_DIR, "summaries")
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")
DECISIONS_DIR = os.path.join(RESULTS_DIR, "decisions")
ANNEALING_DEBUG_DIR = os.path.join(RESULTS_DIR, "annealing", "debug")


def generate_random_seed() -> str:
    # Balatro seeds use 8 uppercase alphanumeric characters (excluding 0/O or standard A-Z0-9)
    alphabet = "123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"
    return "".join(random.choices(alphabet, k=8))


def run_single_episode(
    client: BalatroClient,
    weights: dict,
    log_decisions: bool = False,
    verbose: bool = False,
) -> dict:
    """
    Play one complete run from Ante 1 Small Blind to Ante 8 Boss Blind (or Game Over).
    Returns metrics (including `final_score`, `peak_chips`, and `final_jokers`) and optional decision trace.
    """
    t0 = time.perf_counter()
    client.rpc("menu")
    run_seed = "".join(random.choices("123456789ABCDEFGHIJKLMNPQRSTUVWXYZ", k=8))
    raw = client.rpc("start", {"deck": "RED", "stake": "WHITE", "seed": run_seed})
    state = client.get_public_state(raw)

    blinds_cleared = 0
    last_round_chips = 0
    peak_chips = 0
    decision_log = []
    played_hand_types_this_round: list[str] = []
    postponed_consumable_ids: set[str] = set()
    won_episode = False
    win_debug_info = None

    while state["state"] != "GAME_OVER":
        cur_round_chips = int(state.get("round", {}).get("chips", 0) or 0)
        if cur_round_chips > peak_chips:
            peak_chips = cur_round_chips

        if int(state.get("ante_num", 1)) > 8:
            won_episode = True
            win_debug_info = {
                "trigger": "loop_ante_gt_8",
                "seed": run_seed,
                "phase": state.get("state"),
                "ante_num": state.get("ante_num"),
                "raw_ante_num": raw.get("ante_num"),
                "round_chips": cur_round_chips,
                "blinds_cleared": blinds_cleared,
                "blinds": state.get("blinds"),
                "raw_won": raw.get("won"),
                "state_won": state.get("won"),
            }
            if verbose:
                print("    [WIN] Ante 8 cleared -> waiting 3s before starting next run...")
            time.sleep(3.0)
            break

        phase = state["state"]

        if phase == "BLIND_SELECT":
            played_hand_types_this_round.clear()
            postponed_consumable_ids.clear()

            # Ensure Ceremonial Dagger ordering is safe before selecting a Blind
            jokers_now = state.get("jokers", {}).get("cards", [])
            if any(j.get("key") == "j_ceremonial" for j in jokers_now) and len(jokers_now) > 1:
                safe_order = arrange_jokers_for_shop_exit(jokers_now, weights, state.get("ante_num", 1))
                if safe_order != list(range(len(jokers_now))):
                    try:
                        raw = client.rpc("rearrange", {"jokers": safe_order})
                        state = client.get_public_state(raw)
                    except Exception:
                        pass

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
            last_round_chips = int(state.get("round", {}).get("chips", 0) or 0)
            if last_round_chips > peak_chips:
                peak_chips = last_round_chips
            hand_cards = state.get("hand", {}).get("cards", [])

            # Verdant Leaf: sell cheapest non-eternal Joker if all cards are debuffed
            cur_blind = next((b for b in state.get("blinds", {}).values() if b.get("status") == "CURRENT"), {})
            if cur_blind.get("key") == "bl_final_leaf" and hand_cards and all(c.get("state", {}).get("debuff") for c in hand_cards):
                jokers_now = state.get("jokers", {}).get("cards", [])
                sellable = [
                    i for i, j in enumerate(jokers_now)
                    if not (isinstance(j.get("modifier"), dict) and j["modifier"].get("eternal"))
                ]
                if sellable:
                    worst_j = min(sellable, key=lambda idx: jokers_now[idx].get("cost", {}).get("sell", 0))
                    if verbose:
                        print(f"    [BOSS] Verdant Leaf -> selling Joker idx={worst_j}")
                    raw = client.rpc("sell", {"joker": worst_j})
                    state = client.get_public_state(raw)
                    continue

            # Use held consumables while preserving Observatory / Perkeo Planet anchors
            cons_cards = state.get("consumables", {}).get("cards", [])
            jokers_now = state.get("jokers", {}).get("cards", [])
            has_perkeo = any(j.get("key") == "j_perkeo" for j in jokers_now)
            has_observatory = "v_observatory" in state.get("used_vouchers", {})
            preferred_hand = get_preferred_hand_archetype(state)

            used_consumable = False
            for c_idx, cons in enumerate(cons_cards):
                c_id = str(cons.get("id", f"{c_idx}_{cons.get('key', '')}"))
                if c_id in postponed_consumable_ids:
                    continue

                c_key = cons.get("key", "")
                c_set = cons.get("set", "")

                # Keep 1 matching Planet in consumable slot if Observatory or Perkeo is active
                if (
                    c_set == "PLANET"
                    and (has_observatory or has_perkeo)
                    and preferred_hand.lower() in cons.get("label", "").lower()
                ):
                    postponed_consumable_ids.add(c_id)
                    continue

                if c_key in CONSUMABLE_TARGET_COUNTS and len(hand_cards) >= CONSUMABLE_TARGET_COUNTS[c_key]:
                    needed = CONSUMABLE_TARGET_COUNTS[c_key]
                    if c_key not in DESTROY_TARGET_CARDS and c_key not in ("c_death", "c_strength"):
                        candidates = [
                            idx for idx in range(len(hand_cards))
                            if not (isinstance(hand_cards[idx].get("modifier"), dict) and hand_cards[idx]["modifier"].get("enhancement"))
                        ]
                        if len(candidates) < needed:
                            candidates = list(range(len(hand_cards)))
                    else:
                        candidates = list(range(len(hand_cards)))

                    ranked = sorted(
                        candidates,
                        key=lambda idx: RANK_ORDER.get(_card_rank(hand_cards[idx]), 0),
                        reverse=(c_key not in DESTROY_TARGET_CARDS),
                    )
                    targets = sorted(ranked[:needed])
                    if verbose:
                        print(f"    [HAND] Using consumable {c_key} on targets={targets}")
                    try:
                        time.sleep(0.15)
                        raw = client.rpc("use", {"consumable": c_idx, "cards": targets})
                        if log_decisions:
                            decision_log.append(("USE_CONSUMABLE", c_key, targets))
                        used_consumable = True
                        break
                    except RuntimeError as exc:
                        if verbose:
                            print(f"    [HAND] Postponing {c_key} ({exc})")
                        postponed_consumable_ids.add(c_id)

                elif c_set == "PLANET" or (c_set in ("TAROT", "SPECTRAL") and c_key not in CONSUMABLE_TARGET_COUNTS):
                    if c_key in ("c_judgement", "c_soul") and len(jokers_now) >= state.get("jokers", {}).get("limit", 5):
                        postponed_consumable_ids.add(c_id)
                        continue
                    if verbose:
                        print(f"    [HAND] Using consumable {c_key}")
                    try:
                        time.sleep(0.15)
                        raw = client.rpc("use", {"consumable": c_idx})
                        if log_decisions:
                            decision_log.append(("USE_CONSUMABLE", c_key))
                        used_consumable = True
                        break
                    except RuntimeError as exc:
                        if verbose:
                            print(f"    [HAND] Postponing {c_key} ({exc})")
                        postponed_consumable_ids.add(c_id)

            if used_consumable:
                state = client.get_public_state(raw)
                jokers_now = state.get("jokers", {}).get("cards", [])
                opt_order = get_optimal_joker_order(jokers_now)
                if len(jokers_now) > 1 and opt_order != list(range(len(jokers_now))):
                    try:
                        raw = client.rpc("rearrange", {"jokers": opt_order})
                        state = client.get_public_state(raw)
                    except Exception:
                        pass
                continue

            # Determine most-played poker hand for The Ox boss constraint
            hands_info = state.get("hands", {})
            most_played_hand = None
            max_played_count = 0
            for h_name, h_stats in hands_info.items():
                cnt = int(h_stats.get("played", 0))
                if cnt > max_played_count:
                    max_played_count = cnt
                    most_played_hand = h_name

            action, indices = choose_hand_or_discard(
                state,
                weights,
                played_hand_types=played_hand_types_this_round,
                most_played_hand=most_played_hand,
            )
            if action == "play" and indices:
                played_cards = [hand_cards[i] for i in indices if i < len(hand_cards)]
                joker_keys = {j["key"] for j in state.get("jokers", {}).get("cards", [])}
                hand_type = evaluate_poker_hand(played_cards, joker_keys)[0]
                played_hand_types_this_round.append(hand_type)

            if verbose:
                cards_str = [hand_cards[i]["key"] for i in indices]
                print(f"    -> {action.upper()} {cards_str}")
            if log_decisions:
                decision_log.append((action.upper(), indices))
            raw = client.rpc(action, {"cards": indices})

        elif phase == "ROUND_EVAL":
            blinds_cleared += 1
            last_round_chips = int(raw.get("round", {}).get("chips", last_round_chips) or 0)
            if last_round_chips > peak_chips:
                peak_chips = last_round_chips
            cur_blind = next(
                (b for b in state.get("blinds", {}).values() if b.get("status") in ("CURRENT", "DEFEATED")),
                {},
            )
            target_score = int(cur_blind.get("score", 0) or 0)
            if (
                int(state.get("ante_num", 1)) >= 9
                and cur_blind.get("type") == "BOSS"
                and cur_blind.get("status") == "DEFEATED"
                and last_round_chips >= target_score
            ):
                won_episode = True
                win_debug_info = {
                    "trigger": "round_eval_boss_defeated",
                    "seed": run_seed,
                    "phase": state.get("state"),
                    "ante_num": state.get("ante_num"),
                    "last_round_chips": last_round_chips,
                    "target_score": target_score,
                    "cur_blind": cur_blind,
                    "blinds_cleared": blinds_cleared,
                }
                if verbose:
                    print("    [WIN] Ante 8 Boss Blind defeated -> waiting 3s before starting next run...")
                time.sleep(3.0)
                break
            raw = client.rpc("cash_out")

        elif phase == "SHOP":
            raw = run_shop_hill_climbing(client, state, weights, decision_log if log_decisions else None, verbose=verbose)

        elif "BOOSTER" in phase or "PACK" in phase:
            time.sleep(0.35)
            raw = client.rpc("gamestate")
            state = client.get_public_state(raw)
            raw = handle_booster_pack(client, state, weights, decision_log if log_decisions else None, verbose=verbose)
            post_pack_state = client.get_public_state(raw)

            # Wait briefly if still inside a booster/pack transition under --fast
            for _ in range(6):
                cur_phase = post_pack_state.get("state", "")
                if "BOOSTER" not in cur_phase and "PACK" not in cur_phase:
                    break
                time.sleep(0.15)
                raw = client.rpc("gamestate")
                post_pack_state = client.get_public_state(raw)

            if "BOOSTER" not in post_pack_state.get("state", "") and "PACK" not in post_pack_state.get("state", ""):
                jokers_now = post_pack_state.get("jokers", {}).get("cards", [])
                opt_order = get_optimal_joker_order(jokers_now)
                if len(jokers_now) > 1 and opt_order != list(range(len(jokers_now))):
                    try:
                        time.sleep(0.1)
                        raw = client.rpc("rearrange", {"jokers": opt_order})
                    except Exception:
                        pass

        else:
            if verbose:
                print(f"    [WAIT] Unhandled phase: {phase}")
            time.sleep(0.2)
            raw = client.rpc("gamestate")

        state = client.get_public_state(raw)
        post_step_chips = int(state.get("round", {}).get("chips", 0) or 0)
        if post_step_chips > peak_chips:
            peak_chips = post_step_chips

    elapsed_sec = time.perf_counter() - t0
    ante_reached = int(state.get("ante_num", raw.get("ante_num", 1)))
    won = won_episode or ante_reached > 8
    final_chips = int(state.get("round", {}).get("chips", raw.get("round", {}).get("chips", last_round_chips)) or 0)
    if final_chips > peak_chips:
        peak_chips = final_chips

    final_jokers = [
        {
            "key": j.get("key"),
            "label": j.get("label"),
            "edition": j.get("modifier", {}).get("edition") if isinstance(j.get("modifier"), dict) else None,
            "ability": j.get("ability"),
        }
        for j in state.get("jokers", {}).get("cards", [])
    ]

    if won:
        Path(ANNEALING_DEBUG_DIR).mkdir(parents=True, exist_ok=True)
        debug_path = os.path.join(ANNEALING_DEBUG_DIR, "win_debug.jsonl")
        debug_entry = dict(win_debug_info) if win_debug_info else {
            "trigger": "post_loop_ante_gt_8",
            "seed": run_seed,
            "final_phase": state.get("state"),
            "ante_reached": ante_reached,
            "blinds_cleared": blinds_cleared,
            "final_chips": final_chips,
            "peak_chips": peak_chips,
            "blinds": state.get("blinds"),
        }
        debug_entry["final_jokers"] = final_jokers
        needs_leading_newline = False
        if os.path.exists(debug_path) and os.path.getsize(debug_path) > 0:
            with open(debug_path, "rb") as rf:
                rf.seek(-1, os.SEEK_END)
                needs_leading_newline = rf.read(1) != b"\n"
        with open(debug_path, "a", encoding="utf-8") as df:
            if needs_leading_newline:
                df.write("\n")
            df.write(json.dumps(debug_entry) + "\n")

    return {
        "seed": run_seed,
        "won": won,
        "ante_num": ante_reached,
        "blinds_cleared": blinds_cleared,
        "final_score": final_chips,
        "peak_chips": peak_chips,
        "duration_sec": round(elapsed_sec, 2),
        "final_jokers": final_jokers,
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
    summaries_dir = out_path / "summaries"
    runs_dir = out_path / "runs"
    decisions_dir = out_path / "decisions"

    summaries_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    if log_decisions:
        decisions_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    runs = []
    wins = 0
    total_ante = 0
    total_blinds = 0
    total_score = 0
    total_peak_chips = 0

    summary = {}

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

        peak_c = int(res.get("peak_chips", res["final_score"]))
        runs.append(res)
        if res["won"]:
            wins += 1
        total_ante += res["ante_num"]
        total_blinds += res["blinds_cleared"]
        total_score += res["final_score"]
        total_peak_chips += peak_c

        completed = len(runs)
        win_rate_so_far = (wins / completed) * 100.0
        print(
            f"[Run {run_idx:02d}/{num_runs:02d}] [{res.get('seed', '????????')}] "
            f"Won (Ante 8): {str(res['won']):<5} | "
            f"Ante Reached: {res['ante_num']} | "
            f"Blinds Cleared: {res['blinds_cleared']:2d}/24 | "
            f"Peak Chips: {peak_c:,} | "
            f"Final Chips: {res['final_score']:,} | "
            f"Time: {res['duration_sec']}s | "
            f"Win Rate: {win_rate_so_far:.1f}%"
        )
        if res["won"]:
            joker_keys_str = ", ".join(j["key"] for j in res.get("final_jokers", []) if j.get("key"))
            print(f"    -> Winning Loadout: [{joker_keys_str}]")

        completed_count = max(1, len(runs))
        summary = {
            "label": label,
            "timestamp": timestamp,
            "num_runs": len(runs),
            "win_rate_pct": round((wins / completed_count) * 100.0, 2),
            "wins": wins,
            "avg_ante": round(total_ante / completed_count, 2),
            "avg_blinds_cleared": round(total_blinds / completed_count, 2),
            "avg_peak_chips": round(total_peak_chips / completed_count, 2),
            "avg_final_score": round(total_score / completed_count, 2),
            "weights": weights,
        }
        from annealing import compute_fitness
        summary["fitness"] = round(compute_fitness(summary), 4)

        summary_file = summaries_dir / f"{label}_summary_{timestamp}.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        csv_file = runs_dir / f"{label}_runs_{timestamp}.csv"
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["run", "seed", "won", "ante_num", "blinds_cleared", "peak_chips", "final_score", "duration_sec", "final_jokers"])
            for idx, r in enumerate(runs, start=1):
                jokers_col = ";".join(j["key"] for j in r.get("final_jokers", []) if j.get("key")) if r["won"] else ""
                writer.writerow([idx, r.get("seed", ""), r["won"], r["ante_num"], r["blinds_cleared"], r.get("peak_chips", r["final_score"]), r["final_score"], r["duration_sec"], jokers_col])

        if log_decisions:
            logs_file = decisions_dir / f"{label}_decisions_{timestamp}.json"
            with open(logs_file, "w", encoding="utf-8") as f:
                json.dump(
                    [
                        {
                            "run": idx,
                            "seed": r.get("seed", ""),
                            "won": r["won"],
                            "ante_num": r["ante_num"],
                            "final_jokers": r.get("final_jokers", []) if r["won"] else [],
                            "decisions": r["decision_log"],
                        }
                        for idx, r in enumerate(runs, start=1)
                    ],
                    f,
                    indent=2,
                )

    print(
        f"\n--- Summary ({label}) ---\n"
        f"Fitness Score:     {summary.get('fitness', 0.0):.4f}\n"
        f"Win Rate (Ante 8): {summary.get('win_rate_pct', 0.0)}% ({wins}/{len(runs)})\n"
        f"Avg Ante Reached:  {summary.get('avg_ante', 0.0)}\n"
        f"Avg Blinds Cleared:{summary.get('avg_blinds_cleared', 0.0)} / 24\n"
        f"Avg Peak Chips:    {summary.get('avg_peak_chips', 0.0):,.0f}\n"
        f"Avg Final Score:   {summary.get('avg_final_score', 0.0):,.0f}\n"
        f"Saved results to:  {out_path.resolve()} ({{summaries, runs, decisions}})\n"
    )
    return summary


if __name__ == "__main__":
    from annealing import load_latest_checkpoint

    ckpt_path, ckpt_data = load_latest_checkpoint("results/annealing")
    if ckpt_data and "best_weights" in ckpt_data:
        print(f"Loaded best_weights from {ckpt_path} (best_fitness={ckpt_data.get('best_fitness')})")
        target_weights = ckpt_data["best_weights"]
        run_label = "sa_best"
    else:
        print("No checkpoint found; falling back to BASE_WEIGHTS.")
        target_weights = BASE_WEIGHTS
        run_label = "baseline"

    client = BalatroClient()
    evaluate_weights(client, target_weights, num_runs=50, label=run_label, verbose=False)
