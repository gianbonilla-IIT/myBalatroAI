import json
import time
from client import BalatroClient
from heuristics import BASE_WEIGHTS, get_optimal_joker_order
from search import choose_hand_or_discard

SEED = "V4AGM9PE"
DECISIONS_FILE = "results/decisions/sa_best_decisions_20261216_032134.json"
RUN_NUMBER = 4


def sync_joker_order(client: BalatroClient, state: dict) -> dict:
    jokers_now = state.get("jokers", {}).get("cards", [])
    opt_order = get_optimal_joker_order(jokers_now)
    if len(jokers_now) > 1 and opt_order != list(range(len(jokers_now))):
        try:
            raw = client.rpc("rearrange", {"jokers": opt_order})
            return client.get_public_state(raw)
        except Exception:
            pass
    return state


def replay_logged_run(seed: str, decisions_file: str, run_number: int = 4) -> None:
    with open(decisions_file, "r", encoding="utf-8") as f:
        all_runs = json.load(f)

    entry = next(r for r in all_runs if r["run"] == run_number)
    actions = entry["decisions"]

    client = BalatroClient()
    client.rpc("menu")
    raw = client.rpc("start", {"deck": "RED", "stake": "WHITE", "seed": seed})
    state = client.get_public_state(raw)

    idx = 0
    while idx < len(actions) and state["state"] != "GAME_OVER":
        if int(state.get("ante_num", 1)) > 8:
            break

        phase = state["state"]

        if phase == "ROUND_EVAL":
            cur_blind = next(
                (b for b in state.get("blinds", {}).values() if b.get("status") in ("CURRENT", "DEFEATED")),
                {},
            )
            target_score = int(cur_blind.get("score", 0) or 0)
            last_chips = int(raw.get("round", {}).get("chips", 0) or 0)
            if (
                int(state.get("ante_num", 1)) >= 9
                and cur_blind.get("type") == "BOSS"
                and cur_blind.get("status") == "DEFEATED"
                and last_chips >= target_score
            ):
                break
            raw = client.rpc("cash_out")
            state = client.get_public_state(raw)
            continue

        act = actions[idx]
        tag = act[0]

        # If a blind needed one extra hand, finish clearing it before resuming SHOP actions
        if phase == "SELECTING_HAND" and tag not in ("PLAY", "DISCARD", "USE_CONSUMABLE"):
            state = sync_joker_order(client, state)
            action, indices = choose_hand_or_discard(state, BASE_WEIGHTS)
            raw = client.rpc(action, {"cards": indices})
            state = client.get_public_state(raw)
            continue

        if tag == "SELECT":
            raw = client.rpc("select")
        elif tag == "SKIP":
            raw = client.rpc("skip")
        elif tag == "PLAY":
            state = sync_joker_order(client, state)
            raw = client.rpc("play", {"cards": act[1]})
        elif tag == "DISCARD":
            raw = client.rpc("discard", {"cards": act[1]})
        elif tag == "USE_CONSUMABLE":
            cons_cards = state.get("consumables", {}).get("cards", [])
            c_idx = next((i for i, c in enumerate(cons_cards) if c.get("key") == act[1]), 0)
            params = {"consumable": c_idx}
            if len(act) > 2:
                params["cards"] = act[2]
            time.sleep(0.15)
            raw = client.rpc("use", params)
        elif tag == "SHOP":
            sub = act[1]
            if sub == "buy_card":
                raw = client.rpc("buy", {"card": act[2]})
            elif sub == "buy_voucher":
                raw = client.rpc("buy", {"voucher": act[2]})
            elif sub == "buy_pack":
                raw = client.rpc("buy", {"pack": act[2]})
            elif sub == "sell_joker":
                raw = client.rpc("sell", {"joker": act[2]})
            elif sub == "swap_joker":
                j_idx, s_idx = act[2]
                client.rpc("sell", {"joker": j_idx})
                raw = client.rpc("buy", {"card": s_idx})
            elif sub == "reroll":
                raw = client.rpc("reroll")
            elif sub == "next_round":
                state = sync_joker_order(client, state)
                raw = client.rpc("next_round")
        elif tag == "PACK_PICK":
            time.sleep(0.35)
            raw = client.rpc("pack", act[2])
        elif tag == "PACK_SKIP":
            time.sleep(0.35)
            raw = client.rpc("pack", {"skip": True})
        elif tag == "PACK_SELL_FOR_SOUL":
            raw = client.rpc("sell", {"joker": act[1]})

        idx += 1
        state = client.get_public_state(raw)
        if phase in ("SHOP", "SELECTING_HAND") or "PACK" in phase or "BOOSTER" in phase:
            state = sync_joker_order(client, state)

    jokers = state.get("jokers", {}).get("cards", [])
    print(f"Replay finished at Ante {state.get('ante_num')} | Actions replayed: {idx}/{len(actions)}")
    print("Final Jokers:")
    for j in jokers:
        print(f"  - {j.get('key')} (label={j.get('label')}, modifier={j.get('modifier')}, ability={j.get('ability')})")


if __name__ == "__main__":
    replay_logged_run(SEED, DECISIONS_FILE, RUN_NUMBER)
