# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "requests",
# ]
# ///

from client import BalatroClient
from heuristics import BASE_WEIGHTS, score_tag
from search import (
    choose_hand_or_discard,
    run_shop_hill_climbing,
    handle_booster_pack,
)


def play_episode(client: BalatroClient, weights: dict, log_decisions: bool = False) -> dict:
    client.rpc("menu")
    raw = client.rpc("start", {"deck": "RED", "stake": "WHITE"})
    state = client.get_public_state(raw)

    blinds_cleared = 0
    decision_log = []

    while state["state"] != "GAME_OVER":
        phase = state["state"]

        if phase == "BLIND_SELECT":
            current_blind = next(
                (b for b in state["blinds"].values() if b.get("status") == "SELECT"),
                None,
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
            action, indices = choose_hand_or_discard(state, weights)
            if log_decisions:
                decision_log.append((action.upper(), indices))
            raw = client.rpc(action, {"cards": indices})

        elif phase == "ROUND_EVAL":
            blinds_cleared += 1
            raw = client.rpc("cash_out")

        elif phase == "SHOP":
            raw = run_shop_hill_climbing(client, state, weights, decision_log if log_decisions else None)

        elif "BOOSTER" in phase or "PACK" in phase:
            raw = handle_booster_pack(client, state, weights, decision_log if log_decisions else None)

        else:
            raw = client.rpc("gamestate")

        state = client.get_public_state(raw)

    return {
        "won": raw.get("won", False),
        "ante_num": raw.get("ante_num", 1),
        "blinds_cleared": blinds_cleared,
        "decision_log": decision_log,
    }


if __name__ == "__main__":
    client = BalatroClient()
    result = play_episode(client, BASE_WEIGHTS, log_decisions=True)
    print(f"Finished: won={result['won']}, ante={result['ante_num']}, blinds_cleared={result['blinds_cleared']}")