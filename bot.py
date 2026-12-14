# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "requests",
# ]
# ///

from client import BalatroClient
from heuristics import BASE_WEIGHTS
from benchmark import run_single_episode


def play_episode(client: BalatroClient, weights: dict, log_decisions: bool = False) -> dict:
    return run_single_episode(client, weights, log_decisions=log_decisions, verbose=True)


if __name__ == "__main__":
    client = BalatroClient()
    result = play_episode(client, BASE_WEIGHTS, log_decisions=True)
    print(f"Finished: won={result['won']}, ante={result['ante_num']}, blinds_cleared={result['blinds_cleared']}")