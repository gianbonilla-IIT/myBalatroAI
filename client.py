import random
import requests


class BalatroClient:
    def __init__(self, url: str = "http://127.0.0.1:12346", timeout: float = 25.0):
        self.url = url
        self.timeout = timeout
        self._req_id = 0

    def rpc(self, method: str, params: dict | None = None) -> dict:
        self._req_id += 1
        payload = {"jsonrpc": "2.0", "method": method, "id": self._req_id}
        if params is not None:
            payload["params"] = params
        res = requests.post(self.url, json=payload, timeout=self.timeout).json()
        if "error" in res:
            raise RuntimeError(f"RPC {method} failed: {res['error']['message']}")
        return res["result"]

    def get_public_state(self, raw_state: dict) -> dict:
        """Strip hidden information (seed, deck order) so search only sees public info."""
        hand_cards = raw_state.get("hand", {}).get("cards", [])
        hand_ids = {c["id"] for c in hand_cards}

        all_deck_cards = raw_state.get("cards", {}).get("cards", [])
        remaining_deck = [c for c in all_deck_cards if c["id"] not in hand_ids]
        random.shuffle(remaining_deck)

        return {
            "state": raw_state["state"],
            "ante_num": raw_state["ante_num"],
            "round_num": raw_state["round_num"],
            "money": raw_state["money"],
            "hands": raw_state["hands"],
            "round": raw_state["round"],
            "blinds": raw_state["blinds"],
            "jokers": raw_state.get("jokers", {}),
            "consumables": raw_state.get("consumables", {}),
            "hand": raw_state.get("hand", {}),
            "remaining_deck": remaining_deck,
            "shop": raw_state.get("shop", {}),
            "vouchers": raw_state.get("vouchers", {}),
            "packs": raw_state.get("packs", {}),
            "pack": raw_state.get("pack", {}),
            "used_vouchers": raw_state.get("used_vouchers", {}),
        }