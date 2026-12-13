from collections import Counter

RANK_ORDER = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
}

BASE_CHIP_VALUES = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "T": 10, "J": 10, "Q": 10, "K": 10, "A": 11,
}

# Fallback level-1 values if a key lookup misses in state["hands"]
FALLBACK_HAND_STATS = {
    "High Card": (5, 1),
    "Pair": (10, 2),
    "Two Pair": (20, 2),
    "Three of a Kind": (30, 3),
    "Straight": (30, 4),
    "Flush": (35, 4),
    "Full House": (40, 4),
    "Four of a Kind": (60, 7),
    "Straight Flush": (100, 8),
    "Five of a Kind": (120, 12),
    "Flush House": (140, 14),
    "Flush Five": (160, 16),
}


def _card_rank(card: dict) -> str:
    return card.get("value", {}).get("rank", "")


def _card_suit(card: dict) -> str:
    return card.get("value", {}).get("suit", "")


def _modifier(card: dict) -> dict:
    mod = card.get("modifier")
    return mod if isinstance(mod, dict) else {}


def _card_state(card: dict) -> dict:
    st = card.get("state")
    return st if isinstance(st, dict) else {}


def _card_value(card: dict) -> dict:
    val = card.get("value")
    return val if isinstance(val, dict) else {}


def _card_rank(card: dict) -> str:
    return _card_value(card).get("rank", "")


def _card_suit(card: dict) -> str:
    return _card_value(card).get("suit", "")


def _enhancement(card: dict) -> str | None:
    return _modifier(card).get("enhancement")


def _edition(card: dict) -> str | None:
    return _modifier(card).get("edition")


def _seal(card: dict) -> str | None:
    return _modifier(card).get("seal")


def _is_debuffed(card: dict) -> bool:
    return bool(_card_state(card).get("debuff", False))


def _is_stone(card: dict) -> bool:
    return _enhancement(card) == "STONE"


def _is_face(card: dict, joker_keys: set[str]) -> bool:
    if _is_stone(card):
        return False
    if "j_pareidolia" in joker_keys:
        return True
    return _card_rank(card) in ("J", "Q", "K")


def _card_matches_suit(card: dict, target_suit: str, joker_keys: set[str]) -> bool:
    if _is_stone(card):
        return False
    if _enhancement(card) == "WILD" and not _is_debuffed(card):
        return True
    suit = _card_suit(card)
    if "j_smeared" in joker_keys:
        if target_suit in ("H", "D") and suit in ("H", "D"):
            return True
        if target_suit in ("S", "C") and suit in ("S", "C"):
            return True
    return suit == target_suit


def _check_straight(non_stone_cards: list[dict], joker_keys: set[str]) -> list[dict] | None:
    """Return the subset of cards forming a Straight, or None if not a Straight."""
    needed = 4 if "j_four_fingers" in joker_keys else 5
    max_gap = 2 if "j_shortcut" in joker_keys else 1
    if len(non_stone_cards) < needed:
        return None

    # Map rank values (with Ace both 14 and 1) to cards
    by_val: dict[int, list[dict]] = {}
    for c in non_stone_cards:
        r = RANK_ORDER.get(_card_rank(c), 0)
        if r:
            by_val.setdefault(r, []).append(c)
            if r == 14:
                by_val.setdefault(1, []).append(c)

    distinct_vals = sorted(by_val.keys(), reverse=True)
    if len(distinct_vals) < needed:
        return None

    # Find highest valid chain of length `needed`
    for start_idx in range(len(distinct_vals)):
        chain = [distinct_vals[start_idx]]
        for next_idx in range(start_idx + 1, len(distinct_vals)):
            diff = chain[-1] - distinct_vals[next_idx]
            if 1 <= diff <= max_gap:
                chain.append(distinct_vals[next_idx])
                if len(chain) == needed:
                    # Pick one card per rank in the straight
                    used_ids = set()
                    straight_cards = []
                    for v in chain:
                        for candidate in by_val[v]:
                            if candidate["id"] not in used_ids:
                                used_ids.add(candidate["id"])
                                straight_cards.append(candidate)
                                break
                    if len(straight_cards) == needed:
                        return straight_cards
            elif diff > max_gap:
                break
    return None


def _check_flush(non_stone_cards: list[dict], joker_keys: set[str]) -> list[dict] | None:
    """Return the subset of cards forming a Flush, or None if not a Flush."""
    needed = 4 if "j_four_fingers" in joker_keys else 5
    if len(non_stone_cards) < needed:
        return None

    for suit in ("S", "H", "C", "D"):
        matching = [c for c in non_stone_cards if _card_matches_suit(c, suit, joker_keys)]
        if len(matching) >= needed:
            return matching
    return None


def evaluate_poker_hand(played_cards: list[dict], joker_keys: set[str]) -> tuple[str, list[dict]]:
    """
    Identify the poker hand name and the list of scoring cards from `played_cards`.
    """
    stone_cards = [c for c in played_cards if _is_stone(c)]
    normal_cards = [c for c in played_cards if not _is_stone(c)]

    rank_groups: dict[str, list[dict]] = {}
    for c in normal_cards:
        rank_groups.setdefault(_card_rank(c), []).append(c)

    # Sort groups by count descending, then rank value descending
    sorted_groups = sorted(
        rank_groups.values(),
        key=lambda g: (len(g), RANK_ORDER.get(_card_rank(g[0]), 0)),
        reverse=True,
    )
    counts = [len(g) for g in sorted_groups]

    flush_cards = _check_flush(normal_cards, joker_keys)
    straight_cards = _check_straight(normal_cards, joker_keys)

    # Check hands from highest tier to lowest tier
    if counts and counts[0] >= 5 and flush_cards is not None:
        hand_name = "Flush Five"
        scoring = list(normal_cards)
    elif len(counts) >= 2 and counts[0] == 3 and counts[1] == 2 and flush_cards is not None:
        hand_name = "Flush House"
        scoring = list(normal_cards)
    elif counts and counts[0] >= 5:
        hand_name = "Five of a Kind"
        scoring = sorted_groups[0][:5]
    elif flush_cards is not None and straight_cards is not None:
        hand_name = "Straight Flush"
        seen = {c["id"] for c in flush_cards}
        scoring = list(flush_cards) + [c for c in straight_cards if c["id"] not in seen]
    elif counts and counts[0] == 4:
        hand_name = "Four of a Kind"
        scoring = sorted_groups[0]
    elif len(counts) >= 2 and counts[0] == 3 and counts[1] >= 2:
        hand_name = "Full House"
        scoring = sorted_groups[0] + sorted_groups[1][:2]
    elif flush_cards is not None:
        hand_name = "Flush"
        scoring = flush_cards
    elif straight_cards is not None:
        hand_name = "Straight"
        scoring = straight_cards
    elif counts and counts[0] == 3:
        hand_name = "Three of a Kind"
        scoring = sorted_groups[0]
    elif len(counts) >= 2 and counts[0] == 2 and counts[1] == 2:
        hand_name = "Two Pair"
        scoring = sorted_groups[0] + sorted_groups[1]
    elif counts and counts[0] == 2:
        hand_name = "Pair"
        scoring = sorted_groups[0]
    else:
        hand_name = "High Card"
        scoring = [sorted_groups[0][0]] if sorted_groups else []

    # Stone cards always score; Splash makes all played cards score
    if "j_splash" in joker_keys:
        scoring = list(played_cards)
    else:
        scoring_ids = {c["id"] for c in scoring}
        for sc in stone_cards:
            if sc["id"] not in scoring_ids:
                scoring.append(sc)

    return hand_name, scoring


def _resolve_joker_sequence(jokers: list[dict]) -> list[dict]:
    """Expand j_blueprint and j_brainstorm into the effective sequence of active jokers."""
    effective = []
    for idx, j in enumerate(jokers):
        if _is_debuffed(j):
            continue
        key = j["key"]
        if key == "j_blueprint" and idx + 1 < len(jokers) and not _is_debuffed(jokers[idx + 1]):
            effective.append(jokers[idx + 1])
        elif key == "j_brainstorm" and len(jokers) > 0 and not _is_debuffed(jokers[0]) and jokers[0]["key"] != "j_brainstorm":
            effective.append(jokers[0])
        else:
            effective.append(j)
    return effective


def estimate_hand_score(played_cards: list[dict], held_cards: list[dict], state: dict) -> float:
    """
    Estimate total chips earned by playing `played_cards` while holding `held_cards`.
    """
    if not played_cards:
        return 0.0

    jokers = state.get("jokers", {}).get("cards", [])
    active_jokers = _resolve_joker_sequence(jokers)
    joker_keys = {j["key"] for j in active_jokers}
    joker_counts = Counter(j["key"] for j in active_jokers)

    hand_name, scoring_cards = evaluate_poker_hand(played_cards, joker_keys)

    # 1. Base hand chips & mult from live state["hands"]
    hands_info = state.get("hands", {})
    if hand_name in hands_info:
        chips = float(hands_info[hand_name].get("chips", 0))
        mult = float(hands_info[hand_name].get("mult", 1))
    else:
        base_c, base_m = FALLBACK_HAND_STATS.get(hand_name, (5, 1))
        chips, mult = float(base_c), float(base_m)

    # Observatory voucher check
    if "v_observatory" in state.get("used_vouchers", {}):
        for cons in state.get("consumables", {}).get("cards", []):
            if cons.get("set") == "PLANET" and hand_name.lower() in cons.get("label", "").lower():
                mult *= 1.5

    hands_left = state.get("round", {}).get("hands_left", 1)
    discards_left = state.get("round", {}).get("discards_left", 0)
    is_final_hand = hands_left <= 1

    # 2. Score each played scoring card (left-to-right, with retriggers)
    first_face_scored = False
    for card_pos, card in enumerate(scoring_cards):
        if _is_debuffed(card):
            continue

        triggers = 1
        if _seal(card) == "RED":
            triggers += 1
        if card_pos == 0:
            triggers += 2 * joker_counts["j_hanging_chad"]
        if _is_face(card, joker_keys):
            triggers += joker_counts["j_sock_and_buskin"]
        if _card_rank(card) in ("2", "3", "4", "5") and not _is_stone(card):
            triggers += joker_counts["j_hack"]
        if is_final_hand:
            triggers += joker_counts["j_dusk"]
        triggers += joker_counts["j_selzer"]

        rank = _card_rank(card)
        enh = _enhancement(card)
        ed = _edition(card)

        for _ in range(triggers):
            if _is_stone(card):
                chips += 50.0
            else:
                chips += float(BASE_CHIP_VALUES.get(rank, 0))

            if enh == "BONUS":
                chips += 30.0
            elif enh == "MULT":
                mult += 4.0
            elif enh == "GLASS":
                mult *= 2.0
            elif enh == "LUCKY":
                # Expected value: 1/5 chance of +20 Mult = +4.0 Mult average
                mult += 4.0

            if ed == "FOIL":
                chips += 50.0
            elif ed == "HOLO":
                mult += 10.0
            elif ed == "POLYCHROME":
                mult *= 1.5

            # On-scored Joker triggers
            if not _is_stone(card):
                if _card_matches_suit(card, "D", joker_keys):
                    mult += 3.0 * joker_counts["j_greedy_joker"]
                if _card_matches_suit(card, "H", joker_keys):
                    mult += 3.0 * joker_counts["j_lusty_joker"]
                    if joker_counts["j_bloodstone"]:
                        prob = 1.0 if "j_oops" in joker_keys else 0.5
                        mult *= (1.5 ** (prob * joker_counts["j_bloodstone"]))
                if _card_matches_suit(card, "S", joker_keys):
                    chips += 50.0 * joker_counts["j_arrowhead"]
                    mult += 3.0 * joker_counts["j_wrathful_joker"]
                if _card_matches_suit(card, "C", joker_keys):
                    mult += 3.0 * joker_counts["j_gluttenous_joker"]
                    mult += 7.0 * joker_counts["j_onyx_agate"]

                if rank in ("A", "2", "3", "5", "8"):
                    mult += 8.0 * joker_counts["j_fibonacci"]
                if rank in ("2", "4", "6", "8", "T"):
                    mult += 4.0 * joker_counts["j_even_steven"]
                if rank in ("A", "3", "5", "7", "9"):
                    chips += 31.0 * joker_counts["j_odd_todd"]
                if rank == "A":
                    chips += 20.0 * joker_counts["j_scholar"]
                    mult += 4.0 * joker_counts["j_scholar"]
                if rank in ("T", "4"):
                    chips += 10.0 * joker_counts["j_walkie_talkie"]
                    mult += 4.0 * joker_counts["j_walkie_talkie"]
                if rank in ("K", "Q"):
                    mult *= (2.0 ** joker_counts["j_triboulet"])
                if _is_face(card, joker_keys):
                    chips += 30.0 * joker_counts["j_scary_face"]
                    mult += 5.0 * joker_counts["j_smiley"]
                    if not first_face_scored and joker_counts["j_photograph"]:
                        mult *= (2.0 ** joker_counts["j_photograph"])
                        first_face_scored = True

    # 3. Held-in-hand effects
    mime_mult = 1 + joker_counts["j_mime"]
    lowest_held_rank = None
    for card in held_cards:
        if _is_debuffed(card):
            continue
        if _enhancement(card) == "STEEL":
            mult *= (1.5 ** mime_mult)
        if not _is_stone(card):
            r = _card_rank(card)
            r_val = RANK_ORDER.get(r, 0)
            if r_val and (lowest_held_rank is None or r_val < lowest_held_rank):
                lowest_held_rank = r_val
            if r == "K":
                mult *= (1.5 ** (mime_mult * joker_counts["j_baron"]))
            if r == "Q":
                mult += 13.0 * mime_mult * joker_counts["j_shoot_the_moon"]

    if lowest_held_rank is not None and joker_counts["j_raised_fist"]:
        # Raised Fist adds double the rank value (Ace=11, Face=10, 2-10=face value)
        rf_val = 11 if lowest_held_rank == 14 else min(lowest_held_rank, 10)
        mult += (2.0 * rf_val) * mime_mult * joker_counts["j_raised_fist"]

    # 4. Independent Jokers (left-to-right)
    non_stone_scoring = [c for c in scoring_cards if not _is_stone(c)]
    rank_counts = Counter(_card_rank(c) for c in non_stone_scoring)
    has_pair = any(v >= 2 for v in rank_counts.values())
    has_three = any(v >= 3 for v in rank_counts.values())
    has_four = any(v >= 4 for v in rank_counts.values())
    has_two_pair = sum(1 for v in rank_counts.values() if v >= 2) >= 2
    has_straight = hand_name in ("Straight", "Straight Flush")
    has_flush = hand_name in ("Flush", "Straight Flush", "Flush House", "Flush Five")

    deck_cards = state.get("remaining_deck", [])
    full_deck_size = len(deck_cards) + len(played_cards) + len(held_cards)
    money = state.get("money", 0)
    joker_limit = state.get("jokers", {}).get("limit", 5)

    for j in active_jokers:
        key = j["key"]
        ed = _edition(j)

        if ed == "FOIL":
            chips += 50.0
        elif ed == "HOLO":
            mult += 10.0

        if key == "j_joker":
            mult += 4.0
        elif key == "j_jolly" and has_pair:
            mult += 8.0
        elif key == "j_zany" and has_three:
            mult += 12.0
        elif key == "j_mad" and has_two_pair:
            mult += 10.0
        elif key == "j_crazy" and has_straight:
            mult += 12.0
        elif key == "j_droll" and has_flush:
            mult += 10.0
        elif key == "j_sly" and has_pair:
            chips += 50.0
        elif key == "j_wily" and has_three:
            chips += 100.0
        elif key == "j_clever" and has_two_pair:
            chips += 80.0
        elif key == "j_devious" and has_straight:
            chips += 100.0
        elif key == "j_crafty" and has_flush:
            chips += 80.0
        elif key == "j_half" and len(played_cards) <= 3:
            mult += 20.0
        elif key == "j_stencil":
            empty_slots = max(0, joker_limit - len(jokers)) + joker_counts["j_stencil"]
            mult *= max(1.0, float(empty_slots))
        elif key == "j_banner":
            chips += 30.0 * discards_left
        elif key == "j_mystic_summit" and discards_left == 0:
            mult += 15.0
        elif key == "j_misprint":
            mult += 11.5  # Expected value of 0..23
        elif key == "j_abstract":
            mult += 3.0 * len(jokers)
        elif key == "j_gros_michel":
            mult += 15.0
        elif key == "j_supernova":
            mult += float(hands_info.get(hand_name, {}).get("played", 0))
        elif key == "j_blackboard":
            if all(_card_matches_suit(c, "S", joker_keys) or _card_matches_suit(c, "C", joker_keys) for c in held_cards):
                mult *= 3.0
        elif key == "j_ice_cream":
            chips += 80.0
        elif key == "j_blue_joker":
            chips += 2.0 * len(deck_cards)
        elif key == "j_cavendish":
            mult *= 3.0
        elif key == "j_card_sharp" and hands_info.get(hand_name, {}).get("played_this_round", 0) >= 1:
            mult *= 3.0
        elif key == "j_erosion" and full_deck_size < 52:
            mult += 4.0 * (52 - full_deck_size)
        elif key == "j_bull":
            chips += 2.0 * max(0, money)
        elif key == "j_popcorn":
            mult += 16.0
        elif key == "j_acrobat" and is_final_hand:
            mult *= 3.0
        elif key == "j_swashbuckler":
            sell_sum = sum(other.get("cost", {}).get("sell", 0) for other in jokers if other["id"] != j["id"])
            mult += float(sell_sum)
        elif key == "j_flower_pot":
            suits_present = {
                s for s in ("H", "D", "C", "S")
                if any(_card_matches_suit(c, s, joker_keys) for c in scoring_cards)
            }
            if len(suits_present) == 4:
                mult *= 3.0
        elif key == "j_seeing_double":
            has_club = any(_card_matches_suit(c, "C", joker_keys) for c in scoring_cards)
            has_other = any(
                any(_card_matches_suit(c, s, joker_keys) for s in ("H", "D", "S"))
                for c in scoring_cards
            )
            if has_club and has_other:
                mult *= 2.0
        elif key == "j_duo" and has_pair:
            mult *= 2.0
        elif key == "j_trio" and has_three:
            mult *= 3.0
        elif key == "j_family" and has_four:
            mult *= 4.0
        elif key == "j_order" and has_straight:
            mult *= 3.0
        elif key == "j_tribe" and has_flush:
            mult *= 2.0
        elif key == "j_stuntman":
            chips += 250.0
        elif key == "j_bootstraps":
            mult += 2.0 * (max(0, money) // 5)

        if ed == "POLYCHROME":
            mult *= 1.5

    return chips * mult