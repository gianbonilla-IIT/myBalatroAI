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

_SUIT_NAME_TO_CODE = {
    "H": "H", "HEARTS": "H",
    "D": "D", "DIAMONDS": "D",
    "C": "C", "CLUBS": "C",
    "S": "S", "SPADES": "S",
}


def normalize_suit(raw_suit: str | None) -> str:
    if not raw_suit:
        return ""
    return _SUIT_NAME_TO_CODE.get(str(raw_suit).strip().upper(), "")


def normalize_rank(raw_rank: str | int | None) -> str:
    if raw_rank is None:
        return ""
    s = str(raw_rank).strip().upper()
    mapping = {
        "ACE": "A", "A": "A",
        "KING": "K", "K": "K",
        "QUEEN": "Q", "Q": "Q",
        "JACK": "J", "J": "J",
        "10": "T", "T": "T",
    }
    return mapping.get(s, s)


def get_joker_ability_field(joker: dict, *keys, default=None):
    """Safely inspect joker['ability'] and joker['ability']['extra'] for dynamic targets/stacks."""
    ab = joker.get("ability")
    if not isinstance(ab, dict):
        return default
    extra = ab.get("extra") if isinstance(ab.get("extra"), dict) else {}
    for k in keys:
        if k in ab and ab[k] is not None:
            return ab[k]
        if k in extra and extra[k] is not None:
            return extra[k]
    return default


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


def _get_joker_tier(joker: dict) -> str:
    """Read rarity/tier from BalatroBot joker payload (Common/Uncommon/Rare/Legendary or 1..4)."""
    for field in ("rarity", "tier"):
        val = joker.get(field)
        if val is not None:
            return str(val).strip().upper()
    ab = joker.get("ability")
    if isinstance(ab, dict):
        for field in ("rarity", "tier"):
            val = ab.get(field)
            if val is not None:
                return str(val).strip().upper()
    return ""


def _read_live_mult(joker: dict, fallback: float = 0.0) -> float:
    val = get_joker_ability_field(joker, "mult", "t_mult")
    if val is None:
        return fallback
    try:
        return float(val)
    except (TypeError, ValueError):
        return fallback


def _read_live_chips(joker: dict, fallback: float = 0.0) -> float:
    val = get_joker_ability_field(joker, "t_chips", "chips")
    if val is None:
        return fallback
    try:
        return float(val)
    except (TypeError, ValueError):
        return fallback


def _read_live_xmult(joker: dict, fallback: float = 1.0) -> float:
    val = get_joker_ability_field(joker, "x_mult", "Xmult", "xmult")
    if val is None:
        return fallback
    try:
        v = float(val)
        return v if v > 0 else fallback
    except (TypeError, ValueError):
        return fallback


def estimate_hand_score(played_cards: list[dict], held_cards: list[dict], state: dict) -> float:
    """
    Estimate total chips earned by playing `played_cards` while holding `held_cards`,
    covering static Jokers, dynamic `ability` targets (Ancient Joker, Idol, Castle),
    and live accumulated scaling stats.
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

    # Extract dynamic target suits/ranks from owned Jokers (Ancient Joker, The Idol)
    ancient_suits: list[str] = []
    idol_targets: list[tuple[str, str]] = []
    for j in active_jokers:
        jk = j.get("key", "")
        if jk == "j_ancient":
            s = normalize_suit(get_joker_ability_field(j, "suit"))
            if s:
                ancient_suits.append(s)
        elif jk == "j_idol":
            s = normalize_suit(get_joker_ability_field(j, "suit"))
            r = normalize_rank(get_joker_ability_field(j, "rank"))
            if s and r:
                idol_targets.append((r, s))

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
        vampire_strips_enh = joker_counts["j_vampire"] > 0

        # Permanent per-card bonus chips (e.g. from Hiker)
        perm_bonus = float(_card_value(card).get("bonus", 0) or _modifier(card).get("bonus", 0) or 0)

        for _ in range(triggers):
            if _is_stone(card):
                chips += 50.0 + perm_bonus
            else:
                chips += float(BASE_CHIP_VALUES.get(rank, 0)) + perm_bonus

            # Vampire strips card enhancements before scoring
            if not vampire_strips_enh:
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

                # Dynamic per-round target Jokers (Ancient Joker & The Idol)
                for a_suit in ancient_suits:
                    if _card_matches_suit(card, a_suit, joker_keys):
                        mult *= 1.5
                for i_rank, i_suit in idol_targets:
                    if rank == i_rank and _card_matches_suit(card, i_suit, joker_keys):
                        mult *= 2.0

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

                # Hiker grants +5 permanent chips to every scored card
                if joker_counts["j_hiker"]:
                    chips += 5.0 * joker_counts["j_hiker"]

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

    # 4. Independent & Scaling Jokers (left-to-right)
    non_stone_scoring = [c for c in scoring_cards if not _is_stone(c)]
    rank_counts = Counter(_card_rank(c) for c in non_stone_scoring)
    has_pair = any(v >= 2 for v in rank_counts.values())
    has_three = any(v >= 3 for v in rank_counts.values())
    has_four = any(v >= 4 for v in rank_counts.values())
    has_two_pair = sum(1 for v in rank_counts.values() if v >= 2) >= 2
    has_straight = hand_name in ("Straight", "Straight Flush")
    has_flush = hand_name in ("Flush", "Straight Flush", "Flush House", "Flush Five")

    deck_cards = state.get("remaining_deck", [])
    all_deck_cards = deck_cards + played_cards + held_cards
    full_deck_size = len(all_deck_cards)
    money = state.get("money", 0)
    joker_limit = state.get("jokers", {}).get("limit", 5)

    # Deck-wide counters for Steel Joker, Stone Joker, and Driver's License
    steel_count = sum(1 for c in all_deck_cards if _enhancement(c) == "STEEL")
    stone_count = sum(1 for c in all_deck_cards if _enhancement(c) == "STONE")
    enhanced_count = sum(1 for c in all_deck_cards if _enhancement(c) is not None)

    # Uncommon Jokers count for Baseball Card
    uncommon_jokers = sum(
        1 for other in jokers
        if not _is_debuffed(other) and _get_joker_tier(other) in ("UNCOMMON", "2")
    )

    # Most-played hand name for Obelisk reset awareness
    most_played_hand = None
    max_played = 0
    for h_name, h_stats in hands_info.items():
        cnt = int(h_stats.get("played", 0))
        if cnt > max_played:
            max_played = cnt
            most_played_hand = h_name

    # Played cards analysis for scaling previews (Ride the Bus, Green Joker, Spare Trousers, etc.)
    has_scored_face = any(_is_face(c, joker_keys) and not _is_debuffed(c) for c in scoring_cards)

    for j in active_jokers:
        key = j["key"]
        ed = _edition(j)

        if ed == "FOIL":
            chips += 50.0
        elif ed == "HOLO":
            mult += 10.0

        # --- Static Flat +Mult Jokers ---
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
        elif key == "j_half" and len(played_cards) <= 3:
            mult += 20.0
        elif key == "j_mystic_summit" and discards_left == 0:
            mult += 15.0
        elif key == "j_misprint":
            mult += 11.5  # Expected value of 0..23
        elif key == "j_abstract":
            mult += 3.0 * len(jokers)
        elif key == "j_gros_michel":
            mult += 15.0
        elif key == "j_supernova":
            # Supernova adds times poker hand has been played (including current hand)
            mult += float(hands_info.get(hand_name, {}).get("played", 0)) + 1.0
        elif key == "j_erosion" and full_deck_size < 52:
            mult += 4.0 * (52 - full_deck_size)
        elif key == "j_popcorn":
            mult += _read_live_mult(j, fallback=16.0)
        elif key == "j_swashbuckler":
            sell_sum = sum(other.get("cost", {}).get("sell", 0) for other in jokers if other["id"] != j["id"])
            mult += float(sell_sum)
        elif key == "j_bootstraps":
            mult += 2.0 * (max(0, money) // 5)

        # --- Scaling +Mult Jokers (read live ability['mult'] + current hand increment) ---
        elif key in ("j_trousers", "j_spare_trousers"):
            cur = _read_live_mult(j, fallback=0.0)
            if has_two_pair:
                cur += 2.0
            mult += cur
        elif key == "j_ride_the_bus":
            cur = _read_live_mult(j, fallback=0.0)
            if has_scored_face:
                cur = 0.0  # Resets to 0 when a face card scores!
            else:
                cur += 1.0
            mult += cur
        elif key == "j_green_joker":
            cur = _read_live_mult(j, fallback=0.0) + 1.0
            mult += cur
        elif key in ("j_red_card", "j_ceremonial", "j_flash", "j_fortune_teller"):
            mult += _read_live_mult(j, fallback=0.0)

        # --- Static & Scaling +Chips Jokers ---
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
        elif key == "j_banner":
            chips += 30.0 * discards_left
        elif key == "j_ice_cream":
            chips += _read_live_chips(j, fallback=80.0)
        elif key == "j_blue_joker":
            chips += 2.0 * len(deck_cards)
        elif key == "j_bull":
            chips += 2.0 * max(0, money)
        elif key == "j_stuntman":
            chips += 250.0
        elif key == "j_stone":
            chips += 25.0 * stone_count
        elif key == "j_runner":
            cur_c = _read_live_chips(j, fallback=0.0)
            if has_straight:
                cur_c += 15.0
            chips += cur_c
        elif key == "j_square":
            cur_c = _read_live_chips(j, fallback=0.0)
            if len(played_cards) == 4:
                cur_c += 4.0
            chips += cur_c
        elif key == "j_wee":
            cur_c = _read_live_chips(j, fallback=0.0)
            twos_scored = sum(1 for c in scoring_cards if not _is_stone(c) and not _is_debuffed(c) and _card_rank(c) == "2")
            cur_c += 8.0 * twos_scored
            chips += cur_c
        elif key == "j_castle":
            chips += _read_live_chips(j, fallback=0.0)

        # --- Independent & Scaling XMult Jokers ---
        elif key == "j_stencil":
            empty_slots = max(0, joker_limit - len(jokers)) + joker_counts["j_stencil"]
            mult *= max(1.0, float(empty_slots))
        elif key == "j_blackboard":
            if all(_card_matches_suit(c, "S", joker_keys) or _card_matches_suit(c, "C", joker_keys) for c in held_cards):
                mult *= 3.0
        elif key == "j_cavendish":
            mult *= 3.0
        elif key == "j_card_sharp" and hands_info.get(hand_name, {}).get("played_this_round", 0) >= 1:
            mult *= 3.0
        elif key == "j_acrobat" and is_final_hand:
            mult *= 3.0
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
        elif key == "j_steel_joker":
            xm = _read_live_xmult(j, fallback=1.0 + 0.2 * steel_count)
            mult *= max(1.0, xm)
        elif key == "j_drivers_license":
            xm = _read_live_xmult(j, fallback=3.0 if enhanced_count >= 16 else 1.0)
            if enhanced_count >= 16 and xm <= 1.0:
                xm = 3.0
            mult *= max(1.0, xm)
        elif key == "j_baseball":
            if uncommon_jokers > 0:
                mult *= (1.5 ** uncommon_jokers)
        elif key == "j_loyalty_card":
            rem = get_joker_ability_field(j, "loyalty_remaining", "remaining")
            if rem is not None and int(rem) == 0:
                mult *= 4.0
            else:
                xm = _read_live_xmult(j, fallback=1.0)
                if xm > 1.0:
                    mult *= xm
        elif key == "j_obelisk":
            xm = _read_live_xmult(j, fallback=1.0)
            if most_played_hand and hand_name == most_played_hand and max_played > 0:
                xm = 1.0  # Playing most-played hand resets Obelisk!
            else:
                xm += 0.2
            mult *= max(1.0, xm)
        elif key in (
            "j_constellation", "j_hologram", "j_vampire", "j_madness",
            "j_lucky_cat", "j_ramen", "j_campfire", "j_throwback",
            "j_glass", "j_hit_the_road", "j_caino", "j_yorick",
        ):
            xm = _read_live_xmult(j, fallback=1.0)
            if key == "j_vampire":
                scored_enh = sum(
                    1 for c in scoring_cards
                    if not _is_debuffed(c) and _enhancement(c) is not None
                )
                xm += 0.1 * scored_enh
            elif key == "j_glass":
                scored_glass = sum(
                    1 for c in scoring_cards
                    if not _is_debuffed(c) and _enhancement(c) == "GLASS"
                )
                # 1 in 4 chance per Glass card to break (+0.75 XMult)
                xm += 0.75 * 0.25 * scored_glass
            mult *= max(1.0, xm)

        if ed == "POLYCHROME":
            mult *= 1.5

    return chips * mult