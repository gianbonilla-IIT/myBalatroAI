import itertools
import random
import time
from client import BalatroClient
from scoring import (
    RANK_ORDER,
    estimate_hand_score,
    evaluate_poker_hand,
    _enhancement,
    _card_rank,
)

from heuristics import (
    SUIT_TAROT_MAP,
    evaluate_build,
    score_joker,
    score_shop_card,
    get_optimal_joker_order,
    get_preferred_hand_archetype,
)

# Tarot/Spectral cards that require target cards from hand
CONSUMABLE_TARGET_COUNTS: dict[str, int] = {
    # Targeted Tarot cards
    "c_magician": 2,
    "c_empress": 2,
    "c_heirophant": 2,
    "c_lovers": 1,
    "c_chariot": 1,
    "c_justice": 1,
    "c_strength": 2,
    "c_hanged_man": 2,
    "c_death": 2,
    "c_devil": 1,
    "c_tower": 1,
    "c_star": 3,
    "c_moon": 3,
    "c_sun": 3,
    "c_world": 3,
    # Targeted Spectral cards
    "c_familiar": 1,
    "c_grim": 1,
    "c_incantation": 1,
    "c_talisman": 1,
    "c_aura": 1,
    "c_deja_vu": 1,
    "c_trance": 1,
    "c_medium": 1,
    "c_cryptid": 1,
}

DESTROY_TARGET_CARDS = {"c_hanged_man", "c_familiar", "c_grim", "c_incantation"}


def _get_current_blind(state: dict) -> dict:
    """Return the active blind dictionary (status == 'CURRENT'), or empty dict."""
    for blind in state.get("blinds", {}).values():
        if blind.get("status") == "CURRENT":
            return blind
    return {}


def _get_target_score(state: dict) -> float:
    """Read the target chips required for the currently active blind."""
    blind = _get_current_blind(state)
    return float(blind.get("score", 300))


def _is_card_forced(card: dict) -> bool:
    """Check whether Cerulean Bell forced-selected this card."""
    if card.get("forced"):
        return True
    st = card.get("state")
    return bool(st.get("forced")) if isinstance(st, dict) else False


def _held_card_retention_penalty(
    held_cards: list[dict],
    played_cards: list[dict],
    target_remaining: float,
    expected_score: float,
) -> float:
    """
    Conservation adjustment:
    - Penalize spending Steel/Gold cards if we aren't clearing the blind yet.
    """
    penalty = 0.0
    for c in played_cards:
        enh = _enhancement(c)
        if enh in ("STEEL", "GOLD") and expected_score < target_remaining:
            penalty += 15.0
    return penalty


def apply_boss_constraints(
    blind: dict,
    hand_cards: list[dict],
    play_indices: tuple[int, ...],
    hand_type: str,
    raw_score: float,
    money: int,
    played_hand_types: list[str],
    most_played_hand: str | None = None,
) -> float:
    """
    Adjusts or invalidates a candidate play's score based on the active Boss Blind.
    Returns -1.0 if the play is illegal/unscored under the Boss Blind rule.
    """
    blind_key = blind.get("key", "")
    blind_name = blind.get("name", "").lower()

    # 1. Cerulean Bell: forced card MUST be included in the played cards
    for idx, card in enumerate(hand_cards):
        if _is_card_forced(card) and idx not in play_indices:
            return -1.0

    # 2. The Psychic: must play 5 cards (unless hand has fewer than 5 cards total)
    if (blind_key == "bl_psychic" or "psychic" in blind_name) and len(hand_cards) >= 5 and len(play_indices) != 5:
        return -1.0

    # 3. The Eye: no repeat hand types this round
    if (blind_key == "bl_eye" or "the eye" in blind_name) and hand_type in played_hand_types:
        return -1.0

    # 4. The Mouth: only 1 hand type allowed this round
    if (blind_key == "bl_mouth" or "the mouth" in blind_name) and played_hand_types and hand_type != played_hand_types[0]:
        return -1.0

    adjusted = raw_score

    # 5. The Flint: base chips and mult halved
    if blind_key == "bl_flint" or "the flint" in blind_name:
        adjusted *= 0.5

    # 6. The Tooth: lose $1 per card played
    if blind_key == "bl_tooth" or "the tooth" in blind_name:
        adjusted -= len(play_indices) * 15.0

    # 7. The Ox: playing most-played hand resets money to $0
    if (blind_key == "bl_ox" or "the ox" in blind_name) and most_played_hand and hand_type == most_played_hand and money > 0:
        adjusted -= money * 25.0

    return adjusted

def _generate_smart_discard_combos(
    hand_cards: list[dict],
    discardable_indices: list[int],
    forced_indices: set[int],
    max_draw: int,
    preferred_hand: str,
) -> list[tuple[int, ...]]:
    """
    Build a deterministic, draw-aware list of candidate discard combinations
    so flush draws, full house draws, and straight draws are never lost to random sampling.
    """
    candidates: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    discardable_set = set(discardable_indices)

    def _add_keep_set(keep_indices: set[int]) -> None:
        to_discard = tuple(sorted(
            i for i in discardable_indices
            if i not in keep_indices or i in forced_indices
        ))
        if 1 <= len(to_discard) <= max_draw and forced_indices.issubset(set(to_discard)):
            if to_discard not in seen:
                seen.add(to_discard)
                candidates.append(to_discard)

    # 1. Flush draws: for each suit with >= 3 cards, keep all cards of that suit and dump off-suit cards
    by_suit: dict[str, list[int]] = {}
    for idx, c in enumerate(hand_cards):
        suit = c.get("value", {}).get("suit", "")
        if suit:
            by_suit.setdefault(suit, []).append(idx)
    for suit, idxs in sorted(by_suit.items(), key=lambda kv: len(kv[1]), reverse=True):
        if len(idxs) >= 3:
            _add_keep_set(set(idxs))

    # 2. Full House / Trips draws: keep pairs & three-of-a-kinds, dump unmatched kickers
    by_rank: dict[str, list[int]] = {}
    for idx, c in enumerate(hand_cards):
        rank = _card_rank(c)
        if rank:
            by_rank.setdefault(rank, []).append(idx)
    paired_indices = {idx for idxs in by_rank.values() if len(idxs) >= 2 for idx in idxs}
    if paired_indices:
        _add_keep_set(paired_indices)
        # Also test keeping only the single highest pair/trips + highest kicker
        top_groups = sorted(
            [idxs for idxs in by_rank.values() if len(idxs) >= 2],
            key=lambda g: (len(g), RANK_ORDER.get(_card_rank(hand_cards[g[0]]), 0)),
            reverse=True,
        )
        if top_groups:
            _add_keep_set(set(top_groups[0]))

    # 3. Straight draws: keep connected rank runs of 3-4 cards
    ranked_cards = sorted(
        [(RANK_ORDER.get(_card_rank(c), 0), idx) for idx, c in enumerate(hand_cards)],
        reverse=True,
    )
    for i in range(len(ranked_cards)):
        run_idxs = {ranked_cards[i][1]}
        last_r = ranked_cards[i][0]
        for j in range(i + 1, len(ranked_cards)):
            r = ranked_cards[j][0]
            if 1 <= last_r - r <= 2 and len(run_idxs) < 4:
                run_idxs.add(ranked_cards[j][1])
                last_r = r
        if len(run_idxs) >= 3:
            _add_keep_set(run_idxs)

    # 4. Fill remaining budget (up to 16 combos) by discarding lowest-rank cards
    lowest_first = sorted(
        discardable_indices,
        key=lambda idx: RANK_ORDER.get(_card_rank(hand_cards[idx]), 0),
    )
    for k in range(1, max_draw + 1):
        for combo in itertools.combinations(lowest_first[: min(len(lowest_first), 6)], k):
            c_sorted = tuple(sorted(combo))
            if forced_indices.issubset(set(c_sorted)) and c_sorted not in seen and set(c_sorted).issubset(discardable_set):
                seen.add(c_sorted)
                candidates.append(c_sorted)
                if len(candidates) >= 16:
                    return candidates

    return candidates[:16]


def choose_hand_or_discard(
    state: dict,
    weights: dict,
    mc_samples: int = 16,
    played_hand_types: list[str] | None = None,
    most_played_hand: str | None = None,
) -> tuple[str, list[int]]:
    """
    Combine Greedy Best-First Search (for playing hands) with draw-aware 1-ply
    Monte Carlo Search (for discarding) while enforcing active Boss Blind rules.
    """
    hand_cards = state.get("hand", {}).get("cards", [])
    n_hand = len(hand_cards)
    if n_hand == 0:
        return "play", []

    ante_num = int(state.get("ante_num", 1))
    blind = _get_current_blind(state)
    blind_key = blind.get("key", "")
    blind_name = blind.get("name", "").lower()
    is_psychic = blind_key == "bl_psychic" or "psychic" in blind_name
    is_eye = blind_key == "bl_eye" or "the eye" in blind_name
    is_mouth = blind_key == "bl_mouth" or "the mouth" in blind_name

    money = int(state.get("money", 0))
    played_history = played_hand_types or []
    joker_keys = {j["key"] for j in state.get("jokers", {}).get("cards", [])}
    preferred_hand = get_preferred_hand_archetype(state)

    target_total = _get_target_score(state)
    current_chips = float(state.get("round", {}).get("chips", 0))
    chips_needed = max(1.0, target_total - current_chips)

    hands_left = state.get("round", {}).get("hands_left", 1)
    discards_left = state.get("round", {}).get("discards_left", 0)
    remaining_deck = state.get("remaining_deck", [])

    # Cerulean Bell: track forced-selected card indices
    forced_indices = {i for i, c in enumerate(hand_cards) if _is_card_forced(c)}

    # 1. Greedy Best-First Search over valid 1..5 card plays
    best_play_indices: list[int] = list(forced_indices) if forced_indices else [0]
    best_play_score = -1.0
    best_play_utility = -1e18
    best_play_type = "High Card"

    all_indices = list(range(n_hand))
    valid_play_sizes = [5] if (is_psychic and n_hand >= 5) else list(range(1, min(5, n_hand) + 1))

    for k in valid_play_sizes:
        for combo in itertools.combinations(all_indices, k):
            combo_set = set(combo)
            if forced_indices and not forced_indices.issubset(combo_set):
                continue

            played = [hand_cards[i] for i in combo]
            held = [hand_cards[i] for i in all_indices if i not in combo_set]

            raw_score = estimate_hand_score(played, held, state)
            hand_type = evaluate_poker_hand(played, joker_keys)[0]
            constrained_score = apply_boss_constraints(
                blind=blind,
                hand_cards=hand_cards,
                play_indices=combo,
                hand_type=hand_type,
                raw_score=raw_score,
                money=money,
                played_hand_types=played_history,
                most_played_hand=most_played_hand,
            )
            if constrained_score < 0:
                continue

            penalty = _held_card_retention_penalty(held, played, chips_needed, constrained_score)
            # Slight tie-breaker toward the build's target hand when scores are close
            archetype_bonus = (constrained_score * 0.08) if hand_type == preferred_hand else 0.0
            utility = constrained_score + archetype_bonus - penalty

            if utility > best_play_utility:
                best_play_utility = utility
                best_play_score = constrained_score
                best_play_indices = list(combo)
                best_play_type = hand_type

    # Fallback if every play was blocked
    if best_play_score < 0:
        fallback_k = min(5, n_hand)
        fallback = list(forced_indices) + [i for i in all_indices if i not in forced_indices]
        best_play_indices = sorted(fallback[:fallback_k])
        best_play_score = 0.0

    # If out of discards, still have >= 2 hands left, and current best play is weak,
    # play junk/off-suit cards as a "pseudo-discard" to protect a 4-card Flush draw
    if discards_left <= 0 and hands_left >= 2 and best_play_score < chips_needed * 0.65 and len(remaining_deck) > 0:
        by_suit: dict[str, list[int]] = {}
        for idx, c in enumerate(hand_cards):
            s = c.get("value", {}).get("suit", "")
            if s:
                by_suit.setdefault(s, []).append(idx)
        flush_draw = max(by_suit.values(), key=len, default=[])
        if len(flush_draw) == 4:
            keep = set(flush_draw)
            junk = [i for i in all_indices if i not in keep or i in forced_indices]
            if forced_indices and not forced_indices.issubset(set(junk)):
                junk = sorted(list(forced_indices) + [i for i in junk if i not in forced_indices])
            if 1 <= len(junk) <= 5:
                return "play", sorted(junk[:5])

    # If the best play clears the blind right now (or we have 0 discards left), play immediately
    if best_play_score >= chips_needed or discards_left <= 0 or len(remaining_deck) == 0:
        return "play", sorted(best_play_indices)
    
    # If out of discards, still have >= 2 hands left, and current best play is weak,
    # play junk/off-suit cards as a "pseudo-discard" to protect a 4-card Flush/Straight/Full House draw
    if discards_left <= 0 and hands_left >= 2 and best_play_score < chips_needed * 0.65 and len(remaining_deck) > 0:
        # Check if holding 4 cards of the same suit
        by_suit: dict[str, list[int]] = {}
        for idx, c in enumerate(hand_cards):
            s = c.get("value", {}).get("suit", "")
            if s:
                by_suit.setdefault(s, []).append(idx)
        flush_draw = max(by_suit.values(), key=len, default=[])
        if len(flush_draw) == 4:
            keep = set(flush_draw)
            junk = [i for i in all_indices if i not in keep or i in forced_indices]
            if forced_indices and not forced_indices.issubset(set(junk)):
                junk = sorted(list(forced_indices) + [i for i in junk if i not in forced_indices])
            if 1 <= len(junk) <= 5:
                return "play", sorted(junk[:5])
                
    # 2. Draw-Aware 1-Ply Search over candidate discards (Flush / Full House / Straight / Lowest)
    best_play_set = set(best_play_indices)
    # Only allow breaking up weak hands (High Card / Pair / Two Pair / Three of a Kind);
    # NEVER discard cards out of a made Straight, Flush, Full House, or Four of a Kind!
    strong_made_hands = {
        "Straight", "Flush", "Full House", "Four of a Kind",
        "Straight Flush", "Five of a Kind", "Flush House", "Flush Five",
    }
    if best_play_score < chips_needed and best_play_type not in strong_made_hands:
        discardable_indices = all_indices
    else:
        discardable_indices = [i for i in all_indices if i not in best_play_set or i in forced_indices]

    best_discard_indices: list[int] | None = None
    best_discard_ev = best_play_score

    max_draw = min(5, len(discardable_indices), len(remaining_deck))
    if max_draw <= 0:
        return "play", sorted(best_play_indices)

    drawn_pools = [random.sample(remaining_deck, max_draw) for _ in range(mc_samples)]
    candidate_discards = _generate_smart_discard_combos(
        hand_cards=hand_cards,
        discardable_indices=discardable_indices,
        forced_indices=forced_indices,
        max_draw=max_draw,
        preferred_hand=preferred_hand,
    )

    for d_combo in candidate_discards:
        k = len(d_combo)
        d_set = set(d_combo)
        kept_cards = [hand_cards[i] for i in all_indices if i not in d_set]

        total_next_best = 0.0
        one_shot_hits = 0
        preferred_hits = 0

        for pool in drawn_pools:
            sim_hand = kept_cards + pool[:k]
            sim_best = 0.0
            sim_best_type = "High Card"
            sim_n = len(sim_hand)
            check_sizes = [min(5, sim_n)] if sim_n >= 5 else [sim_n]
            if not is_psychic and sim_n > 2 and 2 not in check_sizes:
                check_sizes.append(2)
            for sz in check_sizes:
                for p_idx in itertools.combinations(range(sim_n), sz):
                    p_set = set(p_idx)
                    p_cards = [sim_hand[idx] for idx in p_idx]
                    h_cards = [sim_hand[idx] for idx in range(sim_n) if idx not in p_set]
                    sc = estimate_hand_score(p_cards, h_cards, state)
                    ht = evaluate_poker_hand(p_cards, joker_keys)[0]
                    if is_eye and ht in played_history:
                        sc = 0.0
                    elif is_mouth and played_history and ht != played_history[0]:
                        sc = 0.0
                    if sc > sim_best:
                        sim_best = sc
                        sim_best_type = ht

            total_next_best += sim_best
            if sim_best >= chips_needed:
                one_shot_hits += 1
            if sim_best_type == preferred_hand or (
                ante_num == 1 and sim_best_type in ("Flush", "Full House", "Straight")
            ):
                preferred_hits += 1

        mean_next = total_next_best / mc_samples
        one_shot_rate = one_shot_hits / mc_samples
        preferred_rate = preferred_hits / mc_samples

        # Boost discard EV when drawing toward a 1-hand blind clear (especially Ante 1) or our target hand
        one_shot_bonus = (chips_needed * 0.35 * one_shot_rate) if (ante_num == 1 or hands_left >= 2) else 0.0
        target_hand_bonus = (mean_next * 0.15 * preferred_rate)
        expected_next_score = (mean_next + one_shot_bonus + target_hand_bonus) * weights["w_discard_bias"]

        # In Ante 1, avoid settling for a non-clearing Two Pair/Pair when a realistic 1-hand clear draw exists
        threshold = best_play_score
        if ante_num == 1 and best_play_type in ("Two Pair", "Pair", "High Card") and one_shot_rate >= 0.25:
            threshold *= 0.85

        # If current play cannot beat the blind (best_play_score < chips_needed), ALWAYS allow discarding
        # when it improves expected score—especially when hands_left == 1 (e.g. The Needle)!
        can_discard = (
            expected_next_score >= chips_needed
            or hands_left > 1
            or best_play_score < chips_needed
        )
        if expected_next_score > best_discard_ev and expected_next_score > threshold and can_discard:
            best_discard_ev = expected_next_score
            best_discard_indices = list(d_combo)

    if best_discard_indices is not None:
        return "discard", sorted(best_discard_indices)

    return "play", sorted(best_play_indices)


def _cost_field(item: dict, field: str, default: int = 999) -> int:
    cost = item.get("cost")
    return cost.get(field, default) if isinstance(cost, dict) else default


def _mod_field(item: dict, field: str, default=None):
    mod = item.get("modifier")
    return mod.get(field, default) if isinstance(mod, dict) else default


def run_shop_hill_climbing(
    client: BalatroClient,
    state: dict,
    weights: dict,
    decision_log: list | None = None,
    verbose: bool = False,
) -> dict:
    """
    Hill-Climbing local search in the SHOP state.
    Recovers cleanly if a shop RPC (e.g., $0 Coupon Tag buy) stalls or fails.
    """
    raw_state = None
    max_steps = 12
    failed_card_indices: set[int] = set()
    failed_voucher_indices: set[int] = set()
    failed_pack_indices: set[int] = set()
    reroll_failed = False

    for _ in range(max_steps):
        money = state.get("money", 0)
        ante_num = state.get("ante_num", 1)
        jokers = state.get("jokers", {}).get("cards", [])
        owned_ids = {j.get("id") for j in jokers}  # Track currently owned Joker IDs
        joker_limit = state.get("jokers", {}).get("limit", 5)
        cons_cards = state.get("consumables", {}).get("cards", [])
        cons_limit = state.get("consumables", {}).get("limit", 2)

        shop_cards = state.get("shop", {}).get("cards", [])
        vouchers = state.get("vouchers", {}).get("cards", [])
        packs = state.get("packs", {}).get("cards", [])
        reroll_cost = state.get("round", {}).get("reroll_cost", 5)

        current_val = evaluate_build(jokers, money, ante_num, weights, owned_ids=owned_ids)
        best_val = current_val
        best_action: tuple[str, int | None] = ("leave", None)

        # Neighbor 1: Buy any affordable card in shop
        for i, item in enumerate(shop_cards):
            if i in failed_card_indices:
                continue
            cost = _cost_field(item, "buy", 999)
            if cost > money:
                continue

            item_set = item.get("set", "")
            if item_set == "BOOSTER":
                continue
            is_negative = _mod_field(item, "edition") == "NEGATIVE"

            if item_set == "JOKER" and len(jokers) >= joker_limit and not is_negative:
                continue
            if item_set in ("PLANET", "TAROT", "SPECTRAL") and len(cons_cards) >= cons_limit and not is_negative:
                continue

            sim_jokers = jokers + [item] if item_set == "JOKER" else jokers
            bonus = 0.0 if item_set == "JOKER" else score_shop_card(item, weights, ante_num, state=state)
            new_val = evaluate_build(sim_jokers, money - cost, ante_num, weights, owned_ids=owned_ids) + bonus

            if new_val > best_val:
                best_val = new_val
                best_action = ("buy_card", i)

        # Neighbor 2: Buy a Voucher
        for i, v in enumerate(vouchers):
            if i in failed_voucher_indices:
                continue
            cost = _cost_field(v, "buy", 999)
            if cost <= money:
                bonus = score_shop_card(v, weights, ante_num, state=state)
                new_val = evaluate_build(jokers, money - cost, ante_num, weights, owned_ids=owned_ids) + bonus
                if new_val > best_val:
                    best_val = new_val
                    best_action = ("buy_voucher", i)

        # Neighbor 3: Buy a Booster Pack
        for i, p in enumerate(packs):
            if i in failed_pack_indices:
                continue
            cost = _cost_field(p, "buy", 999)
            if cost <= money:
                bonus = score_shop_card(p, weights, ante_num, state=state)
                new_val = evaluate_build(jokers, money - cost, ante_num, weights, owned_ids=owned_ids) + bonus
                if new_val > best_val:
                    best_val = new_val
                    best_action = ("buy_pack", i)

        # Neighbor 4: Sell a non-eternal Joker
        for i, j in enumerate(jokers):
            if _mod_field(j, "eternal", False):
                continue
            sell_val = _cost_field(j, "sell", 0)
            sim_jokers = [other for idx, other in enumerate(jokers) if idx != i]
            new_val = evaluate_build(sim_jokers, money + sell_val, ante_num, weights, owned_ids=owned_ids)
            if new_val > best_val:
                best_val = new_val
                best_action = ("sell_joker", i)

        # Neighbor 5: Reroll the shop
        if not reroll_failed and money >= reroll_cost:
            post_reroll_cash = money - reroll_cost
            if post_reroll_cash >= 6:
                expected_gain = weights["w_reroll_prior"] * (0.6 if len(jokers) < joker_limit else 0.25)
                new_val = evaluate_build(jokers, post_reroll_cash, ante_num, weights, owned_ids=owned_ids) + expected_gain
                if new_val > best_val:
                    best_val = new_val
                    best_action = ("reroll", None)

        # Neighbor 6: Swap (sell an owned non-eternal Joker to buy a stronger shop Joker)
        if len(jokers) >= joker_limit:
            for s_idx, item in enumerate(shop_cards):
                if s_idx in failed_card_indices or item.get("set") != "JOKER":
                    continue
                if _mod_field(item, "edition") == "NEGATIVE":
                    continue  # Already handled by buy_card without needing a sell
                buy_cost = _cost_field(item, "buy", 999)

                for j_idx, owned in enumerate(jokers):
                    if _mod_field(owned, "eternal", False):
                        continue
                    sell_val = _cost_field(owned, "sell", 0)
                    if money + sell_val < buy_cost:
                        continue

                    sim_jokers = [other for idx, other in enumerate(jokers) if idx != j_idx] + [item]
                    new_val = evaluate_build(sim_jokers, money + sell_val - buy_cost, ante_num, weights, owned_ids=owned_ids)
                    if new_val > best_val:
                        best_val = new_val
                        best_action = ("swap_joker", (j_idx, s_idx))

        act_type, idx = best_action
        if act_type == "leave":
            break

        if verbose:
            item_info = ""
            if act_type == "buy_card" and idx is not None and idx < len(shop_cards):
                item_info = f" [{shop_cards[idx].get('set')}: {shop_cards[idx].get('key')}]"
            elif act_type == "buy_voucher" and idx is not None and idx < len(vouchers):
                item_info = f" [{vouchers[idx].get('key')}]"
            elif act_type == "buy_pack" and idx is not None and idx < len(packs):
                item_info = f" [{packs[idx].get('key')}]"
            elif act_type == "swap_joker" and isinstance(idx, tuple):
                j_idx, s_idx = idx
                sold_key = jokers[j_idx].get("key") if j_idx < len(jokers) else "?"
                bought_key = shop_cards[s_idx].get("key") if s_idx < len(shop_cards) else "?"
                item_info = f" [sell {sold_key} -> buy {bought_key}]"
            print(f"    [SHOP] {act_type} (idx={idx}){item_info} | Build: {current_val:.1f} -> {best_val:.1f} | ${money}")

        if decision_log is not None:
            decision_log.append(("SHOP", act_type, idx))

        try:
            if act_type == "buy_card":
                raw_state = client.rpc("buy", {"card": idx})
                failed_card_indices.clear()
            elif act_type == "buy_voucher":
                raw_state = client.rpc("buy", {"voucher": idx})
                failed_voucher_indices.clear()
            elif act_type == "buy_pack":
                raw_state = client.rpc("buy", {"pack": idx})
                return raw_state
            elif act_type == "sell_joker":
                raw_state = client.rpc("sell", {"joker": idx})
            elif act_type == "swap_joker":
                j_idx, s_idx = idx
                raw_state = client.rpc("sell", {"joker": j_idx})
                state = client.get_public_state(raw_state)
                raw_state = client.rpc("buy", {"card": s_idx})
                failed_card_indices.clear()
            elif act_type == "reroll":
                raw_state = client.rpc("reroll")
                failed_card_indices.clear()
        except Exception as exc:
            if verbose:
                print(f"    [SHOP] Action {act_type} (idx={idx}) stalled/failed ({exc}); verifying state...")
            time.sleep(0.5)
            raw_state = client.rpc("gamestate")
            if "BOOSTER" in raw_state.get("state", "") or "PACK" in raw_state.get("state", ""):
                return raw_state
            if act_type == "buy_card" and idx is not None:
                failed_card_indices.add(idx)
            elif act_type == "swap_joker" and isinstance(idx, tuple):
                failed_card_indices.add(idx[1])
            elif act_type == "buy_voucher" and idx is not None:
                failed_voucher_indices.add(idx)
            elif act_type == "buy_pack" and idx is not None:
                failed_pack_indices.add(idx)
            elif act_type == "reroll":
                reroll_failed = True
            state = client.get_public_state(raw_state)
            continue

        state = client.get_public_state(raw_state)

        # Immediately use any consumable that does not require hand card targets
        cons_now = state.get("consumables", {}).get("cards", [])
        for c_idx, cons in enumerate(cons_now):
            c_set = cons.get("set", "")
            c_key = cons.get("key", "")
            if c_set == "PLANET" or (c_set in ("TAROT", "SPECTRAL") and c_key not in CONSUMABLE_TARGET_COUNTS):
                if c_key in ("c_judgement", "c_soul") and len(state.get("jokers", {}).get("cards", [])) >= joker_limit:
                    continue
                if verbose:
                    print(f"    [SHOP] Using consumable [{c_set}: {c_key}]")
                if decision_log is not None:
                    decision_log.append(("USE_CONSUMABLE", c_key))
                try:
                    raw_state = client.rpc("use", {"consumable": c_idx})
                    state = client.get_public_state(raw_state)
                except Exception as exc:
                    if verbose:
                        print(f"    [SHOP] Postponing consumable {c_key} ({exc})")
                break

    # Optimize Joker order before leaving the shop
    jokers_final = state.get("jokers", {}).get("cards", [])
    optimal_order = get_optimal_joker_order(jokers_final)
    if optimal_order != list(range(len(jokers_final))) and len(jokers_final) > 1:
        try:
            raw_state = client.rpc("rearrange", {"jokers": optimal_order})
        except Exception:
            pass

    # Do not leave the shop if a booster pack is currently open or opening
    if "BOOSTER" in state.get("state", "") or "PACK" in state.get("state", ""):
        return raw_state if raw_state is not None else client.rpc("gamestate")

    if decision_log is not None:
        decision_log.append(("SHOP", "next_round"))

    if verbose:
        print("    [SHOP] Leaving shop -> next_round")
    return client.rpc("next_round")

def _select_consumable_targets(consumable_key: str, hand_cards: list[dict]) -> list[int]:
    """Pick the best 0-based hand indices for a targeted Tarot/Spectral card."""
    needed = min(CONSUMABLE_TARGET_COUNTS[consumable_key], len(hand_cards))
    all_indices = list(range(len(hand_cards)))

    # For suit-changing Tarots, prioritize cards NOT already matching the target suit
    if consumable_key in SUIT_TAROT_MAP:
        target_suit = SUIT_TAROT_MAP[consumable_key]
        off_suit = [
            i for i in all_indices
            if hand_cards[i].get("value", {}).get("suit") != target_suit
        ]
        pool = off_suit if len(off_suit) >= needed else all_indices
    elif consumable_key not in DESTROY_TARGET_CARDS and consumable_key not in ("c_death", "c_strength"):
        # Prefer unenhanced cards when applying Glass/Steel/Mult/Bonus enhancements
        unenhanced = [
            i for i in all_indices
            if not (isinstance(hand_cards[i].get("modifier"), dict) and hand_cards[i]["modifier"].get("enhancement"))
        ]
        pool = unenhanced if len(unenhanced) >= needed else all_indices
    else:
        pool = all_indices

    ranked = sorted(
        pool,
        key=lambda idx: RANK_ORDER.get(_card_rank(hand_cards[idx]), 0),
        reverse=(consumable_key not in DESTROY_TARGET_CARDS),
    )
    return sorted(ranked[:needed])
def handle_booster_pack(
    client: BalatroClient,
    state: dict,
    weights: dict,
    decision_log: list | None = None,
    verbose: bool = False,
) -> dict:
    """
    Select the best card from an opened booster pack (SMODS_BOOSTER_OPENED),
    selling the weakest non-eternal Joker if The Soul appears with full Joker slots.
    """
    pack_cards = state.get("pack", {}).get("cards", [])
    if not pack_cards:
        if verbose:
            print("    [PACK] Empty pack -> skip")
        return client.rpc("pack", {"skip": True})

    ante_num = state.get("ante_num", 1)
    jokers = state.get("jokers", {}).get("cards", [])
    joker_limit = state.get("jokers", {}).get("limit", 5)
    hand_cards = state.get("hand", {}).get("cards", [])

    # If The Soul is in the pack and Joker slots are full, sell the weakest non-eternal Joker
    has_soul = any(c.get("key") == "c_soul" for c in pack_cards)
    if has_soul and len(jokers) >= joker_limit:
        sellable_indices = [
            i for i, j in enumerate(jokers)
            if not _mod_field(j, "eternal", False)
        ]
        if sellable_indices:
            weakest_idx = min(
                sellable_indices,
                key=lambda idx: score_joker(jokers[idx], weights, ante_num),
            )
            weakest_val = score_joker(jokers[weakest_idx], weights, ante_num)
            legendary_ev = weights["w_x_mult"] * 1.4

            if legendary_ev > weakest_val:
                if verbose:
                    print(
                        f"    [PACK] Selling weakest Joker idx={weakest_idx} "
                        f"({jokers[weakest_idx].get('key')}, val={weakest_val:.1f}) to make room for The Soul"
                    )
                if decision_log is not None:
                    decision_log.append(("PACK_SELL_FOR_SOUL", weakest_idx, jokers[weakest_idx].get("key")))
                try:
                    raw_after_sell = client.rpc("sell", {"joker": weakest_idx})
                    state = client.get_public_state(raw_after_sell)
                    jokers = state.get("jokers", {}).get("cards", [])
                    joker_limit = state.get("jokers", {}).get("limit", 5)
                    pack_cards = state.get("pack", {}).get("cards", pack_cards)
                except Exception as exc:
                    if verbose:
                        print(f"    [PACK] Could not sell Joker for The Soul ({exc})")

    best_idx = 0
    best_score = -1.0

    for i, card in enumerate(pack_cards):
        c_set = card.get("set", "")
        c_key = card.get("key", "")

        # Skip Joker cards or The Soul if Joker slots are still full
        if (c_set == "JOKER" or c_key == "c_soul") and len(jokers) >= joker_limit and _mod_field(card, "edition") != "NEGATIVE":
            continue

        if c_key in CONSUMABLE_TARGET_COUNTS and len(hand_cards) < CONSUMABLE_TARGET_COUNTS[c_key]:
            continue

        sc = score_shop_card(card, weights, ante_num, state=state)
        if c_key == "c_soul":
            sc = max(sc, weights["w_x_mult"] * 1.5)  # Always prioritize The Soul when a slot is open

        if sc > best_score:
            best_score = sc
            best_idx = i

    has_hologram = any(j.get("key") == "j_hologram" for j in jokers)
    if best_score < 0 or (
        pack_cards[best_idx].get("set") in ("DEFAULT", "ENHANCED")
        and best_score < 4.5
        and not has_hologram
    ):
        if verbose:
            print(f"    [PACK] No high-value pack card (best_score={best_score:.1f}) -> skip")
        if decision_log is not None:
            decision_log.append(("PACK_SKIP",))
        return client.rpc("pack", {"skip": True})

    chosen = pack_cards[best_idx]
    chosen_key = chosen.get("key", "")

    if (chosen.get("set") == "JOKER" or chosen_key == "c_soul") and len(jokers) >= joker_limit and _mod_field(chosen, "edition") != "NEGATIVE":
        if verbose:
            print("    [PACK] No Joker room -> skip")
        if decision_log is not None:
            decision_log.append(("PACK_SKIP",))
        return client.rpc("pack", {"skip": True})

    params: dict = {"card": best_idx}
    if chosen_key in CONSUMABLE_TARGET_COUNTS:
        params["targets"] = _select_consumable_targets(chosen_key, hand_cards)

    if verbose:
        print(f"    [PACK] Picked {chosen_key} (params={params})")
    if decision_log is not None:
        decision_log.append(("PACK_PICK", chosen_key, params))

    try:
        return client.rpc("pack", params)
    except Exception as exc:
        if verbose:
            print(f"    [PACK] Pack pick RPC stalled ({exc}); checking if pick already resolved...")
        time.sleep(1.5)
        raw = client.rpc("gamestate")
        # If Black Hole / pack card already resolved, pack.cards will be empty or state will have left SMODS_BOOSTER_OPENED
        for _ in range(4):
            if raw.get("state") != "SMODS_BOOSTER_OPENED" or not raw.get("pack", {}).get("cards"):
                time.sleep(0.5)
                return client.rpc("gamestate")
            time.sleep(0.8)
            raw = client.rpc("gamestate")

        # Only skip if cards are genuinely still sitting unpicked in the pack
        if raw.get("state") == "SMODS_BOOSTER_OPENED" and raw.get("pack", {}).get("cards"):
            try:
                return client.rpc("pack", {"skip": True})
            except Exception:
                return client.rpc("gamestate")
        return raw