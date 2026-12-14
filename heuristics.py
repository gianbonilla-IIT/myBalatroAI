from collections import Counter
from scoring import RANK_ORDER, _edition, _enhancement, _seal, _card_rank, _card_suit

# Baseline hand-crafted weights
BASE_WEIGHTS = {
    "w_chips": 1.1,             # Value of chip-focused jokers
    "w_flat_mult": 4.5,         # Value of strong/scaling +Mult jokers
    "w_x_mult": 28.0,           # Value of multiplicative XMult jokers
    "w_x_mult_ante_scale": 0.22,# NEW: Extra XMult priority per Ante after Ante 1
    "w_flat_ante_decay": 0.14,  # NEW: Late-game decay rate for non-scaling flat +Chips/+Mult
    "w_econ_joker": 11.0,       # Value of economy / utility jokers (decays after Ante 2)
    "w_money": 1.3,             # Value per $1 kept (up to the $25 interest cap)
    "w_planet": 8.0,            # Value of upgrading a poker hand via Planet
    "w_tarot": 5.0,             # Value of Tarot enhancement / utility cards
    "w_voucher": 16.0,          # Value of permanent Vouchers
    "w_discard_bias": 0.90,     # Risk factor applied to expected post-discard score gain
    "w_skip_threshold": 15.0,   # Minimum tag score required to skip Small/Big Blind
    "w_reroll_prior": 10.0,     # Expected value of seeing fresh shop cards on a reroll
    "w_synergy": 14.0,          # Bonus multiplier for cohesive Joker archetypes & combo pairs
}

WEAK_FLAT_MULT_JOKERS = {
    "j_joker", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker",
    "j_gluttenous_joker", "j_jolly", "j_zany", "j_mad", "j_crazy",
    "j_droll", "j_half", "j_mystic_summit", "j_misprint",
    "j_gros_michel", "j_popcorn",
}

# Jokers that start at +0 and require multiple rounds/shops to scale
SCALING_JOKERS = {
    "j_trousers", "j_red_card", "j_green_joker", "j_ride_the_bus",
    "j_fortune_teller", "j_flash", "j_ceremonial", "j_wee",
    "j_runner", "j_castle", "j_hiker", "j_square",
    "j_constellation", "j_hologram", "j_vampire", "j_obelisk",
    "j_lucky_cat", "j_campfire", "j_caino", "j_yorick",
}

# Categorized Joker archetypes for build evaluation in the shop
XMULT_JOKERS = {
    "j_stencil", "j_loyalty_card", "j_steel_joker", "j_blackboard",
    "j_constellation", "j_cavendish", "j_card_sharp", "j_madness",
    "j_vampire", "j_hologram", "j_baron", "j_obelisk", "j_photograph",
    "j_lucky_cat", "j_baseball", "j_ancient", "j_ramen", "j_campfire",
    "j_acrobat", "j_throwback", "j_bloodstone", "j_glass", "j_flower_pot",
    "j_seeing_double", "j_hit_the_road", "j_duo", "j_trio",
    "j_family", "j_order", "j_tribe", "j_drivers_license", "j_caino",
    "j_triboulet", "j_yorick", "j_blueprint", "j_brainstorm",
}

FLAT_MULT_JOKERS = {
    "j_joker", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker",
    "j_gluttenous_joker", "j_jolly", "j_zany", "j_mad", "j_crazy",
    "j_droll", "j_half", "j_ceremonial", "j_mystic_summit", "j_misprint",
    "j_raised_fist", "j_fibonacci", "j_abstract", "j_gros_michel",
    "j_even_steven", "j_scholar", "j_supernova", "j_ride_the_bus",
    "j_green_joker", "j_red_card", "j_erosion", "j_fortune_teller",
    "j_flash", "j_popcorn", "j_trousers", "j_walkie_talkie",
    "j_smiley", "j_swashbuckler", "j_onyx_agate", "j_shoot_the_moon",
    "j_bootstraps",
}

CHIP_JOKERS = {
    "j_sly", "j_wily", "j_clever", "j_devious", "j_crafty", "j_banner",
    "j_scary_face", "j_odd_todd", "j_runner", "j_ice_cream", "j_blue_joker",
    "j_hiker", "j_square", "j_stone", "j_bull", "j_castle", "j_arrowhead",
    "j_wee", "j_stuntman",
}

ECON_UTIL_JOKERS = {
    "j_four_fingers", "j_mime", "j_credit_card", "j_chaos", "j_delayed_grat",
    "j_hack", "j_pareidolia", "j_business", "j_space", "j_egg", "j_burglar",
    "j_dna", "j_splash", "j_faceless", "j_todo_list", "j_riff_raff",
    "j_shortcut", "j_vagabond", "j_cloud_9", "j_rocket", "j_midas_mask",
    "j_gift", "j_turtle_bean", "j_reserved_parking", "j_mail", "j_to_the_moon",
    "j_hallucination", "j_juggler", "j_drunkard", "j_golden", "j_trading",
    "j_ticket", "j_sock_and_buskin", "j_troubadour", "j_certificate",
    "j_smeared", "j_hanging_chad", "j_rough_gem", "j_oops", "j_merry_andy",
    "j_satellite", "j_cartomancer", "j_astronomer", "j_burnt", "j_chicot",
    "j_perkeo",
}

# Explicit high-impact Joker synergy pairs (set_a, set_b, multiplier)
SYNERGY_PAIRS = [
    ({"j_photograph"}, {"j_hanging_chad", "j_sock_and_buskin"}, 1.5),
    ({"j_baron", "j_shoot_the_moon"}, {"j_mime"}, 1.4),
    ({"j_pareidolia"}, {"j_scary_face", "j_smiley", "j_photograph", "j_sock_and_buskin", "j_midas_mask", "j_business"}, 1.3),
    ({"j_smeared"}, {"j_bloodstone", "j_arrowhead", "j_onyx_agate", "j_rough_gem", "j_droll", "j_crafty", "j_tribe", "j_blackboard"}, 1.3),
    ({"j_four_fingers", "j_shortcut"}, {"j_crazy", "j_devious", "j_order", "j_runner"}, 1.2),
    ({"j_oops"}, {"j_bloodstone", "j_lucky_cat", "j_space", "j_business"}, 1.4),
    ({"j_hack"}, {"j_wee", "j_fibonacci", "j_even_steven", "j_odd_todd", "j_walkie_talkie"}, 1.3),
    ({"j_jolly", "j_sly", "j_duo"}, {"j_mad", "j_clever", "j_trousers"}, 1.0),
    ({"j_droll", "j_crafty", "j_tribe"}, {"j_lusty_joker", "j_greedy_joker", "j_wrathful_joker", "j_gluttenous_joker"}, 1.0),
]

def _live_joker_progress_bonus(joker: dict) -> float:
    """
    Read accumulated scaling stats from BalatroBot's `ability` dict so owned
    scaling Jokers (e.g., +40 Mult Spare Trousers or X3.5 Constellation) are
    valued for the stacks they already built.
    """
    ability = joker.get("ability")
    if not isinstance(ability, dict):
        return 0.0

    bonus = 0.0
    # Accumulated +Mult (Red Card, Spare Trousers, Green Joker, Ride the Bus, etc.)
    acc_mult = float(ability.get("mult", 0) or 0)
    if acc_mult > 0:
        bonus += min(28.0, acc_mult * 0.45)

    # Accumulated +Chips (Wee Joker, Runner, Castle, Square Joker, etc.)
    acc_chips = float(ability.get("t_chips", 0) or 0)
    if acc_chips > 0:
        bonus += min(20.0, acc_chips * 0.12)

    # Accumulated XMult above 1.0 (Constellation, Hologram, Vampire, Yorick, etc.)
    x_mult = float(ability.get("x_mult", 1) or ability.get("Xmult", 1) or 1)
    if x_mult > 1.0:
        bonus += min(35.0, (x_mult - 1.0) * 12.0)

    return bonus


def score_joker(
    joker: dict,
    weights: dict,
    ante_num: int = 1,
    is_owned: bool = True,
) -> float:
    """
    Estimate the strategic value of a Joker.
    `is_owned=False` discounts scaling Jokers that have not yet accumulated stacks
    so the bot does not buy fresh +0 Mult scaling cards in Ante 5-8.
    """
    key = joker.get("key", "")
    ed = _edition(joker)
    val = 6.0  # Baseline floor for any Joker

    # The Idol is unreliable without heavy single-card deck fixing; avoid picking it up
    if key == "j_idol":
        return 12.0 if ed == "NEGATIVE" else 0.5

    # --- Archetype & Ante-scaling valuation ---
    late_ante_steps = max(0, ante_num - 1)
    flat_decay = 1.0 / (1.0 + weights.get("w_flat_ante_decay", 0.14) * max(0, ante_num - 2))

    if key in XMULT_JOKERS:
        val = weights["w_x_mult"] * (1.0 + weights.get("w_x_mult_ante_scale", 0.22) * late_ante_steps)
    elif key in WEAK_FLAT_MULT_JOKERS:
        ante_decay = 1.0 if ante_num <= 2 else (0.65 if ante_num <= 4 else 0.45)
        val = weights["w_flat_mult"] * 2.5 * ante_decay * flat_decay
    elif key in FLAT_MULT_JOKERS:
        # Unscaled flat +Mult decays in Ante 3+, while owned scaling Jokers keep their live stack bonus
        val = weights["w_flat_mult"] * 4.5 * (1.0 if key in SCALING_JOKERS else flat_decay)
    elif key in CHIP_JOKERS:
        val = weights["w_chips"] * 14.0 * (1.0 if key in SCALING_JOKERS else flat_decay)
    elif key in ECON_UTIL_JOKERS:
        if ante_num == 1:
            mult_factor = 1.15
        elif ante_num == 2:
            mult_factor = 0.85
        elif ante_num <= 4:
            mult_factor = 0.45
        else:
            mult_factor = 0.25
        val = weights["w_econ_joker"] * mult_factor

    # --- Scaling Joker adjustment: reward owned stacks, heavily discount late unscaled buys ---
    if key in SCALING_JOKERS:
        if is_owned:
            val += _live_joker_progress_bonus(joker)
        else:
            # Fresh unscaled scaling Jokers start at +0 and lose value rapidly in mid/late Antes
            if ante_num <= 2:
                val *= 1.15
            elif ante_num == 3:
                val *= 0.85
            elif ante_num <= 5:
                val *= 0.45
            else:
                val *= 0.20  # Ante 6+: ~4.0 pts for fresh Red Card / Spare Trousers

    # --- Edition bonuses ---
    if ed == "NEGATIVE":
        val += 18.0
    elif ed == "POLYCHROME":
        val += weights["w_x_mult"] * 0.6
    elif ed == "HOLO":
        val += weights["w_flat_mult"] * 2.5
    elif ed == "FOIL":
        val += weights["w_chips"] * 10.0

    # --- Penalize rental/perishable slightly ---
    raw_mod = joker.get("modifier")
    mod = raw_mod if isinstance(raw_mod, dict) else {}
    if mod.get("rental"):
        val -= 6.0
    if mod.get("perishable") is not None:
        val -= 4.0

    return val


def compute_synergy_bonus(jokers: list[dict], weights: dict, ante_num: int = 1) -> float:
    """Reward balanced +Chips/+Mult/XMult engines and explicit Joker combo pairs."""
    if len(jokers) <= 1:
        return 0.0

    w_syn = weights.get("w_synergy", 12.0)
    keys = [j.get("key", "") for j in jokers]
    key_set = set(keys)
    bonus = 0.0

    # 1. Core Balatro Scoring Triangle (+Chips + +Mult + XMult)
    has_chips = any(k in CHIP_JOKERS for k in key_set)
    has_flat = any(k in FLAT_MULT_JOKERS for k in key_set)
    xmult_count = sum(1 for k in keys if k in XMULT_JOKERS)
    has_xmult = xmult_count > 0

    # Taper flat-triangle synergy in late Antes once Planet levels provide base Chips & Mult
    early_triangle_scale = 1.0 if ante_num <= 4 else 0.45
    if has_chips and has_flat:
        bonus += w_syn * 0.8 * early_triangle_scale
    if has_flat and has_xmult:
        bonus += w_syn * 1.6  # Strong protection for keeping at least ONE +Mult engine with XMult
    if has_chips and has_xmult:
        bonus += w_syn * 0.7
    if has_chips and has_flat and has_xmult:
        bonus += w_syn * 1.0 * early_triangle_scale

    # Penalize stacking 2+ XMult Jokers with ZERO +Mult Jokers (multiplying base 2-4 Mult is weak)
    if xmult_count >= 2 and not has_flat:
        bonus -= w_syn * 1.8 * (xmult_count - 1)

    # 2. Explicit Combo Pairs
    for set_a, set_b, mult in SYNERGY_PAIRS:
        if (key_set & set_a) and (key_set & set_b):
            bonus += w_syn * mult

    # 3. Copy Jokers (Blueprint / Brainstorm) scale with the strongest non-copy Joker
    copy_count = sum(1 for k in keys if k in ("j_blueprint", "j_brainstorm"))
    if copy_count > 0:
        other_scores = [
            score_joker(j, weights, ante_num)
            for j in jokers
            if j.get("key", "") not in ("j_blueprint", "j_brainstorm")
        ]
        if other_scores:
            bonus += copy_count * max(other_scores) * 0.65

    return bonus

PLANET_TO_HAND = {
    "c_pluto": "High Card",
    "c_mercury": "Pair",
    "c_uranus": "Two Pair",
    "c_venus": "Three of a Kind",
    "c_saturn": "Straight",
    "c_jupiter": "Flush",
    "c_earth": "Full House",
    "c_mars": "Four of a Kind",
    "c_neptune": "Straight Flush",
    "c_planet_x": "Five of a Kind",
    "c_ceres": "Flush House",
    "c_eris": "Flush Five",
}

SECRET_OR_LONGSHOT_HANDS = {"Straight Flush", "Five of a Kind", "Flush House", "Flush Five"}

SUIT_TAROT_MAP = {
    "c_star": "D",   # Diamonds
    "c_moon": "C",   # Clubs
    "c_sun": "H",    # Hearts
    "c_world": "S",  # Spades
}


def get_dominant_suit(state: dict) -> tuple[str | None, int]:
    """
    Inspect hand + remaining deck to find the dominant suit for deck-fixing.
    Returns (dominant_suit_code, off_suit_cards_in_hand) if the deck is leaning
    toward a suit (or on a Flush build); otherwise returns (None, 0).
    """
    hand_cards = state.get("hand", {}).get("cards", [])
    all_cards = hand_cards + state.get("remaining_deck", [])
    if not all_cards:
        return None, 0

    suit_counts = Counter(
        c.get("value", {}).get("suit", "")
        for c in all_cards
        if c.get("value", {}).get("suit")
    )
    if not suit_counts:
        return None, 0

    ranked_suits = suit_counts.most_common()
    top_suit, top_count = ranked_suits[0]
    second_count = ranked_suits[1][1] if len(ranked_suits) > 1 else 0

    # Consider deck-fixing worthwhile if one suit leads by >= 2 cards (or >= 14 total)
    # or if we are actively running a Flush build
    is_flush_build = get_preferred_hand_archetype(state) == "Flush"
    if top_count >= 14 or (top_count - second_count) >= 2 or (is_flush_build and top_count >= second_count):
        off_suit_in_hand = sum(
            1 for c in hand_cards
            if c.get("value", {}).get("suit") and c.get("value", {}).get("suit") != top_suit
        )
        return top_suit, off_suit_in_hand

    return None, 0

def score_shop_card(
    item: dict,
    weights: dict,
    ante_num: int = 1,
    state: dict | None = None,
) -> float:
    """Evaluate the immediate strategic benefit of buying/picking a shop or pack item."""
    card_set = item.get("set", "")
    key = item.get("key", "")

    if card_set == "JOKER":
        return score_joker(item, weights, ante_num, is_owned=False)

    if card_set == "PLANET":
        base = weights["w_planet"]
        target_hand = PLANET_TO_HAND.get(key)
        if not target_hand or state is None:
            return base

        preferred = get_preferred_hand_archetype(state)
        hands_info = state.get("hands", {})
        times_played = int(hands_info.get(target_hand, {}).get("played", 0))
        current_lvl = int(hands_info.get(target_hand, {}).get("level", 1))

        # 1. Primary build hand (e.g., Jupiter for Flush, or deck-fixed Flush Five)
        if target_hand == preferred:
            return base * 2.2

        # 2. Don't pick Straight Flush / Flush House / Flush Five unless deck is fixed for it
        if target_hand in SECRET_OR_LONGSHOT_HANDS:
            return base * 0.55

        # 3. Practical secondary hands: favor hands you actually play or already leveled
        play_bonus = min(0.45, times_played * 0.05)
        lvl_bonus = min(0.35, max(0, current_lvl - 1) * 0.12)
        return base * (1.05 + play_bonus + lvl_bonus)

    if card_set == "TAROT":
        base = weights["w_tarot"]

        # 1. Enhancement Tarots: Glass > Steel > Mult > Bonus Chips > others
        if key == "c_justice":      # Glass (X2 Mult on score)
            return base * 2.1
        if key == "c_chariot":      # Steel (X1.5 Mult held in hand)
            return base * 1.85
        if key == "c_empress":      # Mult (+4 Mult x2 cards)
            return base * 1.55
        if key == "c_heirophant":   # Bonus (+30 Chips x2 cards)
            return base * 1.35
        if key in ("c_magician", "c_lovers", "c_devil", "c_tower"):
            return base * 1.1

        # 2. Deck-thinning / rank-fixing Tarots
        if key in ("c_hanged_man", "c_death"):
            return base * 1.75
        if key == "c_strength":
            return base * 1.2

        # 3. Suit-changing Tarots: only valuable if converting toward our dominant suit
        if key in SUIT_TAROT_MAP:
            if state is None:
                return base * 0.4
            target_suit = SUIT_TAROT_MAP[key]
            dom_suit, off_suit_in_hand = get_dominant_suit(state)
            if dom_suit == target_suit and off_suit_in_hand >= 2:
                return base * 1.5
            return base * 0.15  # Ignore / skip non-dominant suit changers

        # 4. Money Tarots: highest priority when strapped for cash
        if key in ("c_hermit", "c_temperance"):
            money = int(state.get("money", 10)) if state is not None else 10
            if key == "c_temperance" and state is not None:
                jokers = state.get("jokers", {}).get("cards", [])
                payout = min(50, sum(
                    j.get("cost", {}).get("sell", 0) if isinstance(j.get("cost"), dict) else 0
                    for j in jokers
                ))
            else:
                payout = min(20, max(0, money))

            if money <= 8:
                return base * 2.6
            if money < 15:
                return base * 2.1
            if money < 25 and payout >= 8:
                return base * 1.6
            return base * 0.85

        # 5. Generator / random Tarots (Fool, Emperor, High Priestess, Judgement, Wheel)
        if key in ("c_fool", "c_judgement", "c_wheel_of_fortune"):
            return base * 1.25
        return base
    
    if card_set == "SPECTRAL":
        if key in ("c_soul", "c_black_hole", "c_immolate"):
            return weights["w_tarot"] * 2.5
        return weights["w_tarot"] * 1.3
    if card_set == "VOUCHER":
        if key in ("v_antimatter", "v_grabber", "v_wasteful", "v_seed_money", "v_money_tree", "v_clearance_sale", "v_liquidation"):
            return weights["w_voucher"] * 1.4
        return weights["w_voucher"]
    if card_set == "BOOSTER":
        if "buffoon" in key:
            return weights["w_x_mult"] * 0.65
        if "celestial" in key:
            return weights["w_planet"] * 1.25
        if "arcana" in key:
            return weights["w_tarot"] * 1.1
        if "standard" in key:
            has_hologram = state is not None and any(
                j.get("key") == "j_hologram" for j in state.get("jokers", {}).get("cards", [])
            )
            return (weights["w_x_mult"] * 0.55) if has_hologram else 5.5
        return 7.0
    if card_set in ("DEFAULT", "ENHANCED"):
        ed = _edition(item)
        enh = _enhancement(item)
        seal = _seal(item)
        rank = _card_rank(item)
        suit = _card_suit(item)

        # Start low so plain unenhanced cards do not bloat the deck
        val = 1.5

        # 1. Editions (highest permanent value)
        if ed == "POLYCHROME":
            val += weights["w_x_mult"] * 0.45
        elif ed == "HOLO":
            val += weights["w_flat_mult"] * 1.6
        elif ed == "FOIL":
            val += weights["w_chips"] * 5.0

        # 2. Seals (Red = retrigger, Purple = Tarot gen, Blue = Planet gen, Gold = $3)
        if seal == "RED":
            val += 7.5
        elif seal == "PURPLE":
            val += 6.0
        elif seal == "BLUE":
            val += 5.5
        elif seal == "GOLD":
            val += 3.5

        # 3. Enhancements (Glass > Steel > Lucky > Mult > Bonus > Wild > Stone/Gold)
        enh_bonuses = {
            "GLASS": 6.5,
            "STEEL": 6.0,
            "LUCKY": 4.5,
            "MULT": 4.0,
            "BONUS": 3.0,
            "WILD": 3.0,
            "GOLD": 2.5,
            "STONE": 1.5,
        }
        if enh:
            val += enh_bonuses.get(enh, 2.0)

        # 4. Build & Rank/Suit Synergy (only matters if card has a buff or matches a core build)
        if state is not None:
            joker_keys = {j.get("key", "") for j in state.get("jokers", {}).get("cards", [])}
            dom_suit, _ = get_dominant_suit(state)
            preferred = get_preferred_hand_archetype(state)

            if dom_suit and (suit == dom_suit or enh == "WILD"):
                val += 2.0 if preferred == "Flush" else 1.0

            if "j_baron" in joker_keys and rank == "K":
                val += 5.0
            elif "j_shoot_the_moon" in joker_keys and rank == "Q":
                val += 4.0
            elif (joker_keys & {"j_photograph", "j_triboulet", "j_sock_and_buskin", "j_scary_face", "j_smiley"}) and rank in ("J", "Q", "K"):
                val += 3.0
            elif "j_wee" in joker_keys and rank == "2":
                val += 4.5
            elif (joker_keys & {"j_hack", "j_fibonacci"}) and rank in ("A", "2", "3", "5"):
                val += 2.5
            elif RANK_ORDER.get(rank, 0) >= 13:  # Ace or King baseline tie-breaker
                val += 0.8

        return val
    return 4.0

def evaluate_build(
    jokers: list[dict],
    money: int,
    ante_num: int,
    weights: dict,
    owned_ids: set | None = None,
) -> float:
    """
    State evaluation function used by Hill-Climbing in the shop.
    Balances total Joker power + Joker synergies against cash reserves (interest thresholds).
    """
    joker_score = sum(
        score_joker(
            j,
            weights,
            ante_num,
            is_owned=(owned_ids is None or j.get("id") in owned_ids),
        )
        for j in jokers
    )
    synergy_score = compute_synergy_bonus(jokers, weights, ante_num)

    interest_cash = min(max(0, money), 25)
    excess_cash = max(0, money - 25)
    money_score = weights["w_money"] * (interest_cash + 0.4 * excess_cash)

    return joker_score + synergy_score + money_score


GOOD_THROWBACK_TAGS = {
    "Investment Tag",
    "Economy Tag",
    "D6 Tag",
    "Coupon Tag",
    "Polychrome Tag",
    "Holographic Tag",
    "Foil Tag",
    "Rare Tag",
    "Uncommon Tag",
    "Negative Tag",
    "Double Tag",
}

def score_tag(tag_name: str, state: dict, weights: dict) -> float:          # Evaluate whether skipping a Small or Big Blind for its Tag is worthwhile.
    ante_num = state.get("ante_num", 1)
    jokers = state.get("jokers", {}).get("cards", [])
    has_throwback = any(j.get("key") == "j_throwback" for j in jokers)
    threshold = weights.get("w_skip_threshold", 15.0)

    # 1. Investment Tag is worthwhile on any build
    if tag_name == "Investment Tag":
        return threshold + 7.0

    # 2. Early Holographic Tag (Antes 1-3)
    if tag_name == "Holographic Tag" and ante_num <= 3:
        return threshold + 5.0

    # 3. Holding Throwback: skip for high-value economy/shop/Joker tags, not booster-pack tags
    if has_throwback and tag_name in GOOD_THROWBACK_TAGS:
        return threshold + 4.0

    return 0.0

# Jokers that trigger during card scoring or held-in-hand phase (fire before independent Jokers)
ON_SCORED_OR_HELD_JOKERS = {
    "j_photograph", "j_triboulet", "j_bloodstone", "j_ancient", "j_idol",
    "j_baron", "j_shoot_the_moon", "j_raised_fist",
    "j_hanging_chad", "j_sock_and_buskin", "j_hack", "j_mime",
    "j_dusk", "j_selzer",
}

def get_optimal_joker_order(jokers: list[dict]) -> list[int]:
    """
    Order Jokers from left to right:
      0: On-scored / held-in-hand / retrigger Jokers (Photograph, Baron, Hanging Chad, etc.)
      1: +Chips & economy/utility Jokers
      2: Independent flat +Mult Jokers (must precede independent XMult)
      3: Independent XMult Jokers (Cavendish, Card Sharp, Duo, Constellation, etc.)
    Then place each `j_blueprint` immediately to the left of the highest-value
    non-copy Joker, and place `j_brainstorm` rightmost (copying slot 0).
    """
    n = len(jokers)
    if n <= 1:
        return list(range(n))

    def base_priority(idx: int) -> int:
        key = jokers[idx].get("key", "")
        if key in ON_SCORED_OR_HELD_JOKERS:
            return 0
        if key in CHIP_JOKERS or key in ECON_UTIL_JOKERS:
            return 1
        if key in FLAT_MULT_JOKERS:
            return 2
        if key in XMULT_JOKERS:
            return 3
        return 2

    blueprints = [i for i, j in enumerate(jokers) if j.get("key") == "j_blueprint"]
    brainstorms = [i for i, j in enumerate(jokers) if j.get("key") == "j_brainstorm"]
    regulars = [
        i for i, j in enumerate(jokers)
        if j.get("key") not in ("j_blueprint", "j_brainstorm")
    ]

    # Sort regular Jokers left-to-right by scoring phase priority
    ordered_regulars = sorted(regulars, key=base_priority)

    if not ordered_regulars:
        return blueprints + brainstorms

    # Find the highest-scoring regular Joker to copy with Blueprint
    best_target = max(
        ordered_regulars,
        key=lambda idx: score_joker(jokers[idx], BASE_WEIGHTS, ante_num=4, is_owned=True),
    )

    final_order: list[int] = []
    for idx in ordered_regulars:
        if idx == best_target and blueprints:
            final_order.extend(blueprints)
        final_order.append(idx)

    # Brainstorm copies slot 0, so place it rightmost
    final_order.extend(brainstorms)
    return final_order

def get_preferred_hand_archetype(state: dict) -> str:
    """
    Determine the primary poker hand the current build wants to hunt/play:
      - Respects explicit Joker synergies first.
      - Only prefers Five of a Kind / Flush House / Flush Five when the deck is actually fixed
        (enough duplicate ranks or identical rank+suit copies to draw them reliably).
      - Never chases low-probability Straight Flushes via discard bias (plays them only if already dealt).
      - Uses the highest leveled-up practical hand (level >= 2), defaulting to 'Flush' on neutral builds.
    """
    hands_info = state.get("hands", {})
    joker_keys = {j.get("key", "") for j in state.get("jokers", {}).get("cards", [])}

    # Combine visible hand + remaining deck to inspect actual deck fixing
    all_cards = state.get("hand", {}).get("cards", []) + state.get("remaining_deck", [])
    rank_counts = Counter(
        c.get("value", {}).get("rank", "")
        for c in all_cards
        if c.get("value", {}).get("rank")
    )
    rank_suit_counts = Counter(
        (c.get("value", {}).get("rank", ""), c.get("value", {}).get("suit", ""))
        for c in all_cards
        if c.get("value", {}).get("rank") and c.get("value", {}).get("suit")
    )
    max_same_rank = max(rank_counts.values(), default=0)
    max_same_rank_suit = max(rank_suit_counts.values(), default=0)

    # 1. Deck-fixed secret hands (Death / Cryptid / DNA / Suit Tarot fixing)
    if max_same_rank_suit >= 8:
        return "Flush Five"
    if max_same_rank >= 7:
        return "Five of a Kind"

    # 2. Explicit Joker-driven archetypes
    if joker_keys & {
        "j_tribe", "j_droll", "j_crafty", "j_lusty_joker", "j_greedy_joker",
        "j_wrathful_joker", "j_gluttenous_joker", "j_bloodstone", "j_arrowhead",
        "j_onyx_agate", "j_rough_gem", "j_smeared",
    }:
        return "Flush"
    if joker_keys & {"j_order", "j_crazy", "j_devious", "j_runner", "j_shortcut"}:
        return "Straight"
    if joker_keys & {"j_trousers", "j_mad", "j_clever"}:
        return "Two Pair"
    if joker_keys & {"j_trio", "j_zany", "j_wily"}:
        return "Three of a Kind"
    if joker_keys & {"j_duo", "j_jolly", "j_sly"}:
        return "Pair"

    # 3. Highest leveled-up practical hand (never chase Straight Flush unless already dealt)
    practical_hands = ("Flush", "Full House", "Straight", "Three of a Kind", "Two Pair", "Pair", "High Card")
    best_hand = "Flush"
    best_power = -1.0
    for h_name in practical_hands:
        info = hands_info.get(h_name, {})
        lvl = int(info.get("level", 1))
        if lvl >= 2:
            power = float(info.get("chips", 10)) * float(info.get("mult", 1)) * (1.0 + 0.15 * lvl)
            if power > best_power:
                best_power = power
                best_hand = h_name

    return best_hand