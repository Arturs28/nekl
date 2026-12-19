"""Blackjack strategy using Hi-Lo counting and basic-strategy deviations."""

BOT_NAME = "AnastasijaPlotnikova"

_MIN_BET = 10
_MAX_BET = 200
_DECKS = 4
_HI_LO = {
    2: 1, 3: 1, 4: 1, 5: 1, 6: 1,
    7: 0, 8: 0, 9: 0,
    10: -1, 11: -1,
}


def _card_value(card: str) -> int:
    rank = card[:-1].upper()
    if rank == "A":
        return 11
    if rank in ("T", "J", "Q", "K"):
        return 10
    return int(rank)


def _hand_state(hand: list[str]) -> tuple[int, bool]:
    low = 0
    has_ace = False
    for card in hand:
        value = _card_value(card)
        if value == 11:
            low += 1
            has_ace = True
        else:
            low += value
    return low, has_ace


def _total(low: int, has_ace: bool) -> int:
    return low + 10 if has_ace and low <= 11 else low


def _running_count(history: list[str]) -> int:
    return sum(_HI_LO.get(_card_value(card), 0) for card in history)


def _true_count(history: list[str], decks_remaining: float) -> float:
    return _running_count(history) / max(float(decks_remaining), 0.25)


def _should_split(pair: int, dealer: int) -> bool:
    if pair in (8, 11):
        return True
    if pair == 9:
        return dealer not in (7, 10, 11)
    if pair in (2, 3, 7):
        return dealer <= 7
    if pair == 6:
        return dealer <= 6
    if pair == 4:
        return dealer in (5, 6)
    return False


def place_bet(bankroll: int, history: list[str], decks_remaining: float) -> int:
    """Increase the bet when the remaining shoe is favorable."""
    global _DECKS

    remaining_decks = max(0.25, float(decks_remaining))
    estimated_decks = round((len(history) + remaining_decks * 52) / 52)
    _DECKS = max(1, int(estimated_decks))
    true_count = _true_count(history, remaining_decks)
    maximum = min(_MAX_BET, int(bankroll))
    if maximum < _MIN_BET:
        return _MIN_BET

    if true_count >= 3 or (bankroll <= 200 and true_count >= 1):
        bet = maximum
    elif true_count >= 2:
        bet = min(_MAX_BET, maximum)
    elif true_count >= 1:
        bet = min(80, maximum)
    elif true_count >= 0:
        bet = min(40, maximum)
    else:
        bet = _MIN_BET
    return max(_MIN_BET, min(maximum, bet))


def decide_action(
    hand: list[str],
    dealer_upcard: str,
    history: list[str],
    can_double: bool,
    can_split: bool,
) -> str:
    """Use basic strategy, with Hi-Lo index plays when the count calls for them."""
    if not hand:
        return "STAND"

    low, has_ace = _hand_state(hand)
    total = _total(low, has_ace)
    if total >= 21:
        return "STAND"

    dealer = _card_value(dealer_upcard)
    decks_left = max(0.25, (_DECKS * 52 - len(history)) / 52)
    true_count = _true_count(history, decks_left)

    if can_split and len(hand) == 2:
        first = _card_value(hand[0])
        second = _card_value(hand[1])
        if first == second and _should_split(first, dealer):
            return "SPLIT"

    # Hi-Lo index plays.
    if total == 16 and dealer == 10 and true_count >= 0:
        return "STAND"
    if total == 15 and dealer == 10 and true_count >= 4:
        return "STAND"
    if total == 12 and dealer == 2 and true_count >= 3:
        return "STAND"
    if total == 12 and dealer == 3 and true_count >= 2:
        return "STAND"
    if total == 10 and dealer == 10 and true_count >= 4 and can_double:
        return "DOUBLE"
    if total == 11 and dealer == 11 and true_count >= 1 and can_double:
        return "DOUBLE"
    if total == 9 and dealer == 2 and true_count >= 1 and can_double:
        return "DOUBLE"

    soft = has_ace and low <= 11
    if soft:
        if total >= 20:
            return "STAND"
        if total == 19:
            if can_double and dealer == 6:
                return "DOUBLE"
            return "STAND"
        if total == 18:
            if can_double and 3 <= dealer <= 6:
                return "DOUBLE"
            if dealer in (2, 7, 8):
                return "STAND"
            return "HIT"
        if can_double:
            if total == 17 and 3 <= dealer <= 6:
                return "DOUBLE"
            if total in (15, 16) and 4 <= dealer <= 6:
                return "DOUBLE"
            if total in (13, 14) and dealer in (5, 6):
                return "DOUBLE"
        return "HIT"

    if total >= 17:
        return "STAND"
    if 13 <= total <= 16:
        return "STAND" if dealer <= 6 else "HIT"
    if total == 12:
        return "STAND" if 4 <= dealer <= 6 else "HIT"
    if total == 11:
        return "DOUBLE" if can_double else "HIT"
    if total == 10:
        return "DOUBLE" if can_double and dealer <= 9 else "HIT"
    if total == 9:
        return "DOUBLE" if can_double and 3 <= dealer <= 6 else "HIT"
    return "HIT"
