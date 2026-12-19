import random
import time


BOT_NAME = "MartaBlackjack"

_RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
_deck_count = 4


def place_bet(bankroll, history, decks_remaining):
    global _deck_count
    try:
        inferred = int(round((len(history) + float(decks_remaining) * 52.0) / 52.0))
        if inferred >= 1:
            _deck_count = inferred
    except Exception:
        pass

    if bankroll >= 10:
        return 10
    return 10


def _card_value(card):
    rank = str(card)[: -1] if len(str(card)) >= 2 else str(card)
    if rank in ("T", "J", "Q", "K"):
        return 10
    if rank == "A":
        return 11
    try:
        return int(rank)
    except Exception:
        return 10




def _hand_value(hand):
    total = 0
    aces = 0
    for card in hand:
        value = _card_value(card)
        total += value
        if str(card).startswith("A"):
            aces += 1
    while total > 21 and aces:
        total -= 10
        aces -= 1
    soft = aces > 0 and total <= 21
    return total, soft


def _remaining_ranks(history):
    seen = {rank: 0 for rank in _RANKS}
    for card in history:
        if isinstance(card, str) and len(card) >= 2:
            rank = card[:-1]
            if rank in seen:
                seen[rank] += 1

    ranks = []
    for rank in _RANKS:
        count = 4 * _deck_count - seen[rank]
        if count < 0:
            count = 0
        ranks.extend([rank] * count)
    if not ranks:
        ranks = [rank for rank in _RANKS for _ in range(4)]
    return ranks


def _draw(pool):
    if not pool:
        return None
    return pool.pop()


def _dealer_outcome(upcard, pool, bj_is_natural=True):
    dealer = [upcard]
    hole = _draw(pool)
    if hole is not None:
        dealer.append(hole)

    total, _ = _hand_value(dealer)
    if len(dealer) == 2 and total == 21:
        return "natural", dealer

    while True:
        total, _ = _hand_value(dealer)
        if total >= 17:
            return "bust" if total > 21 else "value", dealer
        card = _draw(pool)
        if card is None:
            return "value", dealer
        dealer.append(card)


def _player_hit_play(hand, pool):
    hand = list(hand)
    while True:
        total, _ = _hand_value(hand)
        if total >= 21:
            return total
        total, _ = _hand_value(hand)
        if total >= 17:
            return total
        card = _draw(pool)
        if card is None:
            return total
        hand.append(card)


def _settle(player_total, player_natural, dealer_result, dealer):
    dealer_total, _ = _hand_value(dealer)
    dealer_natural = len(dealer) == 2 and dealer_total == 21

    if player_total > 21:
        return -1.0
    if dealer_natural:
        if player_natural:
            return 0.0
        return -1.0
    if dealer_total > 21:
        return 1.0
    if player_natural:
        return 1.5
    if player_total > dealer_total:
        return 1.0
    if player_total == dealer_total:
        return 0.0
    return -1.0


def _simulate_action(action, hand, dealer_upcard, remaining):
    pool = remaining[:]
    random.shuffle(pool)
    player = list(hand)

    if action == "STAND":
        player_total, _ = _hand_value(player)
        player_natural = len(player) == 2 and player_total == 21
        dealer_result, dealer = _dealer_outcome(dealer_upcard, pool)
        return _settle(player_total, player_natural, dealer_result, dealer)

    if action == "HIT":
        card = _draw(pool)
        if card is not None:
            player.append(card)
        player_total = _player_hit_play(player, pool)
        dealer_result, dealer = _dealer_outcome(dealer_upcard, pool)
        return _settle(player_total, False, dealer_result, dealer)

    if action == "DOUBLE":
        card = _draw(pool)
        if card is not None:
            player.append(card)
        player_total, _ = _hand_value(player)
        player_natural = False
        dealer_result, dealer = _dealer_outcome(dealer_upcard, pool)
        return 2.0 * _settle(player_total, player_natural, dealer_result, dealer)

    if action == "SPLIT":
        if len(player) != 2:
            return -1.0
        first_card = player[0]
        second_card = player[1]
        first = [first_card]
        second = [second_card]
        card1 = _draw(pool)
        card2 = _draw(pool)
        if card1 is not None:
            first.append(card1)
        if card2 is not None:
            second.append(card2)

        dealer_result, dealer = _dealer_outcome(dealer_upcard, pool)
        total = 0.0
        for split_hand in (first, second):
            split_total, _ = _hand_value(split_hand)
            total += _settle(split_total, False, dealer_result, dealer)
        return total

    return -1.0


def _fallback_action(hand, dealer_upcard, can_double, can_split):
    total, soft = _hand_value(hand)
    dealer = _card_value(dealer_upcard)
    if total >= 21:
        return "STAND"

    if can_split and len(hand) == 2:
        pair = _card_value(hand[0])
        if pair in (11, 8):
            return "SPLIT"
        if pair in (2, 3, 7) and 2 <= dealer <= 7:
            return "SPLIT"
        if pair == 6 and 2 <= dealer <= 6:
            return "SPLIT"
        if pair == 9 and (2 <= dealer <= 6 or dealer in (8, 9)):
            return "SPLIT"

    if soft:
        if total >= 19:
            return "STAND"
        if total == 18:
            if can_double and 3 <= dealer <= 6:
                return "DOUBLE"
            return "STAND" if dealer in (2, 7, 8) else "HIT"
        if can_double and 3 <= dealer <= 6:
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


def decide_action(hand, dealer_upcard, history, can_double, can_split):
    start = time.perf_counter()
    deadline = start + 0.42
    fallback = _fallback_action(hand, dealer_upcard, can_double, can_split)

    try:
        if not hand or not dealer_upcard:
            return fallback
        if _hand_value(hand)[0] >= 21:
            return "STAND"

        actions = ["STAND", "HIT"]
        if can_double and len(hand) == 2:
            actions.append("DOUBLE")
        if can_split and len(hand) == 2:
            actions.append("SPLIT")

        remaining = _remaining_ranks(history)
        totals = {action: 0.0 for action in actions}
        counts = {action: 0 for action in actions}
        next_action = 0

        while time.perf_counter() < deadline:
            action = actions[next_action % len(actions)]
            next_action += 1
            totals[action] += _simulate_action(action, hand, dealer_upcard[:-1], remaining)
            counts[action] += 1
            if next_action >= 4 * len(actions):
                if next_action >= 12:
                    means_ready = all(counts[a] >= 12 for a in actions)
                else:
                    means_ready = False
                if means_ready and time.perf_counter() >= deadline - 0.025:
                    break

        averages = {
            action: totals[action] / counts[action]
            for action in actions
            if counts[action] > 0
        }
        if not averages:
            return fallback
        best = max(averages, key=lambda action: (averages[action], action == fallback))
        return best if best in actions else fallback
    except Exception:
        return fallback
