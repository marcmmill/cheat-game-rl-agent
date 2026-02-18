import random


class CheatGameEnvironment:
    def __init__(self):
        self.deck = []
        self.player_hands = {"AI": [], "Opponent": []}
        # self.chip_counts = {"AI": 0, "Opponent": 0}  # Commented out for future use
        self.turn_order = "AI"  # Alternates each round
        self.current_table = None  # Tracks the current table (King, Queen, or Ace)
        self.last_play = None  # Tracks the last play made (for Cheat! calls)
        self.reset_game()

    def initialize_deck(self):
        # Create a deck with 6 of each face card (Ace, Queen, King) and 2 Jokers
        return ["Ace"] * 6 + ["Queen"] * 6 + ["King"] * 6 + ["Joker"] * 2

    def reset_game(self):
        # Shuffle and deal 5 cards to each player
        self.deck = self.initialize_deck()
        random.shuffle(self.deck)
        self.player_hands["AI"] = self.deck[:5]
        self.player_hands["Opponent"] = self.deck[5:10]
        self.deck = self.deck[10:]  # Remaining deck
        # self.chip_counts = {"AI": 0, "Opponent": 0}  # Commented out for future use
        self.current_table = random.choice(["King", "Queen", "Ace"])  # Randomize table each round
        self.last_play = None

    def rotate_turn_order(self):
        self.turn_order = "Opponent" if self.turn_order == "AI" else "AI"

    def get_state(self):
        # Return the current state of the game
        return {
            "AI_hand": self.player_hands["AI"],
            "Opponent_hand": len(self.player_hands["Opponent"]),  # AI doesn't see actual opponent cards
            "Opponent_cards": self.player_hands["Opponent"],  # Added for debugging
            # "Chips": self.chip_counts,  # Commented out for future use
            "Table": self.current_table,
        }

    def step(self, player, action):
        """
        Process a player's action:
        - Play cards (truthful or bluff).
        - Call cheat on the opponent.
        """
        opponent = "Opponent" if player == "AI" else "AI"

        if action["type"] == "play":
            cards_to_play = action["cards"]
            truthful = all(card == self.current_table or card == "Joker" for card in cards_to_play)

            if all(card in self.player_hands[player] for card in cards_to_play):
                for card in cards_to_play:
                    self.player_hands[player].remove(card)

                self.last_play = {"player": player, "cards": cards_to_play, "truthful": truthful}

                if len(self.player_hands[player]) == 0:
                    return self.get_state(), 0, False, {
                        "player": player,
                        "cards_played": cards_to_play,
                        "truthful": truthful,
                        "action": "Hand emptied"
                    }

                reward = 1 if truthful else -1
                return (
                    self.get_state(),
                    reward,
                    False,
                    {"player": player, "cards_played": cards_to_play, "truthful": truthful},
                )

        elif action["type"] == "call_cheat":
            if not self.last_play:
                return self.get_state(), -1, False, {"player": player, "action": "Invalid Cheat call"}

            if self.last_play["truthful"]:
                # self.chip_counts[player] -= 1  # Commented out for future use
                # self.chip_counts[opponent] += 1  # Commented out for future use
                return (
                    self.get_state(),
                    -10,
                    True,
                    {"player": player, "action": "Cheat call failed", "truthful": True},
                )
            else:
                # self.chip_counts[player] += 1  # Commented out for future use
                # self.chip_counts[opponent] -= 1  # Commented out for future use
                return (
                    self.get_state(),
                    10,
                    True,
                    {"player": player, "action": "Cheat call succeeded", "truthful": False},
                )

    def get_last_played_cards(self, player):
        """Returns the last cards played by the specified player."""
        if self.last_play and self.last_play["player"] == player:
            return self.last_play["cards"]
        return []
