import csv
import pickle
import random
from cheat_game_env import CheatGameEnvironment
from agent import QLearningAgent


def train_agent(episodes, max_moves=50, save_file="trained_agent.pkl"):
    env = CheatGameEnvironment()
    agent = QLearningAgent(state_size=3, action_size=2)

    try:
        with open(save_file, "rb") as f:
            agent.q_table = pickle.load(f)
            print(f"Loaded existing Q-table from '{save_file}'")
    except FileNotFoundError:
        print(f"No existing Q-table found. Starting fresh.")

    def serialize_state(state):
        """Serialize the state into a consistent string format for Q-table keys."""
        ai_hand_size = len(state["AI_hand"])
        opponent_hand_size = len(env.player_hands["Opponent"])  # Fixed to reflect actual opponent hand size

        # Ensure the hand sizes reflect the actual game rules
        if ai_hand_size + opponent_hand_size > 10 or ai_hand_size < 0 or opponent_hand_size < 0:
            return None  # Skip invalid states

        return str({
            "AI_hand": ai_hand_size,
            "Opponent_hand": opponent_hand_size,
            "Table": state["Table"]
            # ,"Chips": state["Chips"]
        })

    def update_q_table(state_key, action, reward, next_state_key):
        """Update the Q-table using the Q-learning formula."""
        if state_key is None or next_state_key is None:
            return  # Skip invalid states
        current_q = agent.q_table.get((state_key, action), 0.0)
        max_next_q = max(
            agent.q_table.get((next_state_key, a), 0.0) for a in range(agent.action_size)
        )
        new_q = current_q + agent.learning_rate * (
            reward + agent.discount_factor * max_next_q - current_q
        )
        agent.q_table[(state_key, action)] = new_q

    for episode in range(episodes):
        print(f"\n--- Episode {episode + 1}/{episodes} ---")
        env.reset_game()
        env.rotate_turn_order()
        state = env.get_state()
        print(f"Table: {state['Table']}")
        done = False
        total_reward = 0
        move_count = 0
        is_first_move = True

        round_summary = {"AI": [], "Opponent": []}
        round_winner = None

        def is_truthful(cards, table_card):
            for card in cards:
                if card != table_card and card != 'Joker':  # Jokers are wild
                    return False
            return True

        while not done and move_count < max_moves:
            print(f"\nState: {state}")

            state_key = serialize_state(state)  # Serialize current state for the Q-table
            if state_key is None:
                print("Skipping invalid state.")
                break

            def check_empty_hand(player):
                """Check if a player's hand is empty and force a Cheat call if so."""
                if not env.player_hands[player]:
                    print(f"\n{player} emptied their hand. {'AI' if player == 'Opponent' else 'Opponent'} is forced to call Cheat!")
                    forced_action = {"type": "call_cheat"}
                    next_state, reward, _, move_info = env.step(
                        "Opponent" if player == "AI" else "AI", forced_action
                    )
                    last_cards = move_info.get(
                        "last_cards_played", env.get_last_played_cards(player)
                    )
                    truthful = is_truthful(last_cards, state["Table"])
                    print(f"{player}'s last play was: {'Truthful' if truthful else 'A Lie'}")
                    winner = player if truthful else ("Opponent" if player == "AI" else "AI")
                    reward = 10 if truthful else -10
                    return {
                        "done": True,
                        "winner": winner,
                        "reward": reward,
                        "next_state": serialize_state(next_state)
                    }
                return None

            def check_after_play():
                """Check after every play if either hand is empty."""
                ai_check = check_empty_hand("AI")
                opponent_check = check_empty_hand("Opponent")
                return ai_check or opponent_check

            if env.turn_order == "AI":
                if not env.player_hands["AI"]:  # AI emptied its hand
                    result = check_empty_hand("AI")
                    if result:
                        done = result["done"]
                        round_winner = result["winner"]
                        total_reward += result["reward"]
                        state_key = result["next_state"]
                        break

                if is_first_move:
                    cards_to_play = random.sample(
                        state["AI_hand"], random.randint(1, min(3, len(state["AI_hand"])))
                    )
                    ai_action = {"type": "play", "cards": cards_to_play}
                    print(f"AI (First Move): Play {cards_to_play}")
                    next_state, reward, done, move_info = env.step("AI", ai_action)
                else:
                    action = agent.select_action(state_key)
                    if action == 0:  # Play cards
                        cards_to_play = random.sample(
                            state["AI_hand"], random.randint(1, min(3, len(state["AI_hand"])))
                        )
                        ai_action = {"type": "play", "cards": cards_to_play}
                        print(f"AI Action: Play {cards_to_play}")
                        next_state, reward, done, move_info = env.step("AI", ai_action)
                    elif action == 1:  # Call cheat
                        ai_action = {"type": "call_cheat"}
                        print("AI Action: Call Cheat!")
                        next_state, reward, done, move_info = env.step("AI", ai_action)

                        last_cards = env.get_last_played_cards("Opponent")
                        truthful = is_truthful(last_cards, state["Table"])
                        print(f"Opponent's last play was: {'Truthful' if truthful else 'A Lie'}")

                        if truthful:
                            round_winner = "Opponent"
                            reward = -10
                        else:
                            round_winner = "AI"
                            reward = 10
                        done = True

                    next_state_key = serialize_state(next_state)
                    update_q_table(state_key, action, reward, next_state_key)

                if move_info.get("cards_played"):
                    truthful = is_truthful(move_info["cards_played"], state["Table"])
                    round_summary["AI"].append((move_info["cards_played"], truthful))
                    print(
                        f"AI played: {move_info['cards_played']} (Truthful: {'Yes' if truthful else 'No'})"
                    )
                total_reward += reward

                # Check for empty hand after AI play
                result = check_after_play()
                if result:
                    done = result["done"]
                    round_winner = result["winner"]
                    total_reward += result["reward"]
                    state_key = result["next_state"]
                    break

            else:  # Opponent's turn
                if not env.player_hands["Opponent"]:  # Opponent emptied their hand
                    result = check_empty_hand("Opponent")
                    if result:
                        done = result["done"]
                        round_winner = result["winner"]
                        total_reward += result["reward"]
                        state_key = result["next_state"]
                        break

                if is_first_move:
                    cards_to_play = random.sample(
                        env.player_hands["Opponent"],
                        random.randint(1, min(3, len(env.player_hands["Opponent"]))),
                    )
                    opponent_action = {"type": "play", "cards": cards_to_play}
                    print(f"Opponent (First Move): Play {cards_to_play}")
                    next_state, reward, done, move_info = env.step("Opponent", opponent_action)
                else:
                    if random.random() < 0.3:  # Opponent has a 30% chance to call cheat
                        print("Opponent decides to call Cheat!")
                        opponent_action = {"type": "call_cheat"}
                        next_state, reward, done, move_info = env.step("Opponent", opponent_action)

                        last_cards = env.get_last_played_cards("AI")
                        truthful = is_truthful(last_cards, state["Table"])
                        print(f"AI's last play was: {'Truthful' if truthful else 'A Lie'}")

                        if truthful:
                            round_winner = "AI"
                            reward = 10
                        else:
                            round_winner = "Opponent"
                            reward = -10
                        done = True
                    else:
                        cards_to_play = random.sample(
                            env.player_hands["Opponent"],
                            random.randint(1, min(3, len(env.player_hands["Opponent"]))),
                        )
                        opponent_action = {"type": "play", "cards": cards_to_play}
                        print(f"Opponent Action: Play {cards_to_play}")
                        next_state, reward, done, move_info = env.step("Opponent", opponent_action)

                if move_info.get("cards_played"):
                    truthful = is_truthful(move_info["cards_played"], state["Table"])
                    round_summary["Opponent"].append((move_info["cards_played"], truthful))
                    print(
                        f"Opponent played: {move_info['cards_played']} (Truthful: {'Yes' if truthful else 'No'})"
                    )

                # Check for empty hand after Opponent play
                result = check_after_play()
                if result:
                    done = result["done"]
                    round_winner = result["winner"]
                    total_reward += result["reward"]
                    state_key = result["next_state"]
                    break

            env.turn_order = "Opponent" if env.turn_order == "AI" else "AI"
            is_first_move = False
            move_count += 1

        if move_count >= max_moves:
            print("Game ended due to maximum move limit.")
            round_winner = "Draw"

        print(f"\nRound Summary:")
        print(f"  AI moves: {round_summary['AI']}")
        print(f"  Opponent moves: {round_summary['Opponent']}")
        print(f"  Winner: {round_winner}")
        print(f"  Total Reward: {total_reward}")
        print(f"AI Exploration Rate: {agent.exploration_rate:.2f}")
        print("------------------------------------------------")

        agent.decay_exploration() # Decays exploration, CAN BE COMMENTED OUT

    with open(save_file, "wb") as f:
        pickle.dump(agent.q_table, f)
    print(f"\nTraining complete. Q-table saved to '{save_file}'.")

    # Display a snapshot of the Q-table in the console
    display_q_table(agent.q_table)


# OLD, UNSORTED, ALL DATA
# def display_q_table(q_table, limit=120):
#     print("\nQ-Table Snapshot:")
#     print("(Action 1 = Call Cheat, 0 = Play Cards)\n")
#     print("{:<70} {:<10} {:<10}".format("State", "Action", "Q-Value"))
#     print("-" * 105)
#     for i, ((state, action), q_value) in enumerate(q_table.items()):
#         if i >= limit:  # Only display a limited number of rows for readability
#             print(f"... ({len(q_table) - limit} more entries not shown)")
#             break
#         print(f"{state:<70} {action:<10} {q_value:<10.2f}")

def display_q_table(q_table, limit=120):
    from collections import defaultdict

    # Group Q-values by state
    grouped_q_table = defaultdict(dict)
    for (state, action), q_value in q_table.items():
        grouped_q_table[state][action] = q_value

    # Sort states for consistent display
    sorted_states = sorted(grouped_q_table.keys())

    print("\nQ-Table Snapshot:")
    print("(Action 1 = Call Cheat, 0 = Play Cards)\n")
    print("{:<70} {:<10} {:<10} {:<10}".format("State", "Action 0", "Action 1", "Best Action"))
    print("-" * 105)

    displayed = 0
    for state in sorted_states:
        if displayed >= limit:  # Limit the display for readability
            print(f"... ({len(q_table) - limit} more entries not shown)")
            break

        # Get Q-values for actions 0 and 1, defaulting to 0.0 if not present
        action_0_q = grouped_q_table[state].get(0, 0.0)
        action_1_q = grouped_q_table[state].get(1, 0.0)

        # Determine the best action
        best_action = 0 if action_0_q >= action_1_q else 1

        print(f"{state:<70} {action_0_q:<10.2f} {action_1_q:<10.2f} {best_action:<10}")
        displayed += 1


if __name__ == "__main__":
    train_agent(episodes=10000, max_moves=50)

# WORKING 100%