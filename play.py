import pickle
import random
from cheat_game_env import CheatGameEnvironment
from agent import QLearningAgent


def load_trained_agent(agent, load_file="trained_agent.pkl"):
    """Load the Q-table from the file, merging with the current Q-table."""
    try:
        with open(load_file, "rb") as f:
            saved_q_table = pickle.load(f)
            agent.q_table.update(saved_q_table)  # Merge existing Q-table
        print(f"Loaded and merged trained agent from '{load_file}'.")
    except FileNotFoundError:
        print("No trained agent found. Starting with a new agent.")


def save_trained_agent(agent, save_file="trained_agent.pkl"):
    """Save the updated Q-table back to the file."""
    try:
        with open(save_file, "rb") as f:
            existing_q_table = pickle.load(f)
            existing_q_table.update(agent.q_table)  # Merge updated Q-table
    except FileNotFoundError:
        existing_q_table = agent.q_table  # No file exists, use current table

    with open(save_file, "wb") as f:
        pickle.dump(existing_q_table, f)
    print(f"Trained agent saved to '{save_file}'.")


def display_hand_with_indices(hand):
    """Display the player's hand with indices for selection."""
    return ", ".join([f"{card}[{i + 1}]" for i, card in enumerate(hand)])


def is_truthful(cards, table_card):
    """Check if the played cards are truthful based on the table card."""
    return all(card == table_card or card == "Joker" for card in cards)


def display_q_table(q_table, limit=120):
    """Display the sorted Q-table."""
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


def get_valid_input(prompt, valid_choices):
    """Get a valid input from the user."""
    while True:
        user_input = input(prompt).strip()
        if user_input in valid_choices:
            return user_input
        print(f"Invalid choice. Please choose one of {valid_choices}.")


def play_game(agent, train_mode):
    """Main function to play the game."""
    env = CheatGameEnvironment()
    print("\n")
    print("-" * 105)
    print("Welcome to Cheaters Bar!")
    print("-" * 105)

    def serialize_state(state):
        """Serialize the state into a consistent format for the Q-table."""
        return str({
            "AI_hand": len(state["AI_hand"]),
            "Opponent_hand": len(env.player_hands["Opponent"]),
            "Table": state["Table"]
        })

    def update_q_table(state_key, action, reward, next_state_key):
        """Update the Q-table using the Q-learning formula."""
        if train_mode:  # Only update Q-table in training mode
            current_q = agent.q_table.get((state_key, action), 0.0)
            max_next_q = max(
                agent.q_table.get((next_state_key, a), 0.0) for a in range(agent.action_size)
            )
            new_q = current_q + agent.learning_rate * (
                reward + agent.discount_factor * max_next_q - current_q
            )
            agent.q_table[(state_key, action)] = new_q

    while True:  # Keep looping until the player chooses to quit
        state = env.reset_game()
        done = False
        is_first_move = True
        winner = None  # Track the winner for each round

        # Randomly decide who starts
        env.turn_order = random.choice(["AI", "Opponent"])
        print("\n")
        print("-" * 105)
        print(f"New round started! The starting table card is: {env.current_table}")
        print("-" * 105)

        print(f"First turn chosen randomly: {env.turn_order}")

        round_summary = {"AI": [], "Player": []}

        while not done:
            print(f"\nAI's hand: {len(env.player_hands['AI'])} cards left")
            print(f"Your hand: {display_hand_with_indices(env.player_hands['Opponent'])}")

            # Serialize state AFTER every player's or AI's action to ensure correctness
            state_key = serialize_state(env.get_state())

            # Check if the game should transition to a forced Cheat call
            if len(env.player_hands["AI"]) == 0:
                print("\nAI emptied its hand. You are forced to call Cheat!")
                move_info = {"truthful": is_truthful(env.get_last_played_cards("AI"), env.current_table)}
                if move_info["truthful"]:
                    print("\nCheat call failed: AI was truthful.")
                    winner = "AI"
                else:
                    print("\nCheat call succeeded: AI was lying!")
                    winner = "Player"
                done = True
                break
            elif len(env.player_hands["Opponent"]) == 0:
                print("\nYou emptied your hand. AI is forced to call Cheat!")
                move_info = {"truthful": is_truthful(env.get_last_played_cards("Opponent"), env.current_table)}
                if move_info["truthful"]:
                    print("\nCheat call failed: You were truthful.")
                    winner = "Player"
                else:
                    print("\nCheat call succeeded: You were lying!")
                    winner = "AI"
                done = True
                break

            if env.turn_order == "Opponent":  # Player's turn
                print(f"\nThe current table card is: {env.current_table}")
                print("Your turn. Choose an action:")
                print("1. Play cards")
                if not is_first_move:
                    print("2. Call Cheat!")
                print("3. Quit game")
                action = get_valid_input("Enter your choice: ", ["1", "2", "3"] if not is_first_move else ["1", "3"])

                if action == "1":
                    print(f"Your cards: {display_hand_with_indices(env.player_hands['Opponent'])}")
                    while True:
                        indices = input("Enter the positions of the cards you want to play (e.g., 1,2,3): ").strip()
                        try:
                            indices = list(map(int, indices.split(",")))
                            if len(indices) > 3:
                                print("You can only play up to 3 cards. Please try again.")
                                continue
                            if all(1 <= i <= len(env.player_hands["Opponent"]) for i in indices):
                                cards_to_play = [env.player_hands["Opponent"][i - 1] for i in indices]
                                break
                            else:
                                print("Invalid indices. Please try again.")
                        except ValueError:
                            print("Invalid input. Please enter numbers separated by commas.")

                    next_state, reward, done, move_info = env.step("Opponent", {"type": "play", "cards": cards_to_play})
                    truthful = is_truthful(cards_to_play, env.current_table)
                    round_summary["Player"].append((cards_to_play, truthful))
                    print(
                        f"\nYou played: {cards_to_play} "
                        f"(Truthful: {'Yes' if truthful else 'No'})"
                    )

                    state_key = serialize_state(env.get_state())  # Update state_key after the action
                    next_state_key = serialize_state(next_state)
                    update_q_table(state_key, 0, reward, next_state_key)

                elif action == "2" and not is_first_move:
                    print("\nYou called Cheat!")
                    next_state, reward, done, move_info = env.step("Opponent", {"type": "call_cheat"})
                    if move_info["truthful"]:
                        print(f"\nCheat call failed: AI was truthful.")
                        round_summary["AI"].append(("Cheat call failed", True))
                        winner = "AI"
                        done = True
                    else:
                        print(f"\nCheat call succeeded: AI was lying!")
                        round_summary["Player"].append(("Cheat call succeeded", False))
                        winner = "Player"
                        done = True

                    # Update Q-table after player's Cheat call
                    next_state_key = serialize_state(next_state)
                    update_q_table(state_key, 1, reward, next_state_key)

                elif action == "3":
                    print("\nExiting the game...")
                    if train_mode:
                        display_q_table(agent.q_table)  # Display Q-table before quitting
                        save_trained_agent(agent)
                        print("Game ended. Your progress has been saved.")
                    else:
                        print("Game ended. Q-table was not updated or saved.")
                    return

                env.turn_order = "AI"  # Switch turn after the player's action

            else:  # AI's turn
                print("\nAI's turn...")
                state_key = serialize_state(env.get_state())  # Correct state for AI's turn
                possible_actions = [agent.q_table.get((state_key, action), 0.0) for action in range(agent.action_size)]
                print(f"AI sees the state: {state_key}")
                print(f"AI evaluates actions: {possible_actions}")

                ai_action = agent.select_action(state_key)
                print(f"AI selected action {ai_action}")

                if ai_action == 0:  # Play cards
                    truthful_cards = [card for card in env.player_hands["AI"] if card == env.current_table or card == 'Joker']
                    untruthful_cards = [card for card in env.player_hands["AI"] if card != env.current_table and card != 'Joker']

                    # Print statements used to debug to ensure random strat is being deployed (This ensures the AI is playing properly)
                    if random.random() < 0.5:  # 50% chance for truthful strategy
                        if truthful_cards:
                            cards_to_play = truthful_cards[:min(3, len(truthful_cards))]
                            #print("AI chose a truthful strategy.")
                        else:
                            cards_to_play = untruthful_cards[:min(3, len(untruthful_cards))]
                            #print("AI wanted to play truthfully but had no valid cards; resorting to lying.")
                    else:  # Lying strategy
                        if untruthful_cards:
                            cards_to_play = untruthful_cards[:min(3, len(untruthful_cards))]
                            #print("AI chose a lying strategy.")
                        else:
                            cards_to_play = truthful_cards[:min(3, len(truthful_cards))]
                            #print("AI wanted to lie but had no valid cards; resorting to truthful play.")

                    next_state, reward, done, move_info = env.step("AI", {"type": "play", "cards": cards_to_play})
                    truthful = is_truthful(cards_to_play, env.current_table)
                    round_summary["AI"].append((cards_to_play, truthful))
                    print(f"\nAI played {len(cards_to_play)} card(s).")

                elif ai_action == 1:  # Call Cheat
                    print("\nAI called Cheat!")
                    next_state, reward, done, move_info = env.step("AI", {"type": "call_cheat"})
                    if move_info["truthful"]:
                        print(f"\nCheat call failed: You were truthful.")
                        round_summary["Player"].append(("Cheat call failed", True))
                        winner = "Player"
                        done = True
                    else:
                        print(f"\nCheat call succeeded: You were lying!")
                        round_summary["AI"].append(("Cheat call succeeded", False))
                        winner = "AI"
                        done = True

                state_key = serialize_state(env.get_state())  # Update state key for next state
                next_state_key = serialize_state(next_state)
                update_q_table(state_key, ai_action, reward, next_state_key)

                env.turn_order = "Opponent"  # Switch turn to player

            is_first_move = False

        print("\nRound Summary:")
        print(f"  Your moves: {round_summary['Player']}")
        print(f"  AI's moves: {round_summary['AI']}")
        print(f"  Winner: {winner}")

        if train_mode:
            save_trained_agent(agent)
            print("\nStarting a new round...\n")


if __name__ == "__main__":
    print("Welcome! Choose an option:")
    print("1. Play against the AI (No Training, Exploration Disabled)")
    print("2. Play and Train the AI (Exploration Disabled, Training Enabled)")
    print("3. Train the AI (Exploration Enabled)")
    print("4. Quit")
    choice = get_valid_input("Enter your choice: ", ["1", "2", "3", "4"])
    if choice == "1":
        agent = QLearningAgent(state_size=3, action_size=2)
        agent.exploration_rate = 0.0  # Disable exploration
        load_trained_agent(agent)
        play_game(agent, train_mode=False)
    elif choice == "2":
        agent = QLearningAgent(state_size=3, action_size=2)
        agent.exploration_rate = 0.0  # Disable exploration
        load_trained_agent(agent)
        play_game(agent, train_mode=True)  # Training enabled
    elif choice == "3":
        agent = QLearningAgent(state_size=3, action_size=2)
        agent.exploration_rate = 1.0  # Enable exploration
        load_trained_agent(agent)
        play_game(agent, train_mode=True)
    elif choice == "4":
        print("Goodbye!")
