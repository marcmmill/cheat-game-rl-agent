import pickle

# OLD, UNSORTED, ALL DATA
def display_q_table_old(q_table, limit=120):
    print("\nQ-Table Snapshot:")
    print("(Action 1 = Call Cheat, 0 = Play Cards)\n")
    print("{:<70} {:<10} {:<10}".format("State", "Action", "Q-Value"))
    print("-" * 105)
    for i, ((state, action), q_value) in enumerate(q_table.items()):
        if i >= limit:  # Only display a limited number of rows for readability
            print(f"... ({len(q_table) - limit} more entries not shown)")
            break
        print(f"{state:<70} {action:<10} {q_value:<10.2f}")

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


def read_qtable(file_name="trained_agent.pkl"):
    try:
        with open(file_name, "rb") as f:
            q_table = pickle.load(f)
            print(f"Q-table loaded from '{file_name}'.")
            display_q_table(q_table)
            #print("\n OLD TABLE")
            #display_q_table_old(q_table)
    except FileNotFoundError:
        print(f"File '{file_name}' not found. Make sure the .pkl file exists.")
    except Exception as e:
        print(f"An error occurred while reading the Q-table: {e}")


if __name__ == "__main__":
    read_qtable()
