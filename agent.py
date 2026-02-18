import numpy as np

class QLearningAgent:
    def __init__(self, state_size, action_size, learning_rate=0.1, discount_factor=0.8, exploration_rate=1.0):
        self.state_size = state_size # Represents the number of unique states
        self.action_size = action_size # The number of possible actions
        self.learning_rate = learning_rate # Determines how much the agent updates the Q-value for a state-action pair after receiving a reward.
        self.discount_factor = discount_factor # Balances immediate rewards versus long-term rewards.
        self.exploration_rate = exploration_rate # Controls how often the agent explores new actions rather than exploiting known strategies
        self.exploration_decay = 0.9995 # Gradually reduces exploration over time, shifting the agent toward exploitation as it learns. This number is good for a 10000 game training session.
        self.q_table = {} # A dictionary that stores the Q-values for each state-action pair

    def get_q_value(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def update_q_value(self, state, action, reward, next_state):
        best_next_action = max([self.get_q_value(next_state, a) for a in range(self.action_size)]) # Finds the maximum Q-value of all possible actions in the next state.
        old_value = self.get_q_value(state, action)
        new_value = old_value + self.learning_rate * ( # Combines the immediate reward and the discounted future rewards
            reward + self.discount_factor * best_next_action - old_value
        )
        self.q_table[(state, action)] = new_value

    def select_action(self, state):
        if np.random.rand() < self.exploration_rate: # Number from 0-1 to determine whether to explore or exploit (decaying exploration rate during training)
            return np.random.randint(0, self.action_size)  # Explore, random action with prob equal to exploration_rate
        else:
            q_values = [self.get_q_value(state, a) for a in range(self.action_size)]
            return np.argmax(q_values)  # Exploit, choose action with highest Q-value in current state

    def decay_exploration(self):
        self.exploration_rate *= self.exploration_decay # Ex. starts at 1.0, then after a few hundred games could become 0.9, and so on
