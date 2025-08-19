import numpy as np
import random

class TicTacToeRL:
    def __init__(self, epsilon=0.2, learning_rate=0.1, discount_factor=0.9, episodes=10000):
        self.epsilon = epsilon  # Probability of exploring (random moves)
        self.learning_rate = learning_rate  # Rate of learning
        self.discount_factor = discount_factor  # How much to value future rewards
        self.episodes = episodes  # Number of training episodes
        self.q_table = {}  # Q-table to store state-action values
        self.training_rewards = []

    def reset_game(self):
        self.board = np.full((3, 3), ' ')
        self.current_player = 'X'
        self.done = False

    def get_state(self):
        return str(self.board)

    def get_available_actions(self):
        return list(zip(*np.where(self.board == ' ')))

    def check_winner(self, player):
        for i in range(3):
            if all(self.board[i, j] == player for j in range(3)) or \
               all(self.board[j, i] == player for j in range(3)):
                return True
        if self.board[0, 0] == self.board[1, 1] == self.board[2, 2] == player or \
           self.board[0, 2] == self.board[1, 1] == self.board[2, 0] == player:
            return True
        return False

    def play_game(self):
        self.reset_game()
        state = self.get_state()

        while not self.done:
            if random.uniform(0, 1) < self.epsilon:
                action = random.choice(self.get_available_actions())
            else:
                if state not in self.q_table:
                    self.q_table[state] = np.zeros((3, 3))
                q_values = self.q_table[state]
                max_q = np.max(q_values)
                actions = np.argwhere(q_values == max_q)
                action = tuple(actions[random.randint(0, len(actions) - 1)])

            row, col = action
            if self.board[row, col] == ' ':
                self.board[row, col] = self.current_player

                if self.check_winner(self.current_player):
                    reward = 1 if self.current_player == 'O' else -1
                    self.done = True
                elif not self.get_available_actions():
                    reward = 0 
                    self.done = True
                else:
                    reward = 0 
                
                next_state = self.get_state()
                if next_state not in self.q_table:
                    self.q_table[next_state] = np.zeros((3, 3))
                
                future_rewards = np.max(self.q_table[next_state]) if not self.done else 0
                current_q = self.q_table[state][row, col]
                self.q_table[state][row, col] = current_q + self.learning_rate * (reward + self.discount_factor * future_rewards - current_q)
                self.current_player = 'O' if self.current_player == 'X' else 'X'
                state = next_state

        return reward

    def train(self):
        for episode in range(self.episodes):
            self.play_game()
            if episode % 1000 == 0:
                print(f"Training Episode {episode}/{self.episodes}")
        print("Training completed!")

    def get_q_table(self):
        return self.q_table

    def get_best_action(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros((3, 3))

        q_values = self.q_table[state]
        max_q = np.max(q_values)
        actions = np.argwhere(q_values == max_q)
        return tuple(actions[random.randint(0, len(actions) - 1)])