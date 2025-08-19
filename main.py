import tkinter as tk
import tkinter.messagebox as popup
import numpy as np

from training import TicTacToeRL

class TicTacToeGUI:
    def __init__(self, agent):
        self.agent = agent
        self.window = tk.Tk()
        self.window.title("Tic-Tac-Toe with RL Agent")
        
        # pasang button
        self.buttons = [[None for _ in range(3)] for _ in range(3)]
        self.reset_game()
        for i in range(3):
            for j in range(3):
                button = tk.Button(self.window, text="", font=('Arial', 20), width=5, height=2,
                                   command=lambda i=i, j=j: self.player_move(i, j))
                button.grid(row=i, column=j)
                self.buttons[i][j] = button 
        self.update_gui()

    def reset_game(self):
        self.board = np.full((3, 3), ' ')
        self.current_player = 'X'
        self.done = False

    def update_gui(self):
        for i in range(3):
            for j in range(3):
                self.buttons[i][j]["text"] = self.board[i, j]

    def player_move(self, row, col):
        if not self.done and self.board[row, col] == ' ':
            self.board[row, col] = 'X'
            self.update_gui()
            if self.check_winner('X'):
                self.show_winner("Player wins!")
            elif not self.is_moves_left():
                self.show_winner("It's a draw!")
            else:
                self.agent_move()

    def agent_move(self):
        state = self.get_state()
        action = self.agent.get_best_action(state)
        row, col = action
        if self.board[row, col] == ' ':
            self.board[row, col] = 'O'
            self.update_gui()
            if self.check_winner('O'):
                self.show_winner("Agent wins!")
            elif not self.is_moves_left():
                self.show_winner("It's a draw!")
        else:
              print(f"Invalid move by agent at ({row}, {col}), trying again...")
              self.agent_move() 
        

    def get_state(self):
        return str(self.board)

    def check_winner(self, player):
        for i in range(3):
            if all(self.board[i, j] == player for j in range(3)) or \
               all(self.board[j, i] == player for j in range(3)):
                return True
        if self.board[0, 0] == self.board[1, 1] == self.board[2, 2] == player or \
           self.board[0, 2] == self.board[1, 1] == self.board[2, 0] == player:
            return True
        return False

    def is_moves_left(self):
        return ' ' in self.board

    def show_winner(self, message):
        self.done = True
        for row in self.buttons:
            for button in row:
                button.config(state="disabled")
        print(message)
        popup.showinfo(title=message, message=message)
        self.reset_game()
        for row in self.buttons:
            for button in row:
                button.config(state="active")
        self.update_gui() 

    def start_game(self):
        self.window.mainloop()

if __name__ == "__main__":
    agent = TicTacToeRL(episodes=10000)
    agent.train()
    game = TicTacToeGUI(agent)
    game.start_game()