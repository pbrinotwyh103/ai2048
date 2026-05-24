import sys
from game.game2048 import Game2048

def manual_play():
    game = Game2048()
    print("Welcome to 2048 Console Version!")
    print("Controls: W(Up), S(Down), A(Left), D(Right), Q(Quit)")
    game.display()
    
    # 建立输入映射: 0:UP, 1:DOWN, 2:LEFT, 3:RIGHT
    moves_map = {'W': 0, 'S': 1, 'A': 2, 'D': 3}
    
    while not game.is_over:
        action_input = input("Enter move (W/A/S/D) or 'Q' to quit: ").upper()
        if action_input == 'Q':
            print("Game Exited.")
            sys.exit()
            
        if action_input in moves_map:
            valid_move, gained_score = game.move(moves_map[action_input])
            if valid_move:
                print(f"Moved {action_input}, Gained Score: {gained_score}")
                game.display()
            else:
                print("Invalid move, no tiles can slide in that direction.")
        else:
            print("Please enter a valid key (W, A, S, D, or Q).")

if __name__ == "__main__":
    manual_play()