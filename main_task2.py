import time
from game.game2048 import Game2048
from agents.heuristic import HeuristicAgent

def run_heuristic_agent(delay=0.05):
    game = Game2048()
    agent = HeuristicAgent()
    
    print("=======================================")
    print("  Task 2: Heuristic Search Agent Play  ")
    print("=======================================")
    game.display()
    
    action_names = {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: 'RIGHT'}
    steps = 0
    
    while not game.is_over:
        # AI 根据当前的评价函数思考最佳动作
        action = agent.get_action(game)
        
        # 执行该动作
        valid_move, gained_score = game.move(action)
        
        if valid_move:
            steps += 1
            print(f"Step: {steps} | AI Choice: {action_names[action]} | Score: {game.score}")
            game.display()
            # 暂停一小会儿，方便观察 AI 是怎么把大数字往角落推的
            time.sleep(delay)
        else:
            break

    print("\n=== Game Over ===")
    print(f"Total Steps: {steps}")
    print(f"Final Score: {game.score}")
    
    # 统计并打印合成的最大方块
    max_tile = max([max(row) for row in game.board])
    print(f"Max Tile Achieved: {max_tile}")

if __name__ == "__main__":
    # 如果觉得 AI 下得太快或太慢，可以在这里调整 delay 的值
    run_heuristic_agent(delay=0.1)