import numpy as np
import torch
import math
from game.game2048 import Game2048
from agents.heuristic import HeuristicAgent
import os

def process_board(board):
    """
    数据预处理：将棋盘数字取对数，缩放特征。
    例如：2 -> 1, 1024 -> 10, 0 -> 0
    这对于神经网络提取特征非常有帮助。
    """
    processed = np.zeros((4, 4), dtype=np.float32)
    for r in range(4):
        for c in range(4):
            if board[r][c] > 0:
                processed[r][c] = math.log2(board[r][c])
    return processed

def collect_training_data(num_games=500, save_path='data/supervised_data.pt'):
    print(f"开始收集 {num_games} 局游戏的数据作为监督学习样本...")
    
    agent = HeuristicAgent()
    # 填入你第3部分跑出来的最优参数
    agent.weights = {'empty_weight': 5530.00, 'matrix_weight': 3.53, 'smooth_weight': -60.34}
    
    states = []
    actions = []
    
    for i in range(num_games):
        game = Game2048()
        while not game.is_over:
            board_state = process_board(game.board)
            action = agent.get_action(game)
            
            # 执行动作
            valid_move, _ = game.move(action)
            
            # 只记录产生了有效移动的状态和动作
            if valid_move:
                states.append(board_state)
                actions.append(action)
                
        if (i + 1) % 50 == 0:
            print(f"已完成: {i + 1} / {num_games} 局")

    # 转换为 PyTorch 张量并保存
    states_tensor = torch.tensor(np.array(states)).unsqueeze(1) # 增加 channel 维度 (N, 1, 4, 4)
    actions_tensor = torch.tensor(np.array(actions), dtype=torch.long)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({'states': states_tensor, 'actions': actions_tensor}, save_path)
    print(f"\n数据收集完成！共采集到 {len(states_tensor)} 步有效决策。")
    print(f"数据已保存至: {save_path}")

if __name__ == "__main__":
    # 在 A100 上，500局大约只要十几秒，你可以根据需要调大（比如 2000局）来获取更多数据
    collect_training_data(num_games=2000)