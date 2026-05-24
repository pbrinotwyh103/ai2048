import torch
import torch.nn as nn
import numpy as np
import math
import copy

class SupervisedNet(nn.Module):
    def __init__(self):
        super(SupervisedNet, self).__init__()
        
        # 输入维度: (Batch, 1, 4, 4)
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 128, kernel_size=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=2, padding=1),
            nn.ReLU(),
        )
        
        # 经过两次 kernel=2, padding=1 的卷积，4x4 大致会变成 5x5
        # 我们直接将其展平，送入全连接层
        self.fc_block = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),
            nn.Linear(256, 4) # 输出 4 个动作的 logits: 上、下、左、右
        )

    def forward(self, x):
        x = self.conv_block(x)
        x = self.fc_block(x)
        return x

class SupervisedAgent:
    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SupervisedNet().to(self.device)
        self.model.eval() # 推理模式
        
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))

    def preprocess(self, board):
        processed = np.zeros((4, 4), dtype=np.float32)
        for r in range(4):
            for c in range(4):
                if board[r][c] > 0:
                    processed[r][c] = math.log2(board[r][c])
        # 转换为 (1, 1, 4, 4) 的 tensor 送入网络
        tensor = torch.tensor(processed).unsqueeze(0).unsqueeze(0).to(self.device)
        return tensor

    def get_action(self, game_env):
        state_tensor = self.preprocess(game_env.board)
        with torch.no_grad():
            logits = self.model(state_tensor)
            
        # 将输出的 4 个分数从大到小排序
        sorted_actions = torch.argsort(logits[0], descending=True).cpu().numpy()
        
        # 依次尝试动作，确保返回的是一个合法的移动（能让棋盘发生变化的）
        # 否则网络可能会陷入卡墙撞墙的死循环
        for action in sorted_actions:
            sim_game = copy.deepcopy(game_env)
            if sim_game.move(action)[0]:
                return int(action)
                
        # 兜底
        return int(sorted_actions[0])