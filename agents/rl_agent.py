import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import random
import copy
from collections import deque
from agents.supervised import SupervisedNet

class ReplayBuffer:
    """经验回放池：打破数据之间的相关性，让网络学习更稳定"""
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self, load_model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 策略网络 (当前正在训练的脑子) 和 目标网络 (用来计算稳定 Q 值的脑子)
        self.policy_net = SupervisedNet().to(self.device)
        self.target_net = SupervisedNet().to(self.device)
        
        # 加载第四阶段的监督学习模型进行“热启动”
        if load_model_path:
            self.policy_net.load_state_dict(torch.load(load_model_path, map_location=self.device))
            print(f"成功加载监督学习预训练模型: {load_model_path}")
            
        # 【新增】：冻结卷积层，防止灾难性遗忘。让它只专心训练全连接层。
        for param in self.policy_net.conv_block.parameters():
            param.requires_grad = False
            
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # 【修改】：将学习率从 1e-4 降低到 1e-5，用极其温柔的力度去微调网络
        self.optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.policy_net.parameters()), lr=1e-5)
        self.memory = ReplayBuffer(capacity=50000)
        
        # DQN 超参数
        self.batch_size = 128
        self.gamma = 0.99       # 折扣因子：有多看重未来的收益
        self.epsilon = 0.1      # 探索率：因为已经有监督学习打底，我们不需要完全随机探索，初始设为 10% 即可
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995

    def preprocess(self, board):
        """与监督学习一致的处理逻辑，注意这里返回的是 NumPy 数组，方便存入回放池"""
        processed = np.zeros((1, 4, 4), dtype=np.float32) # (Channel, Height, Width)
        for r in range(4):
            for c in range(4):
                if board[r][c] > 0:
                    processed[0][r][c] = math.log2(board[r][c])
        return processed

    def get_action(self, state, env, is_training=True):
        """选择动作：ε-贪婪策略"""
        if is_training and random.random() < self.epsilon:
            return random.randint(0, 3) # 随机探索
            
        with torch.no_grad():
            state_tensor = torch.tensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)[0]
            
            # 在测试（非训练）模式下，如果得分最高的动作是非法的，尝试次优动作
            if not is_training:
                sorted_actions = torch.argsort(q_values, descending=True).cpu().numpy()
                for action in sorted_actions:
                    sim_env = copy.deepcopy(env)
                    if sim_env.move(action)[0]:
                        return int(action)
                return int(sorted_actions[0])
                
            return torch.argmax(q_values).item()

    def update(self):
        """从经验回放池中抽样并执行一次梯度下降更新"""
        if len(self.memory) < self.batch_size:
            return 0 # 数据量不够时不更新

        state, action, reward, next_state, done = self.memory.sample(self.batch_size)
        
        state = torch.tensor(state).to(self.device)
        action = torch.tensor(action, dtype=torch.long).unsqueeze(1).to(self.device)
        reward = torch.tensor(reward, dtype=torch.float32).unsqueeze(1).to(self.device)
        next_state = torch.tensor(next_state).to(self.device)
        done = torch.tensor(done, dtype=torch.float32).unsqueeze(1).to(self.device)

        # 当前 Q 值: Q(s, a)
        q_values = self.policy_net(state).gather(1, action)
        
        # 下一步的最大 Q 值: max Q(s', a') (使用 target_net 计算，更加稳定)
        with torch.no_grad():
            next_q_values = self.target_net(next_state).max(1)[0].unsqueeze(1)
            
        # 贝尔曼期望目标值
        target_q_values = reward + (1 - done) * self.gamma * next_q_values

        # 计算 Huber Loss (Smooth L1 Loss)，对异常值更鲁棒
        criterion = nn.SmoothL1Loss()
        loss = criterion(q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()

    def update_target_network(self):
        """同步目标网络的权重"""
        self.target_net.load_state_dict(self.policy_net.state_dict())