import time
import math
import torch
from game.game2048 import Game2048
from agents.rl_agent import DQNAgent

def train_rl(episodes=1000):
    print("=======================================")
    print("  Task 5: Reinforcement Learning (DQN) ")
    print("=======================================")
    
    # 关键：加载我们在 Task 4 中训练出来的监督学习模型
    agent = DQNAgent(load_model_path='models/supervised_2048.pth')
    
    scores = []
    max_tiles = []
    update_target_every = 10  # 每多少局同步一次目标网络
    
    start_time = time.time()
    
    for episode in range(episodes):
        env = Game2048()
        state = agent.preprocess(env.board)
        total_loss = 0
        step_count = 0
        
        while not env.is_over:
            # 1. 选动作
            action = agent.get_action(state, env, is_training=True)
            
            # 2. 执行动作
            moved, gained_score = env.move(action)
            
            # 3. 计算奖励 (Reward Shaping)
            # 3. 计算奖励 (Reward Shaping)
            if moved:
                # 基础收益：分数对数
                reward = math.log2(gained_score + 1) if gained_score > 0 else 0.0
                
                # 【新增】：生存空间奖励。每多一个空格，给 0.5 的奖励
                # 逼迫 AI 学会保持阵型紧凑，不要把棋盘搞得全是碎块
                empty_count = sum([row.count(0) for row in env.board])
                reward += empty_count * 0.5
                
            else:
                # 撞墙无效移动：维持严厉惩罚
                reward = -5.0
                
            done = env.is_over
            next_state = agent.preprocess(env.board)
            
            # 4. 存入经验回放池
            agent.memory.push(state, action, reward, next_state, done)
            state = next_state
            
            # 5. 更新网络
            loss = agent.update()
            total_loss += loss
            step_count += 1
            
            # 如果陷入撞墙死循环，强行终止这局（防止网络早期变傻卡死）
            if not moved and step_count > 5000:
                break
                
        # 记录战绩
        scores.append(env.score)
        max_tile = max([max(row) for row in env.board])
        max_tiles.append(max_tile)
        
        # 衰减探索率
        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)
        
        # 定期同步目标网络
        if episode % update_target_every == 0:
            agent.update_target_network()
            
        if (episode + 1) % 10 == 0:
            avg_score = sum(scores[-10:]) / 10
            print(f"Episode: {episode+1:4d}/{episodes} | Avg Score: {avg_score:6.1f} | Max Tile: {max_tile:4d} | Epsilon: {agent.epsilon:.3f}")

    # 保存 RL 训练后的终极模型
    torch.save(agent.policy_net.state_dict(), 'models/rl_2048_final.pth')
    print("\n训练结束！终极模型已保存至 models/rl_2048_final.pth")
    print(f"总耗时: {time.time() - start_time:.2f} 秒")

if __name__ == "__main__":
    # 在 A100 上，跑 1000 局 RL 大概需要几分钟
    train_rl(episodes=1000)