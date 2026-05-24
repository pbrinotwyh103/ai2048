import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from agents.supervised import SupervisedNet, SupervisedAgent
from game.game2048 import Game2048
import time

def train_model(data_path='data/supervised_data.pt', epochs=20, batch_size=256):
    print("=======================================")
    print("  Task 4: Supervised Learning Training ")
    print("=======================================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # 1. 加载数据
    data = torch.load(data_path)
    dataset = TensorDataset(data['states'], data['actions'])
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 2. 初始化网络、损失函数和优化器
    model = SupervisedNet().to(device)
    criterion = nn.CrossEntropyLoss() # 多分类任务的标准损失函数
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 3. 训练循环
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_states, batch_actions in dataloader:
            batch_states, batch_actions = batch_states.to(device), batch_actions.to(device)
            
            # 前向传播
            outputs = model(batch_states)
            loss = criterion(outputs, batch_actions)
            
            # 反向传播与优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_actions.size(0)
            correct += (predicted == batch_actions).sum().item()
            
        acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(dataloader):.4f}, Accuracy: {acc:.2f}%")
        
    # 保存模型权重
    torch.save(model.state_dict(), 'models/supervised_2048.pth')
    print("Model saved to models/supervised_2048.pth")

def test_model():
    print("\n--- Testing Supervised Agent ---")
    agent = SupervisedAgent(model_path='models/supervised_2048.pth')
    game = Game2048()
    
    action_names = {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: 'RIGHT'}
    steps = 0
    game.display()
    
    while not game.is_over:
        action = agent.get_action(game)
        valid_move, _ = game.move(action)
        
        if valid_move:
            steps += 1
            print(f"Step: {steps} | AI Moved: {action_names[action]} | Score: {game.score}")
            game.display()
            time.sleep(0.05) # 暂停以便观察
        else:
            break

    print("\n=== Game Over ===")
    print(f"Total Steps: {steps}, Final Score: {game.score}")

if __name__ == "__main__":
    # 第一步运行 collect_data.py 后，再运行这里
    train_model(epochs=30)
    
    # 训练完成后，立刻让这个神经网络玩一把试试
    test_model()