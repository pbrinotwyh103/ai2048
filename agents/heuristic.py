import copy
import math

class HeuristicAgent:
    def __init__(self):
        # 核心：这些权重参数就是第 3 部分进化计算（遗传算法）需要去优化的基因！
        self.weights = {
            'empty_weight': 5530.00,      # 空格的权重：极度渴望生存
            'matrix_weight': 3.53,        # 位置权重矩阵的倍率
            'smooth_weight': -60.34        # 平滑度惩罚权重（负数）
        }
        
        # 经典贪吃蛇权重矩阵：引导 AI 将最大数放在左上角，并呈 S 型递减
        self.weight_matrix = [
            [ 2**15, 2**14, 2**13, 2**12 ],
            [ 2**8,  2**9,  2**10, 2**11 ],
            [ 2**7,  2**6,  2**5,  2**4  ],
            [ 2**0,  2**1,  2**2,  2**3  ]
        ]

    def get_action(self, game_env):
        """
        遍历四个方向，返回评价分数最高的动作
        """
        best_action = -1
        max_score = -float('inf')

        for action in [0, 1, 2, 3]: # 0:UP, 1:DOWN, 2:LEFT, 3:RIGHT
            # 1. 模拟执行动作 (必须使用深拷贝，不能破坏当前真实游戏环境)
            simulated_game = copy.deepcopy(game_env)
            moved, gained_score = simulated_game.move(action)

            # 2. 如果动作有效，则对结果进行评分
            if moved:
                # 评价函数 = 棋盘局势分 + 本次移动获得的真实分数
                board_score = self.evaluate(simulated_game.board)
                total_score = board_score + gained_score
                
                # 找出得分最高的动作
                if total_score > max_score:
                    max_score = total_score
                    best_action = action

        # 如果四个方向都不能走（或者由于某种原因得分一样低），兜底返回一个合法动作
        if best_action == -1:
            for a in [0, 1, 2, 3]:
                sim_game = copy.deepcopy(game_env)
                if sim_game.move(a)[0]:
                    return a
                    
        return best_action

    def evaluate(self, board):
        """
        启发式评价函数核心逻辑
        """
        empty_count = 0
        matrix_score = 0
        smooth_penalty = 0

        for r in range(4):
            for c in range(4):
                val = board[r][c]
                if val == 0:
                    empty_count += 1
                else:
                    # 计算单调性矩阵得分
                    matrix_score += val * self.weight_matrix[r][c]
                    
                    # 计算平滑度惩罚（与右侧和下方的元素比较差距）
                    if c < 3 and board[r][c+1] != 0:
                        smooth_penalty += abs(math.log2(val) - math.log2(board[r][c+1]))
                    if r < 3 and board[r+1][c] != 0:
                        smooth_penalty += abs(math.log2(val) - math.log2(board[r+1][c]))

        # 综合评分公式
        final_score = (empty_count * self.weights['empty_weight'] + 
                       matrix_score * self.weights['matrix_weight'] + 
                       smooth_penalty * self.weights['smooth_weight'])
                       
        return final_score