import random
import copy

class Game2048:
    def __init__(self):
        # 游戏在一个 4×4 棋盘中进行
        self.size = 4
        self.board = [[0] * self.size for _ in range(self.size)]
        self.score = 0
        self.is_over = False
        
        # 游戏开始时，系统随机生成2个初始数字方块，通常为2或4
        self.add_new_tile()
        self.add_new_tile()

    def add_new_tile(self):
        """在空白位置随机生成一个新的数字方块"""
        empty_cells = [(r, c) for r in range(self.size) for c in range(self.size) if self.board[r][c] == 0]
        if not empty_cells:
            return
        
        r, c = random.choice(empty_cells)
        # 生成概率：2 为 90%，4 为 10%
        self.board[r][c] = 2 if random.random() < 0.9 else 4

    def slide_and_merge_row(self, row):
        """处理单行的滑动和合并逻辑"""
        # 1. 提取非零数字，模拟滑动
        new_row = [val for val in row if val != 0]
        
        # 2. 合并相同的相邻方块
        merged_score = 0
        for i in range(len(new_row) - 1):
            if new_row[i] != 0 and new_row[i] == new_row[i + 1]:
                new_row[i] *= 2          # 两个数值相同的方块合并为一个数值翻倍的新方块
                merged_score += new_row[i] # 获得相应分数
                new_row[i + 1] = 0         # 每个方块在一次移动中最多只能合并一次
                
        # 3. 再次去除合并产生的空隙，并在末尾补零维持结构
        new_row = [val for val in new_row if val != 0]
        new_row += [0] * (self.size - len(new_row))
        return new_row, merged_score

    def move(self, direction):
        """
        执行移动: 0: UP, 1: DOWN, 2: LEFT, 3: RIGHT
        返回: (是否发生有效移动, 本次移动获得的分数)
        """
        if self.is_over:
            return False, 0

        original_board = copy.deepcopy(self.board)
        gained_score = 0

        if direction == 2: # LEFT
            for r in range(self.size):
                self.board[r], score = self.slide_and_merge_row(self.board[r])
                gained_score += score
                
        elif direction == 3: # RIGHT
            for r in range(self.size):
                reversed_row = self.board[r][::-1]
                new_row, score = self.slide_and_merge_row(reversed_row)
                self.board[r] = new_row[::-1]
                gained_score += score
                
        elif direction == 0: # UP
            for c in range(self.size):
                col = [self.board[r][c] for r in range(self.size)]
                new_col, score = self.slide_and_merge_row(col)
                for r in range(self.size):
                    self.board[r][c] = new_col[r]
                gained_score += score
                
        elif direction == 1: # DOWN
            for c in range(self.size):
                col = [self.board[r][c] for r in range(self.size)][::-1]
                new_col, score = self.slide_and_merge_row(col)
                new_col = new_col[::-1]
                for r in range(self.size):
                    self.board[r][c] = new_col[r]
                gained_score += score

        moved = (self.board != original_board)
        
        if moved:
            self.score += gained_score
            # 每完成一次有效移动后，系统会在空白位置随机生成一个新的数字方块
            self.add_new_tile()
            self.check_game_over()
            
        return moved, gained_score

    def check_game_over(self):
        """当棋盘中没有空白位置，且向上、下、左、右任意方向移动都无法产生移动或合并时，游戏结束"""
        for r in range(self.size):
            for c in range(self.size):
                if self.board[r][c] == 0:
                    return False
                    
        for r in range(self.size):
            for c in range(self.size - 1):
                if self.board[r][c] == self.board[r][c + 1]:
                    return False
                    
        for c in range(self.size):
            for r in range(self.size - 1):
                if self.board[r][c] == self.board[r + 1][c]:
                    return False
                    
        self.is_over = True
        return True

    def get_state(self):
        """返回当前棋盘的二维列表，供后续 AI 算法读取"""
        return copy.deepcopy(self.board)

    def display(self):
        """在控制台打印当前棋盘"""
        print("-" * 25)
        for row in self.board:
            print("|" + "|".join(f"{str(cell) if cell != 0 else '':^5}" for cell in row) + "|")
        print("-" * 25)
        print(f"Current Score: {self.score}")
        if self.is_over:
            print("Game Over!")