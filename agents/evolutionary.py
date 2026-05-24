import random
import copy
from game.game2048 import Game2048
from agents.heuristic import HeuristicAgent

class GeneticAlgorithm:
    def __init__(self, pop_size=10, mutation_rate=0.1):
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        # 种群：每个个体是一个基因组 [empty_weight, matrix_weight, smooth_weight]
        self.population = self._init_population()

    def _init_population(self):
        """随机初始化种群"""
        population = []
        for _ in range(self.pop_size):
            gene = [
                random.uniform(5000, 15000),  # empty_weight 的探索范围
                random.uniform(1, 50),        # matrix_weight 的探索范围
                random.uniform(-100, -10)     # smooth_weight 的探索范围 (通常是惩罚项，为负)
            ]
            population.append(gene)
        return population

    def evaluate_fitness(self, gene, games_per_eval=10):
        """
        适应度函数：让当前参数组合去玩游戏，返回平均得分。
        为了节省时间，这里默认每个个体只玩2局取平均，实际训练中最好设为5或10。
        """
        agent = HeuristicAgent()
        agent.weights['empty_weight'] = gene[0]
        agent.weights['matrix_weight'] = gene[1]
        agent.weights['smooth_weight'] = gene[2]

        total_score = 0
        for _ in range(games_per_eval):
            game = Game2048()
            while not game.is_over:
                action = agent.get_action(game)
                # 传入动作并忽略返回值，因为这里只在乎最终得分
                game.move(action)
            total_score += game.score
            
        return total_score / games_per_eval

    def select(self, population, fitnesses):
        """轮盘赌选择法 (Roulette Wheel Selection)"""
        total_fitness = sum(fitnesses)
        pick = random.uniform(0, total_fitness)
        current = 0
        for i, fitness in enumerate(fitnesses):
            current += fitness
            if current > pick:
                return population[i]
        return population[-1]

    def crossover(self, parent1, parent2):
        """单点交叉"""
        child = []
        for i in range(len(parent1)):
            # 随机从父母中继承基因
            if random.random() > 0.5:
                child.append(parent1[i])
            else:
                child.append(parent2[i])
        return child

    def mutate(self, gene):
        """高斯变异：给基因加上一个随机扰动"""
        if random.random() < self.mutation_rate:
            gene[0] += random.gauss(0, 1000)
        if random.random() < self.mutation_rate:
            gene[1] += random.gauss(0, 5)
        if random.random() < self.mutation_rate:
            gene[2] += random.gauss(0, 10)
        return gene

    def evolve(self, generations=5):
        """执行进化主循环"""
        best_gene = None
        best_fitness = -float('inf')

        for gen in range(generations):
            print(f"\n--- Generation {gen + 1} / {generations} ---")
            fitnesses = []
            
            # 1. 评估种群中每个个体的适应度
            for i, gene in enumerate(self.population):
                fitness = self.evaluate_fitness(gene)
                fitnesses.append(fitness)
                print(f"Individual {i+1} Fitness (Avg Score): {fitness:.2f} | Gene: {[round(g, 2) for g in gene]}")
                
                # 记录历史最优
                if fitness > best_fitness:
                    best_fitness = fitness
                    best_gene = copy.deepcopy(gene)

            # 2. 生成新一代种群
            new_population = []
            # 精英保留策略：直接把这一代最强的个体放到下一代
            new_population.append(copy.deepcopy(best_gene))
            
            # 繁衍剩余的个体
            while len(new_population) < self.pop_size:
                p1 = self.select(self.population, fitnesses)
                p2 = self.select(self.population, fitnesses)
                child = self.crossover(p1, p2)
                child = self.mutate(child)
                new_population.append(child)

            self.population = new_population
            print(f"Generation {gen + 1} Best Fitness: {best_fitness:.2f}")

        print("\n=== Evolution Complete ===")
        print(f"Best Gene Found: {[round(g, 2) for g in best_gene]}")
        print(f"Best Fitness Expected: {best_fitness:.2f}")
        return best_gene