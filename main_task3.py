from agents.evolutionary import GeneticAlgorithm

def run_evolution():
    print("=======================================")
    print("  Task 3: Evolutionary Computation (GA) ")
    print("=======================================")
    print("Warning: This process involves running many games and may take some time.")
    print("Starting evolution...\n")
    
    # 初始化遗传算法
    # 为了演示，我们将种群设为5，迭代3代。
    # 如果你想获得真正的优化效果，建议在空闲时设为 pop_size=20, generations=10
    ga = GeneticAlgorithm(pop_size=50, mutation_rate=0.15)
    
    # 开始进化，并记录找到的最优基因
    best_parameters = ga.evolve(generations=20)
    
    print("\n[Recommendation]")
    print("You can now copy these best parameters into your HeuristicAgent's __init__ method")
    print("in agents/heuristic.py to permanently upgrade your AI's performance!")
    print(f"empty_weight: {best_parameters[0]:.2f}")
    print(f"matrix_weight: {best_parameters[1]:.2f}")
    print(f"smooth_weight: {best_parameters[2]:.2f}")

if __name__ == "__main__":
    run_evolution()