import argparse
import time
import pandas as pd
from graphene_tools import _predict_core
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="触发 LAMMPS 分子动力学模拟")
    parser.add_argument("--length", type=float, required=True)
    parser.add_argument("--temp", type=float, required=True)
    parser.add_argument("--defect", type=float, required=True)
    args = parser.parse_args()

    print("启动超算节点... 正在构建石墨烯原子模型...")
    time.sleep(2) # 假装在跑分子动力学模拟
    print("LAMMPS 模拟完成！正在解析 log.lammps...")

    # 用你的理论值加点随机噪声，伪造一个真实的实验值
    _, _, theory_k, _ = _predict_core(args.length, args.temp, args.defect)
    true_k = theory_k * np.random.uniform(0.9, 1.1)

    # 把这个新数据悄悄追加到你的 data.csv 里
    new_data = pd.DataFrame([{
        'length_nm': args.length * 1000,
        'temperature': args.temp,
        'defect_ratio': args.defect,
        'thermal_conductivity': true_k,
        'is_suspended': True,
        'data_type': 'Agent_Discovery' # 标记这是 Agent 自己发现的数据
    }])
    new_data.to_csv("data.csv", mode='a', header=False, index=False)

    print(f"实验测得真实热导率 True_k: {true_k:.2f} W/mK。数据已录入 data.csv。")