import argparse
from graphene_tools import _predict_core

if __name__ == "__main__":
    # 1. 接收 OpenClaw 从命令行传来的参数
    parser = argparse.ArgumentParser(description="GPR 预测工具")
    parser.add_argument("--length", type=float, required=True)
    parser.add_argument("--temp", type=float, required=True)
    parser.add_argument("--defect", type=float, required=True)
    args = parser.parse_args()

    # 2. 调用你现有的核心预测函数
    k_pred, std, theory_k, warning = _predict_core(args.length, args.temp, args.defect)

    # 3. 打印出纯文本，这是 OpenClaw 的“眼睛”能看到的内容
    print(f"Prediction_k: {k_pred:.2f}")
    print(f"Uncertainty_std: {std:.4f}")
    if warning:
        print(f"Warning: {warning}")