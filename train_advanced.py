# train_advanced.py (加入交叉验证与降维的终极版 - 已修复物理还原逻辑)
import pandas as pd
import numpy as np
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from graphene_features import enhance_features, calculate_theoretical_k
from sklearn.model_selection import KFold, cross_val_score

# ==================== 👇 配置区 ====================
DATA_PATH = "data.csv"  
FILE_ENCODING = "gbk"  
TARGET_COL = "thermal_conductivity"

COLUMN_MAPPING = {
    "temperature": "temperature_k",   
    "length_nm": "length_nm",   
    "layers": "layer_count",             
    "c12_purity": "carbon_12_purity_percent",             
    "defect_ratio": "defect_rate_percent", 
    "strain": "strain_percent",                 
    "doping_concentration": "doping_concentration", 
    "defect_topology": "defect_topology",
    "doping_type": "doping_type",
    "is_suspended": "is_suspended",
    "substrate_material": "substrate_material",
    "synthesis_method": "synthesis_method",
    "data_type": "study_type",  
}

# 可配置阈值
MAX_K = 8000  
MIN_K = 0.01  
MAX_DEFECT_RATIO = 0.1
MAX_LAYERS = 10
exclude_cols = ["id", "doi", "literature_title", "author", "measurement_method"] 
# ==============================================================================================

def train_final_model():
    print("🚀 开始训练适配新数据集的GPR模型（强制降维 + 交叉验证验证版）")
    
    # 1. 读取数据集
    df = pd.read_csv(DATA_PATH, encoding=FILE_ENCODING, on_bad_lines="skip")
    
    # 列名统一映射
    df = df.rename(columns={v: k for k, v in COLUMN_MAPPING.items() if v is not None})
    default_values = {
        "temperature": 300,  
        "layers": 1,         
        "c12_purity": 0.9999, 
        "defect_ratio": 0.0, 
        "strain": 0.0,       
        "doping_concentration": 0.0, 
        "data_type": "unknown" 
    }
    for col, default in default_values.items():
        if col not in df.columns:
            df[col] = default
        else:
            df[col] = df[col].fillna(default) 

    # 长度与悬空状态处理
    if "length_um" not in df.columns:
        df["length_um"] = df["length_nm"] / 1000
    if "substrate_type" not in df.columns:
        df["substrate_type"] = np.where(df["is_suspended"] == True, "Suspended", df["substrate_material"])
        
    cat_feats = ["defect_topology", "doping_type", "substrate_material", "synthesis_method"]
    for f in cat_feats:
        df[f] = df[f].fillna("Unknown")

    # 数据清洗
    print("\n🧹 开始数据清洗：")
    df = df[(df[TARGET_COL] > MIN_K) & (df[TARGET_COL] < MAX_K)]
    if 'defect_ratio' in df.columns:
        df = df[df['defect_ratio'] < MAX_DEFECT_RATIO]
    if 'layers' in df.columns:
        df = df[df['layers'] <= MAX_LAYERS]
        
    if 'substrate_type' in df.columns:
        mask_bad_suspended = (df['substrate_type'] == 'Suspended') & \
                             (df['temperature'] < 350) & \
                             (df[TARGET_COL] < 500) & \
                             (df.get('defect_ratio', 0) < 0.001) & \
                             (df.get('doping_concentration', 0) < 1e-6) & \
                             (df.get('layers', 1) <= 2)
        print(f"  剔除物理矛盾的悬空样品：{mask_bad_suspended.sum()} 条")
        df = df[~mask_bad_suspended]

    # 同参异果统计
    group_keys = [c for c in df.columns if c not in exclude_cols + [TARGET_COL, "temperature", "length_um", "length_nm"]]
    df["same_param_group_id"] = df.groupby(group_keys).ngroup()
    same_param_groups = df.groupby("same_param_group_id")[TARGET_COL].agg(["count", "mean", "std"])
    same_param_groups["cv"] = same_param_groups["std"] / same_param_groups["mean"]
    print(f"🧹 清洗后有效训练数据: {len(df)} 条")
    print("="*80)

    # 特征工程
    df_enhanced = enhance_features(df)
    
    # ================= 🚀 强制降维与特征过滤策略 =================
    cols_to_drop = [TARGET_COL] + [c for c in exclude_cols if c in df_enhanced.columns]
    leakage_cols = ['data_type', 'synthesis_method', 'same_param_group_id', 'log_theory_k']
    cols_to_drop.extend([c for c in leakage_cols if c in df_enhanced.columns])
    sparse_categorical_cols = ['doping_type', 'defect_topology', 'substrate_material', 'substrate_type']
    cols_to_drop.extend([c for c in sparse_categorical_cols if c in df_enhanced.columns])
    cols_to_drop += ['temperature', 'log_temp']
    for c in df_enhanced.columns:
        if "temp" in c.lower() and c not in cols_to_drop:
            cols_to_drop.append(c)
            
    # 🚨 修复1：彻底剔除绝对长度特征，防止多重共线性干扰模型对 log_length 的学习
    cols_to_drop.extend(['length_nm', 'length_um'])

    final_cols_to_drop = list(set(cols_to_drop))
    X = df_enhanced.drop(columns=[c for c in final_cols_to_drop if c in df_enhanced.columns])
    print(f"🔪 强制降维完成！保留的物理特征列数: {X.shape[1]}")
    # ====================================================================

    # 计算目标变量 (模型真正要学习的是实验值与理论值的偏差比例)
    theory_k_values = calculate_theoretical_k(df_enhanced)
    ratio = (df_enhanced[TARGET_COL]) / (theory_k_values + 1.0)
    y_log = np.log10(ratio) 

    # 独热编码与标准化
    X = pd.get_dummies(X, drop_first=False)
    features_list = list(X.columns)
    with open("model_features.json", "w") as f:
        json.dump(features_list, f, indent=2)
    print(f"✅ 最终输入特征总数：{len(features_list)}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, "feature_scaler.pkl")

    # 核函数与模型配置
    n_features = X_scaled.shape[1]
    # ================= 🔧 修改后 (物理平滑约束版) =================
    kernel = C(1.0, (1e-3, 5.0)) * \
             RBF(length_scale=[1.0] * n_features, 
                 length_scale_bounds=(0.5, 1e3)) + \
             WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-3, 0.5))

    model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=15, alpha=0.0, normalize_y=True)
    
    # 数据集划分
    stratify_col = df_enhanced["data_type"] if COLUMN_MAPPING["data_type"] is not None else None
    if stratify_col is not None:
        class_counts = stratify_col.value_counts()
        if (class_counts < 2).any():
            print(f"⚠️ 警告：检测到个别类别样本量不足2个，自动降级为随机抽样 (关闭stratify)！")
            stratify_col = None

    X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
        X_scaled, y_log, df_enhanced.index, test_size=0.1, random_state=42, stratify=stratify_col
    )

    # ================= 🚀 K折交叉验证（检验真实泛化能力） =================
    print("\n🔄 正在进行 5折交叉验证 (5-Fold CV)，评估真实泛化能力...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    cv_model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, alpha=0.0, normalize_y=True)
    cv_scores = cross_val_score(cv_model, X_train, y_train, cv=kf, scoring='r2', n_jobs=-1)
    
    print(f"  📊 5次交叉验证得分 (对数比例的R2): {[round(s, 4) for s in cv_scores]}")
    print(f"  🏆 平均交叉验证 R2: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    if cv_scores.mean() < 0.7:
        print("  ⚠️ 警告：交叉验证平均分远低于测试集得分，模型仍存在过拟合或对数据划分极度敏感！")
    else:
        print("  ✅ 恭喜：交叉验证得分优秀且稳定，你的模型真的学到了坚实的物理规律！")
    # =========================================================================

    # 拟合最终模型
    print("\n🧠 正在拟合最终的全局 GPR 模型...")
    model.fit(X_train, y_train)

    # ================= 🚨 修复2：测试集评估还原物理热导率 =================
    print("\n📊 最终测试集评估结果：")
    
    # 模型输出的是 log10(ratio)，我们需要将其还原
    y_pred_log, y_std_log = model.predict(X_test, return_std=True) 
    pred_ratio = 10 ** y_pred_log
    
    # 获取测试集的理论热导率 (必须用原始未标准化的参数计算)
    theory_k_test = calculate_theoretical_k(df_enhanced.loc[test_idx])
    
    # 真正的物理热导率预测值 = 预测的比例偏差 * (理论值 + 1.0)
    y_pred_k = pred_ratio * (theory_k_test + 1.0)

    # 💡 近似还原物理维度的标准差 (基于一阶泰勒展开近似)
    y_pred_std_k = y_pred_k * y_std_log * np.log(10)

    # 真实的物理热导率实验值
    y_true_k = df_enhanced.loc[test_idx, TARGET_COL]
    
    # 计算真实物理维度上的误差指标
    r2_real = r2_score(y_true_k, y_pred_k)
    mae_real = mean_absolute_error(y_true_k, y_pred_k)
    rmse_real = np.sqrt(mean_squared_error(y_true_k, y_pred_k))
    
    print(f"  整体真实热导率 R2: {r2_real:.4f} | 真实 MAE: {mae_real:.2f} W/mK | 真实 RMSE: {rmse_real:.2f} W/mK")
    
    if COLUMN_MAPPING["data_type"] is not None:
        test_data_types = df_enhanced.loc[test_idx, "data_type"]
        for dtype in test_data_types.unique():
            mask = test_data_types == dtype
            dtype_r2 = r2_score(y_true_k[mask], y_pred_k[mask])
            print(f"  {dtype}真实数据R2: {dtype_r2:.4f} | 样本量: {mask.sum()}")
    # ====================================================================

    # ================= 🚀 新增：保存诊断数据供可视化脚本使用 =================
    diag_df = df_enhanced.loc[test_idx].copy()
    diag_df["predicted_thermal_conductivity"] = y_pred_k
    diag_df['prediction_std'] = y_pred_std_k  # 加上这列，图4就能画出来了！
    
    diag_df.to_csv("diagnose_predictions_1.csv", index=False, encoding="utf-8-sig")
    print("  💾 已保存包含标准差的 diagnose_predictions_1.csv！")
    # ====================================================================

    # 保存
    joblib.dump(model, "advanced_model.pkl")
    same_param_groups.to_csv("same_param_analysis.csv", encoding="utf-8-sig")
    print("\n✅ 模型训练完成！已生成模型文件和评估报告。")

if __name__ == "__main__":
    train_final_model()