"""
核心算法：随机森林缺失值插值
用途：对多变量数据进行智能缺失值填补
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer


# ========== 1. 随机森林插值核心函数 ==========
def random_forest_imputation(df, target_column, max_attempts=3):
    """
    使用随机森林对单个变量进行插值
    Args:
        df: DataFrame
        target_column: 要插值的目标列
        max_attempts: 最大尝试次数
    Returns:
        df: 插值后的DataFrame
        mse: 模型均方误差
        r2: R²得分
    """
    df = df.copy()

    # 分离特征和目标
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # 只保留数值型特征
    X = X.select_dtypes(include=[np.number])

    # 对特征中的缺失值进行简单填充（使用中位数）
    X = X.fillna(X.median())

    # 训练集和测试集划分
    mask_train = ~y.isnull()
    X_train = X[mask_train]
    y_train = y[mask_train]
    X_test = X[~mask_train]

    # 检查训练数据是否充足
    if len(X_train) < 10:
        print(f"警告: 列 {target_column} 的有效样本数过少 ({len(X_train)})，使用中位数填充")
        median_value = y_train.median() if len(y_train) > 0 else 0
        df.loc[~mask_train, target_column] = median_value
        return df, None, None

    # 训练随机森林模型
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=5  # 防止过拟合
    )
    model.fit(X_train, y_train)

    # 预测并填补缺失值
    if len(X_test) > 0:
        y_pred = model.predict(X_test)
        df.loc[~mask_train, target_column] = y_pred

    # 计算模型效果
    y_train_pred = model.predict(X_train)
    mse = mean_squared_error(y_train, y_train_pred)
    r2 = r2_score(y_train, y_train_pred)

    # 如果仍有缺失值，递归尝试
    still_missing = df[target_column].isnull().sum()
    if still_missing > 0 and max_attempts > 1:
        print(f"列 {target_column} 仍有 {still_missing} 个缺失值，再次尝试插值")
        return random_forest_imputation(df, target_column, max_attempts - 1)

    # 最后兜底：使用中位数填充
    if df[target_column].isnull().sum() > 0:
        median_value = df[target_column].median()
        df[target_column] = df[target_column].fillna(median_value)

    return df, mse, r2


# ========== 2. 批量插值函数 ==========
def impute_dataframe(df, id_cols=['hadm_id'], threshold=0.8):
    """
    对整个DataFrame进行批量插值
    Args:
        df: 输入DataFrame
        id_cols: ID列，不参与插值
        threshold: 缺失率阈值，超过此值的列会被删除
    Returns:
        df_imputed: 插值后的DataFrame
        stats_dict: 插值统计信息
    """
    df_imputed = df.copy()
    stats_dict = {}

    # 1. 移除缺失率过高的列
    missing_rate = df_imputed.isnull().mean()
    columns_to_drop = missing_rate[missing_rate > threshold].index.tolist()
    columns_to_drop = [col for col in columns_to_drop if col not in id_cols]

    if columns_to_drop:
        print(f"移除缺失率超过{threshold*100}%的列: {', '.join(columns_to_drop)}")
        df_imputed = df_imputed.drop(columns=columns_to_drop)

    # 2. 按缺失值数量从高到低排序处理
    columns_by_missing = df_imputed.isnull().sum().sort_values(ascending=False)

    for col in columns_by_missing.index:
        if col in id_cols:  # 跳过ID列
            continue

        missing_count = df_imputed[col].isnull().sum()
        if missing_count > 0:
            print(f"\n处理列 {col}，缺失值数量：{missing_count}")

            # 执行随机森林插值
            df_imputed, mse, r2 = random_forest_imputation(df_imputed, col)

            # 记录统计信息
            if mse is not None:
                stats_dict[col] = {
                    'mse': mse,
                    'r2': r2,
                    'missing_before': missing_count,
                    'missing_after': df_imputed[col].isnull().sum()
                }
                print(f"插值完成：MSE={mse:.4f}, R²={r2:.4f}")

    # 3. 最终检查：确保没有缺失值
    remaining_missing = df_imputed.isnull().sum()
    cols_with_missing = remaining_missing[remaining_missing > 0]
    cols_with_missing = cols_with_missing.drop(id_cols, errors='ignore')

    if not cols_with_missing.empty:
        print(f"\n警告：以下列仍有缺失值，使用中位数填充：")
        print(cols_with_missing)

        numeric_cols = [col for col in df_imputed.select_dtypes(include=[np.number]).columns
                       if col not in id_cols]
        if numeric_cols:
            imputer = SimpleImputer(strategy='median')
            df_imputed[numeric_cols] = imputer.fit_transform(df_imputed[numeric_cols])

    # 4. 最终验证
    numeric_cols = [col for col in df_imputed.columns if col not in id_cols]
    assert df_imputed[numeric_cols].isnull().sum().sum() == 0, "仍存在缺失值！"

    print(f"\n插值完成，已确认没有缺失值")
    return df_imputed, stats_dict


# ========== 3. 打印缺失值统计 ==========
def print_missing_stats(df, title="数据集"):
    """打印缺失值统计"""
    print(f"\n{title} 缺失值统计：")
    missing_stats = pd.DataFrame({
        '缺失值数量': df.isnull().sum(),
        '缺失率(%)': (df.isnull().mean() * 100).round(2)
    })
    missing_stats = missing_stats.sort_values('缺失率(%)', ascending=False)
    missing_with_nulls = missing_stats[missing_stats['缺失值数量'] > 0]

    if len(missing_with_nulls) > 0:
        print(missing_with_nulls)
    else:
        print("数据中没有缺失值")

    return missing_stats


# ========== 4. 主函数 ==========
def main(input_file, output_file, id_cols=['hadm_id'], threshold=0.8):
    """
    完整的缺失值插值流程
    Args:
        input_file: 输入文件路径
        output_file: 输出文件路径
        id_cols: ID列列表
        threshold: 缺失率阈值
    """
    # 1. 读取数据
    print(f"读取数据: {input_file}")
    df = pd.read_csv(input_file)
    print(f"数据形状: {df.shape}")

    # 2. 打印初始缺失值统计
    print_missing_stats(df, "原始数据")

    # 3. 执行插值
    print("\n开始插值...")
    df_imputed, stats = impute_dataframe(df, id_cols=id_cols, threshold=threshold)

    # 4. 打印最终缺失值统计
    print_missing_stats(df_imputed, "插值后数据")

    # 5. 保存结果
    df_imputed.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n插值数据已保存至: {output_file}")

    # 6. 保存统计信息
    if stats:
        stats_df = pd.DataFrame(stats).T
        stats_file = output_file.replace('.csv', '_stats.csv')
        stats_df.to_csv(stats_file, encoding='utf-8-sig')
        print(f"插值统计已保存至: {stats_file}")

    return df_imputed, stats


# ========== 5. 示例用法 ==========
if __name__ == "__main__":
    # 配置参数
    input_file = 'data/admission_lab_raw.csv'
    output_file = 'output/admission_lab_imputed.csv'

    # 执行插值
    df_imputed, stats = main(
        input_file=input_file,
        output_file=output_file,
        id_cols=['hadm_id'],  # ID列不参与插值
        threshold=0.8  # 删除缺失率>80%的列
    )

    print("\n缺失值插值完成！")
