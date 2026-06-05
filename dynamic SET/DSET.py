from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1. 路径配置
# =========================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "fig"

FOUR_NODE_FILE = DATA_DIR / "Four_node_model.csv"
OUTPUT_FILE = DATA_DIR / "DR_5min_processed.xlsx"
OUTPUT_FIG = FIG_DIR / "TSV_vs_DSET.png"

DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# =========================
# 2. Matplotlib 配置
# =========================
plt.rcParams["font.sans-serif"] = ["Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False


# =========================
# 3. DSET 计算函数
# =========================
def calculate_dset_vectorized(delta_set: pd.Series, d_tskin: pd.Series) -> np.ndarray:
    """
    向量化计算 DSET
    """
    a = np.where(d_tskin > 0, 0.2049, 0.168)
    b = np.where(d_tskin > 0, 0.0152, 0.0354)

    exponent = a * delta_set + b * d_tskin
    return 3 * (1 - 2 / (1 + np.exp(exponent)))


# =========================
# 4. 核心处理逻辑
# =========================
def process_data(csv_file: Path) -> pd.DataFrame:
    """
    处理原始数据：清洗、去前60行、重采样、计算斜率及 DSET
    """
    if not csv_file.exists():
        raise FileNotFoundError(f"未找到输入文件: {csv_file}")

    # 读取数据
    df = pd.read_csv(csv_file)

    # 强制清洗列名
    df.columns = df.columns.str.strip()

    # --- 新增步骤：去掉前 60 行 ---
    if len(df) > 60:
        df = df.iloc[60:].reset_index(drop=True)
    else:
        print("警告：数据总行数不足 60 行，未进行剔除操作。")

    # 检查必要列
    required = ["time", "SET", "Tskmean", "TSV"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"文件缺少必要列: {missing}")

    # 排序
    df = df.sort_values("time").reset_index(drop=True)

    # -------------------------
    # 5. 提取 5 分钟步长数据
    # -------------------------
    df_5min = df[df["time"] % 10 == 0].copy().reset_index(drop=True)

    if df_5min.empty:
        raise ValueError("提取失败")

    # -------------------------
    # 6. 计算物理量
    # -------------------------
    # 计算皮肤温度斜率 dTskmean_real (℃/h)
    df_5min["dTskmean_real"] = df_5min["Tskmean"].diff().div(10).mul(60)
    df_5min["dTskmean_real"] = df_5min["dTskmean_real"].fillna(0)

    # 计算 DSET (基准 SET 25)
    df_5min["DSET"] = calculate_dset_vectorized(
        df_5min["SET"] - 25,
        df_5min["dTskmean_real"]
    )

    return df_5min


# =========================
# 7. 绘图函数
# =========================
def plot_comparison(df: pd.DataFrame, fig_path: Path) -> None:
    """
    绘制真实 TSV 与预测 DSET 的对比曲线
    """
    plt.figure(figsize=(12, 7), dpi=120)

    # 绘制真实值 (黑色方块)
    plt.plot(
        df["time"],
        df["TSV"],
        marker='s',
        markersize=6,
        linewidth=2,
        label="Actual TSV",
        color='#2C3E50',
        alpha=0.8
    )

    # 绘制 DSET 预测值 (红色圆点)
    plt.plot(
        df["time"],
        df["DSET"],
        marker='o',
        markersize=6,
        linewidth=2,
        linestyle="--",
        label="Predicted DSET",
        color='#E74C3C',
        alpha=0.8
    )

    # 装饰
    plt.axhline(0, color='black', linewidth=1, alpha=0.3)
    plt.xlabel("Time (min)", fontsize=14, fontweight='bold')
    plt.ylabel("Thermal Sensation", fontsize=14, fontweight='bold')
    plt.title("Actual TSV vs. Predicted DSET (Trimmed 60 Rows)", fontsize=16)
    plt.ylim(-3.5, 3.5)
    plt.yticks([-3, -2, -1, 0, 1, 2, 3])
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=12, frameon=True, loc='best')
    plt.tight_layout()

    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.show()


# =========================
# 8. 执行主程序
# =========================
def main():
    print("========== 动态热感觉分析程序 (含数据裁剪) ==========")
    try:
        result_df = process_data(FOUR_NODE_FILE)
        result_df.to_excel(OUTPUT_FILE, index=False)
        print(f"✅ 处理完成，数据已保存。")
        plot_comparison(result_df, OUTPUT_FIG)
    except Exception as e:
        print(f"❌ 出错: {e}")


if __name__ == "__main__":
    main()
