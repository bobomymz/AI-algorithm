import random
import csv

# ========== 参数设置（你可以修改这里）==========
NUM_SAMPLES = 50          # 数据点数量
INPUT_DIM = 3             # 输入维度 (固定为3)
X1_RANGE = (0.0, 1.0)     # 输入 x1 范围
X2_RANGE = (0.0, 1.0)     # 输入 x2 范围
X3_RANGE = (0.0, 1.0)     # 输入 x3 范围
THRESHOLD = 0.1           # 分类阈值
OUTPUT_FILE = "training_data_3d.csv"
# ============================================

def generate_samples(n):
    """生成 n 个 (x1, x2, x3) 和对应的二分类标签"""
    data = []
    for _ in range(n):
        x1 = random.uniform(*X1_RANGE)
        x2 = random.uniform(*X2_RANGE)
        x3 = random.uniform(*X3_RANGE)       # 保证 x3 > 0
        label = 1 if (x1**2 + x2**2 - x3 ) > THRESHOLD else 0
        data.append(([x1, x2, x3], [label]))
    return data

def print_data(data):
    """打印数据到控制台，方便复制"""
    print("生成的数据点 (格式：x1, x2, x3, label)：")
    print("----------------------------------------")
    for i, (inputs, targets) in enumerate(data, 1):
        inp_str = ", ".join(f"{v:.4f}" for v in inputs)
        print(f"#{i:2d}: {inp_str} -> {targets[0]}")

def save_to_csv(data, filename):
    """保存为 CSV 文件（无表头，每行四个值：x1,x2,x3,label）"""
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for inputs, targets in data:
            writer.writerow([f"{v:.4f}" for v in inputs] + [targets[0]])
    print(f"\n已将数据保存到 {filename}")

if __name__ == "__main__":
    random.seed(42)  # 可选：固定随机种子，使每次生成的数据相同
    samples = generate_samples(NUM_SAMPLES)
    print_data(samples)
    save_to_csv(samples, OUTPUT_FILE)
    print(f"\n共生成 {len(samples)} 个样本。")
    print(f"你可以直接复制上面的数字，用神经网络工具的“粘贴数据”导入；")
    print(f"或者使用“导入CSV”功能打开 {OUTPUT_FILE}。")