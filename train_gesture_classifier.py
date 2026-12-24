"""划分训练集和验证集，评估五近邻分类器并保存训练样本。"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from gesture import FEATURES, MODEL


def main():
    if not FEATURES.exists():
        raise SystemExit("请先运行 python extract_feature.py")
    with np.load(FEATURES, allow_pickle=False) as data:
        x, y = data["X"], data["y"]
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or counts.min() < 5:
        raise SystemExit("至少需要两类手势，每类至少 5 条有效特征。")
    train_x, val_x, train_y, val_y = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )
    model = KNeighborsClassifier(n_neighbors=5).fit(train_x, train_y)
    print(f"成功提取关键点的样本中，验证集分类准确率为 {model.score(val_x, val_y):.2%}")
    np.savez_compressed(MODEL, X=train_x, y=train_y)
    print(f"已保存 {MODEL.name}，共 {len(train_y)} 条训练样本。")


if __name__ == "__main__":
    main()
