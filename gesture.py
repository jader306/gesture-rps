"""手势特征、分类器和石头剪刀布规则。"""

from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "gesture_detector.npz"
FEATURES = ROOT / "features.npz"
NAMES = ("石头", "一", "剪刀", "三", "四", "布", "六", "七", "八", "九")
BEATS = {0: 2, 2: 5, 5: 0}


def winner(first, second):
    """返回胜方编号，平局返回 0，出拳无效返回 None。"""
    if first not in BEATS or second not in BEATS:
        return None
    if first == second:
        return 0
    return 1 if BEATS[first] == second else 2


def finger_distance_feature(hand_landmarks):
    """用掌根到五个指根的距离之和归一化相邻指尖间距。"""
    points = np.asarray([(p.x, p.y, p.z) for p in hand_landmarks.landmark])
    scale = sum(np.linalg.norm(points[i] - points[0]) for i in (1, 5, 9, 13, 17))
    if scale == 0:
        raise ValueError("手部关键点重合，无法计算特征")
    tips = points[[4, 8, 12, 16, 20, 4]]
    return np.linalg.norm(np.diff(tips, axis=0), axis=1) / scale


def load_model(path=MODEL):
    with np.load(path, allow_pickle=False) as data:
        return KNeighborsClassifier(n_neighbors=5).fit(data["X"], data["y"])
