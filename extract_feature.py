"""从 dataset/数字-名称/ 下的单手照片提取特征。"""

import cv2
import mediapipe as mp
import numpy as np

from gesture import FEATURES, NAMES, ROOT, finger_distance_feature


def main():
    dataset = ROOT / "dataset"
    features, labels = [], []
    with mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5
    ) as hands:
        for label in range(len(NAMES)):
            for folder in sorted(dataset.glob(f"{label:03d}-*")):
                if not folder.is_dir():
                    continue
                files = sorted(p for p in folder.iterdir()
                               if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.is_file())
                before = len(features)
                for file in files:
                    raw = np.fromfile(file, dtype=np.uint8)
                    if not raw.size:
                        continue
                    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                    if image is None:
                        continue
                    rgb = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
                    results = hands.process(rgb)
                    if results.multi_hand_landmarks:
                        features.append(finger_distance_feature(results.multi_hand_landmarks[0]))
                        labels.append(label)
                print(f"{folder.name} 提取成功 {len(features) - before}/{len(files)}")
    if not features:
        raise SystemExit("未提取到手势，请检查 dataset 下的目录名和照片内容。")
    np.savez_compressed(FEATURES, X=features, y=labels)


if __name__ == "__main__":
    main()
