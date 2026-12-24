"""摄像头实时手势识别与双人猜拳。"""

import argparse
import os
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gesture import NAMES, ROOT, finger_distance_feature, load_model, winner

COLORS = ((255, 70, 70), (60, 155, 255))  # RGB
ENGLISH = ("Rock", "1", "Scissors", "3", "4", "Paper", "6", "7", "8", "9")


def find_font(custom=None):
    if custom:
        return ImageFont.truetype(custom, 30)
    for path in (
        ROOT / "simhei.ttf",
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(str(path), 30)
    return None


def annotate(frame, landmarks, model, font):
    # 按画面中手腕的横坐标编号，避免检测顺序变化导致两位玩家对调。
    hands = sorted(landmarks or [], key=lambda hand: hand.landmark[0].x)
    labels = model.predict([finger_distance_feature(h) for h in hands]) if hands else []
    drawing = mp.solutions.drawing_utils
    for hand, color in zip(hands, COLORS):
        spec = drawing.DrawingSpec(color=color[::-1], thickness=2, circle_radius=3)
        drawing.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS, spec, spec)

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)

    def line(row, text, color="white"):
        draw.text((10, 8 + row * 40), text, fill=color, font=font or ImageFont.load_default(24),
                  stroke_width=2, stroke_fill="black")

    if not hands:
        line(0, "未检测到手势" if font else "No hands detected")
    for index, label in enumerate(labels):
        text = f"玩家 {index + 1}：{NAMES[label]}" if font else f"P{index + 1}: {ENGLISH[label]}"
        line(index, text, COLORS[index])
    if len(labels) == 2:
        result = winner(*labels)
        if result == 0:
            line(2, "平局！" if font else "Draw!")
        elif result is not None:
            line(2, f"玩家 {result} 获胜！" if font else f"P{result} wins!", COLORS[result - 1])
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    parser.add_argument("--font", help="中文字体文件路径")
    args = parser.parse_args()
    font = find_font(args.font)
    model = load_model()
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise SystemExit("无法打开摄像头，请检查权限或尝试 --camera 1")
        with mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=2,
            min_detection_confidence=0.6, min_tracking_confidence=0.4,
        ) as hands:
            while True:
                success, frame = cap.read()
                if not success:
                    raise SystemExit("无法读取摄像头画面")
                results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image = annotate(frame, results.multi_hand_landmarks, model, font)
                cv2.imshow("Gesture RPS", image)
                if cv2.waitKey(5) & 0xFF in (27, ord("q")):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
