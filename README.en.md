# Gesture RPS · A Webcam Referee for Rock, Paper, Scissors

[简体中文](README.md) · **English**

Play rock, paper, scissors in front of a single webcam. Gesture RPS labels each player's hand and shows who wins in real time. Playing solo? Use both hands to try a match, or hold up one hand to explore all ten gestures.

| Left side of the screen · Player 1 🔴 | Right side of the screen · Player 2 🔵 | Result |
| --- | --- | --- |
| ✊ Rock | ✌️ Scissors | Player 1 wins |
| ✌️ Scissors | ✊ Rock | Player 2 wins |
| 🖐️ Paper | 🖐️ Paper | Draw |

The app assigns player numbers by wrist position in each frame. If you switch sides, the numbers switch too. The app displays a result only when both hands show rock, paper, or scissors. For other gestures, it shows the labels alone.

## Quick start

The repository includes a trained model. Use 64-bit Python 3.10 and run these commands in Windows PowerShell.

```powershell
git clone https://github.com/jader306/gesture-rps.git
cd gesture-rps
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe gesture_detector.py
```

Keep your wrists and fingertips in view and leave some space between the two hands. Press **Esc** or **Q** to quit. The app processes video locally and never saves or uploads it.

- The default camera index is 0. To try an external webcam, append `--camera 1` to the launch command.
- The app uses Chinese labels when it finds a supported Chinese font and falls back to English otherwise. To specify a font, append `--font "C:\Windows\Fonts\msyh.ttc"`.
- Use a fresh virtual environment to avoid conflicts between OpenCV packages that share the `cv2` module.

## How it works

MediaPipe Hands tracks 21 landmarks on each hand. The app measures the distance between each pair of adjacent fingertips, then completes the loop from the little finger to the thumb. To account for hand size, it divides each distance by the sum of the five distances from the wrist to the base of each finger.

The [classifier](gesture.py) predicts a gesture from the five nearest neighbors. The bundled `gesture_detector.npz` contains 1,122 labeled samples from the original model, each with five measurements. At startup, scikit-learn builds a search index from these samples. The original training photos are excluded.

| Class ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gesture | Rock | One | Scissors | Three | Four | Paper | Six | Seven | Eight | Nine |

## Train with your own photos

Create a `dataset` folder in the project root. Use one hand per JPG, JPEG, or PNG image. Group photos by gesture in folders such as `dataset/000-rock/`, `dataset/002-scissors/`, and `dataset/005-paper/`. Start each folder name with the three-digit class ID and a hyphen.

Include at least five photos per class in which MediaPipe can detect the hand. Vary the lighting, camera angle, and hand shape.

The first command creates `features.npz`. The second **overwrites the bundled model**. Back up `gesture_detector.npz` first if you want to keep it.

```powershell
.\.venv\Scripts\python.exe extract_feature.py
.\.venv\Scripts\python.exe train_gesture_classifier.py
```

The training script reserves 25% of the samples for validation, preserving class proportions. Reported accuracy covers only images with detected hand landmarks. If you train on rock, paper, and scissors alone, the classifier will assign every detected hand to one of those three classes.

## Tests

Run `.\.venv\Scripts\python.exe -m unittest -v` to check all nine matchups, invalid gestures, and model loading. The tests run without a webcam.

## License

[MIT](LICENSE)
