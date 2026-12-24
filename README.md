# Gesture RPS · 手势识别与石头剪刀布裁判

**简体中文** · [English](README.en.md)

两个人站在同一个摄像头前，各伸出一只手，程序就会在画面里标出双方的手势和胜负。一个人也可以用双手试玩，或伸出一只手测试十种手势。

| 画面左侧 · 玩家 1 🔴 | 画面右侧 · 玩家 2 🔵 | 判定 |
| --- | --- | --- |
| ✊ 石头 | ✌️ 剪刀 | 玩家 1 获胜 |
| ✌️ 剪刀 | ✊ 石头 | 玩家 2 获胜 |
| 🖐️ 布 | 🖐️ 布 | 平局 |

玩家编号按画面中手腕的位置从左到右分配。交换位置后，编号也会交换。程序逐帧判断，双方都出石头、剪刀或布时才显示结果。其他手势只显示名称。

## 快速开始

仓库自带分类模型，可直接运行。推荐使用 64 位 Python 3.10。以下命令适用于 Windows PowerShell。

```powershell
git clone https://github.com/jader306/gesture-rps.git
cd gesture-rps
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe gesture_detector.py
```

打开摄像头后，让手腕和五个指尖完整入镜，两只手尽量分开。按 **Esc** 或 **Q** 退出。画面在本机处理，程序不会保存或上传视频。

- 默认使用编号为 0 的摄像头。使用外接摄像头时，可在启动命令末尾加上 `--camera 1`。
- 程序自动查找常用中文字体。找不到时显示英文，也可用 `--font "C:\Windows\Fonts\msyh.ttc"` 指定本机字体。
- 请在独立虚拟环境里安装依赖，避免多个 OpenCV 包共用同一个 `cv2` 模块。

## 识别原理

MediaPipe Hands 为每只手提取 21 个关键点。程序依次计算拇指、食指、中指、无名指、小指之间的指尖距离，再计算小指到拇指的距离。将这五个距离除以手腕到五个指根的距离之和，可以减小手掌大小对分类的影响。

[分类器](gesture.py)使用五近邻算法。随附的 `gesture_detector.npz` 保存了原模型的 1,122 条五维特征和对应标签，启动时由 scikit-learn 建立近邻索引。原始训练照片未随仓库发布。

| 编号 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 手势 | 石头 | 一 | 剪刀 | 三 | 四 | 布 | 六 | 七 | 八 | 九 |

## 用自己的照片训练

在项目根目录创建 `dataset`，每张图片只放一只手。按三位编号和短横线建立子目录，例如 `dataset/000-rock/`、`dataset/002-scissors/` 和 `dataset/005-paper/`。支持 JPG、JPEG 和 PNG。每类至少需要 5 张能提取到关键点的照片，建议覆盖不同角度、光线和手型。

下面的命令会生成 `features.npz`，然后**覆盖随附模型**。如需保留原模型，请先备份 `gesture_detector.npz`。

```powershell
.\.venv\Scripts\python.exe extract_feature.py
.\.venv\Scripts\python.exe train_gesture_classifier.py
```

训练脚本按类别分层抽取 25% 的样本用于验证。输出的分类准确率只统计成功提取关键点的图片。只训练三种出拳手势时，其他手势也会被归入这三类。

## 测试

运行 `.\.venv\Scripts\python.exe -m unittest -v` 可检查九种对局、无效手势和模型加载。测试无需摄像头。

## 许可证

[MIT](LICENSE)
