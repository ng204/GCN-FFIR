import xml.etree.ElementTree as ET
import numpy as np
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# -------------------------- 1. 配置参数（需根据你的实际路径修改）--------------------------
LABEL_CSV_PATH = "fish_action_labels.csv"  # 动作类别标注文件
VIDEO_DIR = "你的视频文件夹路径"  # 如 "D:/文件/硕/研一/1/videos"
XML_DIR = "D:/文件/硕/研一/1/img"  # XML 文件所在文件夹（和图片同路径）
SAVE_NPZ_PATH = "fish_swarm_data.npz"  # 输出的 .npz 文件路径
COORD_DIM = 2  # 特征维度：鱼的中心点 (x,y) → 2 维
USE_FISH_TYPE = False  # 是否用 <name> 标签（left/mid）作为额外特征（False 则仅用坐标）

# -------------------------- 2. 读取动作类别标签 --------------------------
label_df = pd.read_csv(LABEL_CSV_PATH)
# 构建 视频文件名→类别编号 的映射（假设视频文件名和 XML 前缀一致，如 0037.jpg 对应 fish_001.mp4）
# 注意：需确保 XML 文件的前缀（如 0037）能对应到视频文件名（如 fish_001.mp4 对应所有 00xx.jpg）
# 若 XML 按视频分文件夹，需修改此处映射逻辑，以下是“单文件夹 XML 对应多视频”的通用处理
video_name_to_label = dict(zip(label_df["视频文件名"], label_df["动作类别编号"]))
# 示例：假设视频 fish_001.mp4 对应 XML 文件名前缀为 0001-0050，需手动补充映射，或按视频分 XML 文件夹

# 简化处理：假设每个视频对应一个 XML 子文件夹（推荐！）
# 若 XML 已按视频分文件夹（如 XML_DIR/fish_001/0037.jpg.xml），则用以下映射：
video_names = [f for f in os.listdir(VIDEO_DIR) if f.endswith((".mp4", ".avi"))]
video_id_to_label = {
    video.split(".")[0]: video_name_to_label[video]  # 如 "fish_001" → 0
    for video in video_names
}

# -------------------------- 3. 统计所有帧的最大鱼数 K_max --------------------------
K_max = 0  # 所有帧中最多鱼的数量（用于统一节点数）
# 遍历所有视频的 XML 文件夹
for video_id in video_id_to_label.keys():
    video_xml_dir = os.path.join(XML_DIR, video_id)  # 每个视频的 XML 子文件夹
    if not os.path.exists(video_xml_dir):
        print(f"警告：未找到 {video_id} 对应的 XML 文件夹，跳过")
        continue
    # 遍历该视频的所有 XML 文件
    xml_files = [f for f in os.listdir(video_xml_dir) if f.endswith(".xml")]
    for xml_file in xml_files:
        tree = ET.parse(os.path.join(video_xml_dir, xml_file))
        root = tree.getroot()
        fish_num = len(root.findall("object"))  # 统计当前帧的鱼数
        if fish_num > K_max:
            K_max = fish_num
print(f"所有帧中最大鱼数：K_max = {K_max}")  # 假设输出 K_max=10

# -------------------------- 4. 解析 XML 生成视频级特征 --------------------------
x_list = []  # 存储所有视频的特征：(N, T_max, K_max×D)，N=视频数，T_max=最大帧数，D=特征维度
y_list = []  # 存储所有视频的类别标签

for video_id, label in video_id_to_label.items():
    video_xml_dir = os.path.join(XML_DIR, video_id)
    if not os.path.exists(video_xml_dir):
        continue
    # 按帧号排序 XML 文件（关键：确保时间顺序）
    xml_files = sorted(
        [f for f in os.listdir(video_xml_dir) if f.endswith(".xml")],
        key=lambda x: int(x.split(".")[0].split("_")[-1])  # 假设 XML 文件名如 "frame_0037.xml" 或 "0037.xml"
    )
    if not xml_files:
        print(f"警告：{video_id} 无 XML 文件，跳过")
        continue

    frame_data_list = []  # 存储当前视频的所有帧特征
    for xml_file in xml_files:
        tree = ET.parse(os.path.join(video_xml_dir, xml_file))
        root = tree.getroot()
        fish_objects = root.findall("object")  # 所有鱼的标注

        # 提取当前帧每条鱼的特征
        fish_features = []
        for fish in fish_objects:
            # 提取边界框，计算中心点坐标 (x, y)
            bndbox = fish.find("bndbox")
            xmin = float(bndbox.find("xmin").text)
            xmax = float(bndbox.find("xmax").text)
            ymin = float(bndbox.find("ymin").text)
            ymax = float(bndbox.find("ymax").text)
            x_center = (xmin + xmax) / 2.0
            y_center = (ymin + ymax) / 2.0
            feature = [x_center, y_center]  # 基础坐标特征

            # 可选：添加鱼的类型（left/mid）作为独热编码特征
            if USE_FISH_TYPE:
                fish_type = fish.find("name").text  # left/mid
                # 假设只有 left/mid 两种类型，转换为独热编码（可扩展更多类型）
                type_onehot = [1, 0] if fish_type == "left" else [0, 1]
                feature.extend(type_onehot)  # 特征变为 (x,y,1,0) 或 (x,y,0,1)

            fish_features.append(feature)

        # 统一当前帧鱼数为 K_max：不足补0，多余裁剪
        D = len(fish_features[0]) if fish_features else COORD_DIM + (2 if USE_FISH_TYPE else 0)
        current_K = len(fish_features)
        if current_K < K_max:
            # 补虚拟鱼：特征全为0
            pad = np.zeros((K_max - current_K, D), dtype=np.float32)
            fish_features = np.concatenate([fish_features, pad], axis=0)
        else:
            # 裁剪：保留前 K_max 条鱼
            fish_features = fish_features[:K_max]

        # 单帧特征展平为 1D 数组（K_max × D）
        frame_data = np.array(fish_features, dtype=np.float32).flatten()
        frame_data_list.append(frame_data)

    # 统一当前视频的帧数为 T_max（后续统一，此处先存储原始帧数）
    video_feature = np.stack(frame_data_list, axis=0)  # (T, K_max×D)，T为当前视频帧数
    x_list.append(video_feature)
    y_list.append(label)

# -------------------------- 5. 统一所有视频的帧数 T_max --------------------------
T_max = max([x.shape[0] for x in x_list])  # 所有视频的最大帧数
x_padded = []
for x in x_list:
    T = x.shape[0]
    if T < T_max:
        # 末尾补0帧
        pad = np.zeros((T_max - T, x.shape[1]), dtype=np.float32)
        x_padded.append(np.concatenate([x, pad], axis=0))
    else:
        # 裁剪前 T_max 帧
        x_padded.append(x[:T_max, :])

# 最终特征和标签数组
x_all = np.stack(x_padded, axis=0)  # (N, T_max, K_max×D)，N=有效视频数
y_all = np.array(y_list, dtype=np.int8)  # (N,)

# -------------------------- 6. 划分训练/测试集，生成 .npz 文件 --------------------------
# 划分 8:2 训练集/测试集
x_train, x_test, y_train, y_test = train_test_split(
    x_all, y_all, test_size=0.2, random_state=42, stratify=y_all  # 保持类别分布
)

# 转换标签为 one-hot 编码（适配 Feeder 要求）
C = len(np.unique(y_all))  # 动作类别总数
y_train_onehot = np.eye(C)[y_train]  # (N_train, C)
y_test_onehot = np.eye(C)[y_test]  # (N_test, C)

# 保存为 .npz 文件
np.savez_compressed(
    SAVE_NPZ_PATH,
    x_train=x_train,
    y_train=y_train_onehot,
    x_test=x_test,
    y_test=y_test_onehot
)

print(f"成功生成 .npz 文件：{SAVE_NPZ_PATH}")
print(f"训练集特征形状：{x_train.shape}（视频数×最大帧数×（最大鱼数×特征维度））")
print(f"测试集特征形状：{x_test.shape}")
print(f"动作类别数：{C}")