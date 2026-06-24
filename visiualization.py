import cv2
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

class VideoFishGraphConstructor:
    def __init__(self, knn=4):
        self.knn = knn
        self.eps = 1e-8

    def load_bbox_csv(self, csv_path):
        # 读取无表头CSV：frame,cls,id,x,y,w,h
        df = pd.read_csv(csv_path, header=None)
        frame_data = {}

        for _, row in df.iterrows():
            frame_idx = int(row.iloc[0])
            x = float(row.iloc[3])
            y = float(row.iloc[4])
            w = float(row.iloc[5])
            h = float(row.iloc[6])

            # 计算中心点
            cx = x + w / 2.0
            cy = y + h / 2.0

            if frame_idx not in frame_data:
                frame_data[frame_idx] = []
            frame_data[frame_idx].append([cx, cy])

        for f in frame_data:
            frame_data[f] = np.array(frame_data[f], dtype=np.float32)

        print(f"✅ 成功读取CSV，总帧数：{len(frame_data)}")
        return frame_data

    def compute_adj_knn_gaussian(self, centers):
        """和第一段代码完全一致：高斯相似度 + KNN=4"""
        V = len(centers)
        print(f"当前帧节点数 V = {V}")

        if V <= 1:
            print("节点数不足，无邻接边")
            return np.zeros((V, V)), []

        coords1 = centers[:, np.newaxis, :]
        coords2 = centers[np.newaxis, :, :]
        dif = coords1 - coords2
        dist2 = np.sum(dif ** 2, axis=-1)

        np.fill_diagonal(dist2, np.inf)

        valid = dist2[np.isfinite(dist2)]
        if len(valid) > 0:
            sigma_val = np.sqrt(np.median(valid)) + self.eps
        else:
            sigma_val = 80.0

        # 高斯邻接权重矩阵
        A = np.exp(-dist2 / (2 * (sigma_val ** 2) + self.eps))
        np.fill_diagonal(A, 0.0)

        # KNN稀疏化
        A_sparse = np.zeros_like(A)
        k = min(self.knn, V - 1)
        for i in range(V):
            topk_idx = np.argpartition(-A[i], k)[:k]
            A_sparse[i, topk_idx] = A[i, topk_idx]

        return A_sparse, np.argwhere(A_sparse > 0)

    def visualize_and_save_all_frames(self, csv_path, video_path, output_dir="frame_vis"):
        os.makedirs(output_dir, exist_ok=True)
        frame_data = self.load_bbox_csv(csv_path)
        cap = cv2.VideoCapture(video_path)

        frame_idx = 0
        print("开始逐帧生成邻接可视化...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            centers = frame_data.get(frame_idx, np.empty((0, 2)))
            adj_mat, edges = self.compute_adj_knn_gaussian(centers)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            fig, ax = plt.subplots(figsize=(14, 9))
            ax.imshow(frame_rgb)
            ax.axis('off')

            # ========== 1. 画邻接线：绿色，粗细随邻接权重变化 ==========
            for i, j in edges:
                weight = adj_mat[i, j]
                # 权重映射到线条粗细：0.8 ~ 4.0 之间
                line_w = 0.2 + weight * 4.8
                x1, y1 = centers[i]
                x2, y2 = centers[j]
                ax.plot([x1, x2], [y1, y2],
                        color='#00c851',   # 绿色线条
                        linewidth=line_w,
                        alpha=0.8)

            # ========== 2. 节点：更小圆圈、同绿色 ==========
            for (x, y) in centers:
                circ = Circle(
                    (x, y),
                    radius=6,          # 节点改小
                    color='#00c851',   # 和线条同绿色
                    edgecolor='black',
                    linewidth=1.2,
                    alpha=0.85
                )
                ax.add_patch(circ)

            save_path = os.path.join(output_dir, f"frame_{frame_idx:04d}.png")
            plt.savefig(save_path, dpi=180, bbox_inches='tight', pad_inches=0)
            plt.close()

            frame_idx += 1

        cap.release()
        print(f"\n🎉 完成！共处理 {frame_idx} 帧，图片保存在 {output_dir}")





if __name__ == '__main__':
    # 你只需要改这两个路径
    CSV_PATH = r"D:\pycharm\fish-data\label\medium\medium-001-0001.csv"  # 你的边界框CSV
    VIDEO_PATH = r"D:\pycharm\fish-data\video\medium\medium-001-0001.mp4"  # 你的视频

    constructor = VideoFishGraphConstructor(knn=4)
    constructor.visualize_and_save_all_frames(CSV_PATH, VIDEO_PATH)