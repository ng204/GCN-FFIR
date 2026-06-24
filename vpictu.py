import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.animation import FuncAnimation
from mpl_toolkits.axes_grid1 import make_axes_locatable


def plot_single_frame_adj_heatmap(adj_mat, frame_idx=0, save_path=None, title=None):
    """
    绘制 单帧 群体交互邻接矩阵热力图
    adj_mat: (V, V) 一帧的邻接矩阵
    """
    V = adj_mat.shape[0]
    plt.figure(figsize=(8, 6))

    # 使用热力图绘制
    ax = sns.heatmap(adj_mat, cmap="jet", vmin=0, vmax=np.max(adj_mat),
                     square=True, annot=False, cbar=True)

    # 标题与标签
    if title is None:
        title = f"Frame {frame_idx} | Group Interaction Adjacency"
    plt.title(title, fontsize=12)
    plt.xlabel("Target Node j")
    plt.ylabel("Source Node i")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.show()


def plot_multi_frame_adj(adj_sequence, num_frames=5, save_dir="./adj_heatmaps"):
    """
    绘制 多帧热力图（均匀采样）
    adj_sequence: (T, V, V)
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    T = adj_sequence.shape[0]
    step = max(1, T // num_frames)

    for t in range(0, T, step):
        mat = adj_sequence[t]
        plot_single_frame_adj_heatmap(
            mat, frame_idx=t,
            save_path=f"{save_dir}/frame_{t:03d}.png"
        )


def plot_adj_animation(adj_sequence, save_path="adj_animation.gif", interval=200):
    """
    生成 动态热力图动画（随时间变化的群体交互）
    """
    T, V, _ = adj_sequence.shape
    fig, ax = plt.subplots(figsize=(7, 6))

    # 初始化图像
    im = ax.imshow(adj_sequence[0], cmap="jet", vmin=0, vmax=np.max(adj_sequence))
    ax.set_title("Frame 0")
    ax.set_xlabel("Target j")
    ax.set_ylabel("Source i")

    # 色条
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = fig.colorbar(im, cax=cax)

    def update(frame):
        im.set_data(adj_sequence[frame])
        ax.set_title(f"Frame {frame}")
        return [im]

    ani = FuncAnimation(fig, update, frames=T, interval=interval, blit=True)
    ani.save(save_path, dpi=150, writer='pillow')
    plt.close()
    print(f"动画已保存：{save_path}")


if __name__ == '__main__':
    # 加载你生成好的邻接矩阵文件
    data = np.load("./fish_dataset/train_group.npz", allow_pickle=True)
    adj_all = data['adj']  # (N, T, V, V)

    # 取第 0 号样本
    sample_adj = adj_all[0]  # (T, V, V)
    T, V, _ = sample_adj.shape

    print(f"样本帧数：{T} | 节点数：{V}")

    # ====================== 可视化 ======================
    # 1. 画第 0 帧热力图
    plot_single_frame_adj_heatmap(sample_adj[0], frame_idx=0)

    # 2. 画多帧（均匀抽5张）
    plot_multi_frame_adj(sample_adj, num_frames=5)

    # 3. 生成动态动画（推荐！）
    plot_adj_animation(sample_adj, save_path="group_interaction.gif")