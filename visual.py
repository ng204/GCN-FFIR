import xml.etree.ElementTree as ET
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

class FishGraphConstructor:
    def __init__(self, distance_threshold=150):
        self.distance_threshold = distance_threshold

    def parse_xml(self, xml_path):
        tree = ET.parse(xml_path)
        root = tree.getroot()

        fish_data = []
        img_width = int(root.find('size/width').text)
        img_height = int(root.find('size/height').text)

        for obj in root.findall('object'):
            bndbox = obj.find('bndbox')
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)
            center_x = (xmin + xmax) / 2
            center_y = (ymin + ymax) / 2
            fish_data.append({
                'center': (center_x, center_y),
                'bndbox': (xmin, ymin, xmax, ymax)
            })
        return fish_data, (img_width, img_height)

    def build_adjacency(self, fish_centers):
        num_fish = len(fish_centers)
        adj_matrix = np.zeros((num_fish, num_fish), dtype=int)
        edges = []

        for i in range(num_fish):
            for j in range(i + 1, num_fish):
                center_i = fish_centers[i]
                center_j = fish_centers[j]
                distance = np.sqrt((center_i[0] - center_j[0])**2 + (center_i[1] - center_j[1])** 2)
                if distance < self.distance_threshold:
                    adj_matrix[i][j] = 1
                    adj_matrix[j][i] = 1
                    edges.append((i, j))
        return adj_matrix, edges

    def visualize_graph(self, img_path, fish_data, edges, save_path='fish_graph_visualization.png'):
        # 读取图像并转换格式
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图像文件：{img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 设置画布
        fig, ax = plt.subplots(1, 1, figsize=(15, 10))
        ax.imshow(img)
        ax.axis('off')

        fish_centers = [fish['center'] for fish in fish_data]

        # 绘制边（白色、加粗、高透明度，确保清晰可见）
        for (i, j) in edges:
            x1, y1 = fish_centers[i]
            x2, y2 = fish_centers[j]
            ax.plot([x1, x2], [y1, y2], color='white', linewidth=3, alpha=0.9)  # 白色线条+加粗+高透明度

        # 绘制节点（统一深灰色，无类别区分，清晰醒目）
        for fish in fish_data:
            x, y = fish['center']
            circle = Circle(
                (x, y),
                radius=10,
                color='#444444',  # 统一深灰色节点
                alpha=0.9,
                edgecolor='white',  # 白色边框增强对比
                linewidth=1.5
            )
            ax.add_patch(circle)

        # 保存并显示
        plt.tight_layout(pad=0)
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        print(f'可视化结果已保存至：{save_path}')

    def run(self, xml_path, img_path, save_visualization=True):
        try:
            fish_data, img_size = self.parse_xml(xml_path)
            num_fish = len(fish_data)
            print(f'解析到 {num_fish} 条鱼')
            print(f'图像尺寸：宽{img_size[0]} × 高{img_size[1]}')

            if num_fish == 0:
                print('未检测到鱼的标注信息，程序退出')
                return None, None, None

            fish_centers = [fish['center'] for fish in fish_data]
            adj_matrix, edges = self.build_adjacency(fish_centers)
            print(f'生成 {len(edges)} 条边连接（距离阈值：{self.distance_threshold}像素）')
            print(f'邻接矩阵形状：{adj_matrix.shape}')

            if save_visualization:
                self.visualize_graph(img_path, fish_data, edges)

            return adj_matrix, edges, fish_data

        except Exception as e:
            print(f'程序运行出错：{str(e)}')
            return None, None, None

# 运行示例
if __name__ == '__main__':
    XML_PATH = r'D:\mamba_data\xml\0002.xml'  # 替换为你的XML路径
    IMG_PATH = r'D:\mamba_data\img\0002.jpg'  # 替换为你的图像路径

    # 调整距离阈值（根据鱼群密度）
    constructor = FishGraphConstructor(distance_threshold=180)
    adj_matrix, edges, fish_data = constructor.run(
        xml_path=XML_PATH,
        img_path=IMG_PATH,
        save_visualization=True
    )