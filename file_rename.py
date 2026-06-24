import os
import shutil

def rename_files_in_folders(root_dir):
    """
    批量重命名 video 和 label 文件夹中的文件
    命名规则: 根目录名-001-四位序号 (如: test-001-0001)
    保证 video 和 label 中的文件一一对应
    """
    # 1. 定义子文件夹名称（固定）
    video_folder = os.path.join(root_dir, "video")
    label_folder = os.path.join(root_dir, "label")

    # 检查文件夹是否存在
    if not os.path.exists(video_folder):
        print(f"❌ 错误：未找到视频文件夹 {video_folder}")
        return
    if not os.path.exists(label_folder):
        print(f"❌ 错误：未找到标签文件夹 {label_folder}")
        return

    # 2. 获取根目录名称（用于命名前缀）
    root_name = os.path.basename(root_dir)
    fixed_part = "001"  # 固定中间部分

    # 3. 获取两个文件夹中的所有文件（按名称排序，保证对应）
    video_files = sorted([f for f in os.listdir(video_folder) if os.path.isfile(os.path.join(video_folder, f))])
    label_files = sorted([f for f in os.listdir(label_folder) if os.path.isfile(os.path.join(label_folder, f))])

    # 提取纯文件名（不带后缀），用于匹配
    video_names = [os.path.splitext(f)[0] for f in video_files]
    label_names = [os.path.splitext(f)[0] for f in label_files]

    # 检查文件是否一一对应（核心安全校验）
    if video_names != label_names:
        print("❌ 错误：video 和 label 文件夹中的文件名不匹配！")
        print(f"视频文件数量: {len(video_files)}, 标签文件数量: {len(label_files)}")
        return

    if len(video_files) == 0:
        print("✅ 文件夹中没有需要重命名的文件")
        return

    # 4. 预览重命名效果（先看效果，不执行操作）
    print("="*50)
    print(f"📁 根目录: {root_name}")
    print(f"📌 重命名规则: {root_name}-{fixed_part}-0001 格式")
    print("="*50)
    print("🔍 预览重命名结果：")

    rename_pairs = []  # 存储所有需要重命名的文件对
    for idx, (video_file, label_file) in enumerate(zip(video_files, label_files), 1):
        # 生成新文件名（不带后缀）
        new_name = f"{root_name}-{fixed_part}-{idx:04d}"
        # 获取文件后缀
        video_ext = os.path.splitext(video_file)[1]
        label_ext = os.path.splitext(label_file)[1]
        # 完整新文件名
        new_video = new_name + video_ext
        new_label = new_name + label_ext

        # 原始路径和目标路径
        old_video_path = os.path.join(video_folder, video_file)
        new_video_path = os.path.join(video_folder, new_video)
        old_label_path = os.path.join(label_folder, label_file)
        new_label_path = os.path.join(label_folder, new_label)

        rename_pairs.append((old_video_path, new_video_path, old_label_path, new_label_path))
        print(f"[{idx:04d}] {video_file} → {new_video}")
        print(f"         {label_file} → {new_label}")
        print("-"*30)

    # 5. 确认是否执行重命名
    while True:
        choice = input("\n✅ 确认执行重命名？(y/n): ").strip().lower()
        if choice in ['y', 'n']:
            break
        print("请输入 y 或 n")

    if choice != 'y':
        print("🚫 已取消重命名操作")
        return

    # 6. 执行重命名
    success_count = 0
    for old_v, new_v, old_l, new_l in rename_pairs:
        try:
            shutil.move(old_v, new_v)
            shutil.move(old_l, new_l)
            success_count += 1
        except Exception as e:
            print(f"❌ 重命名失败: {e}")

    print(f"\n🎉 重命名完成！成功处理 {success_count} 对文件")

# ====================== 使用方法 ======================
if __name__ == "__main__":
    # 【重要】在这里修改为你的目标文件夹路径
    # Windows 示例: TARGET_DIR = r"C:\data\my_dataset"
    # Mac/Linux 示例: TARGET_DIR = "/home/user/data/my_dataset"
    TARGET_DIR = r"D:\pycharm\fish-data\weak"

    # 执行重命名
    rename_files_in_folders(TARGET_DIR)