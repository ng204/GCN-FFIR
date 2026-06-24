# 配置：把这里改成你的文件路径
file_path = "./train_test_files/train_list.txt"  # 例如："C:/files/data.txt"

try:
    # 1. 读取文件内容（支持中文，不乱码）
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 2. 替换 \ 为 /
    new_content = content.replace("\\", "/")

    # 3. 写回原文件（如果不想覆盖原文件，可改成 new_file.txt）
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(new_content)

    print("✅ 替换完成！所有 \\ 已换成 /")

except FileNotFoundError:
    print(f"❌ 找不到文件：{file_path}")
except Exception as e:
    print(f"❌ 出错了：{e}")