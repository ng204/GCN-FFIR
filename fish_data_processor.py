#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
鱼群行为数据处理脚本
功能：复刻骨骼数据处理逻辑，对鱼群标注CSV文件进行加载、筛选降噪、标准化、帧对齐、数据划分
输出：标准化的鱼群数据集（npz格式），可直接用于后续模型训练
作者：自动生成（基于骨骼数据处理逻辑适配）
日期：2025年
"""

import pandas as pd
import numpy as np
import os
import logging
import argparse
from sklearn.model_selection import train_test_split


def init_logger(save_dir):
    """
    初始化日志记录器（复刻骨骼数据处理的日志逻辑）
    :param save_dir: 日志保存目录
    :return: 日志记录器对象
    """
    logger = logging.getLogger('fish_data_processing')
    logger.setLevel(logging.INFO)
    logger.propagate = False  # 避免重复打印
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_formatter)
    
    # 文件处理器
    file_handler = logging.FileHandler(os.path.join(save_dir, 'processing_log.log'), encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger


def load_fish_data(csv_path, logger):
    """
    加载鱼群CSV数据，整理为结构化格式
    对应骨骼数据的get_raw_bodies_data函数
    :param csv_path: CSV文件路径
    :param logger: 日志记录器
    :return: 帧-鱼数据字典、原始DataFrame
    """
    try:
        # 读取CSV并指定标准字段名（基于用户提供的CSV格式）
        df = pd.read_csv(
            csv_path,
            names=['frame_id', 'class', 'fish_id', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h'],
            encoding='utf-8'
        )
        
        # 数据类型转换与基础校验
        df['frame_id'] = df['frame_id'].astype(int)
        df['fish_id'] = df['fish_id'].astype(int)
        
        # 检查必要字段是否存在
        required_cols = ['frame_id', 'fish_id', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"CSV文件缺少必要字段，需包含：{required_cols}")
        
        # 按帧号分组，构建帧-鱼数据结构
        frame_fish_data = {}
        for frame_id, frame_group in df.groupby('frame_id'):
            fish_dict = {}
            for _, row in frame_group.iterrows():
                fish_id = row['fish_id']
                # 存储边界框数据（可扩展特征点、行为标签等）
                fish_dict[fish_id] = {
                    'original_bbox': np.array([
                        row['bbox_x'], row['bbox_y'], row['bbox_w'], row['bbox_h']
                    ], dtype=np.float32),
                    'fish_id': fish_id,
                    'frame_id': frame_id
                }
            frame_fish_data[frame_id] = fish_dict
        
        # 日志记录加载结果
        total_frames = len(frame_fish_data)
        total_fish = df['fish_id'].nunique()
        total_records = len(df)
        logger.info(f"数据加载完成：")
        logger.info(f"  - 总标注记录数：{total_records}")
        logger.info(f"  - 有效帧数：{total_frames}")
        logger.info(f"  - 涉及鱼数量：{total_fish}")
        logger.info(f"  - 帧号范围：{min(frame_fish_data.keys())} ~ {max(frame_fish_data.keys())}")
        
        return frame_fish_data, df
    
    except Exception as e:
        logger.error(f"数据加载失败：{str(e)}", exc_info=True)
        raise


def denoise_fish_data(frame_fish_data, raw_df, logger, min_frames_per_fish=5, max_bbox_size=2000):
    """
    鱼群数据筛选降噪（对应骨骼数据的denoising_bodies_data函数）
    1. 过滤标注帧数过少的鱼
    2. 过滤异常边界框（尺寸为0、超大规模等）
    3. 标记无效帧（无有效鱼数据的帧）
    :param frame_fish_data: 帧-鱼数据字典
    :param raw_df: 原始DataFrame
    :param logger: 日志记录器
    :param min_frames_per_fish: 单条鱼的最小标注帧数阈值
    :param max_bbox_size: 边界框最大面积阈值（过滤异常大框）
    :return: 降噪后的帧-鱼数据字典、有效鱼ID列表
    """
    logger.info("开始数据降噪处理...")
    
    # 步骤1：统计每条鱼的标注帧数，过滤帧数不足的鱼
    fish_frame_count = raw_df['fish_id'].value_counts()
    valid_fish_ids = fish_frame_count[fish_frame_count >= min_frames_per_fish].index.tolist()
    invalid_fish_ids = fish_frame_count[fish_frame_count < min_frames_per_fish].index.tolist()
    
    logger.info(f"鱼数量筛选：")
    logger.info(f"  - 原始鱼数量：{len(fish_frame_count)}")
    logger.info(f"  - 有效鱼数量：{len(valid_fish_ids)}")
    logger.info(f"  - 过滤鱼数量：{len(invalid_fish_ids)}")
    if invalid_fish_ids:
        logger.info(f"  - 过滤的鱼ID：{sorted(invalid_fish_ids)}")
    
    # 步骤2：逐帧处理，过滤异常数据
    denoised_frame_data = {}
    invalid_frames = []
    abnormal_bbox_records = []
    
    for frame_id, fish_dict in frame_fish_data.items():
        valid_fish_dict = {}
        
        for fish_id, fish_data in fish_dict.items():
            # 过滤条件1：鱼ID不在有效列表中
            if fish_id not in valid_fish_ids:
                continue
            
            # 过滤条件2：边界框数据异常
            bbox = fish_data['original_bbox']
            bbox_x, bbox_y, bbox_w, bbox_h = bbox
            
            # 检查边界框尺寸有效性
            if bbox_w <= 0 or bbox_h <= 0:
                abnormal_bbox_records.append(f"帧{frame_id}鱼{fish_id}：边界框尺寸为0（w={bbox_w}, h={bbox_h}）")
                continue
            
            # 检查边界框面积有效性
            bbox_area = bbox_w * bbox_h
            if bbox_area > max_bbox_size:
                abnormal_bbox_records.append(f"帧{frame_id}鱼{fish_id}：边界框面积过大（{bbox_area} > {max_bbox_size}）")
                continue
            
            # 检查边界框坐标合理性（避免负坐标）
            if bbox_x < 0 or bbox_y < 0:
                abnormal_bbox_records.append(f"帧{frame_id}鱼{fish_id}：边界框坐标为负（x={bbox_x}, y={bbox_y}）")
                continue
            
            # 保留有效鱼数据
            valid_fish_dict[fish_id] = fish_data
        
        # 步骤3：标记无有效鱼的帧
        if len(valid_fish_dict) == 0:
            invalid_frames.append(frame_id)
            continue
        
        denoised_frame_data[frame_id] = valid_fish_dict
    
    # 日志记录异常数据
    if abnormal_bbox_records:
        logger.warning(f"发现{len(abnormal_bbox_records)}个异常边界框：")
        for record in abnormal_bbox_records[:10]:  # 只打印前10个，避免日志过长
            logger.warning(f"  - {record}")
        if len(abnormal_bbox_records) > 10:
            logger.warning(f"  - ...（省略{len(abnormal_bbox_records)-10}条记录）")
    
    # 日志记录无效帧
    logger.info(f"帧筛选结果：")
    logger.info(f"  - 原始帧数：{len(frame_fish_data)}")
    logger.info(f"  - 有效帧数：{len(denoised_frame_data)}")
    logger.info(f"  - 无效帧数：{len(invalid_frames)}")
    if invalid_frames:
        logger.info(f"  - 无效帧ID：{sorted(invalid_frames[:10])}...（省略{len(invalid_frames)-10}个）" if len(invalid_frames) > 10 else f"  - 无效帧ID：{sorted(invalid_frames)}")
    
    return denoised_frame_data, valid_fish_ids


def normalize_fish_data(denoised_frame_data, raw_df, valid_fish_ids, logger):
    """
    鱼群数据标准化（对应骨骼数据的seq_translation+frame_translation函数）
    1. 空间归一化：边界框坐标转换为相对画面尺寸的比例
    2. 体型归一化：边界框尺寸转换为相对平均体型的比例
    :param denoised_frame_data: 降噪后的帧-鱼数据字典
    :param raw_df: 原始DataFrame
    :param valid_fish_ids: 有效鱼ID列表
    :param logger: 日志记录器
    :return: 标准化后的帧-鱼数据字典、画面尺寸、平均体型
    """
    logger.info("开始数据标准化处理...")
    
    # 步骤1：计算画面尺寸（基于所有有效边界框的最大范围）
    valid_df = raw_df[raw_df['fish_id'].isin(valid_fish_ids)]
    max_x = valid_df['bbox_x'].max() + valid_df['bbox_w'].max()
    max_y = valid_df['bbox_y'].max() + valid_df['bbox_h'].max()
    frame_size = np.array([max_x, max_y], dtype=np.float32)
    
    # 步骤2：计算有效鱼的平均体型
    avg_width = valid_df['bbox_w'].mean()
    avg_height = valid_df['bbox_h'].mean()
    avg_size = np.array([avg_width, avg_height], dtype=np.float32)
    
    logger.info(f"标准化参数计算结果：")
    logger.info(f"  - 画面尺寸（宽×高）：{max_x:.0f} × {max_y:.0f}")
    logger.info(f"  - 平均体型（宽×高）：{avg_width:.1f} × {avg_height:.1f}")
    
    # 步骤3：逐帧逐鱼进行标准化
    normalized_frame_data = {}
    for frame_id, fish_dict in denoised_frame_data.items():
        normalized_fish_dict = {}
        
        for fish_id, fish_data in fish_dict.items():
            bbox = fish_data['original_bbox'].copy()
            bbox_x, bbox_y, bbox_w, bbox_h = bbox
            
            # 空间归一化：x/y坐标相对画面尺寸
            norm_x = bbox_x / frame_size[0] if frame_size[0] != 0 else 0.0
            norm_y = bbox_y / frame_size[1] if frame_size[1] != 0 else 0.0
            
            # 体型归一化：w/h相对平均体型
            norm_w = bbox_w / avg_size[0] if avg_size[0] != 0 else 0.0
            norm_h = bbox_h / avg_size[1] if avg_size[1] != 0 else 0.0
            
            # 存储标准化后的数据
            normalized_fish_dict[fish_id] = {
                'original_bbox': fish_data['original_bbox'],
                'normalized_bbox': np.array([norm_x, norm_y, norm_w, norm_h], dtype=np.float32),
                'fish_id': fish_id,
                'frame_id': frame_id
            }
        
        normalized_frame_data[frame_id] = normalized_fish_dict
    
    logger.info("数据标准化完成：所有边界框已转换为相对比例")
    return normalized_frame_data, frame_size, avg_size


def align_fish_frames(normalized_frame_data, valid_fish_ids, logger):
    """
    帧长度对齐（对应骨骼数据的align_frames函数）
    将所有帧的鱼数据整理为固定维度的数组：(总帧数, 最大鱼数, 4)
    空白位置用0填充
    :param normalized_frame_data: 标准化后的帧-鱼数据字典
    :param valid_fish_ids: 有效鱼ID列表
    :param logger: 日志记录器
    :return: 对齐后的数组、帧ID列表
    """
    logger.info("开始帧长度对齐处理...")
    
    # 步骤1：确定基础参数
    frame_ids = sorted(normalized_frame_data.keys())
    total_frames = len(frame_ids)
    max_fish_num = len(valid_fish_ids)  # 最大鱼数=有效鱼总数
    bbox_dim = 4  # 边界框维度：x,y,w,h
    
    # 步骤2：初始化对齐数组（帧数×鱼数×边界框维度）
    aligned_data = np.zeros((total_frames, max_fish_num, bbox_dim), dtype=np.float32)
    
    # 步骤3：填充数据（按帧顺序、鱼ID顺序）
    fish_id_to_idx = {fish_id: idx for idx, fish_id in enumerate(valid_fish_ids)}
    for frame_idx, frame_id in enumerate(frame_ids):
        fish_dict = normalized_frame_data[frame_id]
        for fish_id, fish_data in fish_dict.items():
            if fish_id in fish_id_to_idx:
                fish_idx = fish_id_to_idx[fish_id]
                aligned_data[frame_idx, fish_idx] = fish_data['normalized_bbox']
    
    # 日志记录对齐结果
    logger.info(f"帧对齐完成：")
    logger.info(f"  - 对齐后数据形状：{aligned_data.shape}")
    logger.info(f"    （帧数：{total_frames} × 鱼数：{max_fish_num} × 边界框维度：{bbox_dim}）")
    logger.info(f"  - 帧ID范围：{frame_ids[0]} ~ {frame_ids[-1]}")
    
    return aligned_data, frame_ids


def split_fish_dataset(aligned_data, logger, split_method='frame_ratio', split_ratio=0.8, random_seed=10000):
    """
    数据集划分（对应骨骼数据的split_dataset函数）
    支持两种划分方式：
    1. frame_ratio：按帧比例划分（前N%为训练集）
    2. random：随机划分
    :param aligned_data: 对齐后的数组
    :param logger: 日志记录器
    :param split_method: 划分方式（frame_ratio/random）
    :param split_ratio: 训练集比例
    :param random_seed: 随机种子（保证可复现）
    :return: 训练集、测试集
    """
    logger.info(f"开始数据集划分（方式：{split_method}，训练集比例：{split_ratio}）...")
    
    total_frames = aligned_data.shape[0]
    train_frames = int(total_frames * split_ratio)
    
    if split_method == 'frame_ratio':
        # 方式1：按帧顺序划分（前半部分训练，后半部分测试）
        train_data = aligned_data[:train_frames]
        test_data = aligned_data[train_frames:]
    
    elif split_method == 'random':
        # 方式2：随机划分
        np.random.seed(random_seed)
        indices = np.arange(total_frames)
        np.random.shuffle(indices)
        train_indices = indices[:train_frames]
        test_indices = indices[train_frames:]
        train_data = aligned_data[train_indices]
        test_data = aligned_data[test_indices]
    
    else:
        raise ValueError(f"不支持的划分方式：{split_method}，请选择frame_ratio或random")
    
    # 日志记录划分结果
    logger.info(f"数据集划分完成：")
    logger.info(f"  - 训练集形状：{train_data.shape}（{train_data.shape[0]}帧）")
    logger.info(f"  - 测试集形状：{test_data.shape}（{test_data.shape[0]}帧）")
    logger.info(f"  - 总帧数：{total_frames}（训练集{split_ratio*100:.0f}% + 测试集{(1-split_ratio)*100:.0f}%）")
    
    return train_data, test_data


def save_processed_data(aligned_data, train_data, test_data, valid_fish_ids, frame_size, avg_size, frame_ids, save_dir, logger):
    """
    保存处理后的数据（复刻骨骼数据的npz格式）
    :param aligned_data: 全量对齐数据
    :param train_data: 训练集数据
    :param test_data: 测试集数据
    :param valid_fish_ids: 有效鱼ID列表
    :param frame_size: 画面尺寸
    :param avg_size: 平均体型
    :param frame_ids: 有效帧ID列表
    :param save_dir: 保存目录
    :param logger: 日志记录器
    :return: 保存文件路径
    """
    logger.info("开始保存处理后的数据...")
    
    # 构建保存数据字典
    save_data = {
        'aligned_data': aligned_data,          # 全量对齐数据（帧数×鱼数×4）
        'train_data': train_data,              # 训练集数据
        'test_data': test_data,                # 测试集数据
        'valid_fish_ids': np.array(valid_fish_ids),  # 有效鱼ID列表
        'frame_size': frame_size,              # 画面尺寸（宽×高）
        'avg_size': avg_size,                  # 平均体型（宽×高）
        'valid_frame_ids': np.array(frame_ids),# 有效帧ID列表
        'data_info': np.array([
            f"处理时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"数据维度：帧数{aligned_data.shape[0]} × 鱼数{aligned_data.shape[1]} × 边界框维度4",
            f"训练集比例：{train_data.shape[0]/aligned_data.shape[0]:.1%}",
            f"画面尺寸：{frame_size[0]:.0f}×{frame_size[1]:.0f}",
            f"平均体型：{avg_size[0]:.1f}×{avg_size[1]:.1f}"
        ], dtype='U100')  # 数据信息
    }
    
    # 保存为npz文件
    save_path = os.path.join(save_dir, 'fish_processed_dataset.npz')
    np.savez_compressed(save_path, **save_data)  # 使用压缩格式减少文件大小
    
    # 日志记录保存结果
    logger.info(f"数据保存完成！")
    logger.info(f"  - 保存路径：{save_path}")
    logger.info(f"  - 文件大小：{os.path.getsize(save_path)/1024:.1f} KB")
    logger.info(f"  - 包含内容：aligned_data, train_data, test_data, valid_fish_ids, frame_size, avg_size, valid_frame_ids, data_info")
    
    return save_path


def load_processed_data(load_path, logger):
    """
    加载处理后的数据集（辅助函数，方便后续使用）
    :param load_path: 加载文件路径
    :param logger: 日志记录器
    :return: 数据字典
    """
    try:
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"处理后的数据集文件不存在：{load_path}")
        
        data = np.load(load_path, allow_pickle=True)
        logger.info(f"成功加载处理后的数据集：{load_path}")
        logger.info(f"数据信息：")
        for info in data['data_info']:
            logger.info(f"  - {info}")
        
        return {
            'aligned_data': data['aligned_data'],
            'train_data': data['train_data'],
            'test_data': data['test_data'],
            'valid_fish_ids': data['valid_fish_ids'],
            'frame_size': data['frame_size'],
            'avg_size': data['avg_size'],
            'valid_frame_ids': data['valid_frame_ids'],
            'data_info': data['data_info']
        }
    
    except Exception as e:
        logger.error(f"加载处理后的数据失败：{str(e)}", exc_info=True)
        raise


def main(args):
    """
    主函数：整合所有处理步骤
    :param args: 命令行参数
    """
    # 1. 初始化工作目录和日志
    os.makedirs(args.save_dir, exist_ok=True)
    logger = init_logger(args.save_dir)
    logger.info("="*50)
    logger.info("开始鱼群行为数据处理流程")
    logger.info(f"输入CSV路径：{args.csv_path}")
    logger.info(f"输出目录：{args.save_dir}")
    logger.info("="*50)
    
    try:
        # 2. 数据加载
        frame_fish_data, raw_df = load_fish_data(args.csv_path, logger)
        
        # 3. 数据降噪
        denoised_frame_data, valid_fish_ids = denoise_fish_data(
            frame_fish_data=frame_fish_data,
            raw_df=raw_df,
            logger=logger,
            min_frames_per_fish=args.min_frames_per_fish,
            max_bbox_size=args.max_bbox_size
        )
        
        # 4. 数据标准化
        normalized_frame_data, frame_size, avg_size = normalize_fish_data(
            denoised_frame_data=denoised_frame_data,
            raw_df=raw_df,
            valid_fish_ids=valid_fish_ids,
            logger=logger
        )
        
        # 5. 帧长度对齐
        aligned_data, frame_ids = align_fish_frames(
            normalized_frame_data=normalized_frame_data,
            valid_fish_ids=valid_fish_ids,
            logger=logger
        )
        
        # 6. 数据集划分
        train_data, test_data = split_fish_dataset(
            aligned_data=aligned_data,
            logger=logger,
            split_method=args.split_method,
            split_ratio=args.split_ratio,
            random_seed=args.random_seed
        )
        
        # 7. 数据保存
        save_path = save_processed_data(
            aligned_data=aligned_data,
            train_data=train_data,
            test_data=test_data,
            valid_fish_ids=valid_fish_ids,
            frame_size=frame_size,
            avg_size=avg_size,
            frame_ids=frame_ids,
            save_dir=args.save_dir,
            logger=logger
        )
        
        # 8. 验证加载（可选）
        if args.validate_load:
            logger.info("\n开始验证数据加载...")
            loaded_data = load_processed_data(save_path, logger)
            logger.info("数据加载验证完成，格式正确！")
        
        logger.info("\n" + "="*50)
        logger.info("鱼群行为数据处理流程全部完成！")
        logger.info(f"最终数据集文件：{save_path}")
        logger.info("="*50)
        
    except Exception as e:
        logger.error(f"数据处理流程失败：{str(e)}", exc_info=True)
        raise


if __name__ == '__main__':
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='鱼群行为数据处理脚本（复刻骨骼数据处理逻辑）')
    
    # 输入输出参数
    parser.add_argument('--csv_path', required=True, help='鱼群标注CSV文件路径（必填）')
    parser.add_argument('--save_dir', default='./fish_processed_data', help='处理后数据保存目录（默认：./fish_processed_data）')
    
    # 降噪参数
    parser.add_argument('--min_frames_per_fish', type=int, default=5, help='单条鱼的最小标注帧数（默认：5）')
    parser.add_argument('--max_bbox_size', type=int, default=2000, help='边界框最大面积阈值（默认：2000）')
    
    # 数据集划分参数
    parser.add_argument('--split_method', choices=['frame_ratio', 'random'], default='frame_ratio', help='数据集划分方式（默认：frame_ratio）')
    parser.add_argument('--split_ratio', type=float, default=0.8, help='训练集比例（默认：0.8）')
    parser.add_argument('--random_seed', type=int, default=10000, help='随机种子（默认：10000）')
    
    # 其他参数
    parser.add_argument('--validate_load', action='store_true', help='是否验证数据加载（默认：不验证）')
    
    # 解析参数并执行主函数
    args = parser.parse_args()
    main(args)
