# -*- coding: utf-8 -*-
"""
病理图像特征提取脚本 v2（Patch 切分版 + MPP 归一化）

v2 改动说明（相对 v1 extract_rawdata_features_patch.py）:
- 新增 MPP 归一化步骤：在读图后、滑窗裁剪前，将图像统一缩放到目标物理尺度
  (target_mpp)，确保不同样本的 patch 覆盖相同的物理组织范围。
- native_mpp 获取优先级：元数据(文件名放大倍数 / sidecar) > 比例尺自动测量
- 支持 magnification→mpp 映射（从文件名解析倍数，如 "200" → 200x → 0.5 μm/px）
- 比例尺测量：自动检测底部黑色横线，测量像素长度；标注微米数可通过参数或 OCR 获取
- 过滤 native_mpp 过大的全景图/低倍图（> max_native_mpp 直接跳过）
- 输出元数据新增 native_mpp, scale_factor, resized_image_size 列
- 内置可视化校验函数 visualize_mpp_normalization()
- 函数签名向后兼容：新增参数均带默认值，追加在原参数列表末尾

使用方式:
    python src/extract_rawdata_features_patch_v2.py
    python src/extract_rawdata_features_patch_v2.py --target_mpp 1.0 --scale_bar_um 100
    python src/extract_rawdata_features_patch_v2.py --visualize          # 仅做可视化校验
    python src/extract_rawdata_features_patch_v2.py --visualize --n_samples 8
"""

import os
import sys
import argparse
import re
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import yaml

# ── 加载配置 ──────────────────────────────────────────────────────────────────
CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config.yaml'
)
with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ctranspath / ConvStem 延迟到 load_model() 内导入，避免可视化模式下无 timm 时报错
# from ctran import ctranspath, ConvStem

# ── 默认超参数（可通过 config.yaml 或命令行覆盖） ────────────────────────────
PATCH_SIZE   = config.get('patch_size_extract', 224)
STRIDE       = config.get('stride', 112)
BG_STD_THR   = config.get('bg_std_thr', 10)
BG_SAT_THR   = config.get('bg_sat_thr', 15)
BATCH_SIZE   = config.get('extract_batch_size', 32)
PAD_BORDER   = config.get('pad_border', True)

# ── MPP 归一化超参数 ──────────────────────────────────────────────────────────
_mpp_cfg = config.get('mpp_normalization', {})
TARGET_MPP            = _mpp_cfg.get('target_mpp', 1.0)
MAX_NATIVE_MPP        = _mpp_cfg.get('max_native_mpp', 2.0)
SCALE_BAR_UM          = _mpp_cfg.get('scale_bar_um', None)
SKIP_IF_NO_MPP        = _mpp_cfg.get('skip_if_no_mpp', False)
SCALE_BAR_DARK_THR    = _mpp_cfg.get('scale_bar_dark_thr', 50)
SCALE_BAR_BOTTOM_RATIO = _mpp_cfg.get('scale_bar_bottom_ratio', 0.75)
DEFAULT_MAG_TO_MPP    = _mpp_cfg.get('mag_to_mpp', {
    400: 0.25, 200: 0.5, 100: 1.0, 50: 2.0, 40: 2.5
})
# YAML 会把整型 key 读成 int，但有时也会读成 str，统一做兼容
DEFAULT_MAG_TO_MPP = {int(k): float(v) for k, v in DEFAULT_MAG_TO_MPP.items()}


# ── 日志配置 ──────────────────────────────────────────────────────────────────
logger = logging.getLogger('extract_v2')
logger.setLevel(logging.DEBUG)
_console = logging.StreamHandler(sys.stdout)
_console.setLevel(logging.INFO)
_console.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
logger.addHandler(_console)


# ── 原有工具函数（保持不变） ──────────────────────────────────────────────────

def parse_day_number(day_folder_name: str) -> int:
    """从文件夹名 dayX 中解析数字 X，用于排序"""
    match = re.search(r'(\d+)', day_folder_name)
    return int(match.group(1)) if match else -1


def get_sorted_day_folders(rawdata_dir: str):
    """获取 rawdata 目录下所有 dayX 文件夹，按 day 数字升序排序"""
    if not os.path.isdir(rawdata_dir):
        raise FileNotFoundError(f"rawdata 目录不存在: {rawdata_dir}")
    day_folders = []
    for name in os.listdir(rawdata_dir):
        full_path = os.path.join(rawdata_dir, name)
        if os.path.isdir(full_path) and re.match(r'^day\d+$', name):
            day_folders.append((name, full_path, parse_day_number(name)))
    day_folders.sort(key=lambda x: x[2])
    return day_folders


def collect_images(day_folder_path: str):
    """收集某个 day 文件夹下所有支持格式的图像路径"""
    images = []
    for name in os.listdir(day_folder_path):
        if name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
            images.append(os.path.join(day_folder_path, name))
    return sorted(images)


def build_patch_transform():
    """Patch 级预处理：仅做 ToTensor + Normalize，不做 Resize/CenterCrop。"""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])


def is_background(patch_pil: Image.Image, std_thr: float, sat_thr: float = 15.0) -> bool:
    """判断 patch 是否为背景（玻片空白区域）。"""
    gray = np.array(patch_pil.convert('L'), dtype=np.float32)
    if gray.std() >= std_thr:
        return False
    hsv = np.array(patch_pil.convert('HSV'), dtype=np.float32)
    sat_mean = hsv[..., 1].mean()
    return sat_mean < sat_thr


# ── MPP 归一化：native_mpp 获取 ───────────────────────────────────────────────

def get_mpp_from_metadata(image_path: str, mag_to_mpp: dict = None):
    """
    尝试从元数据获取 native_mpp（优先级最高）。

    查找顺序:
      1. sidecar 文件（同名 .json/.txt/.csv/.xml）中 mpp 字段
      2. 文件名中编码的放大倍数（如 "200" → 200x → mag_to_mpp[200]）

    返回: mpp (float) 或 None
    """
    if mag_to_mpp is None:
        mag_to_mpp = DEFAULT_MAG_TO_MPP

    # 1) 检查 sidecar 元数据文件
    base = os.path.splitext(image_path)[0]
    for ext in ('.json', '.txt', '.csv', '.xml'):
        sidecar = base + ext
        if os.path.exists(sidecar):
            try:
                with open(sidecar, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                # 匹配 mpp=0.5 / mpp: 0.5 / "MPP": 0.5 等
                m = re.search(r'mpp\s*[=:]\s*"?([\d.]+)"?', content, re.IGNORECASE)
                if m:
                    val = float(m.group(1))
                    logger.debug(f"  [元数据] {os.path.basename(image_path)} "
                                 f"sidecar mpp={val}")
                    return val
            except Exception:
                pass

    # 2) 从文件名解析放大倍数
    #    文件名格式: "day0 114-肿瘤 200-1.jpg" → 200x
    #    需要找出所有候选数字，再匹配 mag_to_mpp 字典（避免误匹配小鼠编号 114）
    fname = os.path.basename(image_path)
    candidates = re.findall(r'(\d{2,3})\s*[-x]', fname)
    for mag_str in candidates:
        mag = int(mag_str)
        if mag in mag_to_mpp:
            mpp = mag_to_mpp[mag]
            logger.debug(f"  [元数据] {fname} 放大倍数={mag}x → mpp={mpp}")
            return mpp

    return None


def measure_scale_bar_length(image, dark_thr: float = 50,
                             bottom_ratio: float = 0.75,
                             min_bar_thickness: int = 2,
                             min_bar_length: int = 20):
    """
    自动检测图像底部的比例尺黑色横线，返回其像素长度。

    策略:
      1. 截取图像底部区域（默认下 25%）
      2. 灰度阈值化找出黑色像素
      3. 逐行寻找最长的连续黑色水平线段
      4. 要求该线段在多行连续出现（条形有一定厚度），取中位数

    参数:
      image         : PIL.Image 或 np.ndarray (H,W,3)
      dark_thr      : 灰度 < 此值视为黑色像素
      bottom_ratio  : 搜索区域起始比例（0.75 = 下 25%）
      min_bar_thickness: 有效比例尺至少跨越的行数
      min_bar_length: 有效比例尺最短像素长度

    返回: 像素长度 (int) 或 None
    """
    if isinstance(image, Image.Image):
        arr = np.array(image.convert('RGB'))
    else:
        arr = np.asarray(image)

    h = arr.shape[0]
    y_start = int(h * bottom_ratio)
    bottom = arr[y_start:, :, :]
    gray = np.mean(bottom, axis=2)
    dark_mask = gray < dark_thr

    # 逐行计算最长连续黑色线段
    row_max = np.zeros(dark_mask.shape[0], dtype=int)
    for i in range(dark_mask.shape[0]):
        row = dark_mask[i]
        if not row.any():
            continue
        padded = np.concatenate(([False], row, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        lengths = ends - starts
        if len(lengths) > 0:
            row_max[i] = int(lengths.max())

    if row_max.max() < min_bar_length:
        return None

    # 筛选：长线段所在的行（>= 最大长度的 80%）
    threshold_len = max(row_max.max() * 0.8, min_bar_length)
    bar_rows = row_max >= threshold_len
    if bar_rows.sum() < min_bar_thickness:
        return None

    return int(np.median(row_max[bar_rows]))


def read_scale_bar_label_ocr(image, dark_thr: float = 120):
    """
    尝试用 OCR 读取比例尺标注文字（如 "100 μm"）。

    需要 pytesseract + Tesseract OCR 引擎。未安装时返回 None。

    返回: 标注微米数 (float) 或 None
    """
    try:
        import pytesseract
    except ImportError:
        return None

    if isinstance(image, Image.Image):
        img = image.convert('RGB')
    else:
        img = Image.fromarray(np.asarray(image))

    h = img.size[1]
    bottom = img.crop((0, int(h * 0.75), img.size[0], h))
    # 放大 2 倍以提高 OCR 精度
    bottom = bottom.resize((bottom.size[0] * 2, bottom.size[1] * 2), Image.LANCZOS)

    try:
        text = pytesseract.image_to_string(bottom, config='--psm 6')
    except Exception:
        return None

    # 匹配 "100 μm" / "100 µm" / "100 um" / "100μm" 等
    m = re.search(r'(\d+(?:\.\d+)?)\s*[μuµ]\s*m', text, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def get_native_mpp(image_path: str, image,
                   mag_to_mpp: dict = None,
                   scale_bar_um: float = None,
                   dark_thr: float = SCALE_BAR_DARK_THR,
                   bottom_ratio: float = SCALE_BAR_BOTTOM_RATIO):
    """
    确定 native_mpp（原始图像的微米/像素）。

    优先级:
      1. 元数据（sidecar / 文件名放大倍数）— 最可靠
      2. 比例尺自动测量 + 已知标注值（scale_bar_um 参数）
      3. 比例尺自动测量 + OCR 读取标注值
      4. 均失败 → 返回 None

    返回: (native_mpp, source_str)  source_str 描述 mpp 来源
    """
    # 1) 元数据
    mpp = get_mpp_from_metadata(image_path, mag_to_mpp)
    if mpp is not None:
        return mpp, 'metadata'

    # 2) 比例尺测量 + 已知标注值
    bar_px = measure_scale_bar_length(image, dark_thr=dark_thr,
                                      bottom_ratio=bottom_ratio)
    if bar_px is not None and scale_bar_um is not None:
        mpp = scale_bar_um / bar_px
        return mpp, f'scale_bar({scale_bar_um}μm/{bar_px}px)'

    # 3) 比例尺测量 + OCR
    if bar_px is not None:
        ocr_um = read_scale_bar_label_ocr(image)
        if ocr_um is not None:
            mpp = ocr_um / bar_px
            return mpp, f'scale_bar_ocr({ocr_um}μm/{bar_px}px)'

    # 4) 失败
    return None, 'unknown'


# ── MPP 归一化：图像缩放 ──────────────────────────────────────────────────────

def resize_to_target_mpp(image: Image.Image, native_mpp: float,
                         target_mpp: float):
    """
    将图像缩放到目标 mpp，使每个像素对应 target_mpp μm。

      scale = native_mpp / target_mpp
      new_size = (round(W * scale), round(H * scale))

    使用 LANCZOS 插值（高质量重采样）。

    返回: (resized_image, scale_factor, new_size)
    """
    scale = native_mpp / target_mpp
    W, H = image.size
    new_W = max(1, round(W * scale))
    new_H = max(1, round(H * scale))
    new_size = (new_W, new_H)
    resized = image.resize(new_size, Image.LANCZOS)
    return resized, scale, new_size


# ── 核心提取函数（v2: 增加 mpp 归一化） ───────────────────────────────────────

def extract_features_for_image(
    model, image_path: str, transform, device,
    patch_size: int = PATCH_SIZE,
    stride: int = STRIDE,
    bg_std_thr: float = BG_STD_THR,
    bg_sat_thr: float = BG_SAT_THR,
    batch_size: int = BATCH_SIZE,
    pad_border: bool = PAD_BORDER,
    # ── v2 新增参数（均有默认值，向后兼容） ──
    target_mpp: float = TARGET_MPP,
    max_native_mpp: float = MAX_NATIVE_MPP,
    scale_bar_um: float = SCALE_BAR_UM,
    mag_to_mpp: dict = None,
    skip_if_no_mpp: bool = SKIP_IF_NO_MPP,
    dark_thr: float = SCALE_BAR_DARK_THR,
    bottom_ratio: float = SCALE_BAR_BOTTOM_RATIO,
):
    """
    对单张大图做 mpp 归一化 + patch 切分后提取特征。

    v2 流程:
      0. 读图
      1. 确定 native_mpp（元数据 → 比例尺测量）
      2. 如果 native_mpp > max_native_mpp → 跳过（返回 None）
      3. resize 整图到 target_mpp（LANCZOS）
      4. 可选补白边
      5. 224×224 滑窗裁剪 + 背景过滤
      6. CTransPath 批量推理 → patch 特征均值池化

    返回:
      feat            : np.ndarray (768,) 或 None（被跳过时）
      n_patches       : int
      meta            : dict  包含 native_mpp / scale_factor / resized_image_size / skip_reason
    """
    meta = {
        'native_mpp': np.nan,
        'scale_factor': 1.0,
        'resized_image_size': None,
        'skip_reason': None,
    }

    image = Image.open(image_path).convert('RGB')
    orig_size = image.size  # (W, H)

    # ── Step 1: 确定 native_mpp ──
    native_mpp, mpp_source = get_native_mpp(
        image_path, image,
        mag_to_mpp=mag_to_mpp,
        scale_bar_um=scale_bar_um,
        dark_thr=dark_thr,
        bottom_ratio=bottom_ratio,
    )

    if native_mpp is None:
        msg = (f"无法确定 native_mpp: {os.path.basename(image_path)} "
               f"(orig={orig_size})")
        if skip_if_no_mpp:
            logger.warning(f"  [跳过] {msg}")
            meta['skip_reason'] = 'no_mpp'
            return None, 0, meta
        else:
            logger.warning(f"  [告警] {msg}，按 scale=1.0 处理（不缩放）")
            native_mpp = target_mpp  # scale = 1.0，相当于不缩放
            meta['native_mpp'] = np.nan
            meta['scale_factor'] = 1.0
    else:
        meta['native_mpp'] = native_mpp

    # ── Step 2: 过滤低倍全景图 ──
    if native_mpp > max_native_mpp:
        logger.info(f"  [跳过] {os.path.basename(image_path)} native_mpp="
                     f"{native_mpp:.3f} > {max_native_mpp} (低倍概览图)")
        meta['skip_reason'] = f'mpp_too_large({native_mpp:.3f})'
        return None, 0, meta

    # ── Step 3: resize 到 target_mpp ──
    image, scale, new_size = resize_to_target_mpp(image, native_mpp, target_mpp)
    meta['scale_factor'] = scale
    meta['resized_image_size'] = str(new_size)  # CSV 中存为字符串

    if abs(scale - 1.0) > 0.001:
        logger.debug(f"  [缩放] {os.path.basename(image_path)} "
                      f"{orig_size}→{new_size} (mpp={native_mpp:.4f}, "
                      f"source={mpp_source}, scale={scale:.4f})")

    W, H = image.size

    # ── Step 4: 可选补白边 ──
    if pad_border:
        pad_w = (stride - (W - patch_size) % stride) % stride
        pad_h = (stride - (H - patch_size) % stride) % stride
        if pad_w > 0 or pad_h > 0:
            from PIL import ImageOps
            image = ImageOps.expand(image, border=(0, 0, pad_w, pad_h),
                                    fill=(255, 255, 255))
            W, H = image.size

    # ── Step 5: 滑窗裁剪 + 背景过滤 ──
    patch_tensors = []
    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            patch = image.crop((x, y, x + patch_size, y + patch_size))
            if is_background(patch, bg_std_thr, bg_sat_thr):
                continue
            tensor = transform(patch)
            patch_tensors.append(tensor)

    if not patch_tensors:
        logger.warning(f"  [警告] {os.path.basename(image_path)} 所有 patch 均为背景，"
                       f"退化为中心裁剪")
        fallback_transform = transforms.Compose([
            transforms.CenterCrop(patch_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                 std=(0.229, 0.224, 0.225))
        ])
        tensor = fallback_transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model(tensor).cpu().numpy().flatten()
        return feat, 1, meta

    # ── Step 6: 批量推理 ──
    all_feats = []
    for i in range(0, len(patch_tensors), batch_size):
        batch = torch.stack(patch_tensors[i:i + batch_size], dim=0).to(device)
        with torch.no_grad():
            feats = model(batch).cpu().numpy()
        all_feats.append(feats)

    feat_matrix = np.concatenate(all_feats, axis=0)
    return feat_matrix.mean(axis=0), feat_matrix.shape[0], meta


# ── 批量提取 ──────────────────────────────────────────────────────────────────

def extract_all_features(rawdata_dir, model, transform, device,
                         patch_size, stride, bg_std_thr, bg_sat_thr,
                         batch_size, pad_border,
                         target_mpp=TARGET_MPP,
                         max_native_mpp=MAX_NATIVE_MPP,
                         scale_bar_um=SCALE_BAR_UM,
                         mag_to_mpp=None,
                         skip_if_no_mpp=SKIP_IF_NO_MPP):
    """
    遍历所有 dayX 文件夹，提取 patch 级特征并两级聚合。

    v2 改动:
      - 传递 mpp 归一化参数到 extract_features_for_image
      - 处理被跳过的图像（native_mpp 过大或无法确定）
      - per_image_records 新增 native_mpp / scale_factor / resized_image_size 列

    返回:
        per_image_records : list[dict]
        per_day_records   : list[dict]
    """
    day_folders = get_sorted_day_folders(rawdata_dir)
    if not day_folders:
        raise FileNotFoundError(f"rawdata 目录下未找到 dayX 文件夹: {rawdata_dir}")

    print(f"[信息] 共发现 {len(day_folders)} 个时间节点")
    print(f"[信息] Patch 参数: size={patch_size}, stride={stride}, "
          f"pad_border={pad_border}")
    print(f"[信息] MPP 归一化: target_mpp={target_mpp}, "
          f"max_native_mpp={max_native_mpp}, scale_bar_um={scale_bar_um}")
    print(f"[信息] Batch 推理: batch_size={batch_size}")

    # 跳过日志文件
    skip_log_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'treat_data', 'skipped_images_v2.log'
    )
    os.makedirs(os.path.dirname(skip_log_path), exist_ok=True)
    skip_log_lines = []

    per_image_records = []
    per_day_records   = []

    for day_name, day_path, day_num in day_folders:
        images = collect_images(day_path)
        if not images:
            print(f"[警告] {day_name} 下没有图像，跳过")
            continue

        print(f"[处理] {day_name}: {len(images)} 张图像")
        day_image_feats = []
        n_skipped = 0

        for img_path in tqdm(images, desc=day_name, leave=False):
            feat, n_valid, meta = extract_features_for_image(
                model, img_path, transform, device,
                patch_size=patch_size, stride=stride,
                bg_std_thr=bg_std_thr, bg_sat_thr=bg_sat_thr,
                batch_size=batch_size, pad_border=pad_border,
                target_mpp=target_mpp, max_native_mpp=max_native_mpp,
                scale_bar_um=scale_bar_um, mag_to_mpp=mag_to_mpp,
                skip_if_no_mpp=skip_if_no_mpp,
            )

            # 记录跳过的图像
            if feat is None:
                n_skipped += 1
                skip_log_lines.append(
                    f"{day_name}/{os.path.basename(img_path)}\t"
                    f"reason={meta.get('skip_reason', 'unknown')}\t"
                    f"native_mpp={meta.get('native_mpp', 'nan')}"
                )
                continue

            day_image_feats.append(feat)

            per_image_records.append({
                'day'               : day_name,
                'day_num'           : day_num,
                'filename'          : os.path.basename(img_path),
                'valid_patches'     : n_valid,
                'native_mpp'        : meta['native_mpp'],
                'scale_factor'      : meta['scale_factor'],
                'resized_image_size': meta['resized_image_size'],
                **{f'feat_{i}': feat[i] for i in range(len(feat))}
            })

        if not day_image_feats:
            logger.warning(f"  [警告] {day_name} 所有图像均被跳过，该时间节点无特征输出")
            continue

        if n_skipped > 0:
            logger.info(f"  [信息] {day_name}: 跳过 {n_skipped}/{len(images)} 张图像")

        # 第二级聚合：该时间节点所有图像 → 时间节点级 768 维特征
        day_feat_arr = np.stack(day_image_feats, axis=0)
        day_mean     = day_feat_arr.mean(axis=0)

        per_day_records.append({
            'day'        : day_name,
            'day_num'    : day_num,
            'image_count': len(day_image_feats),
            **{f'feat_{i}': day_mean[i] for i in range(len(day_mean))}
        })

    # 写入跳过日志
    if skip_log_lines:
        with open(skip_log_path, 'w', encoding='utf-8') as f:
            f.write(f"# MPP 归一化 v2 跳过图像日志\n")
            f.write(f"# target_mpp={target_mpp}, max_native_mpp={max_native_mpp}\n")
            f.write(f"# 共跳过 {len(skip_log_lines)} 张图像\n\n")
            for line in skip_log_lines:
                f.write(line + '\n')
        print(f"[信息] 跳过图像日志已保存: {skip_log_path}")

    return per_image_records, per_day_records


# ── 模型加载（保持不变） ──────────────────────────────────────────────────────

def load_model(weight_path: str, device):
    """加载 CTransPath，将 head 替换为 Identity，输出 768 维特征。"""
    from ctran import ctranspath  # 延迟导入，避免可视化模式下无 timm 时报错
    model = ctranspath()
    model.head = nn.Identity()

    if weight_path and weight_path.strip() and os.path.exists(weight_path):
        td = torch.load(weight_path, map_location='cpu')
        state_dict = td['model'] if 'model' in td else td
        try:
            model.load_state_dict(state_dict, strict=False)
            print(f"[信息] 已加载预训练权重: {weight_path}")
        except Exception as e:
            print(f"[警告] 加载权重时出错: {e}")
            print(f"[警告] 将使用随机初始化的模型")
    elif weight_path and weight_path.strip():
        print(f"[警告] 未找到权重文件 {weight_path}，将使用随机初始化的模型（仅用于流程测试）")

    return model.to(device).eval()


# ── CSV 保存 ──────────────────────────────────────────────────────────────────

def save_csv(records, output_path):
    """保存记录列表到 CSV，元数据列置于前"""
    if not records:
        print(f"[警告] 无记录可保存: {output_path}")
        return
    df = pd.DataFrame(records)
    # v2: 新增 native_mpp / scale_factor / resized_image_size 置于元数据区
    meta_cols = ['day', 'day_num', 'image_count', 'filename', 'valid_patches',
                 'native_mpp', 'scale_factor', 'resized_image_size']
    front = [c for c in meta_cols if c in df.columns]
    rest  = [c for c in df.columns if c not in front]
    df[front + rest].to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"[完成] 已保存: {output_path}  形状: {df.shape}")


# ── 可视化校验函数 ────────────────────────────────────────────────────────────

def visualize_mpp_normalization(rawdata_dir: str,
                                output_path: str = None,
                                n_samples: int = 6,
                                target_mpp: float = TARGET_MPP,
                                scale_bar_um: float = SCALE_BAR_UM,
                                mag_to_mpp: dict = None,
                                dark_thr: float = SCALE_BAR_DARK_THR,
                                bottom_ratio: float = SCALE_BAR_BOTTOM_RATIO,
                                seed: int = 42):
    """
    随机抽取若干图像，绘制 resize 前后对比图，人工确认缩放是否合理。

    每张图显示: 左=原图, 右=缩放后图, 标题标注 native_mpp / scale_factor / 尺寸。
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 配置中文字体，避免文件名中的中文显示为方块
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    if mag_to_mpp is None:
        mag_to_mpp = DEFAULT_MAG_TO_MPP

    # 收集所有图像路径
    all_images = []
    day_folders = get_sorted_day_folders(rawdata_dir)
    for _, day_path, _ in day_folders:
        all_images.extend(collect_images(day_path))

    if not all_images:
        print("[错误] 未找到任何图像")
        return

    rng = np.random.RandomState(seed)
    n_samples = min(n_samples, len(all_images))
    sampled = rng.choice(len(all_images), size=n_samples, replace=False)

    n_cols = 2  # 原图 + 缩放后
    n_rows = n_samples
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for idx, sample_i in enumerate(sampled):
        img_path = all_images[sample_i]
        image = Image.open(img_path).convert('RGB')
        orig_size = image.size

        native_mpp, mpp_source = get_native_mpp(
            img_path, image,
            mag_to_mpp=mag_to_mpp,
            scale_bar_um=scale_bar_um,
            dark_thr=dark_thr,
            bottom_ratio=bottom_ratio,
        )

        if native_mpp is None:
            title_orig = (f"{os.path.basename(img_path)}\n"
                          f"orig={orig_size} | mpp=未知 (无法确定)")
            axes[idx, 0].imshow(image)
            axes[idx, 0].set_title(title_orig, fontsize=9, color='red')
            axes[idx, 0].axis('off')
            axes[idx, 1].text(0.5, 0.5, 'N/A\n(mpp 未知)',
                              ha='center', va='center', fontsize=14, color='red')
            axes[idx, 1].axis('off')
            continue

        scale = native_mpp / target_mpp
        resized, scale, new_size = resize_to_target_mpp(image, native_mpp, target_mpp)

        title_orig = (f"{os.path.basename(img_path)}\n"
                      f"orig={orig_size} | native_mpp={native_mpp:.4f} μm/px "
                      f"(source: {mpp_source})")
        title_resized = (f"resized={new_size} | scale={scale:.4f}\n"
                         f"target_mpp={target_mpp} μm/px")

        axes[idx, 0].imshow(image)
        axes[idx, 0].set_title(title_orig, fontsize=8)
        axes[idx, 0].axis('off')

        axes[idx, 1].imshow(resized)
        axes[idx, 1].set_title(title_resized, fontsize=8, color='darkgreen')
        axes[idx, 1].axis('off')

    plt.suptitle(f'MPP 归一化校验 (target_mpp={target_mpp} μm/px)', fontsize=12)
    plt.tight_layout()

    if output_path is None:
        output_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'treat_data', 'mpp_normalization_check.png'
        )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[完成] 可视化校验图已保存: {output_path}")


# ── 入口 ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='病理图像特征提取 v2（CTransPath · Patch 切分 + MPP 归一化）')
    parser.add_argument('--rawdata',    default=config['rawdata_dir'],  help='rawdata 目录路径')
    parser.add_argument('--weight',     default=config['weight_path'],  help='CTransPath 权重路径')
    parser.add_argument('--output_dir', default=config['output_dir'],   help='输出目录')
    parser.add_argument('--device',     default=config['device'],       help='推理设备')
    parser.add_argument('--patch_size', type=int, default=PATCH_SIZE)
    parser.add_argument('--stride',     type=int, default=STRIDE)
    parser.add_argument('--bg_std',     type=float, default=BG_STD_THR)
    parser.add_argument('--bg_sat',     type=float, default=BG_SAT_THR)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--no_pad',     action='store_true')

    # ── v2 新增参数 ──
    parser.add_argument('--target_mpp',     type=float, default=TARGET_MPP,
                        help='目标 mpp (μm/px)，默认 1.0 ≈ 10x')
    parser.add_argument('--max_native_mpp', type=float, default=MAX_NATIVE_MPP,
                        help='native_mpp 超过此值的图像被跳过 (默认 2.0)')
    parser.add_argument('--scale_bar_um',   type=float, default=SCALE_BAR_UM,
                        help='比例尺标注微米数 (如 100)；不传则尝试放大倍数/OCR')
    parser.add_argument('--skip_if_no_mpp', action='store_true', default=SKIP_IF_NO_MPP,
                        help='无法确定 native_mpp 时跳过图像 (默认不跳过，按 scale=1.0 处理)')
    parser.add_argument('--visualize',      action='store_true',
                        help='仅运行可视化校验，不提取特征')
    parser.add_argument('--n_samples',      type=int, default=6,
                        help='可视化校验抽样数量 (默认 6)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    # ── 仅可视化模式 ──
    if args.visualize:
        print("[信息] 可视化校验模式（不提取特征）")
        visualize_mpp_normalization(
            args.rawdata,
            n_samples=args.n_samples,
            target_mpp=args.target_mpp,
            scale_bar_um=args.scale_bar_um,
        )
        return

    print(f"[信息] 使用设备: {device}")
    print(f"[信息] MPP 归一化: target_mpp={args.target_mpp}, "
          f"max_native_mpp={args.max_native_mpp}, scale_bar_um={args.scale_bar_um}")

    model     = load_model(args.weight, device)
    transform = build_patch_transform()

    per_image_records, per_day_records = extract_all_features(
        args.rawdata, model, transform, device,
        patch_size=args.patch_size,
        stride=args.stride,
        bg_std_thr=args.bg_std,
        bg_sat_thr=args.bg_sat,
        batch_size=args.batch_size,
        pad_border=not args.no_pad,
        target_mpp=args.target_mpp,
        max_native_mpp=args.max_native_mpp,
        scale_bar_um=args.scale_bar_um,
        mag_to_mpp=DEFAULT_MAG_TO_MPP,
        skip_if_no_mpp=args.skip_if_no_mpp,
    )

    save_csv(per_image_records,
             os.path.join(args.output_dir, 'image_features_per_image_v2.csv'))
    save_csv(per_day_records,
             os.path.join(args.output_dir, 'image_features_per_day_v2.csv'))

    print("\n[完成] 特征提取全部结束 (v2)")
    print(f"[完成] image_features_per_day_v2.csv 可直接与 qPCR 数据按 day 列对齐")
    print(f"[提示] 如需可视化校验: python src/extract_rawdata_features_patch_v2.py --visualize")


if __name__ == '__main__':
    main()
