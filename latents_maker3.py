#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图片处理工具箱（含基本画板、SVG/AI导出、实际尺寸模式、按层自定义线型/颜色、自定义线条预设）
================================================================================
本版新增/优化：
1) 【导出分组】SVG/AI：同一灰度级别的线条放入同一组（<g id="level-k"> / PostScript gsave/grestore）。
2) 【按层CMYK颜色】在“自定义填充”选项卡可为每个灰度级别设置线条颜色（CMYK 0-100%），导出时生效：
   - SVG：CMYK 转 RGB（近似）作为 stroke 颜色；
   - AI(EPS)：使用 setcmykcolor，按层输出。
3) 【自定义线条预设】新增“线条预设”选项卡：
   - 可以用数学公式（t 为变量，支持常见初等函数/多项式）定义填充线条的形状；
   - 保存后预设会出现在“线型”下拉框中（名称为“custom:预设名”）。
4) 【线条组数】自定义线条预设以及其他曲线线型（除直线）可设置线条组数（2 组=180°相位、3 组=120°等）。
5) 【参数自动保存】所有线型（包含“custom:预设名”）的填充参数会自动保存并在启动时加载；自定义预设也持久化保存。
6) 【劈叉线偏移】在“等级灰度图序列”区域新增“劈叉线”复选框：开启后直线偏移改为沿法线±方向各生成一条，线宽各为原线宽 1/2。
7) 【偏移平滑】对用于偏移的灰度图执行高斯模糊（σ 可调），使偏移更平滑。

依赖：
    pip install numpy pillow opencv-python shapely
    （可选 DNN） pip install onnxruntime

运行：
    python toolbox_app.py
"""

from __future__ import annotations
import os, sys, math, json, threading, traceback, copy, ast
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

# --- Tk / ttk ---
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser

# --- Core deps ---
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont
import cv2

# --- Shapely ---
try:
    from shapely.geometry import LineString, Polygon, MultiPolygon, MultiLineString, box, GeometryCollection, Point
    from shapely.ops import unary_union
    from shapely.affinity import rotate
    from shapely.prepared import prep as shapely_prep
    SHAPELY_AVAILABLE = True
except Exception:
    SHAPELY_AVAILABLE = False

# onnxruntime（可选）
try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except Exception:
    ORT_AVAILABLE = False


# ==============================================================================
# 工具函数
# ==============================================================================
def ensure_rgb888(img: Image.Image) -> Image.Image:
    return img.convert("RGB") if img.mode != "RGB" else img

def image_thumbnail(img: Image.Image, max_size: Tuple[int,int]) -> Image.Image:
    im = img.copy()
    im.thumbnail(max_size, Image.LANCZOS)
    return im

def clamp(x: float, a: float, b: float) -> float:
    return a if x < a else b if x > b else x

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def inch_to_mm(x: float) -> float:
    return x * 25.4

def mm_to_inch(x: float) -> float:
    return x / 25.4

def cmyk_01_to_rgb_255(c: float, m: float, y: float, k: float) -> Tuple[int,int,int]:
    """CMYK(0..1)→RGB(0..255)近似（设备无关简化）。"""
    c = clamp(c,0.0,1.0); m = clamp(m,0.0,1.0); y = clamp(y,0.0,1.0); k = clamp(k,0.0,1.0)
    r = int(round(255 * (1.0 - c) * (1.0 - k)))
    g = int(round(255 * (1.0 - m) * (1.0 - k)))
    b = int(round(255 * (1.0 - y) * (1.0 - k)))
    return (max(0,min(255,r)), max(0,min(255,g)), max(0,min(255,b)))

def rgb_to_hex(rgb: Tuple[int,int,int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)

def hsv_to_rgb(h: float, s: float, v: float) -> Tuple[int,int,int]:
    """简单 HSV→RGB，h:0..360, s,v:0..1，返回 0..255"""
    h = h % 360.0
    c = v * s
    x = c * (1 - abs((h/60.0) % 2 - 1))
    m = v - c
    if   0 <= h < 60:   r,g,b = c,x,0
    elif 60 <= h < 120: r,g,b = x,c,0
    elif 120<= h < 180: r,g,b = 0,c,x
    elif 180<= h < 240: r,g,b = 0,x,c
    elif 240<= h < 300: r,g,b = x,0,c
    else:               r,g,b = c,0,x
    R = int(round((r+m)*255)); G = int(round((g+m)*255)); B = int(round((b+m)*255))
    return (max(0,min(255,R)), max(0,min(255,G)), max(0,min(255,B)))


# ==============================================================================
# 数据结构
# ==============================================================================
@dataclass
class GrayInfo:
    gray_native: np.ndarray
    maxval: float
    gray_u8: np.ndarray

@dataclass
class PatternSettings:
    # 线型
    line_type: str = "straight"  # straight | arc | arc2 | sine | zigzag | herringbone | custom:NAME
    # 密度/角度
    density: int = 20
    angle_start: float = 0.0
    angle_end: float = 180.0
    # 线宽
    linewidth_min: float = 0.6
    linewidth_max: float = 3.0
    linewidth_by_gray: bool = True
    keep_contour_outline: bool = False
    # 曲线/精度
    curve_precision: float = 1.0
    arc_radius: float = 12.0
    # 正弦/自定义
    sine_amplitude: float = 6.0
    sine_wavelength: float = 24.0
    # 组数（除直线外）
    groups_count: int = 1
    # 区域跳过
    skip_white_areas: bool = False
    white_threshold: int = 240
    # 实际尺寸模式
    real_mode: bool = False
    unit: str = "mm"
    physical_width: float = 200.0
    linewidth_min_phys: float = 0.2
    linewidth_max_phys: float = 1.0
    sine_amplitude_phys: float = 1.0
    sine_wavelength_phys: float = 5.0
    max_offset_phys: float = 2.0
    px_per_unit: float = 1.0
    # 偏移增强
    split_lines: bool = False          # 劈叉线
    blur_sigma: float = 0.0            # 模糊 σ（用于偏移图）

    # --- 换算 ---
    def _window_len_unit(self) -> float:
        return 10.0 if self.unit == "mm" else 0.5

    def spacing_px(self) -> float:
        if not self.real_mode:
            return 100.0 / max(1, int(self.density))
        spacing_unit = self._window_len_unit() / max(1, int(self.density))
        return max(0.5, spacing_unit * max(1e-6, self.px_per_unit))

    def lw_min_px(self) -> float:
        return self.linewidth_min if not self.real_mode else max(0.1, self.linewidth_min_phys * self.px_per_unit)

    def lw_max_px(self) -> float:
        return self.linewidth_max if not self.real_mode else max(0.1, self.linewidth_max_phys * self.px_per_unit)

    def amplitude_px(self) -> float:
        return self.sine_amplitude if not self.real_mode else self.sine_amplitude_phys * self.px_per_unit

    def wavelength_px(self) -> float:
        return max(1.0, self.sine_wavelength if not self.real_mode else self.sine_wavelength_phys * self.px_per_unit)

    def max_offset_px(self) -> float:
        return 0.0 if not self.real_mode else max(0.0, self.max_offset_phys * self.px_per_unit)

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d

    @staticmethod
    def from_dict(d: Dict) -> "PatternSettings":
        ps = PatternSettings()
        for k,v in d.items():
            if hasattr(ps, k):
                setattr(ps, k, v)
        return ps

@dataclass
class LatticeSettings:
    lattice_type: str = "low_poly"  # low_poly | pixel
    pixel_block: int = 12
    tri_point_step: int = 16
    tri_edge_points: int = 400

@dataclass
class DNNSettings:
    onnx_path: str = "model_int8.onnx"
    use_onnxruntime: bool = False
    input_size: Tuple[int,int] = (256,256)
    input_mean: float = 0.0
    input_std: float = 1.0
    input_scale: float = 1.0
    input_swap_rb: bool = True

@dataclass
class ProcessingConfig:
    mode: int = 3
    level_count: int = 8           # 最大 64
    target_width: int = 1000
    pattern: PatternSettings = field(default_factory=PatternSettings)
    lattice: LatticeSettings = field(default_factory=LatticeSettings)
    dnn: DNNSettings = field(default_factory=DNNSettings)
    level_image_paths: List[str] = field(default_factory=list)
    per_level_line_type: Dict[int, str] = field(default_factory=dict)  # 每层线型覆盖
    per_level_cmyk: Dict[int, Tuple[float,float,float,float]] = field(default_factory=dict)  # 每层颜色 CMYK(0..1)
    saved_profiles: Dict[str, PatternSettings] = field(default_factory=dict)

@dataclass
class AppState:
    image_orig: Optional[Image.Image] = None
    image_path: str = ""
    last_svg: Optional[str] = None
    last_preview_svg: Optional[str] = None
    preview_roi: Tuple[int,int,int,int] = (0,0,0,0)
    window_width: int = 1280
    window_height: int = 840
    processing: bool = False
    cancel_flag: bool = False


# ==============================================================================
# 自定义线条预设管理
# ==============================================================================
class SafeMathEvaluator:
    """安全计算 f(t) 表达式，仅允许 +,-,*,/,**,(),常数、变量 t、常见 math 函数。"""
    ALLOWED_FUNCS = {
        'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
        'asin': math.asin, 'acos': math.acos, 'atan': math.atan,
        'sinh': math.sinh, 'cosh': math.cosh, 'tanh': math.tanh,
        'exp': math.exp, 'log': math.log, 'log10': math.log10,
        'sqrt': math.sqrt, 'abs': abs, 'floor': math.floor, 'ceil': math.ceil,
        'pi': math.pi, 'e': math.e
    }
    ALLOWED_NODES = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Load,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
        ast.Constant, ast.Name, ast.Mod
    )

    @staticmethod
    def compile_expr(expr: str):
        tree = ast.parse(expr, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, SafeMathEvaluator.ALLOWED_NODES):
                raise ValueError(f"不允许的语法: {type(node).__name__}")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in SafeMathEvaluator.ALLOWED_FUNCS:
                    raise ValueError(f"不允许的函数: {getattr(node.func,'id',str(node.func))}")
            if isinstance(node, ast.Name):
                if node.id not in ("t",) and node.id not in SafeMathEvaluator.ALLOWED_FUNCS:
                    raise ValueError(f"不允许的标识符: {node.id}")
        code = compile(tree, "<expr>", "eval")
        return code

    @staticmethod
    def eval_on_array(code, t_array: np.ndarray) -> np.ndarray:
        # 向量化：逐元素安全求值
        res = np.empty_like(t_array, dtype=np.float64)
        env = dict(SafeMathEvaluator.ALLOWED_FUNCS)
        for i in range(t_array.size):
            env['t'] = float(t_array[i])
            val = eval(code, {"__builtins__": {}}, env)
            res[i] = float(val)
        return res

class CustomPresetManager:
    """
    保存自定义线条预设：名称 -> 表达式字符串 expr
    文件：~/.toolbox_custom_presets.json
    """
    def __init__(self, file_path: Optional[str] = None):
        if file_path is None:
            home = os.path.expanduser("~")
            file_path = os.path.join(home, ".toolbox_custom_presets.json")
        self.file_path = file_path
        self._data: Dict[str, str] = {}
        self._load()

    def _load(self):
        try:
            if os.path.isfile(self.file_path):
                with open(self.file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        self._data = {str(k):str(v) for k,v in data.items()}
        except Exception:
            self._data = {}

    def _save(self):
        try:
            tmp = self.file_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.file_path)
        except Exception:
            pass

    def list_names(self) -> List[str]:
        return sorted(self._data.keys())

    def get_expr(self, name: str) -> Optional[str]:
        return self._data.get(name)

    def set_preset(self, name: str, expr: str):
        self._data[name] = expr
        self._save()

    def del_preset(self, name: str):
        if name in self._data:
            self._data.pop(name, None)
            self._save()


# ==============================================================================
# 线型参数配置管理（自动保存/读取）
# ==============================================================================
class PatternProfileManager:
    """
    保存每种“线型键”的 PatternSettings 配置，其中线型键包括：
      - 固定基础线型：straight/arc/arc2/sine/zigzag/herringbone
      - 自定义预设：custom:NAME
    文件：~/.toolbox_line_profiles.json
    """
    BASE_TYPES = ["straight","arc","arc2","sine","zigzag","herringbone"]

    def __init__(self, file_path: Optional[str] = None, custom_names: Optional[List[str]] = None):
        if file_path is None:
            home = os.path.expanduser("~")
            file_path = os.path.join(home, ".toolbox_line_profiles.json")
        self.file_path = file_path
        self._data: Dict[str, Dict] = {}
        self._load()
        if custom_names:
            for nm in custom_names:
                key = f"custom:{nm}"
                if key not in self._data:
                    self._data[key] = self._default_for(key).to_dict()
        self._save()

    def refresh_customs(self, custom_names: List[str]):
        for nm in custom_names:
            key = f"custom:{nm}"
            if key not in self._data:
                self._data[key] = self._default_for(key).to_dict()
        self._save()

    def _default_for(self, lt: str) -> PatternSettings:
        ps = PatternSettings()
        ps.line_type = lt
        if lt == "sine" or lt.startswith("custom:"):
            ps.sine_amplitude = 6.0
            ps.sine_wavelength = 24.0
        elif lt in ("arc","arc2"):
            ps.arc_radius = 12.0
        elif lt in ("zigzag","herringbone"):
            ps.sine_amplitude = 8.0
            ps.sine_wavelength = 28.0
        ps.groups_count = 1
        return ps

    def _load(self):
        try:
            if os.path.isfile(self.file_path):
                with open(self.file_path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
        except Exception:
            self._data = {}
        # 补齐基础线型
        for lt in self.BASE_TYPES:
            if lt not in self._data: self._data[lt] = self._default_for(lt).to_dict()

    def _save(self):
        try:
            tmp = self.file_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.file_path)
        except Exception:
            pass

    def get(self, lt: str) -> PatternSettings:
        d = self._data.get(lt)
        if not isinstance(d, dict):
            ps = self._default_for(lt)
            self._data[lt] = ps.to_dict()
            self._save()
            return ps
        return PatternSettings.from_dict(d)

    def save(self, ps: PatternSettings):
        lt = ps.line_type
        self._data[lt] = ps.to_dict()
        self._save()

    def export_all_as_settings(self) -> Dict[str, PatternSettings]:
        out: Dict[str, PatternSettings] = {}
        for lt, d in self._data.items():
            out[lt] = PatternSettings.from_dict(d)
        return out


# ==============================================================================
# 全局应用配置（按层线型/颜色、目标宽度等）
# ==============================================================================
class AppConfigManager:
    """
    存储一些与“项目无关”的 UI 状态（例如每层线型覆盖/颜色、目标宽度等），
    目的是“每次运行时自动读入”。
    文件：~/.toolbox_app_state.json
    """
    def __init__(self, file_path: Optional[str] = None):
        if file_path is None:
            home = os.path.expanduser("~")
            file_path = os.path.join(home, ".toolbox_app_state.json")
        self.file_path = file_path
        self.data: Dict = {}
        self._load()

    def _load(self):
        try:
            if os.path.isfile(self.file_path):
                with open(self.file_path, "r", encoding="utf-8") as f:
                    self.data = json.load(f)
        except Exception:
            self.data = {}

    def save(self):
        try:
            tmp = self.file_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.file_path)
        except Exception:
            pass

    def get_per_level_lt(self) -> Dict[str,str]:
        return self.data.get("per_level_lt", {})

    def set_per_level_lt(self, d: Dict[int,str]):
        self.data["per_level_lt"] = {str(k):v for k,v in d.items()}; self.save()

    def get_per_level_cmyk(self) -> Dict[str, List[float]]:
        return self.data.get("per_level_cmyk", {})

    def set_per_level_cmyk(self, d: Dict[int, Tuple[float,float,float,float]]):
        self.data["per_level_cmyk"] = {str(k): [float(x) for x in v] for k,v in d.items()}; self.save()

    def get_target_width(self) -> int:
        return int(self.data.get("target_width", 1000))

    def set_target_width(self, w: int):
        self.data["target_width"] = int(w); self.save()

    def set_levels(self, L: int):
        self.data["levels"] = int(L); self.save()

    def get_levels(self) -> int:
        return int(self.data.get("levels", 8))


# ==============================================================================
# 灰度加载（按位深）
# ==============================================================================
def _load_gray_with_bitdepth_resize(path_or_img: Tuple[str, Optional[Image.Image]], target_w: int) -> GrayInfo:
    path, pil_img = path_or_img
    if path and os.path.isfile(path):
        arr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            if pil_img is None:
                raise RuntimeError("无法加载图像")
            img = ensure_rgb888(pil_img)
            bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            gray8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            h, w = gray8.shape[:2]
            if w != target_w:
                gray8 = cv2.resize(gray8, (target_w, int(round(h * target_w / w))), interpolation=cv2.INTER_AREA)
            return GrayInfo(gray_native=gray8, maxval=255.0, gray_u8=gray8)
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        else:
            gray = arr
        h, w = gray.shape[:2]
        if w != target_w:
            interp = cv2.INTER_AREA if target_w < w else cv2.INTER_LINEAR
            gray = cv2.resize(gray, (target_w, int(round(h * target_w / w))), interpolation=interp)
        if gray.dtype == np.uint8:
            maxval = 255.0
        elif gray.dtype == np.uint16:
            maxval = float(np.max(gray)) if np.max(gray) > 0 else 65535.0
        elif gray.dtype in (np.float32, np.float64):
            mv = float(np.max(gray)); maxval = mv if mv > 0 else 1.0
        else:
            gray = gray.astype(np.float32)
            mv = float(np.max(gray)); maxval = mv if mv > 0 else 1.0
        if gray.dtype == np.uint8:
            gray_u8 = gray
        else:
            gray_u8 = np.clip((gray.astype(np.float64) / max(1e-9, maxval)) * 255.0, 0, 255).astype(np.uint8)
        return GrayInfo(gray_native=gray, maxval=maxval, gray_u8=gray_u8)
    else:
        if pil_img is None:
            raise RuntimeError("无法加载图像")
        img = pil_img
        if img.mode not in ("I;16", "I", "F", "L", "RGB", "RGBA"):
            img = img.convert("RGB")
        if img.mode in ("I;16", "I"):
            gray_native = np.array(img, dtype=np.uint16)
        elif img.mode == "F":
            gray_native = np.array(img, dtype=np.float32)
        elif img.mode == "L":
            gray_native = np.array(img, dtype=np.uint8)
        else:
            arr = cv2.cvtColor(np.array(ensure_rgb888(img)), cv2.COLOR_RGB2BGR)
            gray_native = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        h, w = gray_native.shape[:2]
        if w != target_w:
            interp = cv2.INTER_AREA if target_w < w else cv2.INTER_LINEAR
            gray_native = cv2.resize(gray_native, (target_w, int(round(h * target_w / w))), interpolation=interp)
        if gray_native.dtype == np.uint8:
            maxval = 255.0
            gray_u8 = gray_native
        elif gray_native.dtype == np.uint16:
            mv = float(np.max(gray_native))
            maxval = mv if mv > 0 else 65535.0
            gray_u8 = np.clip((gray_native.astype(np.float64) / max(1e-9, maxval)) * 255.0, 0, 255).astype(np.uint8)
        else:
            mv = float(np.max(gray_native))
            maxval = mv if mv > 0 else 1.0
            gray_u8 = np.clip((gray_native.astype(np.float64) / max(1e-9, maxval)) * 255.0, 0, 255).astype(np.uint8)
        return GrayInfo(gray_native=gray_native, maxval=maxval, gray_u8=gray_u8)


# ==============================================================================
# 轮廓/等高线提取（位深兼容）
# ==============================================================================
class ContourExtractor:
    def __init__(self, cfg: ProcessingConfig):
        self.cfg = cfg

    def quantize_gray_levels(self, gi: GrayInfo) -> np.ndarray:
        L = int(self.cfg.level_count)
        L = max(1, min(64, L))
        g = gi.gray_native.astype(np.float64)
        q = np.floor((g / max(1e-9, gi.maxval)) * L + 1e-9).astype(np.int32)
        return np.clip(q, 0, L)

    def polys_from_quant(self, quant: np.ndarray) -> Dict[int, List[Polygon]]:
        res: Dict[int, List[Polygon]] = {k: [] for k in range(int(self.cfg.level_count)+1)}
        if not SHAPELY_AVAILABLE:
            return res
        H, W = quant.shape[:2]
        L = int(self.cfg.level_count)
        for k in range(L+1):
            mask = (quant == k).astype(np.uint8) * 255
            if mask.max() == 0:
                continue
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            polys: List[Polygon] = []
            for cnt in contours:
                if cnt.ndim == 3 and cnt.shape[1] == 1: pts = cnt.reshape(-1,2)
                else: pts = cnt
                if len(pts) < 3: continue
                poly = Polygon([(float(x), float(y)) for x,y in pts])
                if not poly.is_valid: poly = poly.buffer(0)
                if poly.is_empty or poly.area < 2.0: continue
                polys.append(poly)
            res[k] = polys
        return res

    def extract_mode3(self, gi: GrayInfo) -> Tuple[GrayInfo, Dict[int, List[Polygon]]]:
        quant = self.quantize_gray_levels(gi)
        return gi, self.polys_from_quant(quant)

    def extract_mode2(self, img_resized_rgb: Image.Image) -> Tuple[Optional[GrayInfo], Dict[int, List[Polygon]]]:
        g8 = self._run_dnn_to_gray_u8(img_resized_rgb)
        if g8 is None:
            return None, {k: [] for k in range(int(self.cfg.level_count)+1)}
        gi = GrayInfo(gray_native=g8, maxval=255.0, gray_u8=g8)
        quant = self.quantize_gray_levels(gi)
        return gi, self.polys_from_quant(quant)

    def extract_mode1(self, gi: GrayInfo) -> Tuple[GrayInfo, Dict[int, List[Polygon]]]:
        res: Dict[int, List[Polygon]] = {k: [] for k in range(int(self.cfg.level_count)+1)}
        if not SHAPELY_AVAILABLE:
            return gi, res
        gray = gi.gray_u8
        H, W = gray.shape[:2]
        lvl = int(self.cfg.level_count)
        if self.cfg.lattice.lattice_type == "pixel":
            bs = max(2, int(self.cfg.lattice.pixel_block))
            for y in range(0, H, bs):
                y2 = min(H, y + bs)
                for x in range(0, W, bs):
                    x2 = min(W, x + bs)
                    block = gray[y:y2, x:x2]
                    if block.size == 0: continue
                    m = float(np.mean(block))
                    k = int(np.clip(math.floor(m / 255.0 * lvl + 1e-6), 0, lvl))
                    res[k].append(box(float(x), float(y), float(x2), float(y2)))
        else:
            step = max(4, int(self.cfg.lattice.tri_point_step))
            edges = cv2.Canny(gray, 50, 150)
            ys, xs = np.where(edges > 0)
            edge_points = list(zip(xs.tolist(), ys.tolist()))
            np.random.shuffle(edge_points)
            edge_points = edge_points[:max(0, int(self.cfg.lattice.tri_edge_points))]
            pts = [(x,y) for y in range(0,H,step) for x in range(0,W,step)]
            pts.extend(edge_points)
            for x in (0, W-1):
                for y in range(0,H,step):
                    pts.append((x,y))
            for y in (0, H-1):
                for x in range(0,W,step):
                    pts.append((x,y))
            pts = np.unique(np.array(pts, dtype=np.int32), axis=0)
            if pts.shape[0] >= 3:
                subdiv = cv2.Subdiv2D((0,0,W,H))
                for (x,y) in pts:
                    try: subdiv.insert((int(x), int(y)))
                    except: pass
                triangles = subdiv.getTriangleList()
                for t in triangles:
                    x1,y1,x2,y2,x3,y3 = t
                    if not (0<=x1<W and 0<=x2<W and 0<=x3<W and 0<=y1<H and 0<=y2<H and 0<=y3<H): continue
                    tri = Polygon([(x1,y1),(x2,y2),(x3,y3)])
                    if tri.is_empty or not tri.is_valid: continue
                    minx, miny, maxx, maxy = tri.bounds
                    minx_i, miny_i = max(0,int(minx)), max(0,int(miny))
                    maxx_i, maxy_i = min(W-1,int(maxx)), min(H-1,int(maxy))
                    sub = gray[miny_i:maxy_i+1, minx_i:maxx_i+1]
                    if sub.size == 0: m = 127.0
                    else:
                        mask = np.zeros_like(sub, dtype=np.uint8)
                        pts_poly = np.array([
                            (int(x1-minx_i), int(y1-miny_i)),
                            (int(x2-minx_i), int(y2-miny_i)),
                            (int(x3-minx_i), int(y3-miny_i)),
                        ], dtype=np.int32)
                        cv2.fillPoly(mask, [pts_poly], 255)
                        vals = sub[mask==255]
                        m = float(np.mean(vals)) if vals.size else 127.0
                    k = int(np.clip(math.floor(m / 255.0 * lvl + 1e-6), 0, lvl))
                    res[k].append(tri)
        return gi, res

    def _run_dnn_to_gray_u8(self, img: Image.Image) -> Optional[np.ndarray]:
        cfg = self.cfg.dnn
        rgb = ensure_rgb888(img)
        arr = np.array(rgb)
        oh, ow = arr.shape[:2]
        in_w, in_h = cfg.input_size
        resized = cv2.resize(arr, (in_w, in_h), interpolation=cv2.INTER_AREA)
        blob = resized.astype(np.float32)
        if cfg.input_swap_rb: blob = blob[:,:,::-1]
        if cfg.input_scale != 1.0: blob *= cfg.input_scale
        if cfg.input_std != 0: blob = (blob - cfg.input_mean) / (cfg.input_std if cfg.input_std!=0 else 1.0)
        blob = np.transpose(blob, (2,0,1))[np.newaxis,:]
        out = None
        try:
            net = cv2.dnn.readNetFromONNX(cfg.onnx_path)
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            net.setInput(blob)
            out = net.forward()
        except Exception:
            out = None
        if out is None and cfg.use_onnxruntime and ORT_AVAILABLE:
            try:
                sess = ort.InferenceSession(cfg.onnx_path, providers=["CPUExecutionProvider"])
                out = sess.run(None, {sess.get_inputs()[0].name: blob})[0]
            except Exception:
                out = None
        if out is None: return None
        arr = out
        if arr.ndim == 4: arr = arr[0,0]
        elif arr.ndim == 3: arr = arr[0]
        arr = arr.astype(np.float32)
        arr -= arr.min()
        mx = arr.max()
        if mx>1e-6: arr /= mx
        arr = (arr * 255.0).astype(np.uint8)
        arr = cv2.resize(arr, (ow, oh), interpolation=cv2.INTER_CUBIC)
        return arr


# ==============================================================================
# Pattern 生成器（含 arc2、自定义、组数）
# ==============================================================================
class PatternGenerator:
    def __init__(self, s: PatternSettings, custom_expr_code=None):
        self.s = s
        self.custom_code = custom_expr_code  # SafeMathEvaluator.compile_expr 返回

    def _bounds_and_margin(self, geom) -> Tuple[float,float,float,float,float]:
        minx, miny, maxx, maxy = geom.bounds
        w = maxx - minx; h = maxy - miny
        diag = math.hypot(w, h)
        margin = diag * 0.25 + self.s.spacing_px() * 2
        return minx - margin, miny - margin, maxx + margin, maxy + margin, diag + margin

    def make_straight(self, geom, angle_deg: float) -> List[LineString]:
        if not SHAPELY_AVAILABLE: return []
        minx, miny, maxx, maxy, diag_plus = self._bounds_and_margin(geom)
        spacing = max(0.5, float(self.s.spacing_px()))
        cx, cy = (minx+maxx)*0.5, (miny+maxy)*0.5
        R = max(maxx-minx, maxy-miny) + diag_plus
        y0, y1 = cy - R, cy + R
        n_lines = max(1, int(math.ceil((y1-y0)/spacing))+1)
        ys = (y0 + np.arange(n_lines) * spacing)
        x0, x1 = cx - R, cx + R
        lines = [LineString([(x0, float(y)), (x1, float(y))]) for y in ys]
        if angle_deg % 360 != 0:
            origin = (cx, cy)
            lines = [rotate(ln, angle_deg, origin=origin, use_radians=False) for ln in lines]
        return lines

    def make_arc(self, geom, angle_deg: float) -> List[LineString]:
        if not SHAPELY_AVAILABLE: return []
        minx, miny, maxx, maxy, diag_plus = self._bounds_and_margin(geom)
        spacing = max(0.5, float(self.s.spacing_px()))
        cx, cy = minx, (miny+maxy)*0.5
        Rmax = math.hypot(maxx - cx, maxy - cy) + diag_plus
        R = max(1.0, float(self.s.arc_radius))
        lines: List[LineString] = []
        group_n = max(1, int(self.s.groups_count))
        # 对弧线的“组数”：用起始角等效旋转进行相位偏移
        while R <= Rmax:
            seg = max(32, int((2.0*math.pi*R) / max(1.0, self.s.curve_precision)))
            for g in range(group_n):
                ts = np.linspace(0.0, 2.0*math.pi, seg+1, dtype=np.float64)
                xs = cx + R*np.cos(ts)
                ys = cy + R*np.sin(ts)
                ln = LineString(np.column_stack((xs, ys)).tolist())
                phase_deg = (360.0 * g / group_n) if group_n>1 else 0.0
                ln = rotate(ln, angle_deg + phase_deg, origin=((minx+maxx)*0.5, (miny+maxy)*0.5), use_radians=False)
                lines.append(ln)
            R += spacing
        return lines

    def make_sine_like(self, geom, angle_deg: float, mode: str) -> List[LineString]:
        """
        mode: "sine" | "zigzag" | "herringbone" | "custom"
        自定义和正弦/人字/之字都走类似生成流程，支持组数=相位偏移。
        """
        if not SHAPELY_AVAILABLE: return []
        minx, miny, maxx, maxy, diag_plus = self._bounds_and_margin(geom)
        spacing = max(0.5, float(self.s.spacing_px()))
        A = max(0.1, float(self.s.amplitude_px()))
        wl = max(1.0, float(self.s.wavelength_px()))
        cx, cy = (minx+maxx)*0.5, (miny+maxy)*0.5
        R = max(maxx-minx, maxy-miny) + diag_plus
        y_start = cy - R
        x0, x1 = cx - R, cx + R
        length = x1 - x0
        seg = max(128, int(length / max(1.0, self.s.curve_precision)))
        xs = np.linspace(x0, x1, seg+1, dtype=np.float64)
        base = 2.0 * math.pi / wl
        lines: List[LineString] = []
        group_n = max(1, int(self.s.groups_count))
        y = y_start
        row_idx = 0
        while y <= cy + R:
            for g in range(group_n):
                phase = (2.0*math.pi * g / group_n) if group_n>1 else 0.0
                if mode == "sine":
                    ys = y + A * np.sin(base * (xs - x0) + phase)
                elif mode == "zigzag":
                    mod = np.mod(xs - x0 + (wl * g / group_n), wl) / wl
                    up = mod < 0.5
                    frac = np.where(up, mod/0.5, (1.0 - (mod-0.5)/0.5))
                    ys_offset = (frac * A) - 0.5*A
                    ys = y + ys_offset
                elif mode == "herringbone":
                    phase_x = (wl * 0.5) if (row_idx % 2 == 1) else 0.0
                    mod = np.mod(xs - x0 + phase_x + (wl * g / group_n), wl) / wl
                    up = mod < 0.5
                    frac = np.where(up, mod/0.5, (1.0 - (mod-0.5)/0.5))
                    ys_offset = (frac * A) - 0.5*A
                    ys = y + ys_offset
                else:  # custom
                    if self.custom_code is None:
                        ys = y + A * np.sin(base * (xs - x0) + phase)
                    else:
                        t = base * (xs - x0) + phase  # t 作为表达式变量
                        try:
                            vals = SafeMathEvaluator.eval_on_array(self.custom_code, t.astype(np.float64))
                            ys = y + A * vals
                        except Exception:
                            ys = y + A * np.sin(t)
                ln = LineString(np.column_stack((xs, ys)).tolist())
                if angle_deg % 360 != 0:
                    ln = rotate(ln, angle_deg, origin=(cx, cy), use_radians=False)
                lines.append(ln)
            y += spacing
            row_idx += 1
        return lines

    def make_arc2(self, geom, angle_deg: float) -> List[LineString]:
        if not SHAPELY_AVAILABLE: return []
        minx, miny, maxx, maxy, diag_plus = self._bounds_and_margin(geom)
        R = max(2.0, float(self.s.arc_radius))
        d = max(0.5, float(self.s.spacing_px()))
        if d >= 2.0 * R:
            d = 1.8 * R
        beta = math.acos(clamp(d/(2.0*R), -1.0, 1.0))
        arc_len = 2.0 * beta * R
        seg = max(24, int(arc_len / max(0.5, self.s.curve_precision)))
        ts = np.linspace(-beta, +beta, seg+1, dtype=np.float64)
        base_arc = np.column_stack((R*np.cos(ts), R*np.sin(ts)))
        dx = d
        dy = math.sqrt(max(1e-6, d*d - (d*0.5)*(d*0.5)))
        minx -= (R + dx); miny -= (R + dy)
        maxx += (R + dx); maxy += (R + dy)
        rows: List[float] = []
        y = miny
        while y <= maxy:
            rows.append(y)
            y += dy
        lines: List[LineString] = []
        group_n = max(1, int(self.s.groups_count))
        for row_idx, cy in enumerate(rows):
            base_shift = 0.0 if (row_idx % 2 == 0) else dx*0.5
            for g in range(group_n):
                x0 = minx + base_shift + dx*(g / max(1, group_n))
                xs = []
                x = x0
                while x <= maxx:
                    xs.append(x)
                    x += dx
                for cx in xs:
                    pts = base_arc + np.array([cx, cy])
                    ln = LineString(pts.tolist())
                    if angle_deg % 360 != 0:
                        cx_all = (minx+maxx)*0.5
                        cy_all = (miny+maxy)*0.5
                        ln = rotate(ln, angle_deg, origin=(cx_all, cy_all), use_radians=False)
                    lines.append(ln)
        return lines

    def make(self, geom, angle_deg: float) -> List[LineString]:
        lt = self.s.line_type
        if lt == "straight":    return self.make_straight(geom, angle_deg)
        if lt == "arc":         return self.make_arc(geom, angle_deg)
        if lt == "arc2":        return self.make_arc2(geom, angle_deg)
        if lt == "sine":        return self.make_sine_like(geom, angle_deg, "sine")
        if lt == "zigzag":      return self.make_sine_like(geom, angle_deg, "zigzag")
        if lt == "herringbone": return self.make_sine_like(geom, angle_deg, "herringbone")
        if lt.startswith("custom:"): return self.make_sine_like(geom, angle_deg, "custom")
        return self.make_straight(geom, angle_deg)


# ==============================================================================
# 填充器（分组、线宽调制、每层颜色） —— 支持每层线型覆盖 & 线型参数池
# ==============================================================================
class HatchFiller:
    def __init__(self, s: PatternSettings, profiles: Optional[Dict[str, PatternSettings]] = None, custom_presets: Optional[CustomPresetManager] = None):
        self.s = s
        self.profiles = profiles if profiles is not None else {}
        self.preset_mgr = custom_presets

    def _clip_lines_bulk(self, lines: List[LineString], geom) -> List[LineString]:
        if not lines: return []
        try:
            ml = MultiLineString([ln.coords for ln in lines])
        except Exception:
            ml = MultiLineString(lines)
        inter = geom.intersection(ml)
        if inter.is_empty: return []
        if isinstance(inter, LineString): return [inter]
        if isinstance(inter, MultiLineString): return list(inter.geoms)
        res: List[LineString] = []
        try:
            for g in inter.geoms:
                if isinstance(g, LineString): res.append(g)
                elif isinstance(g, MultiLineString): res.extend(list(g.geoms))
        except Exception:
            pass
        return res

    def _gray_at_u8(self, gi: Optional[GrayInfo], x: float, y: float) -> float:
        if gi is None: return 127.0
        arr = gi.gray_u8
        h, w = arr.shape[:2]
        ix = int(clamp(x, 0, w-1))
        iy = int(clamp(y, 0, h-1))
        return float(arr[iy, ix])

    def _settings_for_line_type(self, lt: Optional[str]) -> PatternSettings:
        if lt is None or lt.strip()=="":
            return copy.copy(self.s)
        if lt in self.profiles:
            ps = copy.copy(self.profiles[lt])
            ps.line_type = lt
            ps.px_per_unit = self.s.px_per_unit
            return ps
        tmp = copy.copy(self.s)
        tmp.line_type = lt
        return tmp

    def _custom_code_for(self, lt: str):
        if lt.startswith("custom:") and self.preset_mgr is not None:
            name = lt.split(":",1)[1]
            expr = self.preset_mgr.get_expr(name)
            if expr:
                try:
                    return SafeMathEvaluator.compile_expr(expr)
                except Exception:
                    return None
        return None

    def fill_level_once(self, level_geom, angle_deg: float, gi: Optional[GrayInfo], override_line_type: Optional[str] = None) -> List[Tuple[LineString, float]]:
        if not SHAPELY_AVAILABLE or level_geom.is_empty: return []
        s_used = self._settings_for_line_type(override_line_type)
        custom_code = self._custom_code_for(s_used.line_type)
        pat = PatternGenerator(s_used, custom_expr_code=custom_code)
        raw_lines = pat.make(level_geom, angle_deg)
        clipped = self._clip_lines_bulk(raw_lines, level_geom)
        if not clipped: return []
        out: List[Tuple[LineString, float]] = []
        if not s_used.linewidth_by_gray or gi is None:
            fixed = 0.5 * (s_used.lw_min_px() + s_used.lw_max_px())
            return [(ln, fixed) for ln in clipped]
        for ln in clipped:
            c = ln.centroid
            g = self._gray_at_u8(gi, c.x, c.y)
            width = (s_used.lw_min_px() + (s_used.lw_max_px() - s_used.lw_min_px()) * (g/255.0))
            out.append((ln, width))
        return out


# ==============================================================================
# 分组 SVG 导出 + AI(EPS) 导出
# ==============================================================================
class GroupedExporter:
    """
    将线条按 level 分组保存：
      groups[level] = [(LineString, width_px), ...]
    以及 per_level RGB 颜色。
    """
    def __init__(self, width: int, height: int, bg: str = "#ffffff"):
        self.w = int(width); self.h = int(height)
        self.bg = bg
        self.groups: Dict[int, List[Tuple[LineString, float]]] = {}
        self.level_rgb: Dict[int, Tuple[int,int,int]] = {}
        self.keep_outline_paths: List[str] = []  # SVG path d 集合（可选）

    def set_level_rgb(self, level: int, rgb: Tuple[int,int,int]):
        self.level_rgb[level] = rgb

    def add_lines(self, level: int, lines: List[Tuple[LineString, float]]):
        if not lines: return
        self.groups.setdefault(level, []).extend(lines)

    def add_poly_outline(self, geom, stroke: str = "#222", sw: float = 0.5):
        if not SHAPELY_AVAILABLE: return
        geoms = []
        if isinstance(geom, (MultiPolygon, GeometryCollection)):
            geoms = [g for g in geom.geoms if isinstance(g, Polygon)]
        elif isinstance(geom, Polygon):
            geoms = [geom]
        else:
            return
        for p in geoms:
            ext = " ".join([f"{x:.2f},{y:.2f}" for (x,y) in p.exterior.coords])
            d = f"M {ext} Z"
            for hole in p.interiors:
                inner = " ".join([f"{x:.2f},{y:.2f}" for (x,y) in hole.coords])
                d += f" M {inner} Z"
            self.keep_outline_paths.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw:.3f}" stroke-linejoin="round"/>')

    def to_svg_string(self) -> str:
        head = f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">'
        bg = f'<rect x="0" y="0" width="{self.w}" height="{self.h}" fill="{self.bg}"/>'
        body_elems: List[str] = [bg]
        # groups
        for level in sorted(self.groups.keys()):
            rgb = self.level_rgb.get(level, (0,0,0))
            color = rgb_to_hex(rgb)
            body_elems.append(f'<g id="level-{level}" stroke="{color}" fill="none" stroke-linecap="round">')
            for ln, sw in self.groups[level]:
                pts = " ".join([f"{x:.2f},{y:.2f}" for (x,y) in ln.coords])
                body_elems.append(f'<polyline points="{pts}" stroke-width="{sw:.3f}"/>')
            body_elems.append("</g>")
        if self.keep_outline_paths:
            body_elems.append('<g id="contours" stroke="#222" fill="none">')
            body_elems.extend(self.keep_outline_paths)
            body_elems.append("</g>")
        tail = "</svg>"
        return "\n".join([head] + body_elems + [tail])

    def export_ai_eps(self, out_path_ai: str, per_level_cmyk_01: Dict[int, Tuple[float,float,float,float]]):
        """
        用 EPS-like 文本输出，按 level 分组，使用 setcmykcolor。
        """
        try:
            with open(out_path_ai, "w", encoding="latin-1") as f:
                f.write("%!PS-Adobe-3.0 EPSF-3.0\n")
                f.write(f"%%BoundingBox: 0 0 {int(self.w)} {int(self.h)}\n")
                f.write("1 setlinecap\n1 setlinejoin\n")
                f.write("/M {moveto} bind def /L {lineto} bind def /S {stroke} bind def\n")
                # 输出组
                for level in sorted(self.groups.keys()):
                    c,m,y,k = per_level_cmyk_01.get(level, (0,0,0,1))
                    f.write(f"%%BeginGroup: level-{level}\n")
                    f.write(f"{c:.3f} {m:.3f} {y:.3f} {k:.3f} setcmykcolor\n")
                    for ln, sw in self.groups[level]:
                        pts = list(ln.coords)
                        if len(pts) < 2: continue
                        f.write(f"{max(0.1, sw):.3f} setlinewidth\nnewpath\n")
                        x0,y0 = pts[0]
                        f.write(f"{x0:.2f} {self.h - y0:.2f} M\n")
                        for (x,y) in pts[1:]:
                            f.write(f"{x:.2f} {self.h - y:.2f} L\n")
                        f.write("S\n")
                    f.write("%%EndGroup\n")
                # 轮廓线（如有），统一深灰
                if self.keep_outline_paths:
                    f.write("0 0 0 0.2 setcmykcolor\n")
                    # 简化：忽略路径重建，略
                f.write("showpage\n%%EOF\n")
        except Exception:
            with open(out_path_ai, "w", encoding="latin-1") as f:
                f.write("%!PS-Adobe-3.0 EPSF-3.0\nshowpage\n%%EOF\n")


# ==============================================================================
# 偏移（直线、逐点法向，支持劈叉线） —— 速度优化版
# ==============================================================================
class OffsetUtils:
    @staticmethod
    def is_almost_straight(coords: List[Tuple[float,float]]) -> bool:
        if len(coords) <= 2: return True
        (x0,y0),(x1,y1) = coords[0], coords[-1]
        vx,vy = (x1-x0),(y1-y0)
        L = math.hypot(vx,vy)
        if L < 1e-9: return True
        vx,vy = vx/L, vy/L
        for (px,py) in coords[1:-1]:
            ux,uy = (px-x0),(py-y0)
            cross = abs(ux*vy - uy*vx)
            if cross > 0.5: return False
        return True

    @staticmethod
    def densify_line_light(ln: LineString, step: float = 1.0) -> LineString:
        coords = list(ln.coords)
        if len(coords) <= 2 or OffsetUtils.is_almost_straight(coords):
            (x0,y0),(x1,y1) = coords[0], coords[-1]
            L = math.hypot(x1-x0,y1-y0)
            if L <= step*1.5: return ln
            n = max(2, int(math.ceil(L / max(1e-3, step))))
            ts = np.linspace(0.0, 1.0, n+1)
            xs = x0 + (x1-x0)*ts
            ys = y0 + (y1-y0)*ts
            return LineString(np.column_stack((xs, ys)).tolist())
        return ln


# ==============================================================================
# 处理器
# ==============================================================================
class ImageProcessor:
    def __init__(self, cfg: ProcessingConfig, preset_mgr: CustomPresetManager):
        self.cfg = cfg
        self.preset_mgr = preset_mgr
        self.extractor = ContourExtractor(cfg)
        self.filler = HatchFiller(cfg.pattern, profiles=cfg.saved_profiles, custom_presets=preset_mgr)

    def _scale_pil_for_processing(self, img: Image.Image) -> Image.Image:
        tw = max(200, int(self.cfg.target_width))
        w, h = img.size
        if w == tw: return ensure_rgb888(img)
        nh = int(round(h * (tw / float(w))))
        return ensure_rgb888(img.resize((tw, nh), Image.LANCZOS))

    def _white_area_geom(self, gi: GrayInfo, ui_thr_0_255: int) -> Optional[MultiPolygon]:
        if not SHAPELY_AVAILABLE: return None
        thr_native = float(ui_thr_0_255) / 255.0 * gi.maxval
        g = gi.gray_native
        mask = (g > thr_native).astype(np.uint8) * 255
        if mask.max() == 0: return None
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys: List[Polygon] = []
        for cnt in contours:
            if cnt.ndim == 3 and cnt.shape[1]==1: pts = cnt.reshape(-1,2)
            else: pts = cnt
            if len(pts) < 3: continue
            poly = Polygon([(float(x), float(y)) for x,y in pts])
            if not poly.is_valid: poly = poly.buffer(0)
            if poly.is_empty or poly.area < 2.0: continue
            polys.append(poly)
        if not polys: return None
        return unary_union(polys)  # type: ignore

    def _prepare(self, img_resized_pil: Image.Image, src_path: str, orig_img: Optional[Image.Image]) -> Tuple[Optional[GrayInfo], Dict[int, List[Polygon]]]:
        if self.cfg.mode == 1:
            gi = _load_gray_with_bitdepth_resize((src_path, orig_img), img_resized_pil.width)
            gi, poly = self.extractor.extract_mode1(gi)
            return gi, poly
        elif self.cfg.mode == 2:
            gi, poly = self.extractor.extract_mode2(img_resized_pil)
            return gi, poly
        else:
            gi = _load_gray_with_bitdepth_resize((src_path, orig_img), img_resized_pil.width)
            gi, poly = self.extractor.extract_mode3(gi)
            return gi, poly

    def _prepare_modulation_images(self, paths: List[str], W: int, H: int, blur_sigma: float) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for p in paths:
            try:
                im = Image.open(p).convert("L")
                w,h = im.size
                if w==0 or h==0: continue
                s = max(W / w, H / h)
                nw, nh = int(math.ceil(w*s)), int(math.ceil(h*s))
                im2 = im.resize((nw, nh), Image.LANCZOS)
                x = max(0, (nw - W)//2); y = max(0, (nh - H)//2)
                im3 = im2.crop((x, y, x+W, y+H))
                arr = np.array(im3)
                if blur_sigma > 1e-6:
                    # sigma 单位：像素
                    arr = cv2.GaussianBlur(arr, ksize=(0,0), sigmaX=blur_sigma, sigmaY=blur_sigma)
                out.append(arr)
            except Exception:
                continue
        return out

    def _variable_normal_offset_inside(self, ln: LineString, gray_map_u8: np.ndarray, max_off_px: float, level_geom, bifurcate: bool=False) -> List[LineString]:
        if max_off_px <= 1e-6 or ln.is_empty: return [ln]
        dense = OffsetUtils.densify_line_light(ln, step=1.0)
        coords = list(dense.coords)
        H, W = gray_map_u8.shape[:2]
        prep_level = shapely_prep(level_geom)
        def sample_u8(xa: np.ndarray, ya: np.ndarray) -> np.ndarray:
            ix = np.clip(xa.astype(np.int32), 0, W-1)
            iy = np.clip(ya.astype(np.int32), 0, H-1)
            return gray_map_u8[iy, ix].astype(np.float32)

        n = len(coords)
        txs = np.zeros(n, dtype=np.float64); tys = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if i==0: (x0,y0),(x1,y1) = coords[i], coords[i+1]
            elif i==n-1: (x0,y0),(x1,y1) = coords[i-1], coords[i]
            else: (x0,y0),(x1,y1) = coords[i-1], coords[i+1]
            L = math.hypot(x1-x0,y1-y0)
            txs[i], tys[i] = ((x1-x0)/L, (y1-y0)/L) if L>1e-9 else (0.0,0.0)

        pts_pos: List[Tuple[float,float]] = []
        pts_neg: List[Tuple[float,float]] = []

        for i in range(n):
            x,y = coords[i]
            tx,ty = txs[i], tys[i]
            nx,ny = -ty, tx
            if nx==0.0 and ny==0.0:
                pts_pos.append((x,y)); pts_neg.append((x,y)); continue
            g = float(sample_u8(np.array([x]), np.array([y]))[0])
            d_target = (g/255.0) * max_off_px
            if d_target <= 0.0:
                pts_pos.append((x,y)); pts_neg.append((x,y)); continue
            # +normal
            lo,hi = 0.0, d_target
            for _ in range(10):
                mid = 0.5*(lo+hi)
                px,py = x+nx*mid, y+ny*mid
                if prep_level.covers(Point(px,py)): lo = mid
                else: hi = mid
            d_ok = lo
            pts_pos.append((x+nx*d_ok, y+ny*d_ok))
            # -normal（仅当劈叉线启用）
            if bifurcate:
                lo,hi = 0.0, d_target
                for _ in range(10):
                    mid = 0.5*(lo+hi)
                    px,py = x-nx*mid, y-ny*mid
                    if prep_level.covers(Point(px,py)): lo = mid
                    else: hi = mid
                d_ok2 = lo
                pts_neg.append((x-nx*d_ok2, y-ny*d_ok2))
            else:
                pts_neg.append((x,y))

        res: List[LineString] = []
        try:
            ln_pos = LineString(pts_pos); res.append(ln_pos)
            if bifurcate:
                ln_neg = LineString(pts_neg); res.append(ln_neg)
        except Exception:
            res = [ln]
        return res

    def process_full(self, image_orig_pil: Image.Image, src_path: str, progress_cb=None) -> Tuple[Optional[str], Optional[GroupedExporter]]:
        if not SHAPELY_AVAILABLE:
            messagebox.showerror("错误", "需要 shapely：pip install shapely")
            return None, None
        img_resized = self._scale_pil_for_processing(image_orig_pil)
        w,h = img_resized.size

        # 实际尺寸模式：更新 px_per_unit
        if self.cfg.pattern.real_mode:
            phys_w = max(1e-6, float(self.cfg.pattern.physical_width))
            px_per_unit = float(w) / phys_w
            self.cfg.pattern.px_per_unit = px_per_unit
            for ps in self.cfg.saved_profiles.values():
                ps.px_per_unit = px_per_unit

        if progress_cb: progress_cb(2)
        gi, level_polys = self._prepare(img_resized, src_path, image_orig_pil)

        exp = GroupedExporter(w, h)
        filled_union = GeometryCollection()
        L = int(self.cfg.level_count)

        white_geom = None
        if self.cfg.pattern.skip_white_areas and gi is not None:
            white_geom = self._white_area_geom(gi, int(self.cfg.pattern.white_threshold))

        # 为导出准备每层颜色（默认黑 K100）
        per_level_rgb: Dict[int, Tuple[int,int,int]] = {}
        per_level_cmyk_01: Dict[int, Tuple[float,float,float,float]] = {}
        for k in range(L+1):
            cmyk = self.cfg.per_level_cmyk.get(k, (0.0,0.0,0.0,1.0))
            per_level_cmyk_01[k] = cmyk
            per_level_rgb[k] = cmyk_01_to_rgb_255(*cmyk)
            exp.set_level_rgb(k, per_level_rgb[k])

        # 准备偏移动图：实尺寸 & 直线 & 存在图像
        mod_maps: List[np.ndarray] = []
        enable_mod = self.cfg.pattern.real_mode and (self.cfg.pattern.line_type == "straight") and (len(self.cfg.level_image_paths) > 0)
        if enable_mod:
            paths = self.cfg.level_image_paths[:max(0, L+1)]
            mod_maps = self._prepare_modulation_images(paths, w, h, blur_sigma=float(self.cfg.pattern.blur_sigma))

        for k in range(L+1):
            if progress_cb: progress_cb(5 + 90 * (k / max(1, L)))
            polys = level_polys.get(k, [])
            if not polys: continue
            level_union = unary_union(polys) if len(polys)>1 else polys[0]

            if not filled_union.is_empty:
                level_union = level_union.difference(filled_union)
            if white_geom is not None and not white_geom.is_empty:
                level_union = level_union.difference(white_geom)
            if level_union.is_empty: continue

            angle = lerp(self.cfg.pattern.angle_start, self.cfg.pattern.angle_end, 0.0 if L==0 else (k/float(L)))
            override_lt = self.cfg.per_level_line_type.get(k, None)
            if override_lt == "默认": override_lt = None

            # 使用最新 profiles 与自定义预设
            self.filler = HatchFiller(self.cfg.pattern, profiles=self.cfg.saved_profiles, custom_presets=self.preset_mgr)

            lines = self.filler.fill_level_once(level_union, angle, gi, override_line_type=override_lt)
            # 偏移调制（仅直线 + 实尺寸模式）
            if enable_mod and len(mod_maps)>0:
                mod_map = mod_maps[k % len(mod_maps)]
                max_off = self.cfg.pattern.max_offset_px()
                bif = bool(self.cfg.pattern.split_lines)
                new_lines: List[Tuple[LineString,float]] = []
                for ln, sw in lines:
                    shifted_list = self._variable_normal_offset_inside(ln, mod_map, max_off, level_union, bifurcate=bif)
                    if bif and len(shifted_list)==2:
                        new_lines.append((shifted_list[0], max(0.1, sw*0.5)))
                        new_lines.append((shifted_list[1], max(0.1, sw*0.5)))
                    else:
                        new_lines.append((shifted_list[0], sw))
                lines = new_lines

            # 分组添加
            exp.add_lines(k, lines)
            if self.cfg.pattern.keep_contour_outline:
                exp.add_poly_outline(level_union, sw=0.5)

            try:
                filled_union = filled_union.union(level_union)
            except Exception:
                filled_union = unary_union([filled_union, level_union])

        if progress_cb: progress_cb(100)
        svg = exp.to_svg_string()
        return svg, exp

    def process_preview(self, image_orig_pil: Image.Image, src_path: str, roi: Tuple[int,int,int,int], progress_cb=None) -> Optional[Image.Image]:
        x,y,w,h = roi
        sub = image_orig_pil.crop((x,y,x+w,y+h))
        svg, _ = self.process_full(sub, src_path, progress_cb)
        if svg is None: return None
        return self._rasterize_svg_subset(svg, (w,h))

    @staticmethod
    def _rasterize_svg_subset(svg: str, size: Tuple[int,int]) -> Image.Image:
        w,h = size
        img = Image.new("RGB", (w,h), (255,255,255))
        dr = ImageDraw.Draw(img)
        # 简化渲染（解析 polyline）
        for line in svg.splitlines():
            s = line.strip()
            if s.startswith("<polyline"):
                pts_attr = _attr_between(s, 'points="', '"')
                sw_attr = _attr_between(s, 'stroke-width="', '"')
                color_attr = None
                # 如果 polyline 没有 stroke 属性，则从上级 <g stroke=""> 继承；此处简化为黑色
                if not pts_attr: continue
                pts = []
                for pair in pts_attr.split():
                    if ',' in pair:
                        x,y = pair.split(',')
                        pts.append((float(x), float(y)))
                sw = int(max(1, round(float(sw_attr or "1"))))
                if len(pts) >= 2:
                    dr.line(pts, fill=(0,0,0), width=sw)
        return img


# ==============================================================================
# 100×100 线型预览
# ==============================================================================
class PatternPreview:
    def __init__(self, s: PatternSettings, preset_mgr: CustomPresetManager):
        self.s = s
        self.preset_mgr = preset_mgr
    def render(self, size: Tuple[int,int]=(100,100)) -> Image.Image:
        w,h = size
        img = Image.new("RGB", (w,h), (255,255,255))
        dr = ImageDraw.Draw(img)
        if not SHAPELY_AVAILABLE:
            spacing = max(1, int(round(self.s.spacing_px())))
            y = 0
            while y <= h:
                dr.line([(0,y),(w,y)], fill=(0,0,0), width=max(1,int(self.s.lw_min_px())))
                y += spacing
            return img
        from shapely.geometry import Polygon as SPolygon
        geom = SPolygon([(0,0),(w,0),(w,h),(0,h)])
        # 支持自定义表达式
        code = None
        if self.s.line_type.startswith("custom:"):
            name = self.s.line_type.split(":",1)[1]
            expr = self.preset_mgr.get_expr(name)
            if expr:
                try: code = SafeMathEvaluator.compile_expr(expr)
                except Exception: code = None
        pg = PatternGenerator(self.s, custom_expr_code=code)
        mid_angle = 0.5*(self.s.angle_start + self.s.angle_end)
        lines = pg.make(geom, mid_angle)
        n = max(1, len(lines))
        lw_min = self.s.lw_min_px(); lw_max = self.s.lw_max_px()
        # 批量裁剪
        filler = HatchFiller(self.s)
        clipped = filler._clip_lines_bulk(lines, geom)
        for i, ln in enumerate(clipped):
            if ln.is_empty: continue
            sw = lw_min + (lw_max - lw_min) * (i / max(1, n-1))
            pts = list(ln.coords)
            dr.line(pts, fill=(0,0,0), width=max(1, int(round(sw))))
        return img


# ==============================================================================
# 画板
# ==============================================================================
class PaintBoard(ttk.Frame):
    def __init__(self, master, state: AppState, **kwargs):
        super().__init__(master, **kwargs)
        self.state = state
        self.brush_color = "#000000"
        self.brush_size = tk.IntVar(value=6)
        self.mode = tk.StringVar(value="brush")

        self.canvas = tk.Canvas(self, bg="#ffffff", width=640, height=360, highlightthickness=1, highlightbackground="#ccc")
        self.canvas.grid(row=1, column=0, columnspan=8, sticky="nsew", padx=4, pady=4)
        self.columnconfigure(0, weight=1); self.rowconfigure(1, weight=1)

        ttk.Button(self, text="画笔", command=lambda: self.mode.set("brush")).grid(row=0, column=0, padx=2, pady=2)
        ttk.Button(self, text="橡皮", command=lambda: self.mode.set("eraser")).grid(row=0, column=1, padx=2, pady=2)
        ttk.Label(self, text="粗细").grid(row=0, column=2)
        self.scl_size = ttk.Scale(self, from_=1, to=80, variable=self.brush_size, orient=tk.HORIZONTAL, length=140)
        self.scl_size.grid(row=0, column=3, padx=2)
        self.ent_size = ttk.Entry(self, width=5); self.ent_size.grid(row=0, column=4, padx=2)
        self.ent_size.insert(0, str(self.brush_size.get()))
        self.ent_size.bind("<Return>", lambda e: self._sync_entry_to_var(self.ent_size, self.brush_size, int))
        self.brush_size.trace_add("write", lambda *args: self._sync_var_to_entry(self.brush_size, self.ent_size))
        ttk.Button(self, text="颜色", command=self.choose_color).grid(row=0, column=5, padx=2)
        ttk.Button(self, text="清空", command=self.clear).grid(row=0, column=6, padx=2)
        ttk.Button(self, text="导出到输入图像", command=self.export_to_input).grid(row=0, column=7, padx=2)

        self._img: Optional[Image.Image] = None
        self._img_tk: Optional[ImageTk.PhotoImage] = None
        self._draw: Optional[ImageDraw.ImageDraw] = None
        self._last_xy: Optional[Tuple[int,int]] = None

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        self.load_from_state()

    def _sync_entry_to_var(self, entry: ttk.Entry, var: tk.Variable, cast):
        try:
            v = cast(entry.get()); var.set(v)
        except Exception: pass
    def _sync_var_to_entry(self, var: tk.Variable, entry: ttk.Entry):
        try:
            entry.delete(0, tk.END); entry.insert(0, str(var.get()))
        except Exception: pass
    def choose_color(self):
        c = colorchooser.askcolor(color=self.brush_color)[1]
        if c: self.brush_color = c
    def load_from_state(self):
        if self.state.image_orig is not None: self._img = self.state.image_orig.copy()
        else: self._img = Image.new("RGB", (800,450), (255,255,255))
        self._draw = ImageDraw.Draw(self._img); self._refresh()
    def _refresh(self):
        if self._img is None: return
        disp = image_thumbnail(self._img, (self.canvas.winfo_width(), self.canvas.winfo_height()))
        self._img_tk = ImageTk.PhotoImage(disp)
        self.canvas.delete("all")
        self.canvas.create_image(0,0,anchor=tk.NW,image=self._img_tk)
    def on_press(self, e): self._last_xy = (e.x, e.y)
    def on_drag(self, e):
        if self._last_xy is None or self._img is None or self._draw is None: return
        x0,y0 = self._last_xy; x1,y1 = e.x, e.y
        sx = self._img.width / max(1, self.canvas.winfo_width())
        sy = self._img.height / max(1, self.canvas.winfo_height())
        ix0,iy0 = int(x0*sx), int(y0*sy)
        ix1,iy1 = int(x1*sx), int(y1*sy)
        w = int(self.brush_size.get())
        col = (255,255,255) if self.mode.get()=="eraser" else tuple(int(self.brush_color.lstrip('#')[i:i+2], 16) for i in (0,2,4))
        self._draw.line([ix0,iy0,ix1,iy1], fill=col, width=w)
        self._last_xy = (x1,y1); self._refresh()
    def on_release(self, e): self._last_xy = None
    def clear(self):
        if self._img is None: return
        self._img.paste((255,255,255), (0,0,self._img.width,self._img.height)); self._refresh()
    def export_to_input(self):
        if self._img is None: return
        self.state.image_orig = self._img.copy()
        messagebox.showinfo("画板", "已将画板内容覆盖到输入图像。")


# ==============================================================================
# 主界面
# ==============================================================================
class App(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.master: tk.Tk = master
        self.state = AppState()

        # 预设与配置管理
        self.preset_mgr = CustomPresetManager()
        self.profile_mgr = PatternProfileManager(custom_names=self.preset_mgr.list_names())
        self.app_cfg = AppConfigManager()

        # 初始配置
        self.cfg = ProcessingConfig()
        self.cfg.target_width = self.app_cfg.get_target_width()
        self.cfg.level_count = self.app_cfg.get_levels()

        # 处理器
        self.processor = ImageProcessor(self.cfg, self.preset_mgr)

        # 状态集合
        self.level_img_paths_ui: List[str] = []
        # 恢复每层线型/颜色
        self.per_level_lt: Dict[int, str] = {int(k):v for k,v in self.app_cfg.get_per_level_lt().items()}
        plc = self.app_cfg.get_per_level_cmyk()
        self.per_level_cmyk: Dict[int, Tuple[float,float,float,float]] = {int(k):tuple(map(float,v)) for k,v in plc.items()}

        self._loading_profile = False
        self._last_linetype = "straight"

        # UI
        self._build_ui()
        self._layout()
        self._bind()

        # 初次载入当前线型配置
        self._load_profile_to_ui(self.var_line_type.get())
        self._update_real_size_labels()
        self._sync_profiles_to_cfg()
        self._reload_custom_table()
        self._reload_preset_list()
        self._update_100_preview()

    # ---------- UI ----------
    def _build_ui(self):
        self.master.title("图片处理工具箱（等高线填充 + 自定义预设 + 分组颜色 + SVG/AI导出）")
        self.master.geometry("1420x900")
        self.state.window_width = 1420; self.state.window_height = 900

        self.toolbar = ttk.Frame(self)
        self.btn_open = ttk.Button(self.toolbar, text="打开图片", command=self.open_image)
        self.btn_preview = ttk.Button(self.toolbar, text="生成局部预览", command=self.generate_preview)
        self.btn_export = ttk.Button(self.toolbar, text="导出 SVG", command=self.export_svg)
        self.btn_export_ai = ttk.Button(self.toolbar, text="导出 AI", command=self.export_ai)
        self.btn_refresh_all = ttk.Button(self.toolbar, text="刷新", command=self.refresh_all)
        self.btn_cancel = ttk.Button(self.toolbar, text="取消", command=self.cancel_processing)
        self.progress = ttk.Progressbar(self.toolbar, orient=tk.HORIZONTAL, mode="determinate", length=240)
        self.lbl_status = ttk.Label(self.toolbar, text="", foreground="#007a2e")

        # 左侧预览
        self.left = ttk.Frame(self)
        self.group_input = ttk.LabelFrame(self.left, text="输入图像预览")
        self.cvs_input = tk.Canvas(self.group_input, bg="#f7f7f7", width=360, height=240)
        self.cvs_input.create_text(180,120, text="未载入", fill="#999")
        self.group_prev = ttk.LabelFrame(self.left, text="局部处理预览（ROI）")
        self.cvs_prev = tk.Canvas(self.group_prev, bg="#fbfbfb", width=360, height=240)
        self.cvs_prev.create_text(180,120, text="点击“生成局部预览”", fill="#999")

        # 右侧 notebook
        self.nb = ttk.Notebook(self)

        # --- 基础/模式 ---
        self.tab_basic = ttk.Frame(self.nb)
        self.scale_frame = ttk.LabelFrame(self.tab_basic, text="统一缩放设置")
        ttk.Label(self.scale_frame, text="处理宽度(px)").grid(row=0, column=0, sticky="e")
        self.var_target_w = tk.IntVar(value=self.cfg.target_width)
        self.spn_target_w = ttk.Spinbox(self.scale_frame, from_=400, to=4000, increment=50, textvariable=self.var_target_w, width=8, command=self._sync_cfg)
        self.spn_target_w.grid(row=0, column=1, sticky="w", padx=4, pady=2)

        self.mode_frame = ttk.LabelFrame(self.tab_basic, text="模式选择")
        self.var_mode = tk.IntVar(value=self.cfg.mode)
        ttk.Radiobutton(self.mode_frame, text="模式1：晶格化", variable=self.var_mode, value=1, command=self._sync_cfg).grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Radiobutton(self.mode_frame, text="模式2：DNN（model_int8.onnx）", variable=self.var_mode, value=2, command=self._sync_cfg).grid(row=0, column=1, sticky="w", padx=4, pady=2)
        ttk.Radiobutton(self.mode_frame, text="模式3：灰度分级", variable=self.var_mode, value=3, command=self._sync_cfg).grid(row=0, column=2, sticky="w", padx=4, pady=2)
        ttk.Label(self.mode_frame, text="等级数（0~64）").grid(row=1, column=0, sticky="e", padx=4)
        self.var_levels = tk.IntVar(value=self.cfg.level_count)
        self.spn_levels = ttk.Spinbox(self.mode_frame, from_=1, to=64, textvariable=self.var_levels, width=5, command=self._sync_cfg)
        self.spn_levels.grid(row=1, column=1, sticky="w")

        # 实际尺寸模式
        self.real_frame = ttk.LabelFrame(self.tab_basic, text="实际尺寸模式")
        self.var_real_mode = tk.BooleanVar(value=self.cfg.pattern.real_mode)
        ttk.Checkbutton(self.real_frame, text="启用实际尺寸模式", variable=self.var_real_mode, command=self._sync_cfg).grid(row=0, column=0, sticky="w", padx=4)
        ttk.Label(self.real_frame, text="单位").grid(row=0, column=1, sticky="e")
        self.var_unit = tk.StringVar(value=self.cfg.pattern.unit)
        ttk.Radiobutton(self.real_frame, text="mm", variable=self.var_unit, value="mm", command=self._sync_cfg).grid(row=0, column=2, sticky="w")
        ttk.Radiobutton(self.real_frame, text="inch", variable=self.var_unit, value="inch", command=self._sync_cfg).grid(row=0, column=3, sticky="w")

        ttk.Label(self.real_frame, text="物理宽度").grid(row=1, column=0, sticky="e")
        self.var_phys_w = tk.DoubleVar(value=self.cfg.pattern.physical_width)
        self.ent_phys_w = ttk.Entry(self.real_frame, textvariable=self.var_phys_w, width=10)
        self.ent_phys_w.grid(row=1, column=1, sticky="w", padx=4)
        self.lbl_phys_w_unit = ttk.Label(self.real_frame, text="mm"); self.lbl_phys_w_unit.grid(row=1, column=2, sticky="w")
        ttk.Label(self.real_frame, text="物理高度").grid(row=1, column=3, sticky="e")
        self.lbl_phys_h_val = ttk.Label(self.real_frame, text="--"); self.lbl_phys_h_val.grid(row=1, column=4, sticky="w", padx=4)

        # 晶格设置
        self.lattice_frame = ttk.LabelFrame(self.tab_basic, text="晶格化设置（模式1）")
        self.var_lat_type = tk.StringVar(value=self.cfg.lattice.lattice_type)
        ttk.Label(self.lattice_frame, text="类型").grid(row=0, column=0, sticky="e")
        self.cmb_lat = ttk.Combobox(self.lattice_frame, values=["low_poly","pixel"], textvariable=self.var_lat_type, state="readonly")
        self.cmb_lat.grid(row=0, column=1, sticky="w", padx=4, pady=2)
        ttk.Label(self.lattice_frame, text="像素块大小").grid(row=1, column=0, sticky="e")
        self.var_pix_block = tk.IntVar(value=self.cfg.lattice.pixel_block)
        ttk.Spinbox(self.lattice_frame, from_=4, to=64, increment=2, textvariable=self.var_pix_block, width=6, command=self._sync_cfg).grid(row=1, column=1, sticky="w")
        ttk.Label(self.lattice_frame, text="三角点步长").grid(row=2, column=0, sticky="e")
        self.var_tri_step = tk.IntVar(value=self.cfg.lattice.tri_point_step)
        ttk.Spinbox(self.lattice_frame, from_=4, to=64, increment=2, textvariable=self.var_tri_step, width=6, command=self._sync_cfg).grid(row=2, column=1, sticky="w")
        ttk.Label(self.lattice_frame, text="边缘附加点数").grid(row=3, column=0, sticky="e")
        self.var_tri_edge = tk.IntVar(value=self.cfg.lattice.tri_edge_points)
        ttk.Spinbox(self.lattice_frame, from_=0, to=2000, increment=50, textvariable=self.var_tri_edge, width=6, command=self._sync_cfg).grid(row=3, column=1, sticky="w")

        # DNN
        self.dnn_frame = ttk.LabelFrame(self.tab_basic, text="DNN 设置（模式2）")
        ttk.Label(self.dnn_frame, text="ONNX 模型文件").grid(row=0, column=0, sticky="e")
        self.var_onnx = tk.StringVar(value=self.cfg.dnn.onnx_path)
        self.ent_onnx = ttk.Entry(self.dnn_frame, textvariable=self.var_onnx, width=44); self.ent_onnx.grid(row=0, column=1, sticky="w", padx=4, pady=2)
        ttk.Button(self.dnn_frame, text="浏览...", command=self._browse_onnx).grid(row=0, column=2, padx=2)
        self.var_use_ort = tk.BooleanVar(value=self.cfg.dnn.use_onnxruntime)
        ttk.Checkbutton(self.dnn_frame, text="失败时使用 onnxruntime", variable=self.var_use_ort, command=self._sync_cfg).grid(row=1, column=1, sticky="w")
        ttk.Label(self.dnn_frame, text="输入尺寸 W,H").grid(row=2, column=0, sticky="e")
        self.var_inw = tk.IntVar(value=self.cfg.dnn.input_size[0])
        self.var_inh = tk.IntVar(value=self.cfg.dnn.input_size[1])
        ttk.Spinbox(self.dnn_frame, from_=64, to=2048, textvariable=self.var_inw, width=6, command=self._sync_cfg).grid(row=2, column=1, sticky="w")
        ttk.Spinbox(self.dnn_frame, from_=64, to=2048, textvariable=self.var_inh, width=6, command=self._sync_cfg).grid(row=2, column=2, sticky="w")

        # --- 填充/线型 ---
        self.tab_pat = ttk.Frame(self.nb)

        self.pat_frame = ttk.LabelFrame(self.tab_pat, text="线型与角度")
        ttk.Label(self.pat_frame, text="线型").grid(row=0, column=0, sticky="e")
        self.var_line_type = tk.StringVar(value=self.cfg.pattern.line_type)
        base_types = ["straight","arc","arc2","sine","zigzag","herringbone"]
        custom_list = [f"custom:{n}" for n in self.preset_mgr.list_names()]
        self.cmb_linetype = ttk.Combobox(self.pat_frame,
                                         values=base_types + custom_list,
                                         textvariable=self.var_line_type, state="readonly", width=22)
        self.cmb_linetype.grid(row=0, column=1, sticky="w", padx=4, pady=2)

        ttk.Label(self.pat_frame, text="起始角度").grid(row=1, column=0, sticky="e")
        self.var_ang_start = tk.DoubleVar(value=self.cfg.pattern.angle_start)
        self.scl_ang_start = ttk.Scale(self.pat_frame, from_=0, to=180, variable=self.var_ang_start, orient=tk.HORIZONTAL, length=180, command=lambda e: self._sync_cfg())
        self.scl_ang_start.grid(row=1, column=1, sticky="w")
        self.ent_ang_start = ttk.Entry(self.pat_frame, width=6); self.ent_ang_start.grid(row=1, column=2, sticky="w", padx=4)
        self.ent_ang_start.insert(0, str(self.var_ang_start.get()))
        self.ent_ang_start.bind("<Return>", lambda e: self._entry_to_var(self.ent_ang_start, self.var_ang_start, float))

        ttk.Label(self.pat_frame, text="结束角度").grid(row=2, column=0, sticky="e")
        self.var_ang_end = tk.DoubleVar(value=self.cfg.pattern.angle_end)
        self.scl_ang_end = ttk.Scale(self.pat_frame, from_=0, to=180, variable=self.var_ang_end, orient=tk.HORIZONTAL, length=180, command=lambda e: self._sync_cfg())
        self.scl_ang_end.grid(row=2, column=1, sticky="w")
        self.ent_ang_end = ttk.Entry(self.pat_frame, width=6); self.ent_ang_end.grid(row=2, column=2, sticky="w", padx=4)
        self.ent_ang_end.insert(0, str(self.var_ang_end.get()))
        self.ent_ang_end.bind("<Return>", lambda e: self._entry_to_var(self.ent_ang_end, self.var_ang_end, float))

        ttk.Label(self.pat_frame, text="密度").grid(row=3, column=0, sticky="e")
        self.var_density = tk.IntVar(value=self.cfg.pattern.density)
        self.spn_density = ttk.Spinbox(self.pat_frame, from_=1, to=400, textvariable=self.var_density, width=6, command=self._sync_cfg)
        self.spn_density.grid(row=3, column=1, sticky="w")
        self.lbl_density_hint = ttk.Label(self.pat_frame, text="（普通：每100px；实尺寸：每10mm/0.5in）", foreground="#666")
        self.lbl_density_hint.grid(row=3, column=2, sticky="w")

        self.width_frame = ttk.LabelFrame(self.tab_pat, text="线宽与调制")
        ttk.Label(self.width_frame, text="最小线宽").grid(row=0, column=0, sticky="e")
        self.var_lw_min = tk.DoubleVar(value=self.cfg.pattern.linewidth_min)
        self.scl_lw_min = ttk.Scale(self.width_frame, from_=0.1, to=8.0, variable=self.var_lw_min, orient=tk.HORIZONTAL, length=180, command=lambda e: self._sync_cfg())
        self.scl_lw_min.grid(row=0, column=1, sticky="w")
        self.ent_lw_min = ttk.Entry(self.width_frame, width=6); self.ent_lw_min.grid(row=0, column=2, sticky="w", padx=4)
        self.ent_lw_min.insert(0, str(self.var_lw_min.get()))
        self.ent_lw_min.bind("<Return>", lambda e: self._entry_to_var(self.ent_lw_min, self.var_lw_min, float))
        self.lbl_lw_min_unit = ttk.Label(self.width_frame, text="px"); self.lbl_lw_min_unit.grid(row=0, column=3, sticky="w")

        ttk.Label(self.width_frame, text="最大线宽").grid(row=1, column=0, sticky="e")
        self.var_lw_max = tk.DoubleVar(value=self.cfg.pattern.linewidth_max)
        self.scl_lw_max = ttk.Scale(self.width_frame, from_=0.1, to=12.0, variable=self.var_lw_max, orient=tk.HORIZONTAL, length=180, command=lambda e: self._sync_cfg())
        self.scl_lw_max.grid(row=1, column=1, sticky="w")
        self.ent_lw_max = ttk.Entry(self.width_frame, width=6); self.ent_lw_max.grid(row=1, column=2, sticky="w", padx=4)
        self.ent_lw_max.insert(0, str(self.var_lw_max.get()))
        self.ent_lw_max.bind("<Return>", lambda e: self._entry_to_var(self.ent_lw_max, self.var_lw_max, float))
        self.lbl_lw_max_unit = ttk.Label(self.width_frame, text="px"); self.lbl_lw_max_unit.grid(row=1, column=3, sticky="w")

        self.var_lw_by_gray = tk.BooleanVar(value=self.cfg.pattern.linewidth_by_gray)
        ttk.Checkbutton(self.width_frame, text="按灰度调制线宽", variable=self.var_lw_by_gray, command=self._sync_cfg).grid(row=2, column=1, sticky="w")
        self.var_keep_outline = tk.BooleanVar(value=self.cfg.pattern.keep_contour_outline)
        ttk.Checkbutton(self.width_frame, text="保留原始轮廓线", variable=self.var_keep_outline, command=self._sync_cfg).grid(row=3, column=1, sticky="w")

        self.skip_frame = ttk.LabelFrame(self.tab_pat, text="跳过白色区域")
        self.var_skip_white = tk.BooleanVar(value=self.cfg.pattern.skip_white_areas)
        ttk.Checkbutton(self.skip_frame, text="启用", variable=self.var_skip_white, command=self._sync_cfg).grid(row=0, column=0, sticky="w", padx=4)
        ttk.Label(self.skip_frame, text="白阈值(0~255 UI，自适应位深)").grid(row=0, column=1, sticky="e")
        self.var_white_thr = tk.IntVar(value=self.cfg.pattern.white_threshold)
        self.scl_white_thr = ttk.Scale(self.skip_frame, from_=0, to=255, variable=self.var_white_thr, orient=tk.HORIZONTAL, length=180, command=lambda e: self._sync_cfg())
        self.scl_white_thr.grid(row=0, column=2, sticky="w")
        self.ent_white_thr = ttk.Entry(self.skip_frame, width=6); self.ent_white_thr.grid(row=0, column=3, sticky="w", padx=4)
        self.ent_white_thr.insert(0, str(self.var_white_thr.get()))
        self.ent_white_thr.bind("<Return>", lambda e: self._entry_to_var(self.ent_white_thr, self.var_white_thr, int))

        self.curve_frame = ttk.LabelFrame(self.tab_pat, text="曲线与参数")
        ttk.Label(self.curve_frame, text="曲线精度(小=精细)").grid(row=0, column=0, sticky="e")
        self.var_curve_prec = tk.DoubleVar(value=self.cfg.pattern.curve_precision)
        self.scl_curve_prec = ttk.Scale(self.curve_frame, from_=0.5, to=10.0, variable=self.var_curve_prec, orient=tk.HORIZONTAL, length=180, command=lambda e: self._sync_cfg())
        self.scl_curve_prec.grid(row=0, column=1, sticky="w")
        self.ent_curve_prec = ttk.Entry(self.curve_frame, width=6); self.ent_curve_prec.grid(row=0, column=2, sticky="w", padx=4)
        self.ent_curve_prec.insert(0, str(self.var_curve_prec.get()))
        self.ent_curve_prec.bind("<Return>", lambda e: self._entry_to_var(self.ent_curve_prec, self.var_curve_prec, float))

        ttk.Label(self.curve_frame, text="圆弧半径(px)").grid(row=1, column=0, sticky="e")
        self.var_arc_r = tk.DoubleVar(value=self.cfg.pattern.arc_radius)
        self.spn_arc_r = ttk.Spinbox(self.curve_frame, from_=2.0, to=240.0, increment=1.0, textvariable=self.var_arc_r, width=8, command=self._sync_cfg)
        self.spn_arc_r.grid(row=1, column=1, sticky="w")

        ttk.Separator(self.curve_frame, orient=tk.HORIZONTAL).grid(row=2, column=0, columnspan=6, sticky="ew", pady=4)

        ttk.Label(self.curve_frame, text="正弦/自定义 振幅").grid(row=3, column=0, sticky="e")
        self.var_amp = tk.DoubleVar(value=self.cfg.pattern.sine_amplitude)
        self.scl_amp = ttk.Scale(self.curve_frame, from_=0.5, to=120.0, variable=self.var_amp, orient=tk.HORIZONTAL, length=180, command=lambda e: self._sync_cfg())
        self.scl_amp.grid(row=3, column=1, sticky="w")
        self.ent_amp = ttk.Entry(self.curve_frame, width=8); self.ent_amp.grid(row=3, column=2, sticky="w", padx=4)
        self.ent_amp.insert(0, str(self.var_amp.get()))
        self.ent_amp.bind("<Return>", lambda e: self._entry_to_var(self.ent_amp, self.var_amp, float))
        self.lbl_amp_unit = ttk.Label(self.curve_frame, text="px"); self.lbl_amp_unit.grid(row=3, column=3, sticky="w")

        ttk.Label(self.curve_frame, text="波长/尺度").grid(row=4, column=0, sticky="e")
        self.var_wl = tk.DoubleVar(value=self.cfg.pattern.sine_wavelength)
        self.scl_wl = ttk.Scale(self.curve_frame, from_=2.0, to=360.0, variable=self.var_wl, orient=tk.HORIZONTAL, length=180, command=lambda e: self._sync_cfg())
        self.scl_wl.grid(row=4, column=1, sticky="w")
        self.ent_wl = ttk.Entry(self.curve_frame, width=8); self.ent_wl.grid(row=4, column=2, sticky="w", padx=4)
        self.ent_wl.insert(0, str(self.var_wl.get()))
        self.ent_wl.bind("<Return>", lambda e: self._entry_to_var(self.ent_wl, self.var_wl, float))
        self.lbl_wl_unit = ttk.Label(self.curve_frame, text="px"); self.lbl_wl_unit.grid(row=4, column=3, sticky="w")

        ttk.Label(self.curve_frame, text="线组数(除直线)").grid(row=5, column=0, sticky="e")
        self.var_group_count = tk.IntVar(value=self.cfg.pattern.groups_count)
        self.spn_group_count = ttk.Spinbox(self.curve_frame, from_=1, to=8, textvariable=self.var_group_count, width=6, command=self._sync_cfg)
        self.spn_group_count.grid(row=5, column=1, sticky="w")

        self.group_100 = ttk.LabelFrame(self.tab_pat, text="线型与线宽预览（100×100）")
        self.cvs_100 = tk.Canvas(self.group_100, width=120, height=120, bg="#ffffff", highlightthickness=1, highlightbackground="#ccc")

        # 等级灰度图序列（直线+实尺寸）
        self.mod_frame = ttk.LabelFrame(self.tab_pat, text="等级灰度图序列（直线 + 实际尺寸模式）")
        self.tree = ttk.Treeview(self.mod_frame, columns=("path",), show="headings", height=5)
        self.tree.heading("path", text="图像路径（自动灰度/等比覆盖裁切）")
        self.tree.column("path", width=440, anchor="w")
        self.tree.grid(row=0, column=0, columnspan=8, sticky="nsew", padx=4, pady=4)
        self.mod_frame.rowconfigure(0, weight=1); self.mod_frame.columnconfigure(0, weight=1)
        self.btn_add_img = ttk.Button(self.mod_frame, text="添加...", command=self._add_mod_images)
        self.btn_del_img = ttk.Button(self.mod_frame, text="移除", command=self._del_mod_images)
        self.btn_up_img = ttk.Button(self.mod_frame, text="上移", command=self._up_mod_image)
        self.btn_dn_img = ttk.Button(self.mod_frame, text="下移", command=self._dn_mod_image)
        self.btn_add_img.grid(row=1, column=0, sticky="w", padx=4, pady=2)
        self.btn_del_img.grid(row=1, column=1, sticky="w", padx=4, pady=2)
        self.btn_up_img.grid(row=1, column=2, sticky="w", padx=4, pady=2)
        self.btn_dn_img.grid(row=1, column=3, sticky="w", padx=4, pady=2)

        ttk.Label(self.mod_frame, text="最大偏移").grid(row=2, column=0, sticky="e")
        self.var_max_offset = tk.DoubleVar(value=self.cfg.pattern.max_offset_phys)
        self.scl_max_off = ttk.Scale(self.mod_frame, from_=0.0, to=10.0, variable=self.var_max_offset, orient=tk.HORIZONTAL, length=200, command=lambda e: self._sync_cfg())
        self.scl_max_off.grid(row=2, column=1, sticky="w")
        self.ent_max_off = ttk.Entry(self.mod_frame, width=8); self.ent_max_off.grid(row=2, column=2, sticky="w", padx=4)
        self.ent_max_off.insert(0, str(self.var_max_offset.get()))
        self.ent_max_off.bind("<Return>", lambda e: self._entry_to_var(self.ent_max_off, self.var_max_offset, float))
        self.lbl_max_off_unit = ttk.Label(self.mod_frame, text="mm"); self.lbl_max_off_unit.grid(row=2, column=3, sticky="w")

        self.var_split = tk.BooleanVar(value=self.cfg.pattern.split_lines)
        ttk.Checkbutton(self.mod_frame, text="劈叉线", variable=self.var_split, command=self._sync_cfg).grid(row=2, column=4, sticky="w", padx=6)

        ttk.Label(self.mod_frame, text="偏移平滑 σ").grid(row=2, column=5, sticky="e")
        self.var_blur_sigma = tk.DoubleVar(value=self.cfg.pattern.blur_sigma)
        self.scl_blur_sigma = ttk.Scale(self.mod_frame, from_=0.0, to=10.0, variable=self.var_blur_sigma, orient=tk.HORIZONTAL, length=140, command=lambda e: self._sync_cfg())
        self.scl_blur_sigma.grid(row=2, column=6, sticky="w")
        self.ent_blur_sigma = ttk.Entry(self.mod_frame, width=6); self.ent_blur_sigma.grid(row=2, column=7, sticky="w", padx=4)
        self.ent_blur_sigma.insert(0, str(self.var_blur_sigma.get()))
        self.ent_blur_sigma.bind("<Return>", lambda e: self._entry_to_var(self.ent_blur_sigma, self.var_blur_sigma, float))

        self.lbl_mod_hint = ttk.Label(self.mod_frame, text="提示：数量≤等级数+1；不足时按顺序循环使用。", foreground="#666")
        self.lbl_mod_hint.grid(row=3, column=0, columnspan=8, sticky="w", padx=6)

        # 画板
        self.tab_paint = PaintBoard(self.nb, self.state)

        # --- 自定义填充（伪彩 + 每层编号 + 每层线型/颜色） ---
        self.tab_custom = ttk.Frame(self.nb)
        self.custom_prev_group = ttk.LabelFrame(self.tab_custom, text="自定义填充预览（分级伪彩 + 每等级一次编号）")
        self.cvs_custom = tk.Canvas(self.custom_prev_group, bg="#fdfdfd", width=420, height=300, highlightthickness=1, highlightbackground="#ccc")
        self.cvs_custom.create_text(210,150, text="点击下方“生成自定义预览”", fill="#999")
        self.btn_custom_preview = ttk.Button(self.custom_prev_group, text="生成自定义预览", command=self._update_custom_preview)

        self.custom_table_group = ttk.LabelFrame(self.tab_custom, text="每层设置（线型 + CMYK 颜色）")
        self.custom_tree = ttk.Treeview(self.custom_table_group, columns=("level","linetype","C","M","Y","K"), show="headings", height=12)
        for i,(hdr,wid,anc) in enumerate([
            ("等级",80,"center"),("线型",160,"center"),
            ("C",60,"center"),("M",60,"center"),("Y",60,"center"),("K",60,"center")
        ]):
            self.custom_tree.heading(self.custom_tree["columns"][i], text=hdr)
            self.custom_tree.column(self.custom_tree["columns"][i], width=wid, anchor=anc)
        self.custom_tree.grid(row=0, column=0, columnspan=10, sticky="nsew", padx=4, pady=4)
        self.custom_table_group.rowconfigure(0, weight=1); self.custom_table_group.columnconfigure(0, weight=1)

        ttk.Label(self.custom_table_group, text="设置选中等级为：").grid(row=1, column=0, sticky="e", padx=4)
        self.var_custom_lt = tk.StringVar(value="默认")
        self.cmb_custom_lt = ttk.Combobox(self.custom_table_group,
                                          values=["默认","straight","arc","arc2","sine","zigzag","herringbone"]+[f"custom:{n}" for n in self.preset_mgr.list_names()],
                                          textvariable=self.var_custom_lt, state="readonly", width=18)
        self.cmb_custom_lt.grid(row=1, column=1, sticky="w")
        self.btn_apply_custom = ttk.Button(self.custom_table_group, text="应用线型到选中", command=self._apply_custom_lt)
        self.btn_clear_custom = ttk.Button(self.custom_table_group, text="清除选中自定义线型", command=self._clear_custom_lt)
        self.btn_reset_all_custom = ttk.Button(self.custom_table_group, text="清除全部自定义线型", command=self._reset_all_custom)
        self.btn_apply_custom.grid(row=1, column=2, sticky="w", padx=6)
        self.btn_clear_custom.grid(row=1, column=3, sticky="w")
        self.btn_reset_all_custom.grid(row=1, column=4, sticky="w", padx=6)

        ttk.Label(self.custom_table_group, text="CMYK(0-100%)：").grid(row=2, column=0, sticky="e")
        self.var_c = tk.IntVar(value=0); self.var_m = tk.IntVar(value=0)
        self.var_y = tk.IntVar(value=0); self.var_k = tk.IntVar(value=100)
        ttk.Spinbox(self.custom_table_group, from_=0, to=100, textvariable=self.var_c, width=5).grid(row=2, column=1, sticky="w")
        ttk.Spinbox(self.custom_table_group, from_=0, to=100, textvariable=self.var_m, width=5).grid(row=2, column=2, sticky="w")
        ttk.Spinbox(self.custom_table_group, from_=0, to=100, textvariable=self.var_y, width=5).grid(row=2, column=3, sticky="w")
        ttk.Spinbox(self.custom_table_group, from_=0, to=100, textvariable=self.var_k, width=5).grid(row=2, column=4, sticky="w")
        self.btn_apply_color = ttk.Button(self.custom_table_group, text="应用颜色到选中", command=self._apply_custom_color)
        self.btn_clear_color = ttk.Button(self.custom_table_group, text="清除选中颜色(默认黑)", command=self._clear_custom_color)
        self.btn_apply_color.grid(row=2, column=5, sticky="w", padx=6)
        self.btn_clear_color.grid(row=2, column=6, sticky="w")

        # --- 线条预设选项卡 ---
        self.tab_presets = ttk.Frame(self.nb)
        self.preset_left = ttk.LabelFrame(self.tab_presets, text="预设列表")
        self.lst_presets = tk.Listbox(self.preset_left, height=14, exportselection=False)
        self.btn_preset_add = ttk.Button(self.preset_left, text="新增/保存", command=self._save_preset)
        self.btn_preset_del = ttk.Button(self.preset_left, text="删除", command=self._del_preset)

        self.preset_right = ttk.LabelFrame(self.tab_presets, text="编辑预设")
        ttk.Label(self.preset_right, text="名称（只含字母/数字/下划线）").grid(row=0, column=0, sticky="e")
        self.var_preset_name = tk.StringVar(value="mywave")
        ttk.Entry(self.preset_right, textvariable=self.var_preset_name, width=24).grid(row=0, column=1, sticky="w", padx=4, pady=4)
        ttk.Label(self.preset_right, text="表达式 f(t)，t 为变量（支持 sin,cos,tan,exp,log,sqrt 等）").grid(row=1, column=0, sticky="e")
        self.var_preset_expr = tk.StringVar(value="sin(t)")
        ttk.Entry(self.preset_right, textvariable=self.var_preset_expr, width=56).grid(row=1, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(self.preset_right, text="说明：曲线按 y = y0 + 振幅 * f( 2π*(x/波长) + 相位 ) 生成；组数>1 时相位均分。").grid(row=2, column=0, columnspan=2, sticky="w", padx=4)

        self.nb.add(self.tab_basic, text="基础/模式")
        self.nb.add(self.tab_pat, text="填充/线型")
        self.nb.add(self.tab_custom, text="自定义填充")
        self.nb.add(self.tab_presets, text="线条预设")
        self.nb.add(self.tab_paint, text="画板")

    def _layout(self):
        self.grid(row=0, column=0, sticky="nsew")
        self.master.rowconfigure(0, weight=1); self.master.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1); self.columnconfigure(1, weight=1)

        self.toolbar.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.toolbar.columnconfigure(8, weight=1)
        self.btn_open.grid(row=0, column=0, padx=4, pady=6)
        self.btn_preview.grid(row=0, column=1, padx=4)
        self.btn_export.grid(row=0, column=2, padx=4)
        self.btn_export_ai.grid(row=0, column=3, padx=4)
        self.btn_refresh_all.grid(row=0, column=4, padx=4)
        self.btn_cancel.grid(row=0, column=5, padx=4)
        self.progress.grid(row=0, column=6, padx=8, pady=6, sticky="e")
        self.lbl_status.grid(row=0, column=8, padx=8, sticky="w")

        self.left.grid(row=1, column=0, sticky="nsw", padx=6, pady=6)
        self.group_input.grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        self.cvs_input.grid(row=0, column=0, padx=4, pady=4)
        self.group_prev.grid(row=1, column=0, sticky="ew", padx=4, pady=4)
        self.cvs_prev.grid(row=0, column=0, padx=4, pady=4)

        self.nb.grid(row=1, column=1, sticky="nsew", padx=6, pady=6)

        # 基础/模式 Tab
        self.scale_frame.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        self.mode_frame.grid(row=1, column=0, sticky="ew", padx=6, pady=6)
        self.real_frame.grid(row=0, column=1, rowspan=2, sticky="nsew", padx=6, pady=6)
        self.lattice_frame.grid(row=2, column=0, sticky="nsew", padx=6, pady=6)
        self.dnn_frame.grid(row=2, column=1, sticky="nsew", padx=6, pady=6)

        # 填充/线型 Tab
        self.pat_frame.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=6)
        self.width_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=6, pady=6)
        self.skip_frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=6, pady=6)
        self.curve_frame.grid(row=3, column=0, columnspan=2, sticky="ew", padx=6, pady=6)
        self.group_100.grid(row=0, column=2, rowspan=4, sticky="nsew", padx=6, pady=6)
        self.cvs_100.grid(row=0, column=0, padx=4, pady=4)
        self.mod_frame.grid(row=4, column=0, columnspan=3, sticky="nsew", padx=6, pady=6)
        self._update_mod_frame_visibility()

        # 自定义填充 Tab
        self.custom_prev_group.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self.custom_prev_group.columnconfigure(0, weight=1)
        self.cvs_custom.grid(row=0, column=0, padx=6, pady=6)
        self.btn_custom_preview.grid(row=1, column=0, sticky="w", padx=8, pady=2)

        self.custom_table_group.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)
        self.tab_custom.rowconfigure(1, weight=1); self.tab_custom.columnconfigure(0, weight=1)

        # 预设 Tab
        self.preset_left.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self.preset_right.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
        self.tab_presets.columnconfigure(0, weight=1); self.tab_presets.columnconfigure(1, weight=2)
        self.tab_presets.rowconfigure(0, weight=1)

        self.lst_presets.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self.btn_preset_add.grid(row=1, column=0, sticky="ew", padx=6, pady=2)
        self.btn_preset_del.grid(row=2, column=0, sticky="ew", padx=6, pady=2)

    def _bind(self):
        self.master.bind("<Configure>", self._on_resize)
        self.nb.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self.cmb_lat.bind("<<ComboboxSelected>>", lambda e: self._sync_cfg())

        def on_linetype_change(_e=None):
            new_lt = self.var_line_type.get()
            self._save_current_profile(self._last_linetype)
            self._load_profile_to_ui(new_lt)
            self._last_linetype = new_lt
            self._sync_cfg()
        self.cmb_linetype.bind("<<ComboboxSelected>>", on_linetype_change)

        # scale ↔ entry
        self.var_ang_start.trace_add("write", lambda *args: self._var_to_entry(self.var_ang_start, self.ent_ang_start))
        self.var_ang_end.trace_add("write", lambda *args: self._var_to_entry(self.var_ang_end, self.ent_ang_end))
        self.var_lw_min.trace_add("write", lambda *args: self._var_to_entry(self.var_lw_min, self.ent_lw_min))
        self.var_lw_max.trace_add("write", lambda *args: self._var_to_entry(self.var_lw_max, self.ent_lw_max))
        self.var_curve_prec.trace_add("write", lambda *args: self._var_to_entry(self.var_curve_prec, self.ent_curve_prec))
        self.var_white_thr.trace_add("write", lambda *args: self._var_to_entry(self.var_white_thr, self.ent_white_thr))
        self.var_amp.trace_add("write", lambda *args: self._var_to_entry(self.var_amp, self.ent_amp))
        self.var_wl.trace_add("write", lambda *args: self._var_to_entry(self.var_wl, self.ent_wl))
        self.var_max_offset.trace_add("write", lambda *args: self._var_to_entry(self.var_max_offset, self.ent_max_off))
        self.var_blur_sigma.trace_add("write", lambda *args: self._var_to_entry(self.var_blur_sigma, self.ent_blur_sigma))

        self.lst_presets.bind("<<ListboxSelect>>", self._on_select_preset)

    # ---------- 事件 ----------
    def _on_resize(self, e):
        self.state.window_width = max(200, int(self.master.winfo_width()))
        self.state.window_height = max(200, int(self.master.winfo_height()))
        max_w = int(self.state.window_width * 0.30)
        for cvs in (self.cvs_input, self.cvs_prev):
            cw = cvs.winfo_width()
            new_w = min(max_w, max(260, cw))
            new_h = int(new_w * 0.7)
            cvs.config(width=new_w, height=new_h)
        cmax_w = int(self.state.window_width * 0.40)
        cmax_h = int(self.state.window_height * 0.40)
        self.cvs_custom.config(width=cmax_w, height=min(cmax_h, int(cmax_w*0.75)))
        self._refresh_left()
        self._update_100_preview()

    def _on_tab_changed(self, e):
        tab = self.nb.tab(self.nb.select(), "text")
        if tab == "自定义填充":
            self._reload_custom_table()
            self._update_custom_preview()
        elif tab == "线条预设":
            self._reload_preset_list()

    def _browse_onnx(self):
        p = filedialog.askopenfilename(title="选择 ONNX 模型", filetypes=[("ONNX", "*.onnx"), ("所有文件", "*.*")])
        if p:
            self.var_onnx.set(p); self._sync_cfg()

    def _entry_to_var(self, entry: ttk.Entry, var: tk.Variable, caster):
        try:
            v = caster(entry.get()); var.set(v); self._sync_cfg()
        except Exception: pass
    def _var_to_entry(self, var: tk.Variable, entry: ttk.Entry):
        try:
            entry.delete(0, tk.END); entry.insert(0, str(var.get()))
        except Exception: pass
        self._update_100_preview()

    def _update_unit_labels(self):
        if self.cfg.pattern.real_mode:
            u = "mm" if self.cfg.pattern.unit=="mm" else "inch"
            for lbl in (self.lbl_lw_min_unit, self.lbl_lw_max_unit, self.lbl_amp_unit, self.lbl_wl_unit, self.lbl_max_off_unit):
                lbl.config(text=u)
            self.lbl_phys_w_unit.config(text=u)
            self.lbl_density_hint.config(text="（实尺寸：每10mm/0.5in）")
        else:
            self.lbl_lw_min_unit.config(text="px")
            self.lbl_lw_max_unit.config(text="px")
            self.lbl_amp_unit.config(text="px")
            self.lbl_wl_unit.config(text="px")
            self.lbl_max_off_unit.config(text="mm/in")
            self.lbl_phys_w_unit.config(text=self.cfg.pattern.unit)
            self.lbl_density_hint.config(text="（普通：每100px）")

    def _update_mod_frame_visibility(self):
        show = self.var_real_mode.get() and (self.var_line_type.get() == "straight")
        if show: self.mod_frame.grid()
        else: self.mod_frame.grid_remove()

    def _update_real_size_labels(self):
        if self.state.image_orig is None:
            self.lbl_phys_h_val.config(text="--"); return
        tw = max(200, int(self.var_target_w.get()))
        w0,h0 = self.state.image_orig.size
        nh = int(round(h0 * (tw / float(w0))))
        if not self.var_real_mode.get():
            self.lbl_phys_h_val.config(text="--"); return
        unit = self.var_unit.get()
        phys_w = max(1e-6, float(self.var_phys_w.get()))
        px_per_unit = tw / phys_w
        phys_h = nh / px_per_unit
        self.lbl_phys_h_val.config(text=f"{phys_h:.2f} {unit}")

    # ---------- Profile 自动保存/读取 ----------
    def _collect_ui_to_settings(self, lt: Optional[str] = None) -> PatternSettings:
        ps = PatternSettings()
        ps.line_type = lt if lt else self.var_line_type.get()
        ps.density = int(self.var_density.get())
        ps.angle_start = float(self.var_ang_start.get())
        ps.angle_end = float(self.var_ang_end.get())
        ps.linewidth_min = float(self.var_lw_min.get())
        ps.linewidth_max = float(self.var_lw_max.get())
        ps.linewidth_by_gray = bool(self.var_lw_by_gray.get())
        ps.keep_contour_outline = bool(self.var_keep_outline.get())
        ps.curve_precision = float(self.var_curve_prec.get())
        ps.arc_radius = float(self.var_arc_r.get())
        ps.sine_amplitude = float(self.var_amp.get())
        ps.sine_wavelength = float(self.var_wl.get())
        ps.groups_count = int(self.var_group_count.get())
        ps.skip_white_areas = bool(self.var_skip_white.get())
        ps.white_threshold = int(self.var_white_thr.get())

        ps.real_mode = bool(self.var_real_mode.get())
        ps.unit = self.var_unit.get()
        ps.physical_width = float(self.var_phys_w.get())
        if ps.real_mode:
            ps.linewidth_min_phys = float(self.var_lw_min.get())
            ps.linewidth_max_phys = float(self.var_lw_max.get())
            ps.sine_amplitude_phys = float(self.var_amp.get())
            ps.sine_wavelength_phys = float(self.var_wl.get())
            ps.max_offset_phys = float(self.var_max_offset.get())
        ps.split_lines = bool(self.var_split.get())
        ps.blur_sigma = float(self.var_blur_sigma.get())
        return ps

    def _apply_settings_to_ui(self, ps: PatternSettings):
        self._loading_profile = True
        try:
            self.var_density.set(ps.density)
            self.var_ang_start.set(ps.angle_start)
            self.var_ang_end.set(ps.angle_end)
            self.var_real_mode.set(ps.real_mode)
            self.var_unit.set(ps.unit)
            self.var_phys_w.set(ps.physical_width)

            if ps.real_mode:
                self.var_lw_min.set(ps.linewidth_min_phys)
                self.var_lw_max.set(ps.linewidth_max_phys)
                self.var_amp.set(ps.sine_amplitude_phys)
                self.var_wl.set(ps.sine_wavelength_phys)
                self.var_max_offset.set(ps.max_offset_phys)
            else:
                self.var_lw_min.set(ps.linewidth_min)
                self.var_lw_max.set(ps.linewidth_max)
                self.var_amp.set(ps.sine_amplitude)
                self.var_wl.set(ps.sine_wavelength)
                self.var_max_offset.set(ps.max_offset_phys)

            self.var_lw_by_gray.set(ps.linewidth_by_gray)
            self.var_keep_outline.set(ps.keep_contour_outline)
            self.var_curve_prec.set(ps.curve_precision)
            self.var_arc_r.set(ps.arc_radius)
            self.var_skip_white.set(ps.skip_white_areas)
            self.var_white_thr.set(ps.white_threshold)
            self.var_group_count.set(ps.groups_count)
            self.var_split.set(ps.split_lines)
            self.var_blur_sigma.set(ps.blur_sigma)

            self._update_mod_frame_visibility()
            self._update_unit_labels()
            self._update_100_preview()
        finally:
            self._loading_profile = False

    def _save_current_profile(self, lt: Optional[str] = None):
        if self._loading_profile:
            return
        ps = self._collect_ui_to_settings(lt)
        self.profile_mgr.save(ps)
        self._sync_profiles_to_cfg()

    def _load_profile_to_ui(self, lt: str):
        ps = self.profile_mgr.get(lt)
        self._apply_settings_to_ui(ps)

    def _sync_profiles_to_cfg(self):
        self.cfg.saved_profiles = self.profile_mgr.export_all_as_settings()
        cur_lt = self.var_line_type.get()
        cur_ps = copy.copy(self.cfg.saved_profiles.get(cur_lt, PatternSettings()))
        cur_ps.line_type = cur_lt
        self.cfg.pattern = cur_ps
        self.processor = ImageProcessor(self.cfg, self.preset_mgr)

    def _sync_cfg(self):
        if not self._loading_profile:
            lt = self.var_line_type.get()
            cur_ps = self._collect_ui_to_settings(lt)
            self.cfg.pattern = cur_ps
            self._save_current_profile(lt)

        self.cfg.target_width = int(self.var_target_w.get()); self.app_cfg.set_target_width(self.cfg.target_width)
        self.cfg.mode = int(self.var_mode.get())
        self.cfg.level_count = int(self.var_levels.get()); self.app_cfg.set_levels(self.cfg.level_count)

        self.cfg.lattice.lattice_type = self.var_lat_type.get()
        self.cfg.lattice.pixel_block = int(self.var_pix_block.get())
        self.cfg.lattice.tri_point_step = int(self.var_tri_step.get())
        self.cfg.lattice.tri_edge_points = int(self.var_tri_edge.get())

        self.cfg.dnn.onnx_path = self.var_onnx.get()
        self.cfg.dnn.use_onnxruntime = bool(self.var_use_ort.get())
        self.cfg.dnn.input_size = (int(self.var_inw.get()), int(self.var_inh.get()))

        self._update_100_preview()
        self._update_unit_labels()
        self._update_real_size_labels()
        self._update_mod_frame_visibility()

        self.cfg.level_image_paths = list(self.level_img_paths_ui)

        # 每层线型/颜色写入 cfg + 持久化
        self.cfg.per_level_line_type = dict(self.per_level_lt)
        self.cfg.per_level_cmyk = dict(self.per_level_cmyk)
        self.app_cfg.set_per_level_lt(self.per_level_lt)
        self.app_cfg.set_per_level_cmyk(self.per_level_cmyk)

        self._reload_custom_table()

    def _refresh_left(self):
        if self.state.image_orig is not None:
            max_w = int(self.state.window_width * 0.30) - 16
            max_h = int(max_w * 0.7)
            thumb = image_thumbnail(self.state.image_orig, (max_w, max_h))
            tkimg = ImageTk.PhotoImage(thumb)
            self.cvs_input.delete("all")
            self.cvs_input.create_image(0,0,anchor=tk.NW,image=tkimg)
            self.cvs_input.image = tkimg
        else:
            self.cvs_input.delete("all")
            self.cvs_input.create_text(self.cvs_input.winfo_width()//2, self.cvs_input.winfo_height()//2, text="未载入", fill="#999")
        if self.state.last_preview_svg is None and not hasattr(self.cvs_prev, "image"):
            self.cvs_prev.delete("all")
            self.cvs_prev.create_text(self.cvs_prev.winfo_width()//2, self.cvs_prev.winfo_height()//2, text="点击“生成局部预览”", fill="#999")

    def _update_100_preview(self):
        pp = PatternPreview(self.cfg.pattern, self.preset_mgr)
        img = pp.render((100,100))
        tkimg = ImageTk.PhotoImage(img)
        self.cvs_100.delete("all")
        cw = self.cvs_100.winfo_width(); ch = self.cvs_100.winfo_height()
        x = max(0, (cw - img.width)//2); y = max(0, (ch - img.height)//2)
        self.cvs_100.create_image(x,y,anchor=tk.NW,image=tkimg)
        self.cvs_100.image = tkimg

    # ---------- 自定义预览（伪彩 + 每等级一次编号） ----------
    def _update_custom_preview(self):
        if self.state.image_orig is None:
            self._set_status("请先打开一张图片。"); return
        try:
            img_resized = self.processor._scale_pil_for_processing(self.state.image_orig)
            gi = None; quant = None

            if self.cfg.mode == 2:
                g8 = self.processor.extractor._run_dnn_to_gray_u8(img_resized)
                if g8 is None:
                    self._set_status("DNN 失败，无法得到灰度。")
                    return
                gi = GrayInfo(gray_native=g8, maxval=255.0, gray_u8=g8)
            else:
                gi = _load_gray_with_bitdepth_resize((self.state.image_path, self.state.image_orig), img_resized.width)
            quant = self.processor.extractor.quantize_gray_levels(gi)  # 0..L

            L = int(self.cfg.level_count)
            L = max(1, min(64, L))
            gray_bg = (quant.astype(np.float32) / max(1, L) * 255.0).astype(np.uint8)
            base = Image.fromarray(gray_bg, mode="L").convert("RGB")

            color_img = Image.new("RGB", base.size, (0,0,0))
            color_np = np.array(color_img)
            for k in range(L+1):
                mask = (quant == k)
                if not np.any(mask): continue
                hue = (k / max(1.0, L+1.0)) * 360.0
                col = hsv_to_rgb(hue, 0.75, 1.0)
                color_np[mask] = col
            color_img = Image.fromarray(color_np, mode="RGB")
            alpha = 0.45
            blend = Image.blend(base, color_img, alpha=alpha)

            dr = ImageDraw.Draw(blend)
            fnt = None
            try:
                fsize = max(24, int(0.05 * min(blend.size)))
                for name in ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf"):
                    try:
                        fnt = ImageFont.truetype(name, fsize)
                        break
                    except Exception:
                        fnt = None
                if fnt is None:
                    fnt = ImageFont.load_default()
            except Exception:
                fnt = ImageFont.load_default()

            H, W = quant.shape[:2]
            for k in range(L+1):
                mask = (quant == k).astype(np.uint8)*255
                if mask.max() == 0: continue
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours: continue
                areas = [cv2.contourArea(c) for c in contours]
                idx = int(np.argmax(areas))
                cnt = contours[idx]
                if len(cnt) < 3:
                    cx, cy = W//2, H//2
                else:
                    M = cv2.moments(cnt)
                    if abs(M.get("m00",0)) < 1e-6:
                        x,y,wc,hc = cv2.boundingRect(cnt)
                        cx, cy = x+wc//2, y+hc//2
                    else:
                        cx = int(M["m10"]/M["m00"]); cy = int(M["m01"]/M["m00"])
                txt = str(k)
                for ox,oy in ((-2,0),(2,0),(0,-2),(0,2),(-2,-2),(2,2),(-2,2),(2,-2)):
                    dr.text((cx+ox, cy+oy), txt, fill=(0,0,0), font=fnt, anchor="mm")
                dr.text((cx, cy), txt, fill=(255,255,240), font=fnt, anchor="mm")

            max_w = int(self.state.window_width * 0.40)
            max_h = int(self.state.window_height * 0.40)
            thumb = image_thumbnail(blend, (max_w, max_h))
            tkimg = ImageTk.PhotoImage(thumb)
            self.cvs_custom.delete("all")
            self.cvs_custom.create_image(0,0,anchor=tk.NW,image=tkimg)
            self.cvs_custom.image = tkimg
            self._set_status("自定义预览已更新。")
        except Exception as e:
            traceback.print_exc()
            self._set_status(f"自定义预览异常：{e}")

    # ---------- 自定义表 ----------
    def _reload_custom_table(self):
        for i in self.custom_tree.get_children():
            self.custom_tree.delete(i)
        L = int(self.var_levels.get())
        for k in range(L+1):
            lt = self.per_level_lt.get(k, "默认")
            cmyk = self.per_level_cmyk.get(k, (0.0,0.0,0.0,1.0))
            C,M,Y,K = [int(round(v*100)) for v in cmyk]
            self.custom_tree.insert("", "end", values=(k, lt, C, M, Y, K))

    def _apply_custom_lt(self):
        sel = self.custom_tree.selection()
        if not sel:
            self._set_status("请先在表中选择一个等级行。")
            return
        lt = self.var_custom_lt.get()
        if lt == "默认":
            for item in sel:
                level = int(self.custom_tree.item(item,"values")[0])
                if level in self.per_level_lt:
                    self.per_level_lt.pop(level, None)
                self.custom_tree.set(item, "linetype", "默认")
        else:
            for item in sel:
                level = int(self.custom_tree.item(item,"values")[0])
                self.per_level_lt[level] = lt
                self.custom_tree.set(item, "linetype", lt)
        self._sync_cfg()
        self._set_status("已应用线型到所选等级。")

    def _clear_custom_lt(self):
        sel = self.custom_tree.selection()
        if not sel: return
        for item in sel:
            level = int(self.custom_tree.item(item,"values")[0])
            if level in self.per_level_lt:
                self.per_level_lt.pop(level, None)
            self.custom_tree.set(item, "linetype", "默认")
        self._sync_cfg()
        self._set_status("已清除所选行的自定义线型。")

    def _reset_all_custom(self):
        self.per_level_lt.clear()
        self._reload_custom_table()
        self._sync_cfg()
        self._set_status("已清除全部自定义线型设置。")

    def _apply_custom_color(self):
        sel = self.custom_tree.selection()
        if not sel:
            self._set_status("请先选择要设置颜色的行。"); return
        C = clamp(self.var_c.get()/100.0, 0.0, 1.0)
        M = clamp(self.var_m.get()/100.0, 0.0, 1.0)
        Y = clamp(self.var_y.get()/100.0, 0.0, 1.0)
        K = clamp(self.var_k.get()/100.0, 0.0, 1.0)
        for item in sel:
            level = int(self.custom_tree.item(item,"values")[0])
            self.per_level_cmyk[level] = (C,M,Y,K)
            self.custom_tree.set(item, "C", int(round(C*100)))
            self.custom_tree.set(item, "M", int(round(M*100)))
            self.custom_tree.set(item, "Y", int(round(Y*100)))
            self.custom_tree.set(item, "K", int(round(K*100)))
        self._sync_cfg()
        self._set_status("已应用颜色到所选等级。")

    def _clear_custom_color(self):
        sel = self.custom_tree.selection()
        if not sel: return
        for item in sel:
            level = int(self.custom_tree.item(item,"values")[0])
            if level in self.per_level_cmyk:
                self.per_level_cmyk.pop(level, None)
            self.custom_tree.set(item, "C", 0)
            self.custom_tree.set(item, "M", 0)
            self.custom_tree.set(item, "Y", 0)
            self.custom_tree.set(item, "K", 100)
        self._sync_cfg()
        self._set_status("已清除所选等级颜色（恢复默认黑）。")

    # ---------- 预设管理 ----------
    def _reload_preset_list(self):
        self.lst_presets.delete(0, tk.END)
        for name in self.preset_mgr.list_names():
            self.lst_presets.insert(tk.END, name)
        # 更新线型下拉中的 custom 列表
        base_types = ["straight","arc","arc2","sine","zigzag","herringbone"]
        customs = [f"custom:{n}" for n in self.preset_mgr.list_names()]
        self.cmb_linetype.configure(values=base_types + customs)
        # 自定义填充表的可选
        self.cmb_custom_lt.configure(values=["默认","straight","arc","arc2","sine","zigzag","herringbone"]+["custom:"+n for n in self.preset_mgr.list_names()])
        # 刷新 ProfileManager 的自定义键
        self.profile_mgr.refresh_customs(self.preset_mgr.list_names())
        self._sync_profiles_to_cfg()

    def _on_select_preset(self, _e=None):
        idxs = self.lst_presets.curselection()
        if not idxs: return
        name = self.lst_presets.get(idxs[0])
        self.var_preset_name.set(name)
        expr = self.preset_mgr.get_expr(name) or "sin(t)"
        self.var_preset_expr.set(expr)

    def _save_preset(self):
        name = self.var_preset_name.get().strip()
        expr = self.var_preset_expr.get().strip()
        if not name or not all(c.isalnum() or c=='_' for c in name):
            self._set_status("预设名仅允许字母/数字/下划线。"); return
        try:
            code = SafeMathEvaluator.compile_expr(expr)  # 校验
        except Exception as e:
            self._set_status(f"表达式错误：{e}"); return
        self.preset_mgr.set_preset(name, expr)
        self._reload_preset_list()
        self._set_status(f"已保存预设：{name}。现在可在“线型”中选择 custom:{name}。")

    def _del_preset(self):
        idxs = self.lst_presets.curselection()
        if not idxs: return
        name = self.lst_presets.get(idxs[0])
        self.preset_mgr.del_preset(name)
        self._reload_preset_list()
        self._set_status(f"已删除预设：{name}。")

    # ---------- 文件与处理 ----------
    def open_image(self):
        p = filedialog.askopenfilename(title="选择图片", filetypes=[
            ("图片文件", "*.jpg;*.jpeg;*.png;*.tif;*.tiff;*.bmp"),
            ("所有文件", "*.*"),
        ])
        if not p: return
        try:
            img = Image.open(p)
            img = ensure_rgb888(img) if img.mode not in ("I;16","I","F","L") else img
        except Exception as e:
            messagebox.showerror("错误", f"无法打开图片：{e}")
            return
        self.state.image_path = p
        self.state.image_orig = img
        self.state.last_preview_svg = None
        self._refresh_left()
        self._update_real_size_labels()
        try:
            self.tab_paint.load_from_state()
        except Exception:
            pass
        self._set_status("已载入图像")
        if self.nb.tab(self.nb.select(),"text")=="自定义填充":
            self._update_custom_preview()

    def export_svg(self):
        if self.state.processing: self._set_status("当前正在处理，请稍候。"); return
        if self.state.image_orig is None: self._set_status("请先打开一张图片。"); return
        default_name = os.path.splitext(os.path.basename(self.state.image_path or "output"))[0] + "_filled.svg"
        save_path = filedialog.asksaveasfilename(title="保存 SVG", defaultextension=".svg", filetypes=[("SVG", "*.svg")], initialfile=default_name)
        if not save_path: return
        self.state.processing = True
        self.progress.configure(mode="determinate"); self.progress["value"]=0
        self._set_status("正在生成 SVG...")

        self._sync_profiles_to_cfg()

        def run():
            try:
                svg, _exp = self.processor.process_full(self.state.image_orig, self.state.image_path, progress_cb=lambda v: self._set_progress(v))
                if svg is not None:
                    with open(save_path, "w", encoding="utf-8") as f: f.write(svg)
                    self.state.last_svg = svg
                    self._set_status(f"已保存：{save_path}")
                else:
                    self._set_status("生成失败，请检查设置。")
            except Exception as e:
                traceback.print_exc(); self._set_status(f"异常：{e}")
            finally:
                self.state.processing = False; self.state.cancel_flag = False; self._set_progress(0)
        threading.Thread(target=run, daemon=True).start()

    def export_ai(self):
        if self.state.processing: self._set_status("当前正在处理，请稍候。"); return
        if self.state.image_orig is None: self._set_status("请先打开一张图片。"); return
        default_name = os.path.splitext(os.path.basename(self.state.image_path or "output"))[0] + "_filled.ai"
        save_path = filedialog.asksaveasfilename(title="保存 AI(EPS)", defaultextension=".ai", filetypes=[("Adobe Illustrator", "*.ai")], initialfile=default_name)
        if not save_path: return
        self.state.processing = True
        self.progress.configure(mode="determinate"); self.progress["value"]=0
        self._set_status("正在生成 AI（按层分组）...")

        self._sync_profiles_to_cfg()

        def run():
            try:
                svg, exp = self.processor.process_full(self.state.image_orig, self.state.image_path, progress_cb=lambda v: self._set_progress(v))
                if exp is None:
                    self._set_status("生成失败，请检查设置。")
                else:
                    # 导出 EPS/AI（直接使用分组数据）
                    exp.export_ai_eps(save_path, self.cfg.per_level_cmyk)
                    self._set_status(f"已保存：{save_path}（AI/EPS 简版，按层分组/CMYK）")
            except Exception as e:
                traceback.print_exc(); self._set_status(f"异常：{e}")
            finally:
                self.state.processing = False; self.state.cancel_flag = False; self._set_progress(0)
        threading.Thread(target=run, daemon=True).start()

    def _current_processed_size(self) -> Tuple[int,int]:
        if self.state.image_orig is None:
            return (self.cfg.target_width, int(self.cfg.target_width*0.75))
        w0,h0 = self.state.image_orig.size
        tw = max(200, int(self.cfg.target_width))
        nh = int(round(h0 * (tw / float(w0))))
        return (tw, nh)

    def generate_preview(self):
        if self.state.processing: self._set_status("当前正在处理，请稍候。"); return
        if self.state.image_orig is None: self._set_status("请先打开一张图片。"); return
        w,h = self.state.image_orig.size
        rw,rh = int(w*0.4), int(h*0.4)
        x = (w-rw)//2; y = (h-rh)//2
        self.state.preview_roi = (x,y,rw,rh)

        self.state.processing = True
        self.progress.configure(mode="determinate"); self.progress["value"]=0
        self._set_status("正在生成预览...")

        self._sync_profiles_to_cfg()

        def run():
            try:
                prev = self.processor.process_preview(self.state.image_orig, self.state.image_path, self.state.preview_roi, progress_cb=lambda v: self._set_progress(v))
                if prev is None: self._set_status("预览失败。")
                else:
                    self._show_preview(prev)
                    self._set_status("预览已更新。")
            except Exception as e:
                traceback.print_exc(); self._set_status(f"异常：{e}")
            finally:
                self.state.processing = False; self.state.cancel_flag = False; self._set_progress(0)
        threading.Thread(target=run, daemon=True).start()

    def refresh_all(self):
        self._sync_cfg(); self._update_100_preview(); self._update_real_size_labels()
        if self.nb.tab(self.nb.select(),"text")=="自定义填充":
            self._update_custom_preview()
        self._set_status("已刷新设置与预览。")

    def cancel_processing(self):
        self.state.cancel_flag = True
        self._set_status("已请求取消。")

    # ---------- 线程安全 UI ----------
    def _set_progress(self, v: float):
        def _(): self.progress["value"] = max(0.0, min(100.0, float(v)))
        self.master.after(0, _)
    def _set_status(self, text: str):
        def _(): self.lbl_status.config(text=text)
        self.master.after(0, _)
    def _show_preview(self, img: Image.Image):
        def _():
            self.state.last_preview_svg = "__preview__"
            max_w = int(self.state.window_width * 0.30) - 16
            max_h = int(max_w * 0.7)
            thumb = image_thumbnail(img, (max_w, max_h))
            tkimg = ImageTk.PhotoImage(thumb)
            self.cvs_prev.delete("all")
            self.cvs_prev.create_image(0,0,anchor=tk.NW,image=tkimg)
            self.cvs_prev.image = tkimg
        self.master.after(0, _)

    # ------- 等级灰度图序列管理 -------
    def _add_mod_images(self):
        paths = filedialog.askopenfilenames(title="选择灰度调制图（数量≤等级数+1）",
                                            filetypes=[("图片文件","*.jpg;*.jpeg;*.png;*.tif;*.tiff;*.bmp"),("所有文件","*.*")])
        if not paths: return
        max_n = int(self.var_levels.get()) + 1
        for p in paths:
            if len(self.level_img_paths_ui) >= max_n: break
            self.level_img_paths_ui.append(p)
        self._reload_tree_from_paths(); self._sync_cfg()
        self._set_status(f"已添加，当前 {len(self.level_img_paths_ui)}/{max_n} 张。")

    def _del_mod_images(self):
        sel = self.tree.selection()
        if not sel: return
        idxs = sorted([self.tree.index(i) for i in sel], reverse=True)
        for idx in idxs:
            if 0 <= idx < len(self.level_img_paths_ui):
                self.level_img_paths_ui.pop(idx)
        self._reload_tree_from_paths(); self._sync_cfg()
        self._set_status("已移除所选。")

    def _up_mod_image(self):
        sel = self.tree.selection()
        if not sel: return
        idx = self.tree.index(sel[0])
        if idx <= 0: return
        self.level_img_paths_ui[idx-1], self.level_img_paths_ui[idx] = self.level_img_paths_ui[idx], self.level_img_paths_ui[idx-1]
        self._reload_tree_from_paths()
        self.tree.selection_set(self.tree.get_children()[idx-1])
        self._sync_cfg(); self._set_status("已上移。")

    def _dn_mod_image(self):
        sel = self.tree.selection()
        if not sel: return
        idx = self.tree.index(sel[0])
        if idx >= len(self.level_img_paths_ui)-1: return
        self.level_img_paths_ui[idx+1], self.level_img_paths_ui[idx] = self.level_img_paths_ui[idx], self.level_img_paths_ui[idx+1]
        self._reload_tree_from_paths()
        self.tree.selection_set(self.tree.get_children()[idx+1])
        self._sync_cfg(); self._set_status("已下移。")

    def _reload_tree_from_paths(self):
        for i in self.tree.get_children(): self.tree.delete(i)
        for p in self.level_img_paths_ui: self.tree.insert("", "end", values=(p,))


# ==============================================================================
# SVG 解析辅助
# ==============================================================================
def _attr_between(s: str, a: str, b: str) -> Optional[str]:
    i = s.find(a)
    if i < 0: return None
    j = s.find(b, i + len(a))
    if j < 0: return None
    return s[i+len(a):j]


# ==============================================================================
# main
# ==============================================================================
def main():
    if not SHAPELY_AVAILABLE:
        print("⚠️ 本程序依赖 shapely 进行矢量布尔运算，请先安装：pip install shapely", file=sys.stderr)
    root = tk.Tk()
    root.call("source", "azure.tcl")
    root.call("set_theme", "light")
    app = App(root)
    app.pack(fill="both", expand=True)
    root.mainloop()

if __name__ == "__main__":
    main()
