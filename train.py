#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PPTX/PPT/DOCX学科分类器训练脚本 (TextCNN) - 优化版
支持7类别：语文、数学、英语、物理、化学、生物、班会
支持文件格式：.pptx, .docx
核心特性：
1. 文本权重85%，文件名权重15%（增强文本重要性）
2. 文件名数据增强（模拟不同命名习惯）
3. 多尺度卷积提取文本特征（增加kernel_size=2）
4. 🔥 文件解析缓存（批量落盘）
5. 类别权重处理（解决小样本类别不平衡）
6. 🎯 支持指定科目只使用缓存（跳过解析，仅从缓存读取）
7. 👤 人名去除（在缓存阶段使用jieba识别并过滤人名）
8. 📊 词表截断（限制在MAX_NB_WORDS，如20000词）
9. 💾 自动保存无依赖的Tokenizer（用于推理）
10. 📝 输出JSON格式词表（便于外部工具使用）
11. 📄 支持DOCX文件解析
12. 🍎 自动导出Core ML模型（.mlpackage，Apple 端侧推理）
13. 🪵 精简训练日志（models/train.log：记录关键节点与每轮指标）
14. 📦 为各模型目录复制独立推理脚本 predict.py（不依赖 run/ 下其它文件）
"""

import os
import re
import sys
import pickle
import json
import random
import time
import zipfile
from io import BytesIO
import numpy as np
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# 在导入tensorflow之前设置环境变量
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout, Input, Concatenate, Rescaling
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, Callback
from tensorflow.keras.utils import to_categorical
import jieba
import jieba.posseg as pseg
from pptx import Presentation

# 尝试导入docx处理库
try:
    from docx import Document
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False
    print("警告: python-docx未安装，docx文件支持将受限。请运行: pip install python-docx")

# ========== 优化后的配置参数 ==========
DATA_ROOT = "./data/data"
CACHE_DIR = "./data/cache"
CATEGORIES = ["语文", "数学", "英语", "物理", "化学", "生物", "班会"]

# 🎯 指定只使用缓存的科目（跳过解析，仅从已有缓存读取）
SKIP_CATEGORIES = []  # 例如: ["语文", "数学"] 表示语文和数学只从缓存读取

# 词向量配置（增强语义表示）
MAX_NB_WORDS = 20000          # 词表最大大小（在20000词处截断）
MAX_SEQUENCE_LENGTH = 1000    # 增加序列长度
EMBEDDING_DIM = 150           # 增强Embedding维度

# 文件名特征配置
MAX_FILENAME_LENGTH = 32
FILENAME_EMBEDDING_DIM = 32
MAX_FILENAME_WORDS = 5000     # 文件名词表最大大小

# 平衡权重（增强文本重要性）
TEXT_WEIGHT = 0.85            # 提高文本权重
FILENAME_WEIGHT = 1 - TEXT_WEIGHT  # 降低文件名权重

# 数据增强配置（减少噪声）
ENABLE_FILENAME_AUGMENTATION = True
FILENAME_AUGMENTATION_COUNT = 3  # 减少变体数量

# 训练配置
BATCH_SIZE = 8              # 更精细的梯度更新
EPOCHS = 50                   # 更多训练轮次
VALIDATION_SPLIT = 0.10
TEST_SPLIT = 0.10

# 交叉验证配置
ENABLE_CROSS_VALIDATION = False
CV_FOLDS = 5

# 缓存配置
ENABLE_CACHE = True
CACHE_VERSION = "v5"          # 更新缓存版本（添加了DOCX支持）
FORCE_REFRESH_CACHE = False
# 每解析多少个新文件就把缓存增量写盘一次（0 = 只在加载结束时保存一次）。
# 作用：解析过程被中断（Ctrl+C / 崩溃）时，已解析的文件不会全部丢失。
CACHE_AUTOSAVE_INTERVAL = 100

# 类别权重配置
USE_CLASS_WEIGHTS = True      # 启用类别权重（处理小样本）

# 人名去除配置
REMOVE_PERSON_NAMES = True    # 是否去除人名
KEEP_SINGLE_CHAR_NAMES = False # 是否保留单字人名（通常单字可能是误判）

# 支持的文档格式
SUPPORTED_EXTENSIONS = ['.pptx', '.docx', '.DOCX', '.PPTX']

# extractor.py 提取后的 JSON 文件（如 xxx.pptx.json / xxx.docx.json），读取时不走解析缓存
EXTRACTED_JSON_EXTENSIONS = ['.pptx.json', '.docx.json', '.PPTX.json', '.DOCX.json']

# ========== 训练产物输出配置 ==========
# 所有训练产物（Keras模型、ONNX模型、Tokenizer、配置、词表等）统一输出到该目录，
# 使项目根目录只保留训练代码。可通过环境变量 CLASSIFIER_OUTPUT_DIR 覆盖。
OUTPUT_DIR = os.environ.get("CLASSIFIER_OUTPUT_DIR", "models")

# ========== 按模型格式分类的子目录 ==========
# Keras 产物（含完整训练资源）写入 models/keras；
# ONNX 与 Core ML 目录各保存对应格式模型 + 一份推理所需词表/Tokenizer。
KERAS_MODEL_DIR = os.path.join(OUTPUT_DIR, "keras")
ONNX_MODEL_DIR = os.path.join(OUTPUT_DIR, "onnx")
COREML_MODEL_DIR = os.path.join(OUTPUT_DIR, "coreml")
VOCAB_DIR = os.path.join(OUTPUT_DIR, "vocab")
TRAIN_LOG_FILE = os.path.join(OUTPUT_DIR, "train.log")

# 推理所需的配置（_none 词表直接写入 onnx/coreml 目录，不进入 models/keras）
INFERENCE_RESOURCE_FILES = [
    "categories.pkl",
    "config_optimized.pkl",
]

# ========== 独立推理脚本（复制到各格式模型目录，不依赖 run/ 下其它文件） ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STANDALONE_RUNNER_SOURCES = [
    (os.path.join(BASE_DIR, "run", "standalone", "predict_keras.py"), KERAS_MODEL_DIR, "predict.py"),
    (os.path.join(BASE_DIR, "run", "standalone", "predict_onnx.py"), ONNX_MODEL_DIR, "predict.py"),
    (os.path.join(BASE_DIR, "run", "standalone", "predict_coreml.py"), COREML_MODEL_DIR, "predict.py"),
]

# ========== ONNX导出配置（训练结束后自动导出，无需手动运行转换脚本） ==========
EXPORT_ONNX = True              # 训练完成后是否自动导出ONNX模型
ONNX_OPSET = 14                 # ONNX opset 版本
ONNX_MODEL_NAME = "textcnn_classifier.onnx"   # ONNX模型文件名（run/ 下的推理脚本默认加载）
VERIFY_ONNX = True              # 是否校验ONNX模型（结构校验 + 与Keras输出的数值一致性）
ONNX_VERIFY_SAMPLES = 8         # 数值一致性校验使用的测试样本数量
ONNX_VERIFY_TIMEOUT = 300       # ONNX校验子进程超时时间（秒）

# ========== Core ML导出配置（训练结束后自动导出 .mlpackage，供 Apple 端侧使用） ==========
EXPORT_COREML = True                             # 训练完成后是否自动导出Core ML模型
COREML_MODEL_NAME = "textcnn_classifier.mlpackage"  # Core ML模型（.mlpackage 目录格式）
COREML_CONVERT_TO = "mlprogram"                  # 转换格式：mlprogram（ML Program，推荐）
COREML_MIN_DEPLOYMENT_TARGET = "macOS13"         # 最低部署目标（ct.target 的属性名）
COREML_BATCH_SIZE = 1                            # 固定批大小（端侧单条推理）
VERIFY_COREML = True                             # 是否校验Core ML模型（预测类别 + 数值一致性）
COREML_VERIFY_SAMPLES = 8                        # 数值一致性校验使用的测试样本数量
COREML_MAX_DIFF = 1e-2                           # 数值一致性阈值（ML Program 默认float16精度）
COREML_VERIFY_TIMEOUT = 300                      # Core ML校验子进程超时时间（秒）


def ensure_output_dir():
    """确保训练产物输出目录（含各格式子目录）存在"""
    for directory in (OUTPUT_DIR, KERAS_MODEL_DIR, ONNX_MODEL_DIR, COREML_MODEL_DIR, VOCAB_DIR):
        os.makedirs(directory, exist_ok=True)
    return OUTPUT_DIR


def out_path(filename, model_dir=None):
    """获取训练产物的输出路径（默认写入 models/keras）"""
    model_dir = model_dir or KERAS_MODEL_DIR
    os.makedirs(model_dir, exist_ok=True)
    return os.path.join(model_dir, filename)


def copy_inference_resources(dest_dir, source_dir=None):
    """将词表/Tokenizer等推理资源复制到指定格式目录（已存在则覆盖）"""
    import shutil
    source_dir = source_dir or KERAS_MODEL_DIR
    os.makedirs(dest_dir, exist_ok=True)
    copied = []
    for filename in INFERENCE_RESOURCE_FILES:
        src = os.path.join(source_dir, filename)
        if not os.path.exists(src):
            continue
        dst = os.path.join(dest_dir, filename)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)
        copied.append(filename)
    return copied


def copy_standalone_runners():
    """把各格式独立推理脚本复制到对应模型目录（模型目录自包含）"""
    import shutil
    copied = []
    for src, dest_dir, dest_name in STANDALONE_RUNNER_SOURCES:
        if not os.path.exists(src):
            continue
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, dest_name)
        shutil.copy2(src, dest)
        copied.append(dest)
    return copied


def init_train_log():
    """每次训练开始时清空日志文件"""
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(TRAIN_LOG_FILE, "w", encoding="utf-8"):
            pass
    except Exception:
        pass


def log_event(tag, message=""):
    """把关键节点的精简信息追加写入 models/train.log"""
    line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [{tag}] {message}".rstrip()
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(TRAIN_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


class TrainingLogCallback(Callback):
    """每个 epoch 结束时把关键指标写入 models/train.log"""

    def __init__(self, total_epochs):
        super().__init__()
        self.total_epochs = total_epochs
        self._epoch_start = None

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        elapsed = time.time() - self._epoch_start if self._epoch_start else 0.0
        fields = [f"epoch={epoch + 1}/{self.total_epochs}"]
        for key in ("loss", "accuracy", "val_loss", "val_accuracy"):
            if logs.get(key) is not None:
                fields.append(f"{key}={float(logs[key]):.4f}")
        if logs.get("learning_rate") is not None:
            fields.append(f"lr={float(logs['learning_rate']):.6g}")
        fields.append(f"time={elapsed:.1f}s")
        log_event("EPOCH", " ".join(fields))


# 停用词表
STOPWORDS = set([
    '的', '了', '是', '我', '你', '他', '她', '它', '我们', '你们', '他们',
    '这', '那', '有', '在', '不', '和', '与', '就', '都', '而', '及', '或',
    '一个', '这个', '那个', '这些', '那些', '这里', '那里', '然后', '因为',
    '所以', '但是', '如果', '虽然', '然而', '并且', '或者'
])

# 有意义的单字词
MEANINGFUL_SINGLE_CHARS = {'圆', '力', '氧', '氢', '碳', '钠', '酸', '碱', '盐', 
                           '电', '光', '声', '热', '诗', '词', '歌', '曲', '数',
                           '方', '程', '函', '数', '角', '形', '体', '积'}

# 常见姓氏（用于人名识别增强）
COMMON_SURNAMES = set([
    '李', '王', '张', '刘', '陈', '杨', '赵', '黄', '周', '吴', '徐', '孙', '马', '朱',
    '胡', '林', '郭', '何', '高', '郑', '罗', '梁', '谢', '宋', '唐', '邓', '萧', '冯',
    '韩', '曹', '彭', '曾', '肖', '田', '董', '潘', '袁', '于', '蒋', '蔡', '余', '杜',
    '苏', '吕', '丁', '沈', '任', '姚', '卢', '傅', '钟', '姜', '崔', '谭', '廖', '范',
    '汪', '陆', '金', '石', '戴', '贾', '韦', '夏', '邱', '方', '侯', '邹', '熊', '孟',
    '秦', '白', '江', '阎', '薛', '尹', '段', '雷', '黎', '史', '龙', '陶', '贺', '顾',
    '毛', '郝', '龚', '邵', '万', '钱', '严', '赖', '覃', '洪', '武', '莫', '孔', '汤',
    '向', '常', '温', '康', '施', '文', '牛', '樊', '葛', '邢'
])

# ---------- 人名识别和去除模块 ----------
class PersonNameRemover:
    """使用jieba词性标注识别并去除人名"""
    
    def __init__(self):
        # 加载jieba词性标注功能
        # 人名词性标签: nr, nr1, nr2, nrj, nrf, nrs, ns, nt, nz 中的人名相关
        self.person_tags = {'nr', 'nr1', 'nr2', 'nrj', 'nrf', 'nrs'}
        self._compile_name_patterns()
    
    def _compile_name_patterns(self):
        """编译人名相关的正则模式"""
        # 匹配常见姓氏开头的2-4字中文词
        surnames_pattern = '|'.join(re.escape(s) for s in COMMON_SURNAMES)
        self.surname_pattern = re.compile(f'[{surnames_pattern}][\\u4e00-\\u9fa5]{{1,3}}')
        
        # 匹配"XX老师"、"XX同学"等称呼模式
        self.title_pattern = re.compile(r'([\u4e00-\u9fa5]{2,4})(?:老师|同学|教授|博士|校长|主任|院长|书记)')
        
        # 匹配"XX说"、"XX认为"等动作模式
        self.action_pattern = re.compile(r'([\u4e00-\u9fa5]{2,4})(?:说|道|问|答|认为|表示|指出|强调|建议|提出)')
    
    def remove_names_by_pos(self, text):
        """
        使用jieba词性标注去除人名
        返回去除人名后的文本
        """
        if not text or not REMOVE_PERSON_NAMES:
            return text
        
        try:
            words = pseg.cut(text)
            filtered_words = []
            
            for word, flag in words:
                # 判断是否为人名
                is_person = flag in self.person_tags
                
                # 对于单字词，如果不是有意义单字且被标记为人名，则过滤
                if is_person:
                    if len(word) == 1 and KEEP_SINGLE_CHAR_NAMES:
                        # 检查是否为有意义单字
                        if word in MEANINGFUL_SINGLE_CHARS:
                            filtered_words.append(word)
                    # 否则跳过（不添加）
                else:
                    filtered_words.append(word)
            
            return ''.join(filtered_words)
        except Exception as e:
            # 如果词性标注失败，返回原文本
            print(f"    警告: 词性标注人名去除失败 ({e})")
            return text
    
    def remove_names_by_regex(self, text):
        """
        使用正则表达式辅助去除可能的人名
        作为词性标注的补充
        """
        if not text:
            return text
        
        result = text
        
        # 替换"XX老师"、"XX同学"等
        result = self.title_pattern.sub(r'\1', result)
        
        # 替换"XX说"、"XX认为"等
        result = self.action_pattern.sub(r'\1', result)
        
        # 移除单独的姓氏（但保留有意义的单字）
        def replace_surname(match):
            surname = match.group(0)
            if surname not in MEANINGFUL_SINGLE_CHARS:
                return ''
            return surname
        
        return result
    
    def remove_all_names(self, text, use_regex=True):
        """
        综合使用多种方法去除人名
        优先使用词性标注，正则作为补充
        """
        if not text or not REMOVE_PERSON_NAMES:
            return text
        
        # 先使用词性标注去除
        result = self.remove_names_by_pos(text)
        
        # 可选：使用正则表达式进一步清理
        if use_regex:
            result = self.remove_names_by_regex(result)
        
        # 清理多余空格
        result = re.sub(r'\s+', ' ', result)
        
        return result.strip()


# 全局人名去除器实例
_name_remover = None

def get_name_remover():
    """获取全局人名去除器实例"""
    global _name_remover
    if _name_remover is None:
        _name_remover = PersonNameRemover()
    return _name_remover


def remove_person_names_from_text(text):
    """
    从文本中去除人名（缓存阶段使用）
    """
    if not REMOVE_PERSON_NAMES or not text:
        return text
    
    remover = get_name_remover()
    return remover.remove_all_names(text)


# ---------- DOCX 文本提取函数 ----------
def extract_text_from_docx(docx_path):
    """从DOCX文件中提取所有文本内容"""
    text_parts = []
    
    if not DOCX_SUPPORT:
        print(f"    警告: python-docx未安装，无法解析 {docx_path}")
        return ""
    
    try:
        doc = Document(docx_path)
        
        # 提取段落文本
        for paragraph in doc.paragraphs:
            if paragraph.text and paragraph.text.strip():
                text_parts.append(paragraph.text.strip())
        
        # 提取表格中的文本
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text and cell.text.strip():
                        text_parts.append(cell.text.strip())
        
        # 提取页眉页脚
        if hasattr(doc, 'sections'):
            for section in doc.sections:
                # 页眉
                if section.header and section.header.paragraphs:
                    for para in section.header.paragraphs:
                        if para.text and para.text.strip():
                            text_parts.append(para.text.strip())
                # 页脚
                if section.footer and section.footer.paragraphs:
                    for para in section.footer.paragraphs:
                        if para.text and para.text.strip():
                            text_parts.append(para.text.strip())
        
        # 提取脚注和尾注
        if hasattr(doc, 'footnotes') and doc.footnotes:
            for footnote in doc.footnotes:
                if hasattr(footnote, 'text') and footnote.text:
                    text_parts.append(footnote.text.strip())
        
        if hasattr(doc, 'endnotes') and doc.endnotes:
            for endnote in doc.endnotes:
                if hasattr(endnote, 'text') and endnote.text:
                    text_parts.append(endnote.text.strip())
        
        result = " ".join(text_parts)
        return result
        
    except Exception as e:
        print(f"    读取DOCX失败 {Path(docx_path).name}: {str(e)[:100]}")
        return ""


def extract_text_from_docx_simple(docx_path):
    """
    简单提取DOCX文本（不使用python-docx，仅通过zip解析）
    作为fallback方案
    """
    text_parts = []
    
    try:
        with zipfile.ZipFile(docx_path, 'r') as zf:
            if 'word/document.xml' in zf.namelist():
                xml_content = zf.read('word/document.xml').decode('utf-8', errors='ignore')
                
                # 简单正则提取文本
                text_matches = re.findall(r'>([^<]+)<', xml_content)
                for match in text_matches:
                    if match.strip() and len(match.strip()) > 1:
                        text_parts.append(match.strip())
                
                # 提取表格中的文本
                # 处理 <w:t> 标签
                w_t_matches = re.findall(r'<w:t[^>]*>([^<]+)</w:t>', xml_content)
                for match in w_t_matches:
                    if match.strip():
                        text_parts.append(match.strip())
    
    except Exception as e:
        return ""
    
    return " ".join(text_parts)


# ---------- PPTX 嵌入DOCX提取 ----------
def extract_embedded_docx_from_pptx(pptx_path):
    """从PPTX文件中提取嵌入的DOCX文件并读取其内容"""
    embedded_texts = []
    
    try:
        with zipfile.ZipFile(pptx_path, 'r') as zf:
            # 查找嵌入的对象
            for file_info in zf.filelist:
                if file_info.filename.startswith('ppt/embeddings/') and file_info.filename.endswith(('.docx')):
                    try:
                        docx_data = zf.read(file_info.filename)
                        
                        if DOCX_SUPPORT:
                            docx_stream = BytesIO(docx_data)
                            doc = Document(docx_stream)
                            
                            for paragraph in doc.paragraphs:
                                if paragraph.text and paragraph.text.strip():
                                    embedded_texts.append(paragraph.text.strip())
                            
                            for table in doc.tables:
                                for row in table.rows:
                                    for cell in row.cells:
                                        if cell.text and cell.text.strip():
                                            embedded_texts.append(cell.text.strip())
                            
                            del doc
                        else:
                            # 降级方案：直接解析XML
                            try:
                                docx_zip = zipfile.ZipFile(BytesIO(docx_data))
                                if 'word/document.xml' in docx_zip.namelist():
                                    xml_content = docx_zip.read('word/document.xml').decode('utf-8', errors='ignore')
                                    text_matches = re.findall(r'>([^<]+)<', xml_content)
                                    for match in text_matches:
                                        if match.strip() and len(match.strip()) > 1:
                                            embedded_texts.append(match.strip())
                                docx_zip.close()
                            except:
                                pass
                    except Exception as e:
                        pass
    
    except Exception as e:
        pass
    
    return " ".join(embedded_texts) if embedded_texts else ""


# ---------- 统一文件解析函数 ----------
def extract_text_from_file(filepath, extract_embedded=True):
    """
    根据文件类型提取文本内容
    支持: .pptx, .docx
    """
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()
    
    if suffix in ['.pptx']:
        return extract_text_from_pptx(filepath, extract_embedded)
    elif suffix == '.docx':
        if DOCX_SUPPORT:
            return extract_text_from_docx(filepath)
        else:
            return extract_text_from_docx_simple(filepath)
    else:
        return ""


# ---------- 提取 JSON 读取 ----------
def is_extracted_json_file(filepath):
    """判断是否为 extractor.py 产出的提取 JSON（xxx.pptx.json / xxx.docx.json）"""
    name = Path(filepath).name.lower()
    return name.endswith('.pptx.json') or name.endswith('.docx.json')


def get_file_type_key(filepath):
    """统计用的文件类型标识（提取 JSON 保留 .pptx.json / .docx.json 特征）"""
    name = Path(filepath).name.lower()
    if name.endswith('.pptx.json'):
        return '.pptx.json'
    if name.endswith('.docx.json'):
        return '.docx.json'
    return Path(filepath).suffix.lower()


def load_text_from_extracted_json(json_path):
    """读取 extractor.py 生成的 JSON 的 text 字段；失败返回 None"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("JSON 根节点不是对象")
        text = data.get('text')
        if text is None:
            raise ValueError("缺少 text 字段")
        return text if isinstance(text, str) else str(text)
    except Exception as e:
        print(f"    读取提取JSON失败 {Path(json_path).name}: {str(e)[:100]}")
        return None


def extract_text_from_pptx(pptx_path, extract_embedded=True):
    """从PPTX文件中提取所有文本内容（包括嵌入的DOCX）"""
    text_parts = []
    embedded_text = ""
    
    try:
        # 提取嵌入的docx文件内容
        if extract_embedded:
            embedded_text = extract_embedded_docx_from_pptx(pptx_path)
            if embedded_text:
                text_parts.append(embedded_text)
        
        prs = Presentation(pptx_path)
        
        for slide in prs.slides:
            # 标题
            try:
                if slide.shapes.title and slide.shapes.title.text:
                    text_parts.append(slide.shapes.title.text.strip())
            except:
                pass
            
            # 形状中的文本
            for shape in slide.shapes:
                try:
                    if hasattr(shape, "text") and shape.text:
                        text_parts.append(shape.text.strip())
                    
                    if hasattr(shape, "table"):
                        for row in shape.table.rows:
                            for cell in row.cells:
                                if cell.text:
                                    text_parts.append(cell.text.strip())
                    
                    if hasattr(shape, "text_frame") and shape.text_frame:
                        for paragraph in shape.text_frame.paragraphs:
                            if paragraph.text:
                                text_parts.append(paragraph.text.strip())
                except:
                    continue
            
            # 备注
            try:
                if slide.has_notes_slide:
                    notes_slide = slide.notes_slide
                    if notes_slide.notes_text_frame and notes_slide.notes_text_frame.text:
                        text_parts.append(notes_slide.notes_text_frame.text.strip())
            except:
                pass
        
        result = " ".join(text_parts)
        return result
        
    except Exception as e:
        print(f"    读取PPTX失败 {Path(pptx_path).name}: {str(e)[:100]}")
        return ""


# ---------- 缓存管理类 ----------
def _atomic_write_json(path, data):
    """原子写入JSON文件（先写临时文件再替换，避免写一半中断导致缓存损坏）"""
    path = Path(path)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
        os.replace(tmp_path, path)
    except Exception:
        # 写入失败时清理临时文件，保留原有缓存文件
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        raise


class FileCache:
    """文件解析缓存管理器（支持PPTX、DOCX）"""
    
    def __init__(self, cache_dir=CACHE_DIR, version=CACHE_VERSION):
        self.cache_dir = Path(cache_dir)
        self.version = version
        self.text_cache_file = self.cache_dir / f"file_cache_{version}.json"
        self.metadata_file = self.cache_dir / f"cache_metadata_{version}.json"
        self.stats_file = self.cache_dir / f"name_removal_stats_{version}.json"
        
        # 创建缓存目录
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载现有缓存
        self.text_cache = self._load_cache()
        self.metadata = self._load_metadata()
        self._last_was_cache_hit = False
        
        # 待保存的新增条数（用于增量保存，避免每次全量重写）
        self._pending_changes = 0
        
        # 统计人名去除情况
        self.names_removed_count = 0
        self.name_removal_stats = {}
        self._load_name_removal_stats()
    
    def _get_file_hash(self, filepath):
        """计算文件的哈希值（用于检测文件是否变化）"""
        filepath = Path(filepath)
        if not filepath.exists():
            return None
        
        stat = filepath.stat()
        # 使用修改时间和文件大小作为简单hash
        return f"{stat.st_mtime}_{stat.st_size}"
    
    def _load_cache(self):
        """加载文本缓存"""
        if not ENABLE_CACHE or FORCE_REFRESH_CACHE:
            return {}
        
        if self.text_cache_file.exists():
            try:
                with open(self.text_cache_file, 'r', encoding='utf-8') as f:
                    cache = json.load(f)
                print(f"  加载文件缓存: {len(cache)} 个文件")
                return cache
            except Exception as e:
                print(f"  警告: 加载缓存失败 ({e})，将重新生成")
                return {}
        return {}
    
    def _load_metadata(self):
        """加载缓存元数据"""
        if not ENABLE_CACHE or FORCE_REFRESH_CACHE:
            return {}
        
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return {}
        return {}
    
    def _load_name_removal_stats(self):
        """加载人名去除统计（与文本缓存同版本时才有意义）"""
        if not ENABLE_CACHE or FORCE_REFRESH_CACHE or not REMOVE_PERSON_NAMES:
            return
        
        if not self.stats_file.exists():
            return
        
        try:
            with open(self.stats_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not data.get('removal_enabled', False):
                return
            self.names_removed_count = int(data.get('names_removed_count', 0) or 0)
            stats = data.get('name_removal_stats', {})
            if isinstance(stats, dict):
                self.name_removal_stats = stats
        except Exception:
            # 统计文件损坏不影响主流程，重新统计即可
            self.names_removed_count = 0
            self.name_removal_stats = {}
    
    def _save_cache(self, quiet=False):
        """保存缓存到磁盘（返回是否保存成功）"""
        if not ENABLE_CACHE:
            return False
        
        try:
            _atomic_write_json(self.text_cache_file, self.text_cache)
            _atomic_write_json(self.metadata_file, self.metadata)
            
            # 保存人名去除统计
            _atomic_write_json(self.stats_file, {
                'names_removed_count': self.names_removed_count,
                'name_removal_stats': self.name_removal_stats,
                'removal_enabled': REMOVE_PERSON_NAMES,
                'cache_version': self.version
            })
            
            if quiet:
                print(f"  💾 缓存已增量保存: {len(self.text_cache)} 个文件")
            else:
                print(f"  缓存已保存: {len(self.text_cache)} 个文件")
            return True
                
        except Exception as e:
            print(f"  警告: 保存缓存失败 ({e})")
            return False
    
    def _is_entry_valid(self, filepath, meta):
        """判断缓存条目是否仍然可用（文件未变 + 人名去除配置未变）"""
        if meta.get('hash') != self._get_file_hash(filepath):
            return False
        # 人名去除开关变化后，旧缓存文本的语义不再一致，必须重新解析
        return meta.get('names_removed', REMOVE_PERSON_NAMES) == REMOVE_PERSON_NAMES
    
    def get(self, filepath):
        """获取缓存的文件内容（未命中时返回 None，并把 _last_was_cache_hit 置为 False）"""
        if not ENABLE_CACHE:
            self._last_was_cache_hit = False
            return None
        
        filepath = str(filepath)
        
        if filepath in self.text_cache:
            if self._is_entry_valid(filepath, self.metadata.get(filepath, {})):
                self._last_was_cache_hit = True
                return self.text_cache[filepath]
        
        self._last_was_cache_hit = False
        return None
    
    def set(self, filepath, text_content):
        """设置缓存（在保存前应用人名去除）
        
        返回值是最终用于训练的文本：调用方必须使用返回值，而不是传入的原文本。
        这样"首次解析"和"后续命中缓存"拿到的训练文本完全一致，
        不会因为缓存是否命中而改变训练数据。
        """
        filepath = str(filepath)
        
        # 在缓存阶段应用人名去除（关闭缓存时也执行，保证两条路径文本一致）
        if REMOVE_PERSON_NAMES and text_content:
            original_len = len(text_content)
            cleaned_content = remove_person_names_from_text(text_content)
            removed_count = original_len - len(cleaned_content)
            
            if removed_count > 0:
                self.names_removed_count += removed_count
                
                # 统计各文件的人名去除情况
                filename = Path(filepath).name
                self.name_removal_stats[filename] = {
                    'original_length': original_len,
                    'cleaned_length': len(cleaned_content),
                    'removed_chars': removed_count,
                    'removal_ratio': removed_count / original_len if original_len > 0 else 0
                }
            
            text_content = cleaned_content
        
        if not ENABLE_CACHE:
            return text_content
        
        self.text_cache[filepath] = text_content
        self.metadata[filepath] = {
            'hash': self._get_file_hash(filepath),
            'cached_at': datetime.now().isoformat(),
            'file_size': Path(filepath).stat().st_size if Path(filepath).exists() else 0,
            'names_removed': REMOVE_PERSON_NAMES,
            'file_type': Path(filepath).suffix.lower()
        }
        self._pending_changes += 1
        
        return text_content
    
    @property
    def pending_changes(self):
        """尚未写盘的新增缓存条数"""
        return self._pending_changes
    
    def clear(self):
        """清空缓存"""
        self.text_cache = {}
        self.metadata = {}
        self.names_removed_count = 0
        self.name_removal_stats = {}
        self._pending_changes = 0
        if self.text_cache_file.exists():
            self.text_cache_file.unlink()
        if self.metadata_file.exists():
            self.metadata_file.unlink()
        if self.stats_file.exists():
            self.stats_file.unlink()
        print("  缓存已清空")
    
    def save(self, quiet=False):
        """保存缓存（只有新增内容时才写盘，避免重复全量重写）"""
        if not ENABLE_CACHE:
            return
        
        if self._pending_changes <= 0:
            if not quiet:
                print(f"  缓存无新增内容，跳过保存（共 {len(self.text_cache)} 个文件）")
            return
        
        if self._save_cache(quiet=quiet):
            self._pending_changes = 0
    
    def get_stats(self):
        """获取缓存统计信息"""
        return {
            'cached_files': len(self.text_cache),
            'cache_file_size': self.text_cache_file.stat().st_size if self.text_cache_file.exists() else 0,
            'metadata_file_size': self.metadata_file.stat().st_size if self.metadata_file.exists() else 0,
            'names_removed_total': self.names_removed_count,
            'files_with_names_removed': len(self.name_removal_stats)
        }
    
    def has_cache(self, filepath):
        """检查文件是否有有效缓存"""
        if not ENABLE_CACHE:
            return False
        
        filepath = str(filepath)
        if filepath in self.text_cache:
            return self._is_entry_valid(filepath, self.metadata.get(filepath, {}))
        return False
    
    def print_name_removal_summary(self):
        """打印人名去除摘要"""
        if not REMOVE_PERSON_NAMES:
            print("\n人名去除: 已禁用")
            return
        
        print(f"\n人名去除统计:")
        print(f"  总共去除字符数: {self.names_removed_count}")
        print(f"  涉及文件数: {len(self.name_removal_stats)}")
        
        # 显示去除最多的5个文件
        if self.name_removal_stats:
            sorted_files = sorted(
                self.name_removal_stats.items(),
                key=lambda x: x[1]['removed_chars'],
                reverse=True
            )[:5]
            
            if sorted_files:
                print(f"  去除最多人名的文件:")
                for filename, stats in sorted_files:
                    print(f"    - {filename[:40]}: 去除 {stats['removed_chars']} 字符 ({stats['removal_ratio']*100:.1f}%)")


# 全局缓存实例
_file_cache = None

def get_cache():
    """获取全局缓存实例"""
    global _file_cache
    if _file_cache is None:
        _file_cache = FileCache()
    return _file_cache


# ---------- 文件名数据增强函数 ----------
def augment_filename(filename):
    """生成文件名的多种变体（减少变体数量）"""
    if not filename:
        return [filename]
    
    variants = [filename]
    
    # 变体1：移除所有数字
    variant1 = re.sub(r'\d+', '', filename)
    variant1 = re.sub(r'\s+', ' ', variant1).strip()
    if variant1 and variant1 != filename:
        variants.append(variant1)
    
    # 变体2：只保留中文（最重要的变体）
    variant2 = re.sub(r'[a-zA-Z0-9]', '', filename)
    variant2 = re.sub(r'\s+', ' ', variant2).strip()
    if variant2 and variant2 != filename and variant2 != variant1:
        variants.append(variant2)
    
    # 去重
    variants = list(dict.fromkeys(variants))
    return variants[:FILENAME_AUGMENTATION_COUNT]


def process_filename_text(filename_text):
    """处理文件名文本：分词、过滤停用词"""
    if not filename_text:
        return ""
    
    words = jieba.cut(filename_text)
    filtered = []
    for w in words:
        if not w or w.strip() == '':
            continue
        if w not in STOPWORDS:
            if len(w) > 1 or w in MEANINGFUL_SINGLE_CHARS:
                filtered.append(w)
    
    if not filtered:
        filtered = [w for w in words if w.strip()]
    
    return " ".join(filtered)


def clean_text(text):
    """基础清洗：保留中文、英文、数字、常用标点"""
    if not text:
        return ""
    
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？；：""''（）【】《》、 ]', '', text)
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def cut_words(text):
    """使用jieba进行分词，过滤停用词"""
    if not text:
        return ""
    
    words = jieba.cut(text)
    filtered = []
    for w in words:
        if not w or w.strip() == '':
            continue
        if w not in STOPWORDS:
            filtered.append(w)
    
    if not filtered:
        filtered = [w for w in words if w.strip()]
    
    if not filtered:
        return "空文本"
    
    return " ".join(filtered)


def process_file(filepath, cat, label_idx, stats, skip_parsing=False):
    """处理单个文件（支持PPTX、DOCX及提取后的JSON）
    
    缓存流程（关键修复）：
    1. 先查缓存，命中则直接使用缓存文本；
    2. 未命中且允许解析时，解析后立即写入缓存（cache.set）；
    3. 无论命中还是新解析，都使用 cache.set/get 返回的文本，
       这样"首次运行"和"后续运行"的训练数据完全一致。
    提取 JSON 文件直接读取 text，不经过 PPTX/DOCX 的解析缓存。
    """
    filename_raw, original_filename = extract_filename_features(str(filepath))
    filename_processed = process_filename_text(filename_raw)
    
    if is_extracted_json_file(filepath):
        raw_text = load_text_from_extracted_json(str(filepath))
        if raw_text is None:
            stats['extract_failed'] += 1
            return None, None, None, False
        stats['json_files'] += 1
        # 与缓存路径保持一致：缓存阶段会去除人名，这里同样处理
        if REMOVE_PERSON_NAMES and raw_text:
            raw_text = remove_person_names_from_text(raw_text)
    else:
        cache = get_cache()
        raw_text = cache.get(str(filepath))
        
        if raw_text is not None:
            # 命中缓存（缓存文本已在写入阶段去除人名）
            pass
        elif skip_parsing:
            stats['cache_missing_skip'] += 1
            return None, None, None, False
        else:
            # 未命中：解析后立即写入缓存，并使用 set() 的返回值参与训练，
            # 保证本次训练用到的文本与之后从缓存读到的文本完全相同。
            raw_text = cache.set(str(filepath), extract_text_from_file(str(filepath)))
    
    if raw_text:
        cleaned = clean_text(raw_text)
        if cleaned:
            segmented = cut_words(cleaned)
            if segmented:
                stats['text_success'] += 1
                text_content = segmented
                if len(cleaned) < 20:
                    stats['text_short'] += 1
            else:
                text_content = "空文本"
        else:
            text_content = "空文本"
    else:
        text_content = "空文本"
        stats['text_empty'] += 1
    
    return text_content, filename_processed, original_filename, True


def extract_filename_features(filepath):
    """从文件路径中提取文件名特征（提取 JSON 先去掉 .json 与原扩展名）"""
    filepath_obj = Path(filepath) if isinstance(filepath, str) else filepath
    if is_extracted_json_file(filepath_obj):
        filename = Path(filepath_obj.name[:-len('.json')]).stem
    else:
        filename = filepath_obj.stem
    
    cleaned = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', filename)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    return cleaned, filename


def load_data_with_cache(data_root):
    """带缓存的加载函数（支持PPTX和DOCX）"""
    texts = []
    filenames = []
    labels = []
    
    stats = {
        'total_files': 0,
        'extract_failed': 0,
        'text_empty': 0,
        'text_short': 0,
        'text_success': 0,
        'filename_success': 0,
        'augmented_count': 0,
        'success': 0,
        'cache_hits': 0,
        'cache_misses': 0,
        'cache_missing_skip': 0,
        'json_files': 0,
        'skipped_categories': 0,
        'by_category': {},
        'by_file_type': {}
    }
    
    cache = get_cache()
    skip_categories_set = set(SKIP_CATEGORIES)
    
    if skip_categories_set:
        print(f"\n🎯 跳过解析的科目（仅使用缓存）: {', '.join(skip_categories_set)}")
        print(f"   ⚠️  注意：这些科目的文件如果不在缓存中将被跳过")
    
    if REMOVE_PERSON_NAMES:
        print(f"\n👤 人名去除: 已启用（在缓存阶段使用jieba词性标注去除）")
    else:
        print(f"\n👤 人名去除: 已禁用")
    
    if not DOCX_SUPPORT:
        print(f"\n⚠️  警告: python-docx未安装，DOCX文件支持将受限")
        print(f"   请运行: pip install python-docx")
    
    print(f"\n📄 支持的文件格式: {', '.join(SUPPORTED_EXTENSIONS + EXTRACTED_JSON_EXTENSIONS)}")
    
    for label_idx, cat in enumerate(CATEGORIES):
        cat_path = os.path.join(data_root, cat)
        if not os.path.isdir(cat_path):
            print(f"警告: 目录不存在 {cat_path}")
            stats['by_category'][cat] = {'total': 0, 'success': 0, 'augmented': 0, 'skipped': 0, 'cache_missing': 0}
            continue
        
        # 查找所有支持的文件类型（提取 JSON 优先，同名 PPTX/DOCX 不重复加载）
        files = []
        seen = set()

        def add_file(path):
            key = os.path.normcase(os.path.abspath(str(path)))
            if key not in seen:
                seen.add(key)
                files.append(path)

        for ext in EXTRACTED_JSON_EXTENSIONS:
            for f in Path(cat_path).glob(f"*{ext}"):
                add_file(f)

        json_paths = {os.path.normcase(os.path.abspath(str(f))) for f in files}
        for ext in SUPPORTED_EXTENSIONS:
            for f in Path(cat_path).glob(f"*{ext}"):
                json_key = os.path.normcase(os.path.abspath(str(f) + ".json"))
                if json_key in json_paths:
                    continue
                add_file(f)
        
        skip_parsing = cat in skip_categories_set
        if skip_parsing:
            stats['skipped_categories'] += 1
        
        # 按文件类型统计
        type_count = {}
        for f in files:
            ext = get_file_type_key(f)
            type_count[ext] = type_count.get(ext, 0) + 1
        
        stats['by_category'][cat] = {
            'total': len(files), 
            'success': 0, 
            'augmented': 0,
            'skipped': 0 if not skip_parsing else len(files),
            'cache_missing': 0,
            'by_type': type_count
        }
        stats['total_files'] += len(files)
        
        if not files:
            print(f"警告: {cat} 目录下没有找到支持的文件")
            continue
        
        skip_msg = " [仅缓存模式]" if skip_parsing else ""
        print(f"\n处理 {cat} 目录{skip_msg}，共 {len(files)} 个文件")
        
        # 显示文件类型分布
        if type_count:
            type_str = ", ".join([f"{k}:{v}" for k, v in type_count.items()])
            print(f"  文件类型: {type_str}")
        
        for idx, filepath in enumerate(files):
            # 更新文件类型统计
            ext = get_file_type_key(filepath)
            stats['by_file_type'][ext] = stats['by_file_type'].get(ext, 0) + 1
            
            text_content, filename_processed, original_filename, success = process_file(
                filepath, cat, label_idx, stats, skip_parsing=skip_parsing
            )
            
            if not success:
                stats['by_category'][cat]['cache_missing'] += 1
                if (idx + 1) % 20 == 0:
                    print(f"  ... 已处理 {idx + 1}/{len(files)} 个文件")
                continue
            
            if not is_extracted_json_file(filepath) and hasattr(cache, '_last_was_cache_hit'):
                if cache._last_was_cache_hit:
                    stats['cache_hits'] += 1
                else:
                    stats['cache_misses'] += 1
            
            # 增量保存：每解析 CACHE_AUTOSAVE_INTERVAL 个新文件就落盘一次，
            # 避免解析到一半被中断时丢失全部已解析内容
            if CACHE_AUTOSAVE_INTERVAL > 0 and not skip_parsing:
                if cache.pending_changes >= CACHE_AUTOSAVE_INTERVAL:
                    cache.save(quiet=True)
            
            filename_variants = [filename_processed]
            if ENABLE_FILENAME_AUGMENTATION and filename_processed:
                augmented_variants = augment_filename(original_filename)
                for variant in augmented_variants:
                    if variant and variant != original_filename:
                        variant_processed = process_filename_text(variant)
                        if variant_processed and variant_processed != filename_processed:
                            filename_variants.append(variant_processed)
                
                filename_variants = list(dict.fromkeys(filename_variants))[:FILENAME_AUGMENTATION_COUNT]
            
            for fname_var in filename_variants:
                if fname_var:
                    texts.append(text_content)
                    filenames.append(fname_var)
                    labels.append(label_idx)
                    stats['success'] += 1
                    stats['by_category'][cat]['success'] += 1
                    
                    if fname_var != filename_processed:
                        stats['augmented_count'] += 1
                        stats['by_category'][cat]['augmented'] += 1
            
            if (idx + 1) % 20 == 0:
                print(f"  ... 已处理 {idx + 1}/{len(files)} 个文件")
        
        cat_stats = stats['by_category'][cat]
        if skip_parsing:
            print(f"  {cat}: 原始{cat_stats['total']}个文件 → "
                  f"成功{cat_stats['success']}个样本（含{cat_stats['augmented']}个增强），"
                  f"缓存缺失{cat_stats['cache_missing']}个文件")
        else:
            print(f"  {cat}: 原始{cat_stats['total']}个文件 → {cat_stats['success']}个样本（含{cat_stats['augmented']}个增强）")
    
    return texts, filenames, labels, stats


def print_stats(stats):
    """打印详细统计信息"""
    print("\n" + "="*50)
    print("数据加载统计报告（带缓存）")
    print("="*50)
    print(f"总文件数:        {stats['total_files']}")
    print(f"生成样本数:      {stats['success']}")
    print(f"增强样本数:      {stats['augmented_count']}")
    if stats.get('json_files', 0) > 0:
        print(f"提取JSON文件数:  {stats['json_files']}")
    if stats['success'] > 0:
        print(f"  └─ 增强比例:   {stats['augmented_count']/stats['success']*100:.1f}%")
    
    if stats.get('cache_missing_skip', 0) > 0:
        print(f"\n⚠️  跳过解析模式中因缓存缺失跳过的文件: {stats['cache_missing_skip']}")
    
    print(f"\n文本状态:")
    print(f"  有文本内容:    {stats['text_success']}")
    print(f"  文本过短:      {stats['text_short']}")
    print(f"  文本为空:      {stats['text_empty']}")
    
    # 文件类型分布
    if stats.get('by_file_type'):
        print(f"\n文件类型分布:")
        for ftype, count in sorted(stats['by_file_type'].items()):
            print(f"  {ftype}: {count} 个文件")
    
    cache = get_cache()
    cache_stats = cache.get_stats()
    print(f"\n缓存统计:")
    print(f"  缓存文件数:    {cache_stats['cached_files']}")
    print(f"  缓存命中:      {stats.get('cache_hits', 0)}")
    print(f"  缓存未命中:    {stats.get('cache_misses', 0)}")
    
    # 打印人名去除统计
    if REMOVE_PERSON_NAMES:
        print(f"\n👤 人名去除统计:")
        print(f"  总共去除字符:  {cache_stats['names_removed_total']}")
        print(f"  涉及文件数:    {cache_stats['files_with_names_removed']}")
    
    print("\n各类别统计:")
    for cat, info in stats['by_category'].items():
        if info['total'] > 0:
            # 显示文件类型分布
            type_info = ""
            if info.get('by_type'):
                type_info = f" [{', '.join([f'{k}:{v}' for k, v in info['by_type'].items()])}]"
            if info.get('cache_missing', 0) > 0:
                print(f"  {cat}{type_info}: {info['total']}个文件 → {info['success']}个样本（{info['augmented']}增强，{info['cache_missing']}缓存缺失）")
            else:
                print(f"  {cat}{type_info}: {info['total']}个文件 → {info['success']}个样本（{info['augmented']}增强）")
    print("="*50)


def normalize_branch_weights(text_weight, filename_weight):
    """
    校验并归一化文本/文件名分支的融合权重。

    两个权重必须是有限非负数且不能同时为 0；返回值按两者之和归一化，
    相加恒为 1，因此配置写成 7/3 或 0.7/0.3 都会得到 0.7/0.3。
    """
    text_weight = float(text_weight)
    filename_weight = float(filename_weight)
    
    if not np.isfinite(text_weight) or not np.isfinite(filename_weight):
        raise ValueError(f"分支权重必须是有限数值，当前: text={text_weight}, filename={filename_weight}")
    if text_weight < 0 or filename_weight < 0:
        raise ValueError(f"分支权重不能为负，当前: text={text_weight}, filename={filename_weight}")
    
    total = text_weight + filename_weight
    if total <= 0:
        raise ValueError("文本权重与文件名权重不能同时为 0")
    
    return text_weight / total, filename_weight / total


def build_optimized_multimodal_model(vocab_size, max_seq_len, max_filename_len, 
                                      filename_vocab_size, num_classes,
                                      text_weight=None, filename_weight=None):
    """
    构建优化版的多模态模型
    特点：
    1. 增加kernel_size=2的卷积核（捕获更短模式）
    2. 降低融合层Dropout率（保留更多信息）
    3. 增加文本分支复杂度
    4. 融合前按 TEXT_WEIGHT / FILENAME_WEIGHT 对两个分支特征做标量缩放
    
    关于权重的说明：缩放系数是固定标量，且紧邻可学习的 Dense 层，
    因此它主要影响优化动态和分支初始尺度，后续 Dense 层可以在训练中
    部分吸收这一缩放，并不是对两个分支最终贡献比例的硬性约束。
    """
    if text_weight is None:
        text_weight = TEXT_WEIGHT
    if filename_weight is None:
        filename_weight = FILENAME_WEIGHT
    text_weight, filename_weight = normalize_branch_weights(text_weight, filename_weight)
    
    # 文本分支 - 增强版
    text_input = Input(shape=(max_seq_len,), name='text_input')
    text_embedding = Embedding(vocab_size, EMBEDDING_DIM, name='text_embedding')(text_input)
    
    # 多尺度卷积（增加kernel_size=2）
    conv_2 = Conv1D(filters=128, kernel_size=2, activation='relu', padding='same', name='text_conv_2')(text_embedding)
    conv_3 = Conv1D(filters=128, kernel_size=3, activation='relu', padding='same', name='text_conv_3')(text_embedding)
    conv_4 = Conv1D(filters=128, kernel_size=4, activation='relu', padding='same', name='text_conv_4')(text_embedding)
    conv_5 = Conv1D(filters=128, kernel_size=5, activation='relu', padding='same', name='text_conv_5')(text_embedding)
    
    pool_2 = GlobalMaxPooling1D(name='text_pool_2')(conv_2)
    pool_3 = GlobalMaxPooling1D(name='text_pool_3')(conv_3)
    pool_4 = GlobalMaxPooling1D(name='text_pool_4')(conv_4)
    pool_5 = GlobalMaxPooling1D(name='text_pool_5')(conv_5)
    
    # 拼接所有尺度特征
    text_multi = Concatenate(name='text_multi')([pool_2, pool_3, pool_4, pool_5])
    text_dense = Dense(128, activation='relu', name='text_dense')(text_multi)
    text_dropout = Dropout(0.5, name='text_dropout')(text_dense)
    
    # 文件名分支
    filename_input = Input(shape=(max_filename_len,), name='filename_input')
    filename_embedding = Embedding(filename_vocab_size, FILENAME_EMBEDDING_DIM, name='filename_embedding')(filename_input)
    filename_conv = Conv1D(filters=64, kernel_size=2, activation='relu', name='filename_conv')(filename_embedding)
    filename_pool = GlobalMaxPooling1D(name='filename_pool')(filename_conv)
    filename_dense = Dense(32, activation='relu', name='filename_dense')(filename_pool)
    filename_dropout = Dropout(0.3, name='filename_dropout')(filename_dense)
    
    # 融合层 - 降低Dropout率
    # 用标准 Rescaling 层显式应用分支权重（等价于乘以常数）：
    # 可序列化、无需 custom_objects 即可加载，tf2onnx(opset 14) 会导出为 Mul 算子。
    text_scaled = Rescaling(scale=text_weight, name='text_branch_scale')(text_dropout)
    filename_scaled = Rescaling(scale=filename_weight, name='filename_branch_scale')(filename_dropout)
    combined = Concatenate(name='combined')([text_scaled, filename_scaled])
    final_dense = Dense(64, activation='relu', name='final_dense')(combined)
    final_dropout = Dropout(0.3, name='final_dropout')(final_dense)  # 0.5 → 0.3
    output = Dense(num_classes, activation='softmax', name='output')(final_dropout)
    
    model = Model(inputs=[text_input, filename_input], outputs=output)
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    return model


# ONNX校验子进程代码（只依赖 onnx / onnxruntime / numpy，不加载TensorFlow，
# 因此不会与训练进程中的 TensorFlow 产生冲突；输出为 ASCII 键值行，便于父进程解析）
_ONNX_VERIFY_CODE = r'''
import sys
import numpy as np
import onnx
import onnxruntime as ort

onnx_path, data_path = sys.argv[1], sys.argv[2]

model = onnx.load(onnx_path)
onnx.checker.check_model(model)
print("CHECKER=OK")

for inp in model.graph.input:
    dims = ",".join(str(d.dim_value) for d in inp.type.tensor_type.shape.dim)
    print("INPUT=%s;%s" % (inp.name, dims))
for out in model.graph.output:
    dims = ",".join(str(d.dim_value) for d in out.type.tensor_type.shape.dim)
    print("OUTPUT=%s;%s" % (out.name, dims))

data = np.load(data_path)
text = data["text"]
filename = data["filename"]
keras_probs = data["keras_probs"]

session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
feeds = {}
for inp in session.get_inputs():
    feeds[inp.name] = filename if "filename" in inp.name else text
onnx_probs = session.run(None, feeds)[0]

print("SAMPLES=%d" % len(text))
print("MAX_DIFF=%.9e" % float(np.max(np.abs(keras_probs - onnx_probs))))
print("SAME_LABELS=%d" % int(np.array_equal(np.argmax(keras_probs, axis=1),
                                           np.argmax(onnx_probs, axis=1))))
'''


def verify_onnx_in_subprocess(onnx_path, text_samples, filename_samples, keras_probs):
    """
    在独立子进程中校验ONNX模型：结构校验 + 与Keras输出的数值一致性

    说明：onnx / onnxruntime 与 TensorFlow 在同一进程内混用时，
    部分环境下会出现进程级崩溃（没有Python异常栈），为避免训练流程
    在最后一步意外中断，这里统一放到子进程中校验；子进程只依赖
    onnx / onnxruntime / numpy，不加载TensorFlow。

    Args:
        onnx_path: ONNX模型路径
        text_samples: 文本序列样本（numpy数组）
        filename_samples: 文件名序列样本（numpy数组）
        keras_probs: 上述样本在Keras模型上的输出

    Returns:
        bool: 是否校验通过（依赖缺失或子进程异常时返回False）
    """
    import subprocess
    import tempfile

    work_dir = tempfile.mkdtemp(prefix="onnx_verify_")
    data_path = os.path.join(work_dir, "onnx_verify_data.npz")
    np.savez(
        data_path,
        text=np.asarray(text_samples, dtype=np.int32),
        filename=np.asarray(filename_samples, dtype=np.int32),
        keras_probs=np.asarray(keras_probs, dtype=np.float32)
    )

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _ONNX_VERIFY_CODE, onnx_path, data_path],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, timeout=ONNX_VERIFY_TIMEOUT
        )
    except subprocess.TimeoutExpired:
        print(f"⚠️  ONNX校验子进程超时（{ONNX_VERIFY_TIMEOUT}秒），跳过校验")
        return False
    except Exception as e:
        print(f"⚠️  ONNX校验子进程启动失败: {e}")
        return False
    finally:
        try:
            os.remove(data_path)
            os.rmdir(work_dir)
        except Exception:
            pass

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        if "ModuleNotFoundError" in stderr:
            print("⚠️  未安装 onnx / onnxruntime，跳过ONNX校验")
            print("   如需校验请安装: pip install onnx onnxruntime")
        else:
            print(f"⚠️  ONNX校验子进程异常退出（code={proc.returncode}）")
            if stderr:
                print(f"    {stderr.splitlines()[-1]}")
        return False

    # ========== 解析子进程输出 ==========
    checker_ok = False
    graph_inputs, graph_outputs = [], []
    samples = 0
    max_diff = None
    same_labels = False

    for line in (proc.stdout or "").splitlines():
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if key == "CHECKER":
            checker_ok = (value == "OK")
        elif key in ("INPUT", "OUTPUT"):
            name, _, dims = value.partition(";")
            (graph_inputs if key == "INPUT" else graph_outputs).append((name, dims))
        elif key == "SAMPLES":
            samples = int(value)
        elif key == "MAX_DIFF":
            max_diff = float(value)
        elif key == "SAME_LABELS":
            same_labels = (value == "1")

    if not checker_ok:
        print("⚠️  ONNX结构校验未通过")
        return False

    print("✅ ONNX结构校验通过 (onnx.checker)")
    if graph_inputs:
        print("  模型输入:")
        for name, dims in graph_inputs:
            print(f"    - {name}: [{dims}]")
    if graph_outputs:
        print("  模型输出:")
        for name, dims in graph_outputs:
            print(f"    - {name}: [{dims}]")

    if max_diff is None:
        print("⚠️  未获取到数值一致性校验结果")
        return False

    print(f"\n  数值一致性校验（{samples}个测试样本）:")
    print(f"    - Keras与ONNX输出最大差异: {max_diff:.3e}")
    print(f"    - 预测类别一致: {'✅ 是' if same_labels else '❌ 否'}")
    if max_diff < 1e-4 and same_labels:
        print("✅ 数值一致性校验通过")
        return True

    print("⚠️  Keras与ONNX输出存在差异，请检查ONNX模型")
    return False


def export_onnx_model(model, output_path=None, max_seq_len=MAX_SEQUENCE_LENGTH,
                      max_filename_len=MAX_FILENAME_LENGTH, opset=ONNX_OPSET,
                      verify_samples=None, verify=VERIFY_ONNX):
    """
    将训练得到的Keras模型导出为ONNX格式（双输入：文本序列 + 文件名序列）

    在训练流程内部自动调用，因此无需再手动运行转换脚本。

    Args:
        model: 训练完成的Keras模型
        output_path: ONNX输出路径，默认 OUTPUT_DIR/textcnn_classifier.onnx
        max_seq_len: 文本序列长度
        max_filename_len: 文件名序列长度
        opset: ONNX opset版本
        verify_samples: (text_sequences, filename_sequences) 用于数值一致性校验
        verify: 是否进行校验

    Returns:
        str: ONNX文件路径；导出失败时返回None
    """
    print("\n" + "="*50)
    print("步骤8: 导出ONNX模型（供 run/ 目录下的推理脚本使用）")
    print("="*50)
    
    if output_path is None:
        output_path = out_path(ONNX_MODEL_NAME, ONNX_MODEL_DIR)
    
    try:
        import tensorflow as tf
        import tf2onnx
    except ImportError as e:
        print(f"⚠️  跳过ONNX导出: 缺少依赖 ({e})")
        print("   如需自动导出请安装: pip install tf2onnx onnx onnxruntime")
        log_event("EXPORT", "onnx=skipped (missing tf2onnx/onnx)")
        return None
    
    # 指定双输入签名（文本序列 + 文件名序列）
    text_input = tf.TensorSpec(shape=[None, max_seq_len], dtype=tf.int32, name='text_input')
    filename_input = tf.TensorSpec(shape=[None, max_filename_len], dtype=tf.int32, name='filename_input')
    
    print(f"  输入签名: text_input=(None, {max_seq_len}), filename_input=(None, {max_filename_len})")
    print(f"  opset: {opset}")
    print("  正在转换 Keras → ONNX ...")
    
    try:
        tf2onnx.convert.from_keras(
            model,
            input_signature=[text_input, filename_input],
            opset=opset,
            output_path=output_path
        )
    except Exception as e:
        print(f"❌ ONNX导出失败: {e}")
        print("   可稍后运行 run/convert_to_onnx.py 手动导出")
        log_event("EXPORT", f"onnx=failed: {e}")
        return None
    
    print(f"✅ ONNX模型已保存: {output_path}")
    log_event("EXPORT", f"onnx={output_path}")
    
    if not verify or verify_samples is None:
        return output_path
    
    # ========== 结构校验 + 数值一致性校验（子进程执行，避免与TF冲突） ==========
    try:
        text_samples, filename_samples = verify_samples
        print("\n  正在校验ONNX模型 ...")
        keras_probs = model.predict([text_samples, filename_samples], verbose=0)
        verify_onnx_in_subprocess(output_path, text_samples, filename_samples, keras_probs)
    except Exception as e:
        print(f"⚠️  ONNX校验跳过: {e}")
    
    return output_path


# Core ML校验子进程代码（只依赖 coremltools / numpy，不加载TensorFlow，
# 避免与训练进程中的 TensorFlow 相互干扰；输出为 ASCII 键值行，便于父进程解析）
_COREML_VERIFY_CODE = r'''
import sys
import numpy as np
import coremltools as ct

model_path, data_path, batch_size = sys.argv[1], sys.argv[2], int(sys.argv[3])

data = np.load(data_path)
text = data["text"]
filename = data["filename"]
keras_probs = data["keras_probs"]

mlmodel = ct.models.MLModel(model_path)
spec = mlmodel.get_spec()

for inp in spec.description.input:
    dims = ",".join(str(d) for d in inp.type.multiArrayType.shape)
    print("INPUT=%s;%s" % (inp.name, dims))
for out in spec.description.output:
    dims = ",".join(str(d) for d in out.type.multiArrayType.shape)
    print("OUTPUT=%s;%s" % (out.name, dims))

output_names = [o.name for o in spec.description.output]

# Core ML 模型为固定批大小，逐批推理后拼接
probs = []
for start in range(0, len(text), batch_size):
    chunk_text = text[start:start + batch_size]
    chunk_name = filename[start:start + batch_size]
    if len(chunk_text) < batch_size:
        pad = batch_size - len(chunk_text)
        chunk_text = np.concatenate([chunk_text, np.repeat(chunk_text[-1:], pad, axis=0)], axis=0)
        chunk_name = np.concatenate([chunk_name, np.repeat(chunk_name[-1:], pad, axis=0)], axis=0)
    pred = mlmodel.predict({"text_input": chunk_text, "filename_input": chunk_name})
    probs.append(pred[output_names[0]][:len(text) - start])

coreml_probs = np.concatenate(probs, axis=0)

print("SAMPLES=%d" % len(text))
print("MAX_DIFF=%.9e" % float(np.max(np.abs(keras_probs - coreml_probs))))
print("SAME_LABELS=%d" % int(np.array_equal(np.argmax(keras_probs, axis=1),
                                           np.argmax(coreml_probs, axis=1))))
'''


def verify_coreml_in_subprocess(model_path, text_samples, filename_samples, keras_probs):
    """
    在独立子进程中校验Core ML模型：读取模型结构 + 与Keras输出的数值一致性

    Args:
        model_path: .mlpackage 路径
        text_samples: 文本序列样本（numpy数组）
        filename_samples: 文件名序列样本（numpy数组）
        keras_probs: 上述样本在Keras模型上的输出

    Returns:
        bool: 是否校验通过（依赖缺失或子进程异常时返回False）
    """
    import subprocess
    import tempfile

    work_dir = tempfile.mkdtemp(prefix="coreml_verify_")
    data_path = os.path.join(work_dir, "coreml_verify_data.npz")
    np.savez(
        data_path,
        text=np.asarray(text_samples, dtype=np.int32),
        filename=np.asarray(filename_samples, dtype=np.int32),
        keras_probs=np.asarray(keras_probs, dtype=np.float32)
    )

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _COREML_VERIFY_CODE, model_path, data_path,
             str(COREML_BATCH_SIZE)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, timeout=COREML_VERIFY_TIMEOUT
        )
    except subprocess.TimeoutExpired:
        print(f"⚠️  Core ML校验子进程超时（{COREML_VERIFY_TIMEOUT}秒），跳过校验")
        return False
    except Exception as e:
        print(f"⚠️  Core ML校验子进程启动失败: {e}")
        return False
    finally:
        try:
            os.remove(data_path)
            os.rmdir(work_dir)
        except Exception:
            pass

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        if "ModuleNotFoundError" in stderr:
            print("⚠️  未安装 coremltools，跳过Core ML校验")
            print("   如需校验请安装: pip install coremltools")
        else:
            print(f"⚠️  Core ML校验子进程异常退出（code={proc.returncode}）")
            if stderr:
                print(f"    {stderr.splitlines()[-1]}")
        return False

    # ========== 解析子进程输出 ==========
    graph_inputs, graph_outputs = [], []
    samples = 0
    max_diff = None
    same_labels = False

    for line in (proc.stdout or "").splitlines():
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if key in ("INPUT", "OUTPUT"):
            name, _, dims = value.partition(";")
            (graph_inputs if key == "INPUT" else graph_outputs).append((name, dims))
        elif key == "SAMPLES":
            samples = int(value)
        elif key == "MAX_DIFF":
            max_diff = float(value)
        elif key == "SAME_LABELS":
            same_labels = (value == "1")

    if graph_inputs:
        print("  模型输入:")
        for name, dims in graph_inputs:
            print(f"    - {name}: [{dims}]")
    if graph_outputs:
        print("  模型输出:")
        for name, dims in graph_outputs:
            print(f"    - {name}: [{dims}]")

    if max_diff is None:
        print("⚠️  未获取到数值一致性校验结果")
        return False

    print(f"\n  数值一致性校验（{samples}个测试样本）:")
    print(f"    - Keras与Core ML输出最大差异: {max_diff:.3e} (阈值 {COREML_MAX_DIFF:.1e})")
    print(f"    - 预测类别一致: {'✅ 是' if same_labels else '❌ 否'}")
    if max_diff < COREML_MAX_DIFF and same_labels:
        print("✅ 数值一致性校验通过")
        return True

    print("⚠️  Keras与Core ML输出存在差异，请检查Core ML模型")
    return False


def export_coreml_model(model, output_path=None, max_seq_len=MAX_SEQUENCE_LENGTH,
                        max_filename_len=MAX_FILENAME_LENGTH,
                        verify_samples=None, verify=VERIFY_COREML):
    """
    将训练得到的Keras模型导出为Core ML格式（.mlpackage 目录，供 Apple 端侧使用）

    Args:
        model: 训练完成的Keras模型
        output_path: Core ML输出路径，默认 OUTPUT_DIR/textcnn_classifier.mlpackage
        max_seq_len: 文本序列长度
        max_filename_len: 文件名序列长度
        verify_samples: (text_sequences, filename_sequences) 用于数值一致性校验
        verify: 是否进行校验

    Returns:
        str: .mlpackage 路径；导出失败时返回None
    """
    print("\n" + "="*50)
    print("步骤9: 导出Core ML模型（.mlpackage，供 Apple 端侧使用）")
    print("="*50)

    if output_path is None:
        output_path = out_path(COREML_MODEL_NAME, COREML_MODEL_DIR)

    try:
        import coremltools as ct
    except ImportError as e:
        print(f"⚠️  跳过Core ML导出: 缺少依赖 ({e})")
        print("   如需自动导出请安装: pip install coremltools")
        log_event("EXPORT", "coreml=skipped (missing coremltools)")
        return None

    batch_size = COREML_BATCH_SIZE
    text_input = ct.TensorType(name='text_input', shape=(batch_size, max_seq_len), dtype=np.int32)
    filename_input = ct.TensorType(name='filename_input', shape=(batch_size, max_filename_len), dtype=np.int32)
    deployment_target = getattr(ct.target, COREML_MIN_DEPLOYMENT_TARGET, ct.target.macOS13)

    print(f"  输入签名: text_input=({batch_size}, {max_seq_len}), "
          f"filename_input=({batch_size}, {max_filename_len})")
    print(f"  转换格式: {COREML_CONVERT_TO}, 最低部署目标: {COREML_MIN_DEPLOYMENT_TARGET}")
    print("  正在转换 Keras → Core ML ...")

    try:
        mlmodel = ct.convert(
            model,
            inputs=[text_input, filename_input],
            convert_to=COREML_CONVERT_TO,
            minimum_deployment_target=deployment_target
        )
    except Exception as e:
        print(f"❌ Core ML导出失败: {e}")
        log_event("EXPORT", f"coreml=failed: {e}")
        return None

    # 把转换后自动生成的输出名（如 Identity）改为语义明确的 probabilities
    spec = mlmodel.get_spec()
    output_names = [o.name for o in spec.description.output]
    if output_names and 'probabilities' not in output_names:
        try:
            ct.utils.rename_feature(spec, output_names[0], 'probabilities')
            mlmodel = ct.models.MLModel(spec, weights_dir=mlmodel.weights_dir)
            output_names = ['probabilities']
        except Exception as e:
            print(f"⚠️  输出重命名失败（保留原名称 {output_names[0]}）: {e}")

    # 写入元数据，便于端侧读取类别顺序与输入长度
    try:
        mlmodel.short_description = '文件学科分类器（TextCNN，文本 + 文件名双输入）'
        mlmodel.author = 'classifer-moodel'
        mlmodel.user_defined_metadata['categories'] = ','.join(CATEGORIES)
        mlmodel.user_defined_metadata['max_sequence_length'] = str(max_seq_len)
        mlmodel.user_defined_metadata['max_filename_length'] = str(max_filename_len)
        mlmodel.input_description['text_input'] = '文本序列（jieba分词后的词索引，padding）'
        mlmodel.input_description['filename_input'] = '文件名序列（文件名分词后的词索引，padding）'
        if output_names:
            mlmodel.output_description[output_names[0]] = '各学科类别的softmax概率（顺序见 metadata.categories）'
    except Exception as e:
        print(f"⚠️  Core ML元数据写入失败: {e}")

    # 保存为 .mlpackage 目录（coremltools 按扩展名自动选择目录格式）
    import shutil
    if os.path.isdir(output_path):
        shutil.rmtree(output_path)
    elif os.path.exists(output_path):
        os.remove(output_path)

    try:
        mlmodel.save(output_path)
    except Exception as e:
        print(f"❌ Core ML模型保存失败: {e}")
        log_event("EXPORT", f"coreml=failed: {e}")
        return None

    print(f"✅ Core ML模型已保存: {output_path}")
    log_event("EXPORT", f"coreml={output_path}")

    if not verify or verify_samples is None:
        return output_path

    # ========== 数值一致性校验（子进程执行，避免与TF冲突） ==========
    try:
        text_samples, filename_samples = verify_samples
        print("\n  正在校验Core ML模型 ...")
        keras_probs = model.predict([text_samples, filename_samples], verbose=0)
        verify_coreml_in_subprocess(output_path, text_samples, filename_samples, keras_probs)
    except Exception as e:
        print(f"⚠️  Core ML校验跳过: {e}")

    return output_path


def save_tokenizers_without_keras(text_tokenizer, filename_tokenizer, categories, config):
    """
    保存无Keras依赖的Tokenizer文件（用于推理）
    在20000词处截断（只保留前MAX_NB_WORDS个词）
    """
    print("\n" + "="*50)
    print("保存无依赖的Tokenizer文件（词表截断）")
    print("="*50)
    
    # 处理文本Tokenizer - 截断到MAX_NB_WORDS
    full_word_index = text_tokenizer.word_index
    full_vocab_size = len(full_word_index)
    
    # 截断：只保留前MAX_NB_WORDS个最常见的词
    truncated_word_index = {}
    truncated_index_word = {}
    
    for i, (word, idx) in enumerate(full_word_index.items()):
        if i < MAX_NB_WORDS:
            truncated_word_index[word] = idx
            truncated_index_word[idx] = word
    
    actual_vocab_size = len(truncated_word_index)
    
    print(f"  文本Tokenizer:")
    print(f"    - 原始词表大小: {full_vocab_size}")
    print(f"    - 截断后词表大小: {actual_vocab_size} (限制在 {MAX_NB_WORDS})")
    print(f"    - 截断比例: {(1 - actual_vocab_size/full_vocab_size)*100:.1f}%")
    
    text_tokenizer_data = {
        'word_index': truncated_word_index,
        'index_word': truncated_index_word,
        'word_counts': {word: text_tokenizer.word_counts.get(word, 0) 
                       for word in truncated_word_index.keys()},
        'document_count': text_tokenizer.document_count,
        'vocab_size': actual_vocab_size,
        'max_words': MAX_NB_WORDS,
        'is_truncated': True,
        'original_vocab_size': full_vocab_size
    }
    
    # 处理文件名Tokenizer - 截断到MAX_FILENAME_WORDS
    full_filename_word_index = filename_tokenizer.word_index
    full_filename_vocab_size = len(full_filename_word_index)
    
    truncated_filename_word_index = {}
    truncated_filename_index_word = {}
    
    for i, (word, idx) in enumerate(full_filename_word_index.items()):
        if i < MAX_FILENAME_WORDS:
            truncated_filename_word_index[word] = idx
            truncated_filename_index_word[idx] = word
    
    actual_filename_vocab_size = len(truncated_filename_word_index)
    
    print(f"\n  文件名Tokenizer:")
    print(f"    - 原始词表大小: {full_filename_vocab_size}")
    print(f"    - 截断后词表大小: {actual_filename_vocab_size} (限制在 {MAX_FILENAME_WORDS})")
    print(f"    - 截断比例: {(1 - actual_filename_vocab_size/full_filename_vocab_size)*100:.1f}%")
    
    filename_tokenizer_data = {
        'word_index': truncated_filename_word_index,
        'index_word': truncated_filename_index_word,
        'word_counts': {word: filename_tokenizer.word_counts.get(word, 0)
                       for word in truncated_filename_word_index.keys()},
        'document_count': filename_tokenizer.document_count,
        'vocab_size': actual_filename_vocab_size,
        'max_words': MAX_FILENAME_WORDS,
        'is_truncated': True,
        'original_vocab_size': full_filename_vocab_size
    }
    
    # 无TensorFlow依赖的Tokenizer只写入各推理格式目录，不放入 models/keras
    for model_dir in (ONNX_MODEL_DIR, COREML_MODEL_DIR):
        text_tokenizer_file = out_path('text_tokenizer_none.pkl', model_dir)
        filename_tokenizer_file = out_path('filename_tokenizer_none.pkl', model_dir)
        with open(text_tokenizer_file, 'wb') as f:
            pickle.dump(text_tokenizer_data, f)
        with open(filename_tokenizer_file, 'wb') as f:
            pickle.dump(filename_tokenizer_data, f)
        print(f"\n✅ 已保存: {text_tokenizer_file}")
        print(f"✅ 已保存: {filename_tokenizer_file}")
    
    # 保存类别和配置（Keras目录，随后复制到各推理格式目录）
    categories_file = out_path('categories.pkl')
    with open(categories_file, 'wb') as f:
        pickle.dump(categories, f)
    
    # 更新配置，记录截断信息
    config['max_nb_words'] = MAX_NB_WORDS
    config['max_filename_words'] = MAX_FILENAME_WORDS
    config['actual_text_vocab_size'] = actual_vocab_size
    config['actual_filename_vocab_size'] = actual_filename_vocab_size
    
    config_file = out_path('config_optimized.pkl')
    with open(config_file, 'wb') as f:
        pickle.dump(config, f)
    
    print(f"✅ 已保存: {categories_file}")
    print(f"✅ 已保存: {config_file}")
    
    # 打印汇总信息
    print("\n" + "="*50)
    print("📊 词表截断汇总:")
    print(f"  文本: {full_vocab_size} → {actual_vocab_size} (保留前{MAX_NB_WORDS}词)")
    print(f"  文件名: {full_filename_vocab_size} → {actual_filename_vocab_size} (保留前{MAX_FILENAME_WORDS}词)")
    print(f"  建议 embedding_dim: {min(EMBEDDING_DIM, actual_vocab_size, actual_filename_vocab_size)}")
    print("="*50)
    
    return text_tokenizer_data, filename_tokenizer_data


def save_json_vocabularies(text_tokenizer, filename_tokenizer):
    """
    保存JSON格式的词表文件（截断在MAX_NB_WORDS和MAX_FILENAME_WORDS）
    便于外部工具读取和使用
    """
    print("\n" + "="*50)
    print("保存JSON格式词表文件")
    print("="*50)
    
    # ========== 1. 保存文本词表 ==========
    full_word_index = text_tokenizer.word_index
    
    # 截断：只保留前MAX_NB_WORDS个最常见的词
    truncated_word_index = {}
    truncated_word_counts = {}
    
    for i, (word, idx) in enumerate(full_word_index.items()):
        if i < MAX_NB_WORDS:
            truncated_word_index[word] = idx
            truncated_word_counts[word] = text_tokenizer.word_counts.get(word, 0)
    
    # 构建文本词表JSON
    text_vocab_json = {
        "metadata": {
            "type": "text_vocabulary",
            "version": CACHE_VERSION,
            "max_words": MAX_NB_WORDS,
            "original_size": len(full_word_index),
            "actual_size": len(truncated_word_index),
            "is_truncated": True,
            "created_at": datetime.now().isoformat(),
            "description": "文本分类器的词表，按词频降序排列，仅保留前{}个最常见的词".format(MAX_NB_WORDS)
        },
        "vocabulary": [
            {
                "index": idx,
                "word": word,
                "frequency": truncated_word_counts.get(word, 0)
            }
            for word, idx in truncated_word_index.items()
        ],
        "word_to_index": truncated_word_index,
        "index_to_word": {str(idx): word for word, idx in truncated_word_index.items()}
    }
    
    text_vocab_json["vocabulary"].sort(key=lambda x: x["index"])
    
    text_vocab_file = out_path('text_vocabulary.json', VOCAB_DIR)
    with open(text_vocab_file, 'w', encoding='utf-8') as f:
        json.dump(text_vocab_json, f, ensure_ascii=False, indent=2)
    print(f"✅ 已保存: {text_vocab_file}")
    print(f"   - 词表大小: {len(truncated_word_index)} 词")
    print(f"   - 原始大小: {len(full_word_index)} 词")
    print(f"   - 文件大小: {os.path.getsize(text_vocab_file) / 1024:.1f} KB")
    
    # 简洁版本
    simple_text_vocab = {
        "metadata": {
            "type": "text_vocabulary_simple",
            "max_words": MAX_NB_WORDS,
            "actual_size": len(truncated_word_index)
        },
        "words_by_frequency": list(truncated_word_index.keys()),
        "frequency_map": truncated_word_counts
    }
    
    simple_text_vocab_file = out_path('text_vocabulary_simple.json', VOCAB_DIR)
    with open(simple_text_vocab_file, 'w', encoding='utf-8') as f:
        json.dump(simple_text_vocab, f, ensure_ascii=False, indent=2)
    print(f"✅ 已保存: {simple_text_vocab_file}")
    
    # ========== 2. 保存文件名词表 ==========
    full_filename_word_index = filename_tokenizer.word_index
    
    truncated_filename_word_index = {}
    truncated_filename_word_counts = {}
    
    for i, (word, idx) in enumerate(full_filename_word_index.items()):
        if i < MAX_FILENAME_WORDS:
            truncated_filename_word_index[word] = idx
            truncated_filename_word_counts[word] = filename_tokenizer.word_counts.get(word, 0)
    
    filename_vocab_json = {
        "metadata": {
            "type": "filename_vocabulary",
            "version": CACHE_VERSION,
            "max_words": MAX_FILENAME_WORDS,
            "original_size": len(full_filename_word_index),
            "actual_size": len(truncated_filename_word_index),
            "is_truncated": True,
            "created_at": datetime.now().isoformat(),
            "description": "文件名词表，按词频降序排列，仅保留前{}个最常见的词".format(MAX_FILENAME_WORDS)
        },
        "vocabulary": [
            {
                "index": idx,
                "word": word,
                "frequency": truncated_filename_word_counts.get(word, 0)
            }
            for word, idx in truncated_filename_word_index.items()
        ],
        "word_to_index": truncated_filename_word_index,
        "index_to_word": {str(idx): word for word, idx in truncated_filename_word_index.items()}
    }
    
    filename_vocab_json["vocabulary"].sort(key=lambda x: x["index"])
    
    filename_vocab_file = out_path('filename_vocabulary.json', VOCAB_DIR)
    with open(filename_vocab_file, 'w', encoding='utf-8') as f:
        json.dump(filename_vocab_json, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 已保存: {filename_vocab_file}")
    print(f"   - 词表大小: {len(truncated_filename_word_index)} 词")
    print(f"   - 原始大小: {len(full_filename_word_index)} 词")
    print(f"   - 文件大小: {os.path.getsize(filename_vocab_file) / 1024:.1f} KB")
    
    # 简洁版本
    simple_filename_vocab = {
        "metadata": {
            "type": "filename_vocabulary_simple",
            "max_words": MAX_FILENAME_WORDS,
            "actual_size": len(truncated_filename_word_index)
        },
        "words_by_frequency": list(truncated_filename_word_index.keys()),
        "frequency_map": truncated_filename_word_counts
    }
    
    simple_filename_vocab_file = out_path('filename_vocabulary_simple.json', VOCAB_DIR)
    with open(simple_filename_vocab_file, 'w', encoding='utf-8') as f:
        json.dump(simple_filename_vocab, f, ensure_ascii=False, indent=2)
    print(f"✅ 已保存: {simple_filename_vocab_file}")
    
    # ========== 3. 保存词频统计报告 ==========
    word_frequencies = [(word, count) for word, count in truncated_word_counts.items()]
    word_frequencies.sort(key=lambda x: x[1], reverse=True)
    
    top_100_words = [
        {"rank": i+1, "word": word, "frequency": freq}
        for i, (word, freq) in enumerate(word_frequencies[:100])
    ]
    
    freq_buckets = {
        "1-10": 0,
        "11-50": 0,
        "51-100": 0,
        "101-500": 0,
        "501-1000": 0,
        "1001+": 0
    }
    
    for _, freq in word_frequencies:
        if freq <= 10:
            freq_buckets["1-10"] += 1
        elif freq <= 50:
            freq_buckets["11-50"] += 1
        elif freq <= 100:
            freq_buckets["51-100"] += 1
        elif freq <= 500:
            freq_buckets["101-500"] += 1
        elif freq <= 1000:
            freq_buckets["501-1000"] += 1
        else:
            freq_buckets["1001+"] += 1
    
    word_frequency_report = {
        "metadata": {
            "type": "word_frequency_report",
            "created_at": datetime.now().isoformat(),
            "vocabulary_size": len(truncated_word_index),
            "total_word_count": sum(truncated_word_counts.values())
        },
        "top_100_words": top_100_words,
        "frequency_distribution": freq_buckets,
        "statistics": {
            "min_frequency": min(truncated_word_counts.values()) if truncated_word_counts else 0,
            "max_frequency": max(truncated_word_counts.values()) if truncated_word_counts else 0,
            "avg_frequency": sum(truncated_word_counts.values()) / len(truncated_word_counts) if truncated_word_counts else 0,
            "median_frequency": sorted(truncated_word_counts.values())[len(truncated_word_counts)//2] if truncated_word_counts else 0
        }
    }
    
    freq_report_file = out_path('word_frequency_report.json', VOCAB_DIR)
    with open(freq_report_file, 'w', encoding='utf-8') as f:
        json.dump(word_frequency_report, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 已保存: {freq_report_file}")
    
    # ========== 4. 保存类别映射 ==========
    category_mapping = {
        "metadata": {
            "type": "category_mapping",
            "created_at": datetime.now().isoformat(),
            "num_categories": len(CATEGORIES)
        },
        "categories": CATEGORIES,
        "index_to_category": {str(i): cat for i, cat in enumerate(CATEGORIES)},
        "category_to_index": {cat: i for i, cat in enumerate(CATEGORIES)}
    }
    
    category_mapping_file = out_path('category_mapping.json', VOCAB_DIR)
    with open(category_mapping_file, 'w', encoding='utf-8') as f:
        json.dump(category_mapping, f, ensure_ascii=False, indent=2)
    print(f"✅ 已保存: {category_mapping_file}")
    
    print("\n" + "="*50)
    print("📊 JSON词表文件汇总:")
    print(f"  文本词表 (完整): text_vocabulary.json ({len(truncated_word_index)} 词)")
    print(f"  文本词表 (简洁): text_vocabulary_simple.json")
    print(f"  文件名词表 (完整): filename_vocabulary.json ({len(truncated_filename_word_index)} 词)")
    print(f"  文件名词表 (简洁): filename_vocabulary_simple.json")
    print(f"  词频统计报告: word_frequency_report.json")
    print(f"  类别映射: category_mapping.json")
    print("="*50)
    
    return True


# ---------- 主流程 ----------
def main():
    # 创建训练产物输出目录（模型、Tokenizer、ONNX等统一输出到该目录）
    ensure_output_dir()
    init_train_log()
    run_start = time.time()
    standalone_runners = copy_standalone_runners()
    
    text_weight_actual, filename_weight_actual = normalize_branch_weights(TEXT_WEIGHT, FILENAME_WEIGHT)
    
    log_event("CONFIG", f"categories={','.join(CATEGORIES)} text_weight={text_weight_actual:.4f} "
                        f"filename_weight={filename_weight_actual:.4f} batch={BATCH_SIZE} epochs={EPOCHS} "
                        f"max_words={MAX_NB_WORDS} max_seq_len={MAX_SEQUENCE_LENGTH} embed_dim={EMBEDDING_DIM}")
    log_event("CONFIG", f"data_root={DATA_ROOT} output_dir={OUTPUT_DIR} "
                        f"export_onnx={EXPORT_ONNX} export_coreml={EXPORT_COREML}")
    if standalone_runners:
        log_event("RUNNER", f"copied={','.join(standalone_runners)}")
    
    print("="*50)
    print("文件学科分类器训练（优化版）")
    print(f"支持类别: {', '.join(CATEGORIES)}")
    print(f"支持格式: {', '.join(SUPPORTED_EXTENSIONS + EXTRACTED_JSON_EXTENSIONS)}")
    print(f"文本权重: {text_weight_actual:.4f}, 文件名权重: {filename_weight_actual:.4f} "
          f"(配置 {TEXT_WEIGHT}/{FILENAME_WEIGHT} 已归一化)")
    print(f"数据增强: {'启用' if ENABLE_FILENAME_AUGMENTATION else '禁用'}")
    print(f"缓存: {'启用' if ENABLE_CACHE else '禁用'} (版本: {CACHE_VERSION})")
    print(f"类别权重: {'启用' if USE_CLASS_WEIGHTS else '禁用'}")
    print(f"人名去除: {'启用 (缓存阶段)' if REMOVE_PERSON_NAMES else '禁用'}")
    print(f"词表截断: 限制在 {MAX_NB_WORDS} 词")
    print(f"DOCX支持: {'✅ 已启用' if DOCX_SUPPORT else '❌ 未安装'}")
    print(f"ONNX导出: {'✅ 训练结束后自动导出' if EXPORT_ONNX else ' 已禁用'} (opset {ONNX_OPSET})")
    print(f"Core ML导出: {'✅ 训练结束后自动导出' if EXPORT_COREML else ' 已禁用'} "
          f"({COREML_CONVERT_TO}, .mlpackage)")
    print(f"产物输出目录: {os.path.abspath(OUTPUT_DIR)} (keras/ onnx/ coreml/)")
    
    if SKIP_CATEGORIES:
        print(f"🎯 仅缓存模式科目: {', '.join(SKIP_CATEGORIES)}")
    
    print("="*50)
    
    if not os.path.exists(DATA_ROOT):
        print(f"错误: 数据目录不存在 '{DATA_ROOT}'")
        log_event("ERROR", f"data_root not found: {DATA_ROOT}")
        return
    
    if FORCE_REFRESH_CACHE:
        print("\n强制刷新缓存模式...")
        cache = get_cache()
        cache.clear()
    
    # 1. 加载数据
    print("\n步骤1: 加载文件（使用缓存加速，缓存阶段自动去除人名）...")
    start_time = time.time()
    texts, filenames, labels, stats = load_data_with_cache(DATA_ROOT)
    load_time = time.time() - start_time
    print(f"数据加载耗时: {load_time:.2f} 秒")
    
    print_stats(stats)
    
    log_event("DATA", f"files={stats['total_files']} samples={stats['success']} "
                      f"augmented={stats['augmented_count']} cache_hits={stats.get('cache_hits', 0)} "
                      f"cache_misses={stats.get('cache_misses', 0)} json_files={stats.get('json_files', 0)} "
                      f"load_time={load_time:.1f}s")
    cat_summary = ", ".join(
        f"{cat}={info['success']}" for cat, info in stats['by_category'].items() if info['total'] > 0
    )
    if cat_summary:
        log_event("DATA", f"by_category: {cat_summary}")
    
    # 打印人名去除详情
    cache = get_cache()
    cache.print_name_removal_summary()
    
    cache.save()
    
    if len(texts) == 0:
        print("\n错误: 未找到任何有效文件！")
        print("请确保数据目录结构为: data/类别/*.pptx|*.docx 或提取后的 *.pptx.json|*.docx.json")
        log_event("ERROR", "no valid files found")
        return
    
    # 2. 划分数据集
    print("\n步骤2: 划分数据集...")
    X_train_text, X_test_text, X_train_filename, X_test_filename, y_train, y_test = train_test_split(
        texts, filenames, labels, test_size=TEST_SPLIT, stratify=labels, random_state=42
    )
    
    val_ratio = VALIDATION_SPLIT / (1 - TEST_SPLIT)
    X_train_text, X_val_text, X_train_filename, X_val_filename, y_train, y_val = train_test_split(
        X_train_text, X_train_filename, y_train, test_size=val_ratio, 
        stratify=y_train, random_state=42
    )
    print(f"训练集: {len(X_train_text)}")
    print(f"验证集: {len(X_val_text)}")
    print(f"测试集: {len(X_test_text)}")
    log_event("SPLIT", f"train={len(X_train_text)} val={len(X_val_text)} test={len(X_test_text)}")
    
    # 3. 构建Tokenizer（使用截断）
    print("\n步骤3: 构建词表并转换序列...")
    print(f"  词表截断: 最多保留 {MAX_NB_WORDS} 个最常见的词")
    
    text_tokenizer = Tokenizer(num_words=MAX_NB_WORDS, oov_token='<UNK>')
    text_tokenizer.fit_on_texts(X_train_text)
    
    text_vocab_size = min(MAX_NB_WORDS, len(text_tokenizer.word_index) + 1)
    
    print(f"  文本原始词汇量: {len(text_tokenizer.word_index)}")
    print(f"  文本实际使用词汇量: {text_vocab_size} (截断在 {MAX_NB_WORDS})")
    
    filename_tokenizer = Tokenizer(num_words=MAX_FILENAME_WORDS, oov_token='<UNK>')
    filename_tokenizer.fit_on_texts(X_train_filename)
    
    filename_vocab_size = min(MAX_FILENAME_WORDS, len(filename_tokenizer.word_index) + 1)
    
    print(f"  文件名字典大小: {len(filename_tokenizer.word_index)}")
    print(f"  文件名实际使用词汇量: {filename_vocab_size} (截断在 {MAX_FILENAME_WORDS})")
    
    def seq_and_pad_text(texts):
        seqs = text_tokenizer.texts_to_sequences(texts)
        return pad_sequences(seqs, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
    
    def seq_and_pad_filename(filenames):
        seqs = filename_tokenizer.texts_to_sequences(filenames)
        return pad_sequences(seqs, maxlen=MAX_FILENAME_LENGTH, padding='post', truncating='post')
    
    X_train_text_pad = seq_and_pad_text(X_train_text)
    X_val_text_pad = seq_and_pad_text(X_val_text)
    X_test_text_pad = seq_and_pad_text(X_test_text)
    
    X_train_filename_pad = seq_and_pad_filename(X_train_filename)
    X_val_filename_pad = seq_and_pad_filename(X_val_filename)
    X_test_filename_pad = seq_and_pad_filename(X_test_filename)
    
    y_train_cat = to_categorical(y_train, num_classes=len(CATEGORIES))
    y_val_cat = to_categorical(y_val, num_classes=len(CATEGORIES))
    y_test_cat = to_categorical(y_test, num_classes=len(CATEGORIES))
    
    print(f"文本输入形状: {X_train_text_pad.shape}")
    print(f"文件名输入形状: {X_train_filename_pad.shape}")
    log_event("VOCAB", f"text_vocab={text_vocab_size} filename_vocab={filename_vocab_size} "
                       f"text_input={X_train_text_pad.shape[1]} filename_input={X_train_filename_pad.shape[1]}")
    
    # 4. 构建模型
    print("\n步骤4: 构建优化版多模态模型...")
    model = build_optimized_multimodal_model(
        vocab_size=text_vocab_size,
        max_seq_len=MAX_SEQUENCE_LENGTH,
        max_filename_len=MAX_FILENAME_LENGTH,
        filename_vocab_size=filename_vocab_size,
        num_classes=len(CATEGORIES),
        text_weight=text_weight_actual,
        filename_weight=filename_weight_actual
    )
    model.summary()
    log_event("MODEL", f"params={model.count_params()}")
    
    # 5. 计算类别权重（可选）
    class_weights = None
    if USE_CLASS_WEIGHTS:
        print("\n计算类别权重...")
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        class_weights = dict(enumerate(class_weights))
        for i, cat in enumerate(CATEGORIES):
            print(f"  {cat}: {class_weights[i]:.4f}")
    
    # 6. 训练
    print("\n步骤5: 开始训练...")
    log_event("TRAIN", f"start max_epochs={EPOCHS} batch_size={BATCH_SIZE}")
    log_callback = TrainingLogCallback(EPOCHS)
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=6,
        restore_best_weights=True,
        min_delta=0.0001
    )
    checkpoint = ModelCheckpoint(
        out_path('best_model_optimized.keras'), 
        monitor='val_accuracy', 
        save_best_only=True, 
        mode='max'
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5, 
        patience=3, 
        min_lr=1e-6,
        cooldown=1
    )
    
    history = model.fit(
        [X_train_text_pad, X_train_filename_pad], y_train_cat,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=([X_val_text_pad, X_val_filename_pad], y_val_cat),
        callbacks=[early_stop, checkpoint, reduce_lr, log_callback],
        class_weight=class_weights,
        verbose=1
    )
    
    hist = history.history or {}
    val_acc_hist = hist.get('val_accuracy') or [0.0]
    val_loss_hist = hist.get('val_loss') or [0.0]
    log_event("TRAIN", f"done epochs={len(hist.get('loss', []))} "
                       f"best_val_accuracy={max(val_acc_hist):.4f} best_val_loss={min(val_loss_hist):.4f}")
    
    # 7. 评估
    print("\n步骤6: 模型评估...")
    loss, acc = model.evaluate([X_test_text_pad, X_test_filename_pad], y_test_cat, verbose=0)
    print(f"测试集准确率: {acc:.4f}")
    log_event("EVAL", f"test_loss={loss:.4f} test_accuracy={acc:.4f}")
    
    y_pred_proba = model.predict([X_test_text_pad, X_test_filename_pad])
    y_pred = np.argmax(y_pred_proba, axis=1)
    print("\n详细分类报告:")
    print(classification_report(y_test, y_pred, target_names=CATEGORIES))
    print("混淆矩阵:")
    print(confusion_matrix(y_test, y_pred))
    
    eval_report = classification_report(
        y_test, y_pred, target_names=CATEGORIES, output_dict=True, zero_division=0
    )
    for cat in CATEGORIES:
        r = eval_report.get(cat, {})
        log_event("EVAL", f"{cat} precision={r.get('precision', 0):.4f} "
                          f"recall={r.get('recall', 0):.4f} f1={r.get('f1-score', 0):.4f} "
                          f"support={int(r.get('support', 0))}")
    
    # 8. 保存模型和Tokenizer
    print("\n步骤7: 保存模型...")
    keras_model_file = out_path('textcnn_optimized_classifier.keras')
    model.save(keras_model_file)
    print(f"✅ 已保存: {keras_model_file}")
    
    text_tokenizer_file = out_path('text_tokenizer.pkl')
    filename_tokenizer_file = out_path('filename_tokenizer.pkl')
    with open(text_tokenizer_file, 'wb') as f:
        pickle.dump(text_tokenizer, f)
    with open(filename_tokenizer_file, 'wb') as f:
        pickle.dump(filename_tokenizer, f)
    
    config = {
        'max_sequence_length': MAX_SEQUENCE_LENGTH,
        'max_filename_length': MAX_FILENAME_LENGTH,
        'categories': CATEGORIES,
        'text_vocab_size': text_vocab_size,
        'filename_vocab_size': filename_vocab_size,
        'embedding_dim': EMBEDDING_DIM,
        'filename_embedding_dim': FILENAME_EMBEDDING_DIM,
        'text_weight': text_weight_actual,
        'filename_weight': filename_weight_actual,
        'text_weight_raw': TEXT_WEIGHT,
        'filename_weight_raw': FILENAME_WEIGHT,
        'cache_version': CACHE_VERSION,
        'skip_categories': SKIP_CATEGORIES,
        'use_class_weights': USE_CLASS_WEIGHTS,
        'remove_person_names': REMOVE_PERSON_NAMES,
        'max_nb_words': MAX_NB_WORDS,
        'max_filename_words': MAX_FILENAME_WORDS,
        'supported_extensions': SUPPORTED_EXTENSIONS
    }
    
    save_tokenizers_without_keras(text_tokenizer, filename_tokenizer, CATEGORIES, config)
    save_json_vocabularies(text_tokenizer, filename_tokenizer)

    # 按格式分目录存放：把词表/Tokenizer 同步到 ONNX 与 Core ML 目录
    copy_inference_resources(ONNX_MODEL_DIR)
    copy_inference_resources(COREML_MODEL_DIR)
    
    # 9. 导出ONNX模型（同一次训练流程直接产出Keras与ONNX两种模型，无需手动转换）
    onnx_model_file = None
    if EXPORT_ONNX:
        onnx_model_file = export_onnx_model(
            model,
            max_seq_len=MAX_SEQUENCE_LENGTH,
            max_filename_len=MAX_FILENAME_LENGTH,
            verify_samples=(X_test_text_pad[:ONNX_VERIFY_SAMPLES],
                            X_test_filename_pad[:ONNX_VERIFY_SAMPLES])
        )
    
    # 10. 导出Core ML模型（.mlpackage，Apple 端侧）
    coreml_model_file = None
    if EXPORT_COREML:
        coreml_model_file = export_coreml_model(
            model,
            max_seq_len=MAX_SEQUENCE_LENGTH,
            max_filename_len=MAX_FILENAME_LENGTH,
            verify_samples=(X_test_text_pad[:COREML_VERIFY_SAMPLES],
                            X_test_filename_pad[:COREML_VERIFY_SAMPLES])
        )
    
    print("\n" + "="*50)
    print(f"训练完成！产物输出目录: {os.path.abspath(OUTPUT_DIR)}")
    print("-"*50)
    print("📁 Root (models/):")
    print("  - training_history.png (训练曲线)")
    print("  - train.log (训练日志)")
    print(f"📁 Keras ({os.path.relpath(KERAS_MODEL_DIR, OUTPUT_DIR)}/):")
    print("  - textcnn_optimized_classifier.keras (完整Keras模型)")
    print("  - best_model_optimized.keras (验证集最佳模型)")
    print("  - text_tokenizer.pkl / filename_tokenizer.pkl (完整版Tokenizer)")
    print("  - 配置: categories.pkl, config_optimized.pkl")
    print("  - predict.py (独立推理脚本，直接使用同目录模型)")
    print(f"\n📁 ONNX ({os.path.relpath(ONNX_MODEL_DIR, OUTPUT_DIR)}/):")
    if onnx_model_file:
        print(f"  - {os.path.basename(onnx_model_file)} (ONNX模型)")
    else:
        print("  - textcnn_classifier.onnx (ONNX模型: 本次未导出)")
    print("  - 配置: text_tokenizer_none.pkl, filename_tokenizer_none.pkl,")
    print("          categories.pkl, config_optimized.pkl")
    print("  - predict.py (独立推理脚本，直接使用同目录模型)")
    print(f"\n📁 Core ML ({os.path.relpath(COREML_MODEL_DIR, OUTPUT_DIR)}/):")
    if coreml_model_file:
        print(f"  - {os.path.basename(coreml_model_file)} (Core ML模型，Apple 端侧使用)")
    else:
        print("  - textcnn_classifier.mlpackage (Core ML模型: 本次未导出)")
    print("  - 配置: text_tokenizer_none.pkl, filename_tokenizer_none.pkl,")
    print("          categories.pkl, config_optimized.pkl")
    print("  - predict.py (独立推理脚本，直接使用同目录模型)")
    print(f"\n📁 Vocab ({os.path.relpath(VOCAB_DIR, OUTPUT_DIR)}/):")
    print("  - text_vocabulary.json / text_vocabulary_simple.json")
    print("  - filename_vocabulary.json / filename_vocabulary_simple.json")
    print("  - word_frequency_report.json / category_mapping.json")
    print(f"\n缓存目录: {CACHE_DIR}/")
    print(f"  - file_cache_{CACHE_VERSION}.json")
    print(f"  - cache_metadata_{CACHE_VERSION}.json")
    if REMOVE_PERSON_NAMES:
        print(f"  - name_removal_stats_{CACHE_VERSION}.json")
    print("="*50)
    print("下一步（独立推理脚本已复制到各模型目录）:")
    print("  python models/keras/predict.py <文件>    # Keras预测")
    print("  python models/onnx/predict.py <文件>     # ONNX预测")
    print("  python models/coreml/predict.py <文件>   # Core ML预测")
    print("  python run/file_mover.py --preview       # 分类预览")
    print("="*50)
    
    # 可选：保存训练历史
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        axes[0].plot(history.history['loss'], label='train')
        axes[0].plot(history.history['val_loss'], label='val')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        
        axes[1].plot(history.history['accuracy'], label='train')
        axes[1].plot(history.history['val_accuracy'], label='val')
        axes[1].set_title('Model Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        
        plt.tight_layout()
        history_png = out_path('training_history.png', OUTPUT_DIR)
        plt.savefig(history_png)
        print(f"训练曲线已保存: {history_png}")
        plt.close()
    except:
        pass
    
    log_event("DONE", f"elapsed={time.time() - run_start:.1f}s "
                      f"output_dir={os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    main()
