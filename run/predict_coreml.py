#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PPTX / DOCX 学科分类器 —— Core ML 推理

支持 7 类别：语文、数学、英语、物理、化学、生物、班会
支持格式：.pptx / .docx
"""
from __future__ import annotations

import os
import sys
import re
import csv
import pickle
import zipfile
import argparse
import logging
import warnings
import traceback
import faulthandler
import multiprocessing as mp
from pathlib import Path
from datetime import datetime
from io import BytesIO

warnings.filterwarnings('ignore')
logging.getLogger().setLevel(logging.ERROR)
faulthandler.enable()          # 原生崩溃时至少打出各线程 Python 栈

import numpy as np
import jieba
from pptx import Presentation

try:
    from docx import Document
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False

jieba.setLogLevel(logging.ERROR)

# 注意：coremltools 不在这里导入！见 CoreMLPredictor.__init__

# ---------- 路径配置 ----------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
COREML_MODEL_DIR = PROJECT_ROOT / "models" / "coreml"

COREML_MODEL_PATH = COREML_MODEL_DIR / "textcnn_classifier.mlpackage"
TEXT_TOKENIZER_PATH = COREML_MODEL_DIR / "text_tokenizer_none.pkl"
FILENAME_TOKENIZER_PATH = COREML_MODEL_DIR / "filename_tokenizer_none.pkl"
CATEGORIES_PATH = COREML_MODEL_DIR / "categories.pkl"
CONFIG_PATH = COREML_MODEL_DIR / "config_optimized.pkl"

MODEL_VOCAB_SIZE = 20000          # 有效索引 0(padding) / 1..19999
MAX_EXTRACT_CHARS = 200_000       # 提取文本上限，远超模型 1000 token 所需
SUPPORTED_EXT = {'.pptx', '.docx'}

STOPWORDS = set([
    '的', '了', '是', '我', '你', '他', '她', '它', '我们', '你们', '他们',
    '这', '那', '有', '在', '不', '和', '与', '就', '都', '而', '及', '或',
    '一个', '这个', '那个', '那些', '这些', '这里', '那里', '然后', '因为',
    '所以', '但是', '如果', '虽然', '然而', '并且', '或者'
])

MEANINGFUL_SINGLE_CHARS = {'圆', '力', '氧', '氢', '碳', '钠', '酸', '碱', '盐',
                           '电', '光', '声', '热', '诗', '词', '歌', '曲', '数',
                           '方', '程', '函', '角', '形', '体', '积'}

_ALLOWED = '\u4e00-\u9fa5a-zA-Z0-9，。！？；：\u201c\u201d\u2018\u2019（）【】《》、 '
_URL_RE = re.compile(r'http\S+|www\S+|https\S+')
_CLEAN_RE = re.compile(f'[^{_ALLOWED}]')
_WS_RE = re.compile(r'\s+')
_FILENAME_RE = re.compile(r'[^\u4e00-\u9fa5a-zA-Z0-9]')


# ============================================================
# Tokenizer：保留训练索引，绝不重映射
# ============================================================
class SimpleTokenizer:
    """轻量分词器。索引与训练时完全一致，仅把越界词映射到 OOV。"""

    def __init__(self, word_index, max_vocab_size=MODEL_VOCAB_SIZE, oov_index=None):
        self.max_vocab_size = max_vocab_size
        self.original_word_index = word_index
        self.original_size = len(word_index)

        self.word_index = {}
        self.dropped_words = 0
        for word, idx in word_index.items():
            if isinstance(idx, (int, np.integer)) and 1 <= int(idx) < max_vocab_size:
                self.word_index[word] = int(idx)     # ← 保留原索引
            else:
                self.dropped_words += 1

        if oov_index is not None and 1 <= int(oov_index) < max_vocab_size:
            self.oov_token = int(oov_index)
            self.oov_known = True
        else:
            self.oov_token = 1
            self.oov_known = False

        self.compressed_size = len(self.word_index)
        self.index_word = {v: k for k, v in self.word_index.items()}

    def texts_to_sequences(self, texts):
        sequences = []
        get = self.word_index.get
        oov = self.oov_token
        for text in texts:
            if not isinstance(text, str):
                sequences.append([])
                continue
            sequences.append([get(w, oov) for w in text.split()])
        return sequences

    def get_vocab_info(self):
        return {
            'original_size': self.original_size,
            'compressed_size': self.compressed_size,
            'dropped': self.dropped_words,
            'max_supported': self.max_vocab_size - 1,
            'oov_token': self.oov_token,
            'oov_known': self.oov_known,
        }


def load_tokenizer(filepath, max_vocab_size=MODEL_VOCAB_SIZE):
    with open(filepath, 'rb') as f:
        data = pickle.load(f)

    if isinstance(data, dict) and 'word_index' in data:
        word_index, oov_word = data['word_index'], data.get('oov_token')
    elif hasattr(data, 'word_index'):
        word_index, oov_word = data.word_index, getattr(data, 'oov_token', None)
    else:
        raise ValueError(f"不支持的 tokenizer 格式: {type(data)}")

    oov_index = word_index.get(oov_word) if isinstance(oov_word, str) else None
    tok = SimpleTokenizer(word_index, max_vocab_size, oov_index)

    print(f"  📊 词表: {tok.original_size} 词，可用 {tok.compressed_size}，"
          f"越界丢弃 {tok.dropped_words}")
    if tok.dropped_words:
        print(f"  ⚠ {tok.dropped_words} 个词索引 ≥ {max_vocab_size}，将按 OOV 处理")
    if not tok.oov_known:
        print(f"  ⚠ 未识别到训练时的 OOV 词，回退使用索引 {tok.oov_token}；"
              f"若训练时该索引是普通词，未知词会被误判")
    return tok


# ============================================================
# 文本提取
# ============================================================
class _TextAcc:
    """线性拼接，避免 total_text += 的 O(n²)。"""
    __slots__ = ('parts', 'size', 'limit')

    def __init__(self, limit=MAX_EXTRACT_CHARS):
        self.parts, self.size, self.limit = [], 0, limit

    def add(self, text):
        if self.size >= self.limit:
            return False
        if text:
            t = text.strip()
            if t:
                self.parts.append(t)
                self.size += len(t) + 1
        return True

    def text(self):
        return " ".join(self.parts)


def _is_zip(path):
    try:
        with open(path, 'rb') as f:
            return f.read(2) == b'PK'
    except OSError:
        return False


def _docx_into(acc, doc):
    for p in doc.paragraphs:
        if not acc.add(p.text):
            return
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if not acc.add(cell.text):
                    return


def extract_text_from_docx(docx_path):
    if not DOCX_SUPPORT:
        return ""
    acc = _TextAcc()
    try:
        doc = Document(docx_path)
        _docx_into(acc, doc)
        for section in getattr(doc, 'sections', []):
            for container in (section.header, section.footer):
                if container is None:
                    continue
                for p in container.paragraphs:
                    acc.add(p.text)
    except Exception:
        return acc.text()
    return acc.text()


def extract_embedded_docx_from_pptx(pptx_path):
    acc = _TextAcc()
    try:
        with zipfile.ZipFile(pptx_path, 'r') as zf:
            for info in zf.filelist:
                name = info.filename
                if not name.startswith('ppt/embeddings/') or not name.lower().endswith('.docx'):
                    continue
                try:
                    blob = zf.read(name)
                    if DOCX_SUPPORT:
                        _docx_into(acc, Document(BytesIO(blob)))
                    else:
                        with zipfile.ZipFile(BytesIO(blob)) as dz:
                            if 'word/document.xml' in dz.namelist():
                                xml = dz.read('word/document.xml').decode('utf-8', 'ignore')
                                for m in re.findall(r'>([^<]+)<', xml):
                                    if len(m.strip()) > 1:
                                        acc.add(m)
                except Exception:
                    continue
    except Exception:
        pass
    return acc.text()


def extract_text_from_pptx(pptx_path, extract_embedded=True):
    if not _is_zip(pptx_path):          # 老 .ppt 二进制格式，python-pptx 无法解析
        return ""
    acc = _TextAcc()
    if extract_embedded:
        acc.add(extract_embedded_docx_from_pptx(pptx_path))
    try:
        prs = Presentation(pptx_path)
        for slide in prs.slides:
            try:
                title = slide.shapes.title
                if title is not None and title.text:
                    acc.add(title.text)
            except Exception:
                pass

            for shape in slide.shapes:
                try:
                    if getattr(shape, 'has_text_frame', False):
                        acc.add(shape.text_frame.text)
                    elif hasattr(shape, 'text'):
                        acc.add(shape.text)
                    if getattr(shape, 'has_table', False):
                        for row in shape.table.rows:
                            for cell in row.cells:
                                acc.add(cell.text)
                except Exception:
                    continue

            try:
                if slide.has_notes_slide:
                    tf = slide.notes_slide.notes_text_frame
                    if tf is not None:
                        acc.add(tf.text)
            except Exception:
                pass
    except Exception:
        return acc.text()
    return acc.text()


def extract_text_from_file(filepath):
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()
    if suffix in ('.pptx', '.ppt'):
        return extract_text_from_pptx(str(filepath))
    if suffix == '.docx':
        return extract_text_from_docx(str(filepath))
    return ""


# ============================================================
# 预处理
# ============================================================
def clean_text(text):
    if not text:
        return ""
    text = _URL_RE.sub('', text)
    text = _CLEAN_RE.sub('', text)
    return _WS_RE.sub(' ', text).strip()


def _filter_words(text, keep_single=False):
    out = []
    for w in jieba.cut(text, HMM=False):
        if not w or not w.strip() or w in STOPWORDS:
            continue
        if keep_single and len(w) == 1 and w not in MEANINGFUL_SINGLE_CHARS:
            continue
        out.append(w)
    return out


def cut_words(text):
    if not text:
        return ""
    filtered = _filter_words(text)
    if not filtered:
        filtered = [w for w in jieba.cut(text, HMM=False) if w and w.strip()]
    return " ".join(filtered) if filtered else "空文本"


def extract_filename_features(filepath):
    filename = Path(filepath).stem
    cleaned = _WS_RE.sub(' ', _FILENAME_RE.sub(' ', filename)).strip()
    filtered = _filter_words(cleaned, keep_single=True)
    if not filtered:
        filtered = [w for w in jieba.cut(cleaned, HMM=False) if w and w.strip()]
    return " ".join(filtered) if filtered else cleaned


def pad_sequences(sequences, maxlen, padding='post', truncating='post'):
    out = np.zeros((len(sequences), maxlen), dtype=np.int32)
    for i, seq in enumerate(sequences):
        s = list(seq)
        s = s[:maxlen] if truncating == 'post' else s[-maxlen:]
        if not s:
            continue
        if padding == 'post':
            out[i, :len(s)] = s
        else:
            out[i, maxlen - len(s):] = s
    return out


# ============================================================
# Core ML 推理封装（崩溃修复核心）
# ============================================================
class CoreMLPredictor:
    """
    输入缓冲常驻复用（生命周期覆盖整个进程），输出立即拷贝。
    这样即使 CoreML 内部延迟持有 MLFeatureValue，也不会指向已释放的 Python 内存。
    """

    def __init__(self, model_path, compute_units='cpu_only'):
        import coremltools as ct                      # ← 延迟导入
        try:
            from coremltools.proto import FeatureTypes_pb2 as ft
            ma = ft.MultiArrayDataType
            dtype_map = {ma.INT32: np.int32, ma.FLOAT32: np.float32,
                         ma.DOUBLE: np.float64}
        except Exception:
            dtype_map = {}

        cu_map = {
            'cpu_only': ct.ComputeUnit.CPU_ONLY,
            'cpu_and_gpu': ct.ComputeUnit.CPU_AND_GPU,
            'cpu_and_ne': ct.ComputeUnit.CPU_AND_NE,
            'all': ct.ComputeUnit.ALL,
        }
        if compute_units not in cu_map:
            raise ValueError(f"未知 compute_units: {compute_units}")
        self.compute_units = compute_units

        self._model = ct.models.MLModel(str(model_path),
                                        compute_units=cu_map[compute_units])
        spec = self._model.get_spec()

        self.input_specs = {}
        for inp in spec.description.input:
            t = inp.type.multiArrayType
            shape = tuple(int(d) if d > 0 else 1 for d in t.shape)
            self.input_specs[inp.name] = (shape, dtype_map.get(t.dataType, np.int32))

        out_names = [o.name for o in spec.description.output]
        if not out_names:
            raise RuntimeError("模型没有输出")
        self.output_name = next((n for n in out_names if 'prob' in n.lower()), out_names[0])
        self.output_names = out_names
        self.input_names = list(self.input_specs)

        # 常驻缓冲：进程存活期间绝不释放
        self._buffers = {n: np.zeros(s, dtype=d) for n, (s, d) in self.input_specs.items()}
        self._keepalive = None

    def predict(self, arrays):
        feed = {}
        for name, arr in arrays.items():
            buf = self._buffers[name]
            if arr.shape != buf.shape:
                raise ValueError(f"输入 {name} 形状 {arr.shape} != 模型要求 {buf.shape}")
            np.copyto(buf, arr, casting='unsafe')
            feed[name] = buf
        self._keepalive = feed                        # 保引用，不 del
        out = self._model.predict(feed)
        return np.array(out[self.output_name], copy=True)   # 与 CoreML 内存解耦


class Classifier:
    def __init__(self, compute_units='cpu_only', quiet=False):
        required = [(COREML_MODEL_PATH, "Core ML 模型"),
                    (TEXT_TOKENIZER_PATH, "文本分词器"),
                    (FILENAME_TOKENIZER_PATH, "文件名词典"),
                    (CATEGORIES_PATH, "类别映射"),
                    (CONFIG_PATH, "配置")]
        missing = [f"{d}缺失: {p}" for p, d in required if not Path(p).exists()]
        if missing:
            raise FileNotFoundError("; ".join(missing))

        if not quiet:
            print("\n📚 加载模型组件...\n" + "-" * 40)
            print("加载文本分词器...", flush=True)
        self.text_tokenizer = load_tokenizer(TEXT_TOKENIZER_PATH)
        if not quiet:
            print("加载文件名词典...", flush=True)
        self.filename_tokenizer = load_tokenizer(FILENAME_TOKENIZER_PATH)

        with open(CATEGORIES_PATH, 'rb') as f:
            self.categories = pickle.load(f)
        with open(CONFIG_PATH, 'rb') as f:
            self.config = pickle.load(f)

        self.maxlen = int(self.config.get('max_sequence_length', 1000))
        self.maxfn = int(self.config.get('max_filename_length', 32))

        if not quiet:
            print("加载 Core ML 模型...", flush=True)
        self.predictor = CoreMLPredictor(COREML_MODEL_PATH, compute_units)

        names = self.predictor.input_names
        self.text_input = next((n for n in names if 'text' in n.lower()), names[0])
        self.filename_input = next((n for n in names if 'filename' in n.lower()),
                                   names[1] if len(names) > 1 else names[0])
        if self.text_input == self.filename_input and len(names) > 1:
            self.filename_input = [n for n in names if n != self.text_input][0]

        if not quiet:
            print(f"✅ 模型加载成功  |  推理设备: {compute_units}")
            for n, (s, d) in self.predictor.input_specs.items():
                print(f"   输入 {n}: {list(s)} {np.dtype(d).name}")
            print(f"   输出 {self.predictor.output_name}")
            print("-" * 40)

    def info(self):
        return {
            'categories': list(self.categories),
            'compute_units': self.predictor.compute_units,
            'text_vocab': self.text_tokenizer.get_vocab_info(),
            'filename_vocab': self.filename_tokenizer.get_vocab_info(),
            'maxlen': self.maxlen,
            'maxfn': self.maxfn,
        }

    def predict_file(self, filepath, verbose=False):
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"文件不存在: {filepath}")
        suffix = filepath.suffix.lower()
        if suffix not in SUPPORTED_EXT:
            raise ValueError(f"不支持的文件格式: {suffix}")

        filename_feature = extract_filename_features(filepath)
        raw_text = extract_text_from_file(filepath)

        embedded_used = False
        if suffix in ('.pptx', '.ppt') and not raw_text.strip():
            embedded = extract_embedded_docx_from_pptx(str(filepath))
            if embedded:
                raw_text, embedded_used = embedded, True

        legacy_ppt = (suffix == '.ppt' and not _is_zip(filepath))

        if raw_text:
            text_feature = cut_words(clean_text(raw_text))
            text_available = True
        else:
            text_feature, text_available = "空文本", False

        text_seq = self.text_tokenizer.texts_to_sequences([text_feature])
        filename_seq = self.filename_tokenizer.texts_to_sequences([filename_feature])
        text_pad = pad_sequences(text_seq, self.maxlen)
        filename_pad = pad_sequences(filename_seq, self.maxfn)

        probs = self.predictor.predict({
            self.text_input: text_pad,
            self.filename_input: filename_pad,
        })[0]

        # 注意：这里绝不 del 输入数组、绝不 gc.collect()
        n = min(len(probs), len(self.categories))
        pred_idx = int(np.argmax(probs[:n]))
        meta = {
            'text_length': len(text_feature.split()),
            'text_available': text_available,
            'embedded_used': embedded_used,
            'legacy_ppt': legacy_ppt,
            'file_type': suffix,
            'probs': [float(p) for p in probs[:n]],
            'max_index': int(max(text_pad.max(), filename_pad.max())),
        }
        return self.categories[pred_idx], float(probs[pred_idx]), meta


# ============================================================
# 子进程隔离（原生崩溃不影响主进程）
# ============================================================
class WorkerCrashed(RuntimeError):
    pass


def _worker_main(conn, compute_units):
    try:
        clf = Classifier(compute_units, quiet=True)
        conn.send({'ok': True, 'info': clf.info()})
    except Exception:
        conn.send({'ok': False, 'error': traceback.format_exc()})
        conn.close()
        os._exit(1)

    while True:
        try:
            req = conn.recv()
        except (EOFError, OSError):
            break
        if req.get('cmd') == 'shutdown':
            break
        if req.get('cmd') == 'predict':
            try:
                c, p, m = clf.predict_file(req['path'])
                conn.send({'ok': True, 'class': c, 'confidence': p, 'meta': m})
            except Exception as e:
                conn.send({'ok': False, 'error': f"{type(e).__name__}: {e}"})
    try:
        conn.close()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)          # 跳过解释器 teardown，规避同类异步析构崩溃


class IsolatedClassifier:
    def __init__(self, compute_units='cpu_only', timeout=180, startup_timeout=180):
        self.ctx = mp.get_context('spawn')
        self.compute_units = compute_units
        self.timeout = timeout
        self.startup_timeout = startup_timeout
        self.proc = None
        self.conn = None
        self.restarts = 0
        self._start()

    def _start(self):
        self.conn, child = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=_worker_main,
                                     args=(child, self.compute_units), daemon=True)
        self.proc.start()
        child.close()
        if not self.conn.poll(self.startup_timeout):
            self._kill()
            raise WorkerCrashed("推理子进程初始化超时")
        msg = self.conn.recv()
        if not msg.get('ok'):
            self._kill()
            raise WorkerCrashed("推理子进程初始化失败:\n" + msg.get('error', ''))
        self.info_data = msg['info']

    def _kill(self):
        try:
            if self.proc is not None and self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(5)
                if self.proc.is_alive():
                    self.proc.kill()
        except Exception:
            pass
        try:
            if self.conn is not None:
                self.conn.close()
        except Exception:
            pass
        self.proc, self.conn = None, None

    def _restart(self):
        self._kill()
        self.restarts += 1
        print(f"\n  ⚠ 推理子进程异常退出（疑似 CoreML 原生崩溃），正在重启 "
              f"(第 {self.restarts} 次)...", flush=True)
        self._start()

    def info(self):
        return self.info_data

    def predict_file(self, filepath, verbose=False):
        for attempt in (0, 1):
            if self.proc is None or not self.proc.is_alive():
                self._restart()
            try:
                self.conn.send({'cmd': 'predict', 'path': str(filepath)})
                if not self.conn.poll(self.timeout):
                    raise WorkerCrashed("推理超时")
                msg = self.conn.recv()
            except (EOFError, OSError, WorkerCrashed) as e:
                if attempt == 0:
                    self._restart()
                    continue
                raise WorkerCrashed(f"推理子进程不可用: {e}")
            if msg.get('ok'):
                return msg['class'], msg['confidence'], msg['meta']
            raise RuntimeError(msg.get('error', '未知错误'))
        raise WorkerCrashed("重试后仍失败")

    def close(self):
        try:
            if self.proc is not None and self.proc.is_alive():
                self.conn.send({'cmd': 'shutdown'})
                self.proc.join(5)
        except Exception:
            pass
        self._kill()


# ============================================================
# 结果展示
# ============================================================
def print_result(filepath, predicted_class, confidence, meta):
    filepath = Path(filepath)
    print("\n" + "=" * 50)
    print(f"文件: {filepath.name}")
    print(f"类型: {meta['file_type'].upper()}")
    print("=" * 50)
    print(f"📝 文本长度: {meta['text_length']} 词")
    print(f"📝 文本可用: {'是' if meta['text_available'] else '否'}")
    if meta.get('legacy_ppt'):
        print("⚠ 旧版 .ppt 二进制格式无法解析正文，仅用文件名分类")
    if meta.get('embedded_used'):
        print("📎 来源: 从 PPTX 嵌入的 DOCX 中提取")
    if meta.get('max_index', 0) >= MODEL_VOCAB_SIZE:
        print(f"⚠ 索引越界: {meta['max_index']} >= {MODEL_VOCAB_SIZE}")
    print(f"\n🎯 预测结果: {predicted_class}")
    print(f"📊 置信度: {confidence:.2%}")


def print_probs(categories, probs):
    pairs = sorted(zip(categories, probs), key=lambda x: x[1], reverse=True)
    print("\n📈 详细分类概率:")
    for cat, prob in pairs:
        bar = "█" * int(prob * 30) or "·"
        print(f"   {cat:4s}: {prob:6.2%} {bar}")


# ============================================================
# 运行模式
# ============================================================
def interactive_mode(engine):
    info = engine.info()
    print("\n" + "=" * 50)
    print("文件分类器 - 交互式预测模式")
    print("支持格式: PPTX, DOCX（.ppt 仅文件名）")
    print(f"DOCX 支持: {'✅ 已启用' if DOCX_SUPPORT else '⚠️ 未安装 python-docx'}")
    print(f"推理设备: {info['compute_units']}")
    tv, fv = info['text_vocab'], info['filename_vocab']
    print(f"文本词表: {tv['compressed_size']}/{tv['original_size']}  文件名词表: "
          f"{fv['compressed_size']}/{fv['original_size']}")
    print(f"OOV 索引: {tv['oov_token']} ({'已确认' if tv['oov_known'] else '回退值'})")
    print("=" * 50)
    print("输入文件路径进行预测，输入 quit / exit 退出")
    print("-" * 50)

    while True:
        try:
            raw = input("\n请输入文件路径: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再见！")
            break
        filepath = raw.strip('"').strip("'")
        if filepath.lower() in ('quit', 'exit', 'q', 'bye'):
            print("再见！")
            break
        if not filepath:
            continue
        p = Path(filepath)
        if not p.exists():
            print(f"错误: 文件不存在 '{filepath}'")
            continue
        if p.suffix.lower() not in SUPPORTED_EXT:
            print(f"错误: 不支持的格式 '{p.suffix}'")
            continue
        try:
            cls, conf, meta = engine.predict_file(p)
            print_result(p, cls, conf, meta)
            print_probs(info['categories'], meta['probs'])
        except Exception as e:
            print(f"预测失败: {e}")


def collect_files(directory, recursive=False):
    it = directory.rglob('*') if recursive else directory.glob('*')
    seen, files = set(), []
    for p in it:
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXT:
            continue
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            files.append(p)
    return sorted(files)


def predict_batch(engine, directory_path, recursive=False):
    directory = Path(directory_path)
    if not directory.exists():
        raise FileNotFoundError(f"目录不存在: {directory}")
    files = collect_files(directory, recursive)
    if not files:
        print(f"未找到支持的文件: {directory}")
        return

    print(f"\n找到 {len(files)} 个文件，开始批量预测...")
    print("=" * 60)
    output_csv = directory / f"prediction_results_{datetime.now():%Y%m%d_%H%M%S}.csv"
    fields = ['file', 'file_type', 'predicted_class', 'confidence',
              'text_available', 'embedded_used', 'error']
    success, class_counts, type_counts = 0, {}, {}

    with open(output_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, fp in enumerate(files, 1):
            print(f"\n[{i}/{len(files)}] {fp.name[:50]}", end=' ', flush=True)
            row = dict.fromkeys(fields, '')
            row.update(file=str(fp), file_type=fp.suffix.lower())
            try:
                cls, conf, meta = engine.predict_file(fp)
                row.update(predicted_class=cls, confidence=f"{conf:.4f}",
                           text_available=str(meta['text_available']),
                           embedded_used=str(meta['embedded_used']))
                success += 1
                class_counts[cls] = class_counts.get(cls, 0) + 1
                type_counts[fp.suffix.lower()] = type_counts.get(fp.suffix.lower(), 0) + 1
                tag = " [embedded]" if meta['embedded_used'] else ""
                print(f"✓ → {cls} ({conf:.1%}){tag}")
            except Exception as e:
                row.update(predicted_class='ERROR', confidence='0',
                           text_available='False', embedded_used='False',
                           error=str(e)[:200])
                print(f"✗ → {str(e)[:60]}")
            writer.writerow(row)
            f.flush()

    print("\n" + "=" * 60)
    print(f"总计 {len(files)}  成功 {success}  失败 {len(files) - success}")
    if type_counts:
        print("\n文件类型分布:")
        for k, v in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"  {k}: {v}")
    if class_counts:
        print("\n类别分布:")
        for k, v in sorted(class_counts.items(), key=lambda x: -x[1]):
            print(f"  {k}: {v} ({v / max(success, 1) * 100:.1f}%)")
    if isinstance(engine, IsolatedClassifier) and engine.restarts:
        print(f"\n⚠ 推理子进程共重启 {engine.restarts} 次")
    print(f"\n📄 结果已导出: {output_csv}")


# ---------- 向后兼容的模块级 API ----------
_ENGINE = None


def get_engine(compute_units='cpu_only'):
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Classifier(compute_units)
    return _ENGINE


def predict_file(filepath, verbose=True):
    cls, conf, meta = get_engine().predict_file(filepath)
    if verbose:
        print_result(filepath, cls, conf, meta)
        print_probs(get_engine().categories, meta['probs'])
    return cls, conf, {k: meta[k] for k in
                       ('text_length', 'text_available', 'embedded_used', 'file_type')}


def predict_pptx(filepath, verbose=True):
    return predict_file(filepath, verbose)


# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='文件分类器（PPTX / DOCX，Core ML）')
    parser.add_argument('input', nargs='?', help='文件或目录路径')
    parser.add_argument('--batch', '-b', action='store_true', help='批量模式')
    parser.add_argument('--recursive', '-r', action='store_true', help='递归子目录')
    parser.add_argument('--interactive', '-i', action='store_true', help='交互模式')
    parser.add_argument('--compute-units', default='cpu_only',
                        choices=['cpu_only', 'cpu_and_gpu', 'cpu_and_ne', 'all'],
                        help='推理设备，默认 cpu_only（all 会启用 ANE，可能触发系统级崩溃）')
    parser.add_argument('--isolate', dest='isolate', action='store_true', default=None,
                        help='子进程隔离推理（批量/交互默认开启）')
    parser.add_argument('--no-isolate', dest='isolate', action='store_false',
                        help='关闭子进程隔离')
    parser.add_argument('--timeout', type=int, default=180, help='单文件推理超时秒数')
    args = parser.parse_args()

    is_batch = args.batch or (args.input and Path(args.input).is_dir())
    isolate = args.isolate if args.isolate is not None else (is_batch or args.interactive)

    print("正在初始化 Core ML 推理引擎...")
    print(f"推理设备: {args.compute_units}   子进程隔离: {'开' if isolate else '关'}")
    print(f"DOCX 支持: {'✅ 已启用' if DOCX_SUPPORT else '❌ 未安装 python-docx'}")
    print("-" * 40)

    engine = None
    exit_code = 0
    try:
        if isolate:
            engine = IsolatedClassifier(args.compute_units, timeout=args.timeout)
            print("✅ 推理子进程就绪")
        else:
            engine = get_engine(args.compute_units)

        if args.interactive:
            interactive_mode(engine)
        elif is_batch:
            predict_batch(engine, args.input or ".", args.recursive)
        elif args.input:
            cls, conf, meta = engine.predict_file(args.input)
            print_result(args.input, cls, conf, meta)
            print_probs(engine.info()['categories'], meta['probs'])
        else:
            parser.print_help()
    except KeyboardInterrupt:
        print("\n用户中断")
        exit_code = 130
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        traceback.print_exc()
        exit_code = 1
    finally:
        if isinstance(engine, IsolatedClassifier):
            engine.close()
    return exit_code


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    if _ENGINE is not None:
        # 本进程加载过 CoreML：硬退出，跳过 teardown 阶段的同类异步析构竞态
        os._exit(code)
    sys.exit(code)