#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件文字提取器（提取逻辑与 train.py 保持一致）

支持格式：.pptx / .ppt / .docx

两种模式：
  raw    单纯提取：保留文档中的原始文本，不做任何清洗
  clean  提取 + 洗脱：去除人名 + 清理噪声（可选 jieba 分词）

输出：默认写出到源文件同目录下的 “文件名.txt”
"""

import argparse
import re
import sys
import zipfile
from io import BytesIO
from pathlib import Path

from pptx import Presentation

try:
    import jieba
    import jieba.posseg as pseg
    JIEBA_SUPPORT = True
except ImportError:
    JIEBA_SUPPORT = False

try:
    from docx import Document
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False
    print("警告: python-docx未安装，DOCX支持将受限。请运行: pip install python-docx")


# ---------- 配置（与 train.py 保持一致） ----------
SUPPORTED_EXTENSIONS = ['.pptx', '.ppt', '.docx']
REMOVE_PERSON_NAMES = True
KEEP_SINGLE_CHAR_NAMES = False

STOPWORDS = set([
    '的', '了', '是', '我', '你', '他', '她', '它', '我们', '你们', '他们',
    '这', '那', '有', '在', '不', '和', '与', '就', '都', '而', '及', '或',
    '一个', '这个', '那个', '这些', '那些', '这里', '那里', '然后', '因为',
    '所以', '但是', '如果', '虽然', '然而', '并且', '或者'
])

MEANINGFUL_SINGLE_CHARS = {'圆', '力', '氧', '氢', '碳', '钠', '酸', '碱', '盐',
                           '电', '光', '声', '热', '诗', '词', '歌', '曲', '数',
                           '方', '程', '函', '数', '角', '形', '体', '积'}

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
    """使用 jieba 词性标注识别并去除人名"""

    def __init__(self):
        self.person_tags = {'nr', 'nr1', 'nr2', 'nrj', 'nrf', 'nrs'}
        self._compile_name_patterns()

    def _compile_name_patterns(self):
        self.title_pattern = re.compile(
            r'([\u4e00-\u9fa5]{2,4})(?:老师|同学|教授|博士|校长|主任|院长|书记)'
        )
        self.action_pattern = re.compile(
            r'([\u4e00-\u9fa5]{2,4})(?:说|道|问|答|认为|表示|指出|强调|建议|提出)'
        )

    def remove_names_by_pos(self, text):
        if not text or not JIEBA_SUPPORT:
            return text

        try:
            filtered_words = []
            for word, flag in pseg.cut(text):
                if flag in self.person_tags:
                    if len(word) == 1 and KEEP_SINGLE_CHAR_NAMES and word in MEANINGFUL_SINGLE_CHARS:
                        filtered_words.append(word)
                else:
                    filtered_words.append(word)
            return ''.join(filtered_words)
        except Exception as e:
            print(f"    警告: 词性标注人名去除失败 ({e})")
            return text

    def remove_names_by_regex(self, text):
        if not text:
            return text
        result = self.title_pattern.sub(r'\1', text)
        result = self.action_pattern.sub(r'\1', result)
        return result

    def remove_all_names(self, text, use_regex=True):
        if not text or not REMOVE_PERSON_NAMES:
            return text
        result = self.remove_names_by_pos(text)
        if use_regex:
            result = self.remove_names_by_regex(result)
        return re.sub(r'\s+', ' ', result).strip()


_name_remover = None


def get_name_remover():
    global _name_remover
    if _name_remover is None:
        _name_remover = PersonNameRemover()
    return _name_remover


def remove_person_names_from_text(text):
    if not REMOVE_PERSON_NAMES or not text or not JIEBA_SUPPORT:
        return text
    return get_name_remover().remove_all_names(text)


# ---------- 清洗 / 分词 ----------
def clean_text(text):
    """基础清洗：去 URL，保留中文、英文、数字和常用标点"""
    if not text:
        return ""
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？；：""''（）【】《》、 ]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def cut_words(text):
    """使用 jieba 分词，过滤停用词"""
    if not text:
        return ""
    if not JIEBA_SUPPORT:
        return text

    words = jieba.cut(text)
    filtered = []
    for w in words:
        if not w or w.strip() == '':
            continue
        if w not in STOPWORDS:
            filtered.append(w)

    if not filtered:
        filtered = [w for w in jieba.cut(text) if w.strip()]
    if not filtered:
        return "空文本"
    return " ".join(filtered)


# ---------- DOCX 文本提取 ----------
def extract_text_from_docx(docx_path):
    """从 DOCX 文件中提取所有文本内容"""
    if not DOCX_SUPPORT:
        return extract_text_from_docx_simple(docx_path)

    parts = []
    try:
        doc = Document(docx_path)

        for paragraph in doc.paragraphs:
            if paragraph.text and paragraph.text.strip():
                parts.append(paragraph.text.strip())

        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells
                         if cell.text and cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))

        if hasattr(doc, 'sections'):
            for section in doc.sections:
                if section.header and section.header.paragraphs:
                    for para in section.header.paragraphs:
                        if para.text and para.text.strip():
                            parts.append(para.text.strip())
                if section.footer and section.footer.paragraphs:
                    for para in section.footer.paragraphs:
                        if para.text and para.text.strip():
                            parts.append(para.text.strip())

        if hasattr(doc, 'footnotes') and doc.footnotes:
            for footnote in doc.footnotes:
                if getattr(footnote, 'text', ''):
                    parts.append(footnote.text.strip())

        if hasattr(doc, 'endnotes') and doc.endnotes:
            for endnote in doc.endnotes:
                if getattr(endnote, 'text', ''):
                    parts.append(endnote.text.strip())

        return "\n".join(parts)
    except Exception as e:
        print(f"    读取DOCX失败 {Path(docx_path).name}: {str(e)[:100]}")
        return extract_text_from_docx_simple(docx_path)


def extract_text_from_docx_simple(docx_path):
    """不依赖 python-docx 的兜底解析（直接读取 word/document.xml）"""
    try:
        with zipfile.ZipFile(docx_path, 'r') as zf:
            if 'word/document.xml' not in zf.namelist():
                return ""
            xml_content = zf.read('word/document.xml').decode('utf-8', errors='ignore')
            matches = re.findall(r'<w:t[^>]*>([^<]+)</w:t>', xml_content)
            return "\n".join(m.strip() for m in matches if m.strip())
    except Exception:
        return ""


# ---------- PPTX 嵌入 DOCX 提取 ----------
def extract_embedded_docx_from_pptx(pptx_path):
    """从 PPTX 文件中提取嵌入的 DOCX 文件并读取其内容"""
    parts = []

    try:
        with zipfile.ZipFile(pptx_path, 'r') as zf:
            for file_info in zf.filelist:
                if not (file_info.filename.startswith('ppt/embeddings/')
                        and file_info.filename.endswith(('.docx', '.doc'))):
                    continue
                try:
                    docx_data = zf.read(file_info.filename)
                    if DOCX_SUPPORT:
                        doc = Document(BytesIO(docx_data))
                        for paragraph in doc.paragraphs:
                            if paragraph.text and paragraph.text.strip():
                                parts.append(paragraph.text.strip())
                        for table in doc.tables:
                            for row in table.rows:
                                cells = [cell.text.strip() for cell in row.cells
                                         if cell.text and cell.text.strip()]
                                if cells:
                                    parts.append(" | ".join(cells))
                        del doc
                    else:
                        with zipfile.ZipFile(BytesIO(docx_data)) as docx_zip:
                            if 'word/document.xml' in docx_zip.namelist():
                                xml_content = docx_zip.read('word/document.xml').decode(
                                    'utf-8', errors='ignore')
                                for m in re.findall(r'<w:t[^>]*>([^<]+)</w:t>', xml_content):
                                    if m.strip():
                                        parts.append(m.strip())
                except Exception:
                    continue
    except Exception:
        pass

    return "\n".join(parts)


# ---------- PPTX 文本提取 ----------
def extract_text_from_pptx(pptx_path, extract_embedded=True):
    """从 PPTX 文件中提取所有文本内容（包括嵌入的 DOCX）"""
    parts = []
    prs = None

    try:
        if extract_embedded:
            embedded_text = extract_embedded_docx_from_pptx(pptx_path)
            if embedded_text:
                parts.append("[嵌入DOCX内容]")
                parts.append(embedded_text)
                parts.append("")

        prs = Presentation(pptx_path)

        for slide_idx, slide in enumerate(prs.slides, 1):
            slide_parts = [f"[幻灯片 {slide_idx}]"]

            try:
                if slide.shapes.title and slide.shapes.title.text:
                    slide_parts.append(f"标题: {slide.shapes.title.text}")
            except Exception:
                pass

            for shape in slide.shapes:
                try:
                    if hasattr(shape, "text") and shape.text:
                        slide_parts.append(shape.text)

                    if hasattr(shape, "table"):
                        for row in shape.table.rows:
                            cells = [cell.text.strip() for cell in row.cells
                                     if cell.text and cell.text.strip()]
                            if cells:
                                slide_parts.append("[表格] " + " | ".join(cells))

                    if hasattr(shape, "text_frame") and shape.text_frame:
                        for paragraph in shape.text_frame.paragraphs:
                            if paragraph.text:
                                slide_parts.append(paragraph.text)
                except Exception:
                    continue

            try:
                if slide.has_notes_slide:
                    notes_text = slide.notes_slide.notes_text_frame.text
                    if notes_text:
                        slide_parts.append("[备注] " + notes_text)
            except Exception:
                pass

            parts.append("\n".join(slide_parts))
            parts.append("")

    except Exception as e:
        print(f"    读取PPTX失败 {Path(pptx_path).name}: {str(e)[:100]}")
        return ""
    finally:
        del prs

    return "\n".join(parts).strip()


# ---------- 统一入口 ----------
def extract_text_from_file(filepath, extract_embedded=True):
    """
    根据文件类型提取文本内容（不做清洗）

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 不支持的文件格式
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"文件不存在: {filepath}")

    suffix = filepath.suffix.lower()
    if suffix in ('.pptx', '.ppt'):
        return extract_text_from_pptx(str(filepath), extract_embedded)
    if suffix == '.docx':
        return extract_text_from_docx(str(filepath))
    raise ValueError(f"不支持的文件格式: {suffix}，仅支持 {', '.join(SUPPORTED_EXTENSIONS)}")


def wash_text(text, segment=False):
    """
    提取后的“洗脱”：去除人名 + 清洗噪声（可选分词）

    Args:
        text: 原始文本
        segment: 是否追加 jieba 分词（训练时的文本形态）
    """
    if not text:
        return ""
    text = remove_person_names_from_text(text)
    text = clean_text(text)
    if segment:
        text = cut_words(text)
    return text


# ---------- 批量处理 ----------
def iter_input_files(input_path, recursive=False):
    input_path = Path(input_path)
    if input_path.is_file():
        yield input_path
        return

    pattern = "**/*" if recursive else "*"
    for path in sorted(input_path.glob(pattern)):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def build_output_path(src_path, input_root, output_dir):
    """输出到 <文件名>.txt；指定输出目录时按源目录结构镜像，避免同名覆盖"""
    if output_dir is None:
        return src_path.with_suffix('.txt')

    output_dir = Path(output_dir)
    if input_root.is_dir():
        rel = src_path.relative_to(input_root)
        return (output_dir / rel).with_suffix('.txt')
    return output_dir / f"{src_path.stem}.txt"


def process_file(src_path, output_path, mode, extract_embedded=True, segment=False):
    raw_text = extract_text_from_file(src_path, extract_embedded=extract_embedded)
    text = raw_text if mode == 'raw' else wash_text(raw_text, segment=segment)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text)

    return len(raw_text), len(text), bool(text.strip())


# ---------- 命令行 ----------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="文件文字提取器：支持单纯提取与提取+洗脱两种模式，输出到 <文件名>.txt"
    )
    parser.add_argument("input", help="待提取的文件或目录")
    parser.add_argument("-m", "--mode", choices=["raw", "clean"], default="raw",
                        help="raw=单纯提取（默认），clean=提取+洗脱（去人名+清洗）")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="输出目录（默认写到源文件同目录）")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="目录模式下递归处理子目录")
    parser.add_argument("--segment", action="store_true",
                        help="洗脱模式下额外进行 jieba 分词（训练文本形态）")
    parser.add_argument("--no-embedded", action="store_true",
                        help="不提取 PPTX 中嵌入的 DOCX 内容")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ 路径不存在: {input_path}")
        return 1

    if args.mode == 'clean' and not JIEBA_SUPPORT:
        print("⚠️  未安装 jieba，洗脱模式将跳过人名去除和分词")
        print("   请运行: pip install jieba")
    if input_path.suffix.lower() == '.docx' and not DOCX_SUPPORT:
        print("⚠️  未安装 python-docx，将使用兜底解析")
        print("   建议运行: pip install python-docx")

    files = list(iter_input_files(input_path, args.recursive))
    if not files:
        print(f"❌ 未找到支持的文件（{', '.join(SUPPORTED_EXTENSIONS)}）: {input_path}")
        return 1

    print("=" * 60)
    print("文件文字提取器")
    print(f"模式: {'单纯提取' if args.mode == 'raw' else '提取+洗脱'}"
          f"{' + 分词' if args.mode == 'clean' and args.segment else ''}")
    print(f"待处理文件: {len(files)} 个")
    print("=" * 60)

    success = 0
    for idx, src in enumerate(files, 1):
        output_path = build_output_path(src, input_path, args.output_dir)
        try:
            raw_len, out_len, has_text = process_file(
                src, output_path, args.mode,
                extract_embedded=not args.no_embedded,
                segment=args.segment
            )
            status = "" if has_text else "（未提取到文本）"
            print(f"[{idx}/{len(files)}] {src.name} -> {output_path} "
                  f"({raw_len} -> {out_len} 字符){status}")
            success += 1
        except Exception as e:
            print(f"[{idx}/{len(files)}] ❌ {src.name}: {e}")

    print("=" * 60)
    print(f"完成: {success}/{len(files)} 个文件")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
