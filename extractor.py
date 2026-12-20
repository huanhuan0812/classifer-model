#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PPTX/DOCX 文本提取器（提取逻辑与 train.py 保持一致）

只做提取，不做清洗（不去人名、不去停用词、不切词）。
将文件中的所有文字合并到 text 字段（换行替换为空格），输出 JSON：

    {
      "version": "5.0",
      "text": "样本1..."
    }

输出文件名为原文件名后追加 .json，保留原扩展名特征（如：xxx.pptx.json）。
"""

import argparse
import json
import re
import sys
import zipfile
from io import BytesIO
from pathlib import Path

from pptx import Presentation

try:
    from docx import Document
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False
    print("警告: python-docx未安装，docx文件支持将受限。请运行: pip install python-docx")


# ---------- 配置 ----------
# 与 train.py 中的 CACHE_VERSION（"v5"）保持一致
CACHE_VERSION = "v5"
# JSON 版本字段，与缓存版本 v5 对齐
JSON_VERSION = "5.0"

SUPPORTED_EXTENSIONS = ['.pptx', '.docx', '.PPTX', '.DOCX']


# ---------- DOCX 文本提取函数（与 train.py 一致） ----------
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

        return " ".join(text_parts)

    except Exception as e:
        print(f"    读取DOCX失败 {Path(docx_path).name}: {str(e)[:100]}")
        return ""


def extract_text_from_docx_simple(docx_path):
    """简单提取DOCX文本（不使用python-docx，仅通过zip解析）"""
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

                # 处理 <w:t> 标签
                w_t_matches = re.findall(r'<w:t[^>]*>([^<]+)</w:t>', xml_content)
                for match in w_t_matches:
                    if match.strip():
                        text_parts.append(match.strip())

    except Exception:
        return ""

    return " ".join(text_parts)


# ---------- PPTX 嵌入DOCX提取 ----------
def extract_embedded_docx_from_pptx(pptx_path):
    """从PPTX文件中提取嵌入的DOCX文件并读取其内容"""
    embedded_texts = []

    try:
        with zipfile.ZipFile(pptx_path, 'r') as zf:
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
                            except Exception:
                                pass
                    except Exception:
                        pass

    except Exception:
        pass

    return " ".join(embedded_texts) if embedded_texts else ""


# ---------- PPTX 文本提取函数（与 train.py 一致） ----------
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
            except Exception:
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
                except Exception:
                    continue

            # 备注
            try:
                if slide.has_notes_slide:
                    notes_slide = slide.notes_slide
                    if notes_slide.notes_text_frame and notes_slide.notes_text_frame.text:
                        text_parts.append(notes_slide.notes_text_frame.text.strip())
            except Exception:
                pass

        return " ".join(text_parts)

    except Exception as e:
        print(f"    读取PPTX失败 {Path(pptx_path).name}: {str(e)[:100]}")
        return ""


# ---------- 统一文件解析函数 ----------
def extract_text_from_file(filepath, extract_embedded=True):
    """根据文件类型提取文本内容（支持: .pptx, .docx）"""
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()

    if suffix == '.pptx':
        return extract_text_from_pptx(filepath, extract_embedded)
    elif suffix == '.docx':
        if DOCX_SUPPORT:
            return extract_text_from_docx(filepath)
        else:
            return extract_text_from_docx_simple(filepath)
    else:
        return ""


def normalize_text(text):
    """把提取结果中的换行替换为空格，不做其它内容清理"""
    if not text:
        return ""
    text = text.replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ')
    return re.sub(r'[ \t]+', ' ', text).strip()


# ---------- JSON 输出 ----------
def build_output_path(src_path, input_root, output_dir=None):
    """输出 <原文件名>.json（保留 .pptx/.docx 特征，如 xxx.pptx.json）"""
    if output_dir is None:
        return src_path.with_name(src_path.name + ".json")

    output_dir = Path(output_dir)
    if input_root.is_dir():
        rel = src_path.relative_to(input_root)
        return output_dir / rel.parent / (rel.name + ".json")
    return output_dir / (src_path.name + ".json")


def extract_to_json(src_path, output_path, extract_embedded=True):
    """提取单个文件并写入 JSON，返回 (原始字符数, 归一化后字符数)"""
    raw_text = extract_text_from_file(src_path, extract_embedded=extract_embedded)
    text = normalize_text(raw_text)

    payload = {
        "version": JSON_VERSION,
        "text": text
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return len(raw_text), len(text)


def iter_input_files(input_path, recursive=False):
    input_path = Path(input_path)
    if input_path.is_file():
        yield input_path
        return

    pattern = "**/*" if recursive else "*"
    for path in sorted(input_path.glob(pattern)):
        if path.is_file() and path.suffix.lower() in ('.pptx', '.docx'):
            yield path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="PPTX/DOCX 文本提取器：提取到 <原文件名>.json（如 xxx.pptx.json）"
    )
    parser.add_argument("input", help="待提取的 pptx/docx 文件或目录")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="输出目录（默认写到源文件同目录）")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="目录模式下递归处理子目录")
    parser.add_argument("--no-embedded", action="store_true",
                        help="不提取 PPTX 中嵌入的 DOCX 内容")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ 路径不存在: {input_path}")
        return 1

    if not DOCX_SUPPORT:
        print("⚠️  未安装 python-docx，将使用兜底解析")
        print("   建议运行: pip install python-docx")

    files = list(iter_input_files(input_path, args.recursive))
    if not files:
        print(f"❌ 未找到支持的文件（{', '.join(SUPPORTED_EXTENSIONS)}）: {input_path}")
        return 1

    print("=" * 60)
    print(f"PPTX/DOCX 文本提取器（仅提取，不清洗；version={JSON_VERSION}）")
    print(f"待处理文件: {len(files)} 个")
    print("=" * 60)

    success = 0
    for idx, src in enumerate(files, 1):
        output_path = build_output_path(src, input_path, args.output_dir)
        try:
            raw_len, out_len = extract_to_json(
                src, output_path, extract_embedded=not args.no_embedded
            )
            print(f"[{idx}/{len(files)}] {src.name} -> {output_path} "
                  f"({raw_len} -> {out_len} 字符)")
            success += 1
        except Exception as e:
            print(f"[{idx}/{len(files)}] ❌ {src.name}: {e}")

    print("=" * 60)
    print(f"完成: {success}/{len(files)} 个文件")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
