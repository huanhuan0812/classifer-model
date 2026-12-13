"""
使用 python-pptx 删除某一文件夹下所有 pptx 文件中的图片（保留视频），原地保存，不备份。
"""

from pathlib import Path
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


def is_video(shape):
    """判断 shape 是否为视频（媒体）——用于在图片判断中排除视频"""
    if shape.shape_type == MSO_SHAPE_TYPE.MEDIA:
        return True
    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
        try:
            if shape.media_format is not None and shape.media_format.type == 1:  # 1 通常为视频
                return True
        except Exception:
            pass
    return False


def is_picture(shape):
    """判断 shape 是否为真正的图片（排除视频）"""
    return shape.shape_type == MSO_SHAPE_TYPE.PICTURE and not is_video(shape)


def _iter_shapes(shapes):
    """递归遍历 shape，包括组合（group）内部的 shape"""
    for shape in shapes:
        yield shape
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(shape.shapes)


def remove_pictures(prs):
    """删除 presentation 中所有幻灯片上的图片 shape（保留视频）"""
    removed = 0
    for slide in prs.slides:
        shapes_to_remove = [
            shape for shape in _iter_shapes(slide.shapes) if is_picture(shape)
        ]
        for shape in shapes_to_remove:
            sp = shape._element
            sp.getparent().remove(sp)
            removed += 1
    return removed


def process_folder(folder: str):
    folder = Path(folder)
    if not folder.exists():
        print(f"文件夹不存在: {folder}")
        return

    pptx_files = list(folder.glob("*.pptx"))
    if not pptx_files:
        print(f"未找到 pptx 文件: {folder}")
        return

    for f in pptx_files:
        print(f"正在处理: {f.name}")
        try:
            prs = Presentation(str(f))
            removed = remove_pictures(prs)
            prs.save(str(f))  # 原地覆盖保存
            print(f"  删除图片 {removed} 个，已原地保存。")
        except Exception as e:
            print(f"  处理失败: {e}")


if __name__ == "__main__":
    target_folder = r'/Users/shibazi/code/cache/data/数学'  # 改成你的文件夹路径
    process_folder(target_folder)