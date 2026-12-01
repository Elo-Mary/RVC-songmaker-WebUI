# -*- coding: utf-8 -*-
"""快速翻唱页：输出文件命名规则。

命名格式（2026-12-01 用户确认）：
    <步号可选>_<模型短名>_<原文件名(去扩展名)>_<角色>.<格式>

示例：
    单模型：hp2_你好_vocal.wav / hp2_你好_instrument.wav
    链式  ：01_hp2_你好_vocal.wav / 02_DeEchoNormal_你好_vocal.wav

角色固定为 vocal（人声）/ instrument（伴奏/非人声）。同名冲突自动加 -2、-3…，绝不覆盖。
"""
import os
import re

# 2026-12-01 用户确认 Q2 的模型短名映射
MODEL_SHORT_NAMES = {
    "HP2_all_vocals": "hp2",
    "HP3_all_vocals": "hp3",
    "HP5_only_main_vocal": "hp5",
    "VR-DeEchoAggressive": "DeEchoAggressive",
    "VR-DeEchoNormal": "DeEchoNormal",
    "VR-DeEchoDeReverb": "DeEchoDeReverb",
    "onnx_dereverb_By_FoxJoy": "dereverb",
}

ROLE_VOCAL = "vocal"
ROLE_INSTRUMENT = "instrument"

_ILLEGAL_FILENAME_CHARS = re.compile(r'[\\/:*?"<>|\r\n\t]+')


def model_short_name(model_name):
    """模型下拉名 -> 文件名前缀。未知模型做保守清洗后回退。"""
    if model_name in MODEL_SHORT_NAMES:
        return MODEL_SHORT_NAMES[model_name]
    name = os.path.splitext(str(model_name))[0]
    name = _ILLEGAL_FILENAME_CHARS.sub("_", name).strip(" ._")
    return name or "model"


def original_stem(path):
    """取原音频文件名（去掉扩展名），用于命名。"""
    name = os.path.basename(str(path))
    stem, _ext = os.path.splitext(name)
    stem = _ILLEGAL_FILENAME_CHARS.sub("_", stem).strip(" ._")
    return stem or "audio"


def build_output_name(model_name, original_path, role, fmt, step=None):
    """生成目标文件名（不含目录）。

    step: 链式处理时的步号（1 起），会格式化为两位数字前缀；单模型传 None。
    """
    parts = []
    if step is not None:
        parts.append("%02d" % int(step))
    parts.append(model_short_name(model_name))
    parts.append(original_stem(original_path))
    parts.append(role)
    extension = str(fmt).lstrip(".").lower()
    return "_".join(parts) + "." + extension


def unique_path(directory, filename):
    """返回 directory/filename；若已存在则依次尝试 filename-2、-3…（绝不覆盖）。"""
    candidate = os.path.join(directory, filename)
    if not os.path.exists(candidate):
        return candidate
    stem, ext = os.path.splitext(filename)
    index = 2
    while True:
        candidate = os.path.join(directory, "%s-%d%s" % (stem, index, ext))
        if not os.path.exists(candidate):
            return candidate
        index += 1
