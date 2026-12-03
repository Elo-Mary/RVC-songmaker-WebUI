# -*- coding: utf-8 -*-
"""快速翻唱页：核心逻辑。

- 复用现有 UVR5 分离模型类（AudioPre / AudioPreDeEcho / MDXNetDereverb），不重写算法；
- 输出先写到 TEMP 下的临时 staging 目录，再按命名规则移动/重命名到 opt/vocal、opt/instrument，
  因此不会覆盖用户目录里已有的同名文件；
- 处理 HP3 / VR-DeEcho 的「输出文件夹语义反转」，保证人声总是进 vocal 目录、伴奏进 instrument 目录；
- 提供单模型批量分离、链式自动化、打开文件夹等能力；原页面代码不修改。
"""
import os
import platform
import shutil
import traceback
import uuid

import ffmpeg
import torch

from infer.modules.uvr5.mdxnet import MDXNetDereverb
from infer.modules.uvr5.vr import AudioPre, AudioPreDeEcho

from .naming import (
    ROLE_INSTRUMENT,
    ROLE_VOCAL,
    build_output_name,
    unique_path,
)

MDX_ANYONX_MODEL = "onnx_dereverb_By_FoxJoy"
DEFAULT_AGG = 10  # 与原分离页隐藏滑块默认值一致


# --------------------------------------------------------------------------- #
# 路径 / 模型工具
# --------------------------------------------------------------------------- #
def clean_path(path_str):
    """清理用户粘贴路径的头尾空格、引号、换行与 Unicode 控制字符（与上游 clean_path 一致）。"""
    if path_str is None:
        return ""
    path_str = str(path_str)
    if platform.system() == "Windows":
        path_str = path_str.replace("/", "\\")
    for ch in ("\u202a", "\u202b", "\u202c", "\u202d", "\u202e"):
        path_str = path_str.replace(ch, "")
    return path_str.strip(" ").strip('"').strip("\n").strip('"').strip(" ")


def resolve_dir(path_str, base_dir=None):
    """把（可能是相对路径的）输入解析为绝对目录路径并创建。"""
    path_str = clean_path(path_str)
    if not path_str:
        raise ValueError("文件夹路径为空")
    if not os.path.isabs(path_str):
        path_str = os.path.abspath(os.path.join(base_dir or os.getcwd(), path_str))
    os.makedirs(path_str, exist_ok=True)
    return path_str


def weight_uvr5_root():
    return os.getenv("weight_uvr5_root", "assets/uvr5_weights")


def model_type(model_name):
    """返回 (kind, is_hp3)。kind: 'mdx' | 'vr_deecho' | 'vr'。

    注意各分离类的 `_path_audio_` 参数语义并不统一（2026-12-03 实测确认）：
    - AudioPre:        (music_file, ins_root, vocal_root)，ins 收非人声、vocal 收人声（正常）；
    - AudioPre + HP3:  (music_file, ins_root, vocal_root)，ins 收人声、vocal 收非人声（内容反转）；
    - AudioPreDeEcho:  (music_file, vocal_root, ins_root)，参数顺序相反，
                       且 ins 收人声（文件名 vocal_）、vocal 收非人声（文件名 instrument_）；
    - MDXNetDereverb:  (input, vocal_root, others_root)，vocal 收人声、others 收非人声（正常）。
    """
    if model_name == MDX_ANYONX_MODEL:
        return "mdx", False
    is_hp3 = "HP3" in model_name
    if "DeEcho" in model_name:
        return "vr_deecho", is_hp3
    return "vr", is_hp3


def load_separator(model_name, config):
    """按原 uvr() 的方式实例化分离模型（agg 固定 10）。"""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("模型名无效：%r（请重新选择模型）" % (model_name,))
    model_name = model_name.strip()
    kind, is_hp3 = model_type(model_name)
    if kind == "mdx":
        return MDXNetDereverb(15, config.device), is_hp3
    cls = AudioPreDeEcho if kind == "vr_deecho" else AudioPre
    model_path = os.path.join(weight_uvr5_root(), model_name + ".pth")
    if not os.path.isfile(model_path):
        raise FileNotFoundError("分离模型不存在: %s" % model_path)
    return cls(agg=DEFAULT_AGG, model_path=model_path, device=config.device, is_half=config.is_half), is_hp3


def release_separator(model_name, separator):
    try:
        if model_type(model_name)[0] == "mdx":
            del separator.pred.model
            del separator.pred.model_
        else:
            del separator.model
            del separator
    except Exception:
        traceback.print_exc()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _temp_root():
    temp_root = os.environ.get("TEMP") or os.path.join(os.getcwd(), "TEMP")
    os.makedirs(temp_root, exist_ok=True)
    return temp_root


def _reformat_if_needed(input_path):
    """与原 uvr() 一致：非 44100Hz 双声道输入先用 ffmpeg 重采样。返回 (路径, 是否临时文件)。"""
    input_path = clean_path(input_path)
    if not os.path.isfile(input_path):
        raise FileNotFoundError("输入音频不存在: %s" % input_path)
    try:
        info = ffmpeg.probe(input_path, cmd="ffprobe")
        stream = info["streams"][0]
        if stream["channels"] == 2 and str(stream["sample_rate"]) == "44100":
            return input_path, False
    except Exception:
        traceback.print_exc()

    temp_root = _temp_root()
    temp_path = os.path.join(temp_root, os.path.basename(input_path) + ".reformatted.wav")
    os.system(
        'ffmpeg -i "%s" -vn -acodec pcm_s16le -ac 2 -ar 44100 "%s" -y'
        % (input_path, temp_path)
    )
    if not os.path.isfile(temp_path):
        raise RuntimeError("ffmpeg 重采样失败: %s" % input_path)
    return temp_path, True


def _single_file(directory):
    files = [name for name in os.listdir(directory) if os.path.isfile(os.path.join(directory, name))]
    if len(files) != 1:
        raise RuntimeError("分离输出数量异常（%d 个文件）: %s" % (len(files), directory))
    return os.path.join(directory, files[0])


def _probe_or_none(path):
    try:
        info = ffmpeg.probe(path, cmd="ffprobe")
        stream = info["streams"][0]
        return {"channels": stream.get("channels"), "sample_rate": stream.get("sample_rate")}
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# 单次分离（一个模型、一个文件）
# --------------------------------------------------------------------------- #
def process_single(separator, model_name, input_path, vocal_dir, instrument_dir, fmt, step=None, name_source=None):
    """用一个已加载的分离模型处理单个音频。

    name_source: 生成文件名时使用的「原始输入」（链式处理时传原歌曲路径，
                 这样第 2 步不会把第 1 步的产物文件名叠加进新文件名）。
    返回 {"vocal": 绝对路径, "instrument": 绝对路径, "input": 原输入路径}。
    """
    kind, is_hp3 = model_type(model_name)
    original_input = clean_path(input_path)
    naming_source = clean_path(name_source) if name_source else original_input
    work_path, is_temp = _reformat_if_needed(original_input)

    work_root = os.path.join(_temp_root(), "quick_cover", uuid.uuid4().hex)
    stage_vocal = os.path.join(work_root, "vocal")
    stage_instrument = os.path.join(work_root, "instrument")
    os.makedirs(stage_vocal, exist_ok=True)
    os.makedirs(stage_instrument, exist_ok=True)

    try:
        if kind == "mdx":
            separator._path_audio_(work_path, vocal_root=stage_vocal,
                                   others_root=stage_instrument, format=fmt)
        elif kind == "vr_deecho":
            # AudioPreDeEcho：ins_root 收人声内容（文件名 vocal_），vocal_root 收非人声内容。
            separator._path_audio_(work_path, ins_root=stage_vocal,
                                   vocal_root=stage_instrument, format=fmt)
        elif is_hp3:
            # HP3：ins_root 收人声内容（文件名 vocal_），vocal_root 收非人声内容。
            separator._path_audio_(work_path, ins_root=stage_vocal,
                                   vocal_root=stage_instrument, format=fmt, is_hp3=True)
        else:
            # 普通 AudioPre（HP2/HP5）：ins_root 收非人声，vocal_root 收人声。
            separator._path_audio_(work_path, ins_root=stage_instrument,
                                   vocal_root=stage_vocal, format=fmt, is_hp3=False)

        vocal_src = _single_file(stage_vocal)
        instrument_src = _single_file(stage_instrument)

        vocal_target = unique_path(
            vocal_dir,
            build_output_name(model_name, naming_source, ROLE_VOCAL, fmt, step=step),
        )
        instrument_target = unique_path(
            instrument_dir,
            build_output_name(model_name, naming_source, ROLE_INSTRUMENT, fmt, step=step),
        )
        # staging 在系统 TEMP（可能与项目盘不同），用 shutil.move 兼容跨盘移动
        shutil.move(vocal_src, vocal_target)
        shutil.move(instrument_src, instrument_target)
    finally:
        try:
            for root, dirs, files in os.walk(work_root, topdown=False):
                for name in files:
                    os.remove(os.path.join(root, name))
                for name in dirs:
                    os.rmdir(os.path.join(root, name))
            os.rmdir(work_root)
        except Exception:
            traceback.print_exc()
        if is_temp and os.path.isfile(work_path):
            try:
                os.remove(work_path)
            except Exception:
                pass

    return {
        "input": original_input,
        "vocal": vocal_target,
        "instrument": instrument_target,
        "probe": {"vocal": _probe_or_none(vocal_target), "instrument": _probe_or_none(instrument_target)},
    }


# --------------------------------------------------------------------------- #
# 批量分离（分离板块：一个模型处理多个文件 / 一个文件夹）
# --------------------------------------------------------------------------- #
def collect_input_files(inp_root, uploaded_files=None):
    """按原页面逻辑收集输入文件：优先读文件夹，否则用上传的文件。

    返回 [(实际路径, 命名用文件名), ...]：
    - 文件夹输入：两者都是路径本身；
    - 上传文件：实际路径是 gradio 临时文件（可能带随机后缀），命名用 file_obj.orig_name
      （gradio 3.14 的 File 组件会带 orig_name，避免输出文件名混入随机串）。
    """
    inp_root = clean_path(inp_root)
    if inp_root:
        if not os.path.isdir(inp_root):
            raise FileNotFoundError("输入文件夹不存在: %s" % inp_root)
        files = []
        for name in os.listdir(inp_root):
            path = os.path.join(inp_root, name)
            if os.path.isfile(path):
                files.append((path, path))
        return files

    files = []
    for item in uploaded_files or []:
        if item is None:
            continue
        if isinstance(item, (list, tuple)):
            item = item[0] if item else None
            if item is None:
                continue
        if isinstance(item, dict):
            path = item.get("name") or item.get("path") or ""
            orig_name = item.get("orig_name") or ""
        else:
            path = getattr(item, "name", item)
            orig_name = getattr(item, "orig_name", "") or ""
        path = clean_path(path)
        if path and os.path.isfile(path):
            files.append((path, clean_path(orig_name) or path))
    return files


def separate_files(model_name, inputs, vocal_dir, instrument_dir, fmt, config, result_holder=None):
    """生成器：批量分离，逐文件 yield 输出信息。result_holder 会收到所有单次结果列表。"""
    vocal_dir = resolve_dir(vocal_dir)
    instrument_dir = resolve_dir(instrument_dir)
    if not inputs:
        raise ValueError("没有可处理的输入音频（请填写文件夹或上传文件）")

    results = []
    if result_holder is not None:
        result_holder["results"] = results

    separator, _is_hp3 = load_separator(model_name, config)
    try:
        infos = []
        for index, item in enumerate(inputs, 1):
            if isinstance(item, (list, tuple)):
                input_path, name_source = item[0], item[1]
            else:
                input_path, name_source = item, item
            try:
                result = process_single(separator, model_name, input_path, vocal_dir, instrument_dir,
                                        fmt, name_source=name_source)
                results.append(result)
                infos.append(
                    "[%d/%d] %s -> 人声 %s | 非人声 %s"
                    % (index, len(inputs), os.path.basename(result["input"]),
                       os.path.basename(result["vocal"]), os.path.basename(result["instrument"]))
                )
            except Exception:
                infos.append("[%d/%d] %s -> 失败\n%s"
                             % (index, len(inputs), os.path.basename(clean_path(input_path)), traceback.format_exc()))
            yield "\n".join(infos)
        infos.append("全部完成：%d 个文件，输出目录：%s | %s" % (len(inputs), vocal_dir, instrument_dir))
        yield "\n".join(infos)
    finally:
        release_separator(model_name, separator)


# --------------------------------------------------------------------------- #
# 链式自动化（第 2 块）
# --------------------------------------------------------------------------- #
def validate_chain(model_names):
    """校验模型行：去掉空白；有内容的行其上一行不能为空。返回 (models, error)。"""
    cleaned = [str(name).strip() if name else "" for name in model_names]
    models = []
    for index, name in enumerate(cleaned):
        if not name:
            # 该行及之后必须全为空，否则中间出现空行
            if any(bool(later) for later in cleaned[index + 1:]):
                return [], "第 %d 步未选择模型，但后面的步骤已选择模型：请保证模型按顺序连续填写。" % (index + 1)
            continue
        models.append(name)
    if not models:
        return [], "请至少在第 1 步选择一个模型。"
    return models, ""


def run_chain(model_names, input_path, vocal_dir, instrument_dir, fmt, config, result_holder=None,
              name_source=None):
    """生成器：按顺序执行模型链，每一步处理上一步产出的人声。

    name_source: 命名用的原始文件名（上传文件时传 gradio 的 orig_name，避免随机后缀进入文件名）。
    result_holder 会收到 {"steps": [...], "final_vocal": path, "final_instrument": path}。
    """
    models, error = validate_chain(model_names)
    if error:
        raise ValueError(error)

    input_path = clean_path(input_path)
    naming_source = clean_path(name_source) if name_source else input_path
    if not os.path.isfile(input_path):
        raise FileNotFoundError("原音频文件不存在: %s" % input_path)
    vocal_dir = resolve_dir(vocal_dir)
    instrument_dir = resolve_dir(instrument_dir)

    holder = result_holder if result_holder is not None else {}
    holder["steps"] = []
    holder["final_vocal"] = ""
    holder["final_instrument"] = ""

    separators = {}
    infos = ["开始模型链：%d 步 | 输入：%s | 输出目录：%s | %s"
             % (len(models), os.path.basename(naming_source), vocal_dir, instrument_dir)]
    yield "\n".join(infos)
    try:
        current_input = input_path
        for index, model_name in enumerate(models, 1):
            if model_name not in separators:
                separator, _is_hp3 = load_separator(model_name, config)
                separators[model_name] = separator
                infos.append("已加载模型：%s" % model_name)
                yield "\n".join(infos)
            try:
                result = process_single(
                    separators[model_name], model_name, current_input,
                    vocal_dir, instrument_dir, fmt, step=index, name_source=naming_source,
                )
                result["step"] = index
                result["model"] = model_name
                holder["steps"].append(result)
                holder["final_vocal"] = result["vocal"]
                holder["final_instrument"] = result["instrument"]
                current_input = result["vocal"]
                infos.append(
                    "第 %d/%d 步：%s 处理 %s\n  -> 人声：%s\n  -> 非人声：%s"
                    % (index, len(models), model_name, os.path.basename(result["input"]),
                       os.path.basename(result["vocal"]), os.path.basename(result["instrument"]))
                )
                yield "\n".join(infos)
            except Exception:
                infos.append("第 %d/%d 步：%s 失败\n%s"
                             % (index, len(models), model_name, traceback.format_exc()))
                yield "\n".join(infos)
                raise
        infos.append("模型链完成：%d 步；最终人声：%s" % (len(models), holder["final_vocal"]))
        yield "\n".join(infos)
    finally:
        for model_name, separator in separators.items():
            release_separator(model_name, separator)


# --------------------------------------------------------------------------- #
# 打开文件夹
# --------------------------------------------------------------------------- #
def open_folder(path_str, base_dir=None):
    """在文件管理器中打开文件夹（不存在则创建）。返回给界面的中文提示。"""
    full_path = resolve_dir(path_str, base_dir=base_dir)
    try:
        if platform.system() == "Windows":
            os.startfile(full_path)
        elif platform.system() == "Darwin":
            import subprocess
            subprocess.Popen(["open", full_path])
        else:
            import subprocess
            subprocess.Popen(["xdg-open", full_path])
    except Exception:
        return "打开文件夹失败：%s\n%s" % (full_path, traceback.format_exc())
    return "已打开文件夹：%s" % full_path
