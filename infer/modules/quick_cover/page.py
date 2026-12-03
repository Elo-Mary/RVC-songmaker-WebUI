# -*- coding: utf-8 -*-
"""「快速翻唱」Gradio 页面（放在 WebUI 第一个 Tab）。

三块（2026-12-01 用户确认的需求）：
    ① 参考原分离页的板块：单模型分离 / 去混响 / 去延迟，输出自动归类命名到 opt/vocal、opt/instrument；
    ② 模型链自动化：单文件输入 + 5 个模型下拉，按顺序用上一步的人声继续处理；
    ③ 模型推理：照搬原「模型推理」页的单次推理（去掉批量推理）。

本模块只新增页面，不修改原有页面行为；原页面组件/事件保持原样。
"""
import os
import traceback

import gradio as gr

from infer.modules.quick_cover import core

# --------------------------------------------------------------------------- #
# 常量 / 小工具
# --------------------------------------------------------------------------- #
DEFAULT_VOCAL_DIR = "opt/vocal"
DEFAULT_INSTRUMENT_DIR = "opt/instrument"
OUTPUT_FORMATS = ["wav", "flac", "mp3", "m4a"]
EMPTY_MODEL_CHOICE = "（不使用）"


def _model_choices(uvr5_names):
    """模型下拉选项：第一项是「不使用」，其余是分离模型。

    注意：gradio 3.14 的 Dropdown 不支持 (label, value) 元组选项，
    传入元组会被原样回传为元组（曾导致 `['HP2_all_vocals', 'HP2_all_vocals']` 被当成模型名）。
    所以这里只能用纯字符串列表，选中后用 _normalize_model_choice 归一化。
    """
    return [EMPTY_MODEL_CHOICE] + list(uvr5_names)


def _normalize_model_choice(value):
    """把下拉返回值归一化成模型名；「不使用」/空 -> ""。"""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = value[-1] if value else ""
    value = str(value).strip()
    if value == EMPTY_MODEL_CHOICE:
        return ""
    return value


def _pick_default_separator(uvr5_names):
    for preferred in ("HP2_all_vocals", "HP3_all_vocals", "HP5_only_main_vocal"):
        if preferred in uvr5_names:
            return preferred
    return uvr5_names[0] if uvr5_names else None


def _uploaded_file_info(file_obj):
    """从 gradio 的 File 值里取出（临时路径, 原始文件名）。

    gradio 3.14 的 File(type="file") 会返回带 .name（临时路径）和 .orig_name（原始文件名）的对象；
    上传的临时文件名可能带随机后缀，命名时应优先用 orig_name。
    """
    if file_obj is None:
        return {"path": "", "orig_name": ""}
    if isinstance(file_obj, (list, tuple)):
        file_obj = file_obj[0] if file_obj else None
        if file_obj is None:
            return {"path": "", "orig_name": ""}
    if isinstance(file_obj, dict):
        path = file_obj.get("name") or file_obj.get("path") or ""
        orig_name = file_obj.get("orig_name") or ""
    else:
        path = getattr(file_obj, "name", file_obj)
        orig_name = getattr(file_obj, "orig_name", "") or ""
    return {"path": core.clean_path(path), "orig_name": core.clean_path(orig_name)}


def _uploaded_path(file_obj):
    return _uploaded_file_info(file_obj)["path"]


def _compact_textbox(label, value, max_lines=3):
    return gr.Textbox(
        label=label,
        value=value,
        lines=2,
        max_lines=max_lines,
        interactive=False,
    )


# --------------------------------------------------------------------------- #
# 页面构建
# --------------------------------------------------------------------------- #
def build_quick_cover_tab(i18n, config, vc, uvr5_names, names, index_paths, refresh_fn, clean_fn,
                          base_dir=None):
    """在 `with gr.TabItem(...)` 内构建「快速翻唱」的完整内容。

    base_dir: 相对路径（如 opt/vocal）的基准目录；默认当前工作目录（WebUI 通常是项目根）。
    """
    base_dir = base_dir or os.getcwd()
    choices = _model_choices(uvr5_names)
    f0_methods = ["pm", "harvest", "crepe", "rmvpe"] if getattr(config, "dml", False) is False else ["pm", "harvest", "rmvpe"]

    # 先声明跨块共享组件（第 ② 块完成后要写入第 ③ 块的推理输入路径）
    inference_input = None

    # ===================================================================== #
    # ① 分离 / 去混响 / 去延迟（单模型，批量）
    # ===================================================================== #
    with gr.Group():
        gr.Markdown(value=i18n("① 伴奏人声分离 / 去混响 / 去延迟（单模型，使用原整合包的 UVR5 模型）"))
        with gr.Row():
            with gr.Column(scale=1):
                sep_dir_input = gr.Textbox(
                    label=i18n("输入待处理音频文件夹路径"),
                    placeholder="C:\\Users\\Desktop\\todo-songs",
                )
                sep_files = gr.File(
                    file_count="multiple",
                    label=i18n("也可批量输入音频文件, 二选一, 优先读文件夹"),
                )
            with gr.Column(scale=1):
                sep_model = gr.Dropdown(
                    label=i18n("模型"),
                    choices=[name for name in uvr5_names],
                    value=_pick_default_separator(uvr5_names),
                    interactive=True,
                )
                sep_vocal_dir = gr.Textbox(label=i18n("指定输出主人声文件夹"), value=DEFAULT_VOCAL_DIR)
                sep_instrument_dir = gr.Textbox(label=i18n("指定输出非人声文件夹"), value=DEFAULT_INSTRUMENT_DIR)
                sep_format = gr.Radio(
                    label=i18n("导出文件格式"),
                    choices=OUTPUT_FORMATS,
                    value="wav",
                    interactive=True,
                )
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=140):
                sep_button = gr.Button(i18n("转换"), variant="primary")
            with gr.Column(scale=4):
                sep_output = _compact_textbox(i18n("输出信息"), "", max_lines=5)
        with gr.Row():
            sep_open_vocal = gr.Button(i18n("打开人声文件夹"))
            sep_open_instrument = gr.Button(i18n("打开非人声文件夹"))

    # ===================================================================== #
    # ② 模型链自动化（4 栏）
    # ===================================================================== #
    with gr.Group():
        gr.Markdown(value=i18n("② 自动化模型链：按顺序用上一步产出的人声继续处理（单文件）"))
        with gr.Row():
            with gr.Column(scale=1, min_width=175):
                chain_input_path = gr.Textbox(
                    label=i18n("原音频文件路径（只支持单个文件，不能是文件夹）"),
                    placeholder="C:\\Users\\Desktop\\song.wav",
                )
                chain_input_file = gr.File(
                    file_count="single",
                    label=i18n("也可拖拽/选择一个音频文件（路径框为空时使用）"),
                )
            with gr.Column(scale=1, min_width=150):
                chain_models = [
                    gr.Dropdown(
                        label=i18n("第 %d 步模型") % step,
                        choices=choices,
                        value=EMPTY_MODEL_CHOICE,
                        interactive=True,
                    )
                    for step in range(1, 6)
                ]
            with gr.Column(scale=1.5, min_width=280):
                with gr.Row():
                    with gr.Column(scale=3, min_width=140):
                        chain_vocal_dir = gr.Textbox(label=i18n("人声输出文件夹"), value=DEFAULT_VOCAL_DIR)
                    with gr.Column(scale=1, min_width=64):
                        chain_open_vocal = gr.Button(i18n("打开"))
                with gr.Row():
                    with gr.Column(scale=3, min_width=140):
                        chain_instrument_dir = gr.Textbox(label=i18n("非人声输出文件夹"), value=DEFAULT_INSTRUMENT_DIR)
                    with gr.Column(scale=1, min_width=64):
                        chain_open_instrument = gr.Button(i18n("打开"))
                chain_format = gr.Radio(
                    label=i18n("导出文件格式"),
                    choices=OUTPUT_FORMATS,
                    value="wav",
                    interactive=True,
                )
            with gr.Column(scale=1, min_width=170):
                chain_button = gr.Button(i18n("开始执行"), variant="primary")
                chain_output = _compact_textbox(i18n("输出信息"), "", max_lines=10)

    # ===================================================================== #
    # ③ 模型推理（照搬原「模型推理」页的单次推理；无批量推理）
    # ===================================================================== #
    with gr.Group():
        gr.Markdown(value=i18n("③ 模型推理（选择音色后直接单次推理）"))
        with gr.Row():
            sid0 = gr.Dropdown(label=i18n("推理音色"), choices=sorted(names))
            with gr.Column():
                refresh_button = gr.Button(i18n("刷新音色列表和索引路径"), variant="primary")
                clean_button = gr.Button(i18n("卸载音色省显存"), variant="primary")
            spk_item = gr.Slider(
                minimum=0,
                maximum=2333,
                step=1,
                label=i18n("请选择说话人id"),
                value=0,
                visible=False,
                interactive=True,
            )
        with gr.Group():
            with gr.Row():
                with gr.Column():
                    vc_transform0 = gr.Number(
                        label=i18n("变调(整数, 半音数量, 升八度12降八度-12)"),
                        value=0,
                    )
                    inference_input = gr.Textbox(
                        label=i18n("输入待处理音频文件路径(默认是正确格式示例)"),
                        placeholder="C:\\Users\\Desktop\\audio_example.wav",
                    )
                    file_index1 = gr.Textbox(
                        label=i18n("特征检索库文件路径,为空则使用下拉的选择结果"),
                        placeholder="C:\\Users\\Desktop\\model_example.index",
                        interactive=True,
                    )
                    file_index2 = gr.Dropdown(
                        label=i18n("自动检测index路径,下拉式选择(dropdown)"),
                        choices=sorted(index_paths),
                        interactive=True,
                    )
                    f0method0 = gr.Radio(
                        label=i18n(
                            "选择音高提取算法,输入歌声可用pm提速,harvest低音好但巨慢无比,crepe效果好但吃GPU,rmvpe效果最好且微吃GPU"
                        ),
                        choices=f0_methods,
                        value="rmvpe",
                        interactive=True,
                    )
                with gr.Column():
                    resample_sr0 = gr.Slider(
                        minimum=0,
                        maximum=48000,
                        label=i18n("后处理重采样至最终采样率，0为不进行重采样"),
                        value=0,
                        step=1,
                        interactive=True,
                    )
                    rms_mix_rate0 = gr.Slider(
                        minimum=0,
                        maximum=1,
                        label=i18n("输入源音量包络替换输出音量包络融合比例，越靠近1越使用输出包络"),
                        value=0.25,
                        interactive=True,
                    )
                    protect0 = gr.Slider(
                        minimum=0,
                        maximum=0.5,
                        label=i18n(
                            "保护清辅音和呼吸声，防止电音撕裂等artifact，拉满0.5不开启，调低加大保护力度但可能降低索引效果"
                        ),
                        value=0.33,
                        step=0.01,
                        interactive=True,
                    )
                    filter_radius0 = gr.Slider(
                        minimum=0,
                        maximum=7,
                        label=i18n(
                            ">=3则使用对harvest音高识别的结果使用中值滤波，数值为滤波半径，使用可以削弱哑音"
                        ),
                        value=3,
                        step=1,
                        interactive=True,
                    )
                    index_rate1 = gr.Slider(
                        minimum=0,
                        maximum=1,
                        label=i18n("检索特征占比"),
                        value=0.75,
                        interactive=True,
                    )
                    f0_file = gr.File(
                        label=i18n("F0曲线文件, 可选, 一行一个音高, 代替默认F0及升降调"),
                        visible=False,
                    )
        with gr.Group():
            with gr.Column():
                infer_button = gr.Button(i18n("转换"), variant="primary")
                with gr.Row():
                    vc_output1 = gr.Textbox(label=i18n("输出信息"))
                    vc_output2 = gr.Audio(label=i18n("输出音频(右下角三个点,点了可以下载)"))

    # ===================================================================== #
    # 事件绑定
    # ===================================================================== #
    def run_separate(model_name, inp_root, vocal_dir, instrument_dir, files, fmt):
        try:
            if not model_name:
                yield "请先选择模型。"
                return
            model_name = _normalize_model_choice(model_name)
            inputs = core.collect_input_files(inp_root, files)
            yield from core.separate_files(model_name, inputs, vocal_dir, instrument_dir, fmt, config)
        except (ValueError, FileNotFoundError) as error:
            yield str(error)
        except Exception:
            yield traceback.format_exc()

    sep_button.click(
        run_separate,
        inputs=[sep_model, sep_dir_input, sep_vocal_dir, sep_instrument_dir, sep_files, sep_format],
        outputs=[sep_output],
        api_name="quick_cover_separate",
    )
    sep_open_vocal.click(
        fn=lambda path: core.open_folder(path, base_dir=base_dir),
        inputs=[sep_vocal_dir],
        outputs=[sep_output],
        queue=False,
    )
    sep_open_instrument.click(
        fn=lambda path: core.open_folder(path, base_dir=base_dir),
        inputs=[sep_instrument_dir],
        outputs=[sep_output],
        queue=False,
    )

    def run_chain(model1, model2, model3, model4, model5,
                  path_text, file_obj, vocal_dir, instrument_dir, fmt):
        models = [_normalize_model_choice(m) for m in (model1, model2, model3, model4, model5)]
        try:
            path_text = core.clean_path(path_text)
            if path_text:
                input_path, name_source = path_text, path_text
            else:
                file_info = _uploaded_file_info(file_obj)
                input_path = file_info["path"]
                name_source = file_info["orig_name"] or file_info["path"]
            if not input_path:
                yield "请填写原音频文件路径，或拖拽/选择一个音频文件。", gr.update()
                return
            holder = {}
            last_info = ""
            for info in core.run_chain(models, input_path, vocal_dir, instrument_dir, fmt, config,
                                       holder, name_source=name_source):
                last_info = info
                yield info, gr.update()
            steps = holder.get("steps") or []
            if steps:
                summary_lines = [last_info, "", "本次产出文件："]
                for step in steps:
                    summary_lines.append(
                        "  %02d %s -> 人声：%s | 非人声：%s"
                        % (step["step"], step["model"],
                           os.path.basename(step["vocal"]), os.path.basename(step["instrument"]))
                    )
                last_info = "\n".join(summary_lines)
            final_vocal = holder.get("final_vocal", "")
            if final_vocal:
                last_info += "\n已把最终人声路径填入下方「模型推理」输入框。"
                yield last_info, gr.update(value=final_vocal)
            else:
                yield last_info, gr.update()
        except (ValueError, FileNotFoundError) as error:
            yield str(error), gr.update()
        except Exception:
            yield traceback.format_exc(), gr.update()

    chain_button.click(
        run_chain,
        inputs=[*chain_models, chain_input_path, chain_input_file,
                chain_vocal_dir, chain_instrument_dir, chain_format],
        outputs=[chain_output, inference_input],
        api_name="quick_cover_chain",
    )
    chain_open_vocal.click(
        fn=lambda path: core.open_folder(path, base_dir=base_dir),
        inputs=[chain_vocal_dir],
        outputs=[chain_output],
        queue=False,
    )
    chain_open_instrument.click(
        fn=lambda path: core.open_folder(path, base_dir=base_dir),
        inputs=[chain_instrument_dir],
        outputs=[chain_output],
        queue=False,
    )

    # ---- 第 ③ 块：音色/索引联动 + 单次推理（与原有单次推理一致） ----
    def refresh_choices():
        names_update, index_update = refresh_fn()
        return names_update, index_update

    def change_voice(sid, protect):
        # 复用 vc.get_vc；本页没有批量推理，第二次 protect 参数只是占位
        result = vc.get_vc(sid, protect, protect)
        return result[0], result[1], result[3]

    def clean_voice():
        return clean_fn()

    refresh_button.click(
        fn=refresh_choices,
        inputs=[],
        outputs=[sid0, file_index2],
        api_name="quick_cover_infer_refresh",
    )
    clean_button.click(
        fn=clean_voice,
        inputs=[],
        outputs=[sid0],
        api_name="quick_cover_infer_clean",
    )
    sid0.change(
        fn=change_voice,
        inputs=[sid0, protect0],
        outputs=[spk_item, protect0, file_index2],
        api_name="quick_cover_infer_change_voice",
    )
    infer_button.click(
        fn=vc.vc_single,
        inputs=[
            spk_item,
            inference_input,
            vc_transform0,
            f0_file,
            f0method0,
            file_index1,
            file_index2,
            index_rate1,
            filter_radius0,
            resample_sr0,
            rms_mix_rate0,
            protect0,
        ],
        outputs=[vc_output1, vc_output2],
        api_name="quick_cover_infer_convert",
    )

    return {
        "sep_output": sep_output,
        "chain_output": chain_output,
        "inference_input": inference_input,
    }
