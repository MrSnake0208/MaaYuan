from __future__ import annotations

import re
import time
from dataclasses import dataclass

from maa.context import Context
from maa.define import RecognitionDetail

from custom.reco.agent_item import _ocr_results


STAMINA_POPUP = "体力不足check"
ATTEMPTS_POPUP = "历练次数不足check"
SWEEP_RESULT = "历练扫荡-固定奖励上报"
SWEEP_RESULT_COUNT = re.compile(
    r"[扫掃][荡蕩盪](?:[数數]量|次[数數]|[结結]果|了)?\s*[:：×xX]?\s*([0-9]{1,2})(?:\s*次|\s*$)"
)
START_SWEEP = "点击开始历练扫荡"
MAX_ATTEMPTS = "历练扫荡-自适应次数检测"
STAMINA_COST_RED = "历练扫荡-检测行动力是否充足"
EXPERIENCE_LEVELS = ("新手", "初级", "中级", "高级", "终极", "实战", "鏖战", "绝境")
ELEMENT_LEVELS = ("一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二")
ELEMENT_GROUPS = {"fh": "风火", "ds": "地水", "yy": "阴阳"}
EXPERIENCE_REPLACE = [
    ["終棲歷辣", "终极历练"], ["實戰歷辣", "实战历练"], ["紹境歷辣", "绝境历练"],
    ["級", "级"], ["終", "终"], ["極", "极"], ["實", "实"], ["戰", "战"],
    ["絕", "绝"], ["歷", "历"], ["練", "练"],
]


class SweepError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrainingStage:
    group: str
    level: int

    @property
    def kind(self) -> str:
        return "经验" if self.group == "experience" else "修为"

    @property
    def label(self) -> str:
        if self.group == "experience":
            return f"{EXPERIENCE_LEVELS[self.level - 1]}历练"
        return f"{ELEMENT_GROUPS[self.group]}历练第{self.level}层"

    @property
    def setup_node(self) -> str:
        return f"想扫荡几次{self.kind}历练"

    @property
    def count_node(self) -> str:
        return f"增加{self.kind}历练扫荡次数至"

    def navigation_overrides(self) -> dict:
        template = None
        if self.group == "experience":
            if self.level == 7:
                template = {"template": "aozhan.png", "threshold": 0.95}
            expected = f"^{EXPERIENCE_LEVELS[self.level - 1]}(?:历练)?$"
            replace = EXPERIENCE_REPLACE
        else:
            if self.level == 10:
                template = {"template": "levels_ten.png"}
            expected = rf"^(?:第\s*)?{ELEMENT_LEVELS[self.level - 1]}(?:\s*[层層])?$"
            replace = []

        stage_node = f"找到{self.kind}历练具体层数"
        open_setup = f"进入{self.kind}历练扫荡界面"
        overrides = {
            stage_node: {
                "recognition": (
                    {"type": "TemplateMatch", "param": template}
                    if template else
                    {"type": "OCR", "param": {"expected": expected, "replace": replace}}
                ),
                "next": [STAMINA_POPUP, ATTEMPTS_POPUP, open_setup],
            },
            open_setup: {"next": [STAMINA_POPUP, ATTEMPTS_POPUP, self.setup_node]},
            self.setup_node: {"next": []},
            STAMINA_POPUP: {"next": []},
            ATTEMPTS_POPUP: {"next": []},
        }
        if self.group != "experience":
            overrides["选择你的修为历练"] = {"next": [f"进入你的{ELEMENT_GROUPS[self.group]}历练"]}
        return overrides


def _frame(context: Context):
    if context.tasker.stopping:
        raise SweepError("任务已停止")
    frame = context.tasker.controller.post_screencap().wait().get()
    if frame is None:
        raise SweepError("无法读取游戏画面")
    return frame


def _recognize(context: Context, node: str, frame, overrides: dict | None = None):
    detail = context.run_recognition(node, frame, overrides or {})
    if detail is None:
        raise SweepError(f"无法运行识别节点「{node}」")
    return detail


def _run(context: Context, node: str, overrides: dict | None = None) -> dict[str, RecognitionDetail | None]:
    if context.tasker.stopping:
        raise SweepError("任务已停止")
    detail = context.run_task(node, overrides or {})
    if detail is None or not detail.status.succeeded:
        raise SweepError(f"未完成游戏界面步骤「{node}」")
    return {step.name: step.recognition for step in detail.nodes if step.completed}


def _click(context: Context, node: str, box) -> None:
    if context.tasker.stopping:
        raise SweepError("任务已停止")
    detail = context.run_action(node, box)
    if detail is None or not detail.success:
        raise SweepError(f"未完成点击「{node}」")
    time.sleep(0.5)


def return_to_training_list(context: Context) -> None:
    if "已在界面-历练" not in _run(context, "YuanHub历练-返回材料关卡"):
        raise SweepError("未确认已返回材料关卡列表")


def open_training_stage(context: Context, stage: TrainingStage) -> str:
    frame = _frame(context)
    if any(_recognize(context, node, frame).hit for node in (SWEEP_RESULT, ATTEMPTS_POPUP, stage.setup_node)):
        return_to_training_list(context)
    nodes = _run(context, f"刷{stage.kind}历练启动", stage.navigation_overrides())
    for node in (STAMINA_POPUP, ATTEMPTS_POPUP, stage.setup_node):
        if node in nodes:
            return node
    raise SweepError(f"未确认{stage.label}的扫荡设置或不足提示")


def _read_count(context: Context, stage: TrainingStage, frame) -> int:
    if not _recognize(context, stage.setup_node, frame).hit:
        raise SweepError("未确认扫荡设置页面")
    node = stage.count_node
    detail = _recognize(context, node, frame, {
        node: {"recognition": {"param": {"expected": "^[0-6]$"}}},
    })
    values = {int(result.text) for result in _ocr_results(detail)
              if re.fullmatch(r"[0-6]", result.text)} if detail.hit else set()
    if len(values) != 1:
        raise SweepError("无法可靠识别扫荡设置的次数")
    return values.pop()


def _read_max(context: Context, stage: TrainingStage) -> tuple[int, object]:
    frame = _frame(context)
    if not _recognize(context, stage.setup_node, frame).hit:
        raise SweepError("未确认扫荡设置页面")
    most = _recognize(context, MAX_ATTEMPTS, frame)
    if not most.hit or most.box is None:
        raise SweepError("无法读取游戏剩余历练次数，未能确认『最多』按钮")
    _click(context, MAX_ATTEMPTS, most.box)
    frame = _frame(context)
    return _read_count(context, stage, frame), frame


def _decrease(context: Context, stage: TrainingStage, expected: int):
    _click(context, STAMINA_COST_RED, [0, 0, 0, 0])
    frame = _frame(context)
    if _read_count(context, stage, frame) != expected:
        raise SweepError("调低扫荡次数后读数与预期不符")
    return frame


def read_training_allowance(context: Context, stage: TrainingStage) -> tuple[int, int]:
    remaining, frame = _read_max(context, stage)
    available = remaining
    while available and _recognize(context, STAMINA_COST_RED, frame).hit:
        available -= 1
        if available:
            frame = _decrease(context, stage, available)
    return remaining, available


def prepare_training_sweep(context: Context, stage: TrainingStage, available: int, runs: int):
    frame = _frame(context)
    if _read_count(context, stage, frame) != available:
        raise SweepError("领取批次后游戏内次数设置已变化")
    for count in range(available - 1, runs - 1, -1):
        frame = _decrease(context, stage, count)
    if _recognize(context, STAMINA_COST_RED, frame).hit:
        raise SweepError("当前体力不足，未开始扫荡")
    if _recognize(context, SWEEP_RESULT, frame).hit:
        raise SweepError("画面仍显示上次扫荡结果，未开始扫荡")
    start = _recognize(context, START_SWEEP, frame)
    if not start.hit or start.box is None:
        raise SweepError("未确认开始扫荡按钮")
    return start.box


def execute_training_sweep(context: Context, box, runs: int) -> tuple[int, bool]:
    _click(context, START_SWEEP, box)
    nodes = _run(context, "YuanHub历练-等待扫荡结果", {
        STAMINA_POPUP: {"next": []},
        ATTEMPTS_POPUP: {"next": []},
        SWEEP_RESULT: {"action": {"type": "DoNothing", "param": {}}, "next": []},
    })
    if STAMINA_POPUP in nodes or ATTEMPTS_POPUP in nodes:
        return 0, STAMINA_POPUP in nodes
    if SWEEP_RESULT not in nodes:
        raise SweepError("未识别到扫荡结果")

    # 标题节点的完整 OCR 结果来自已确认的结果页，可同时包含带标签的次数。
    recognition = nodes[SWEEP_RESULT]
    if recognition is not None:
        counts = {
            int(match[1])
            for row in recognition.all_results
            for match in SWEEP_RESULT_COUNT.finditer(row.text.strip())
        }
        if len(counts) == 1:
            actual = counts.pop()
            if actual <= runs:
                return actual, False
    return runs, False
