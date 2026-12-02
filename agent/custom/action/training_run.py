from __future__ import annotations

import json
import os
import platform
import uuid
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from http.client import HTTPException
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path
from urllib import error, request
from urllib.parse import urlsplit

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from custom.action.fixed_reward_reporting import FixedRewardPlan, _item_names, build_fixed_reward_results
from custom.action.inventory_reporting import (
    ACCOUNT_PATH,
    AUTH_NODE_NAME,
    AUTO_UPLOAD_MODE,
    DEFAULT_BASE_URL,
    TOKEN_REQUIRED_HINT,
    UploadSettings,
    _parse_bound_account,
    _retry_wait,
    append_inventory_report,
    build_exchange_document,
    configured_upload_token,
    inventory_recovery_hint,
    update_upload_status,
    upload_inventory_document,
)
from custom.action.paged_item_recognition import _parse_params
from custom.action.toolbox_diagnostics_transport import MAX_RESPONSE, _NoRedirect, trusted_base
from custom.action.training_sweep import (
    ELEMENT_GROUPS,
    ELEMENT_LEVELS,
    EXPERIENCE_LEVELS,
    STAMINA_POPUP,
    SweepError,
    TrainingStage,
    execute_training_sweep,
    open_training_stage,
    prepare_training_sweep,
    read_training_allowance,
    return_to_training_list,
)
from custom.reco.agent_item import REPO_ROOT
from utils import logger
from utils.remote_file_sync import create_https_context


RUN_PATH = "/open-api/operator/training-run"
BATCH_PATH = f"{RUN_PATH}/batches"
PENDING_DIR = REPO_ROOT / "debug" / "training-run"
DEV_BASE_ENV = "MAAYUAN_YUANHUB_DEV_BASE_URL"
DEV_NETWORKS = tuple(
    IPv4Network(network) for network in ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
CONFLICT_MESSAGES = {
    "run_changed": "YuanHub 历练计划已变更或停止",
    "batch_in_progress": "其他实例正在刷取或有待确认批次",
}

# YuanHub 培养储备的必得奖励表，修为层数按（起始材料档位，单次掉落）排列。
ELEMENT_REWARDS = (
    (0, (15,)), (0, (25,)), (0, (25, 15)), (0, (30, 20)),
    (1, (35, 25)), (1, (40, 30)), (2, (40, 30)), (2, (45, 35)),
    (3, (45, 35)), (3, (50, 40)), (4, (55, 40)), (4, (60, 45)),
)
ELEMENT_ITEMS = {
    "fh": ("juanshan", "cuishan", "jinsishan", "yushan", "xianmenshan", "beihuifengshan"),
    "ds": ("zhuojiu", "qingjiu", "baimozhijiu", "lingshanquan", "bawanglei", "mulanzhuilu"),
    "yy": ("tongjing", "liubojing", "liujinjing", "baoshijing", "shuijing", "xinghanjing"),
}
EXPERIENCE_REWARDS = ((25, 0), (25, 2), (30, 3), (40, 4), (50, 5), (65, 6), (85, 8), (100, 9))


class HubError(RuntimeError):
    def __init__(self, method: str, status: int, code: str | None):
        self.status = status
        message = CONFLICT_MESSAGES.get(code)
        if message is None:
            message = {
                0: "请求超时或连接失败",
                401: "连接码无效或已失效",
                403: "连接码缺少权限或账号绑定不符",
                409: "计划或批次状态已变化",
                422: "计划条目或剩余次数已变化",
            }.get(status, f"HTTP {status}")
        super().__init__(f"YuanHub {method} 请求未成功，{message}")


def _development_base_url() -> str | None:
    value = os.getenv(DEV_BASE_ENV)
    if value is None:
        return None
    try:
        parsed = urlsplit(value)
        host, port = parsed.hostname, parsed.port
        if (
            parsed.scheme in ("http", "https")
            and host is not None
            and parsed.username is None and parsed.password is None
            and not any(char in value for char in "?#\\")
            and not any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value)
        ):
            address = None if host == "localhost" else IPv4Address(host)
            if address is None or any(address in network for network in DEV_NETWORKS):
                origin = f"{parsed.scheme}://{host}" + (f":{port}" if port is not None else "")
                return origin + parsed.path.rstrip("/")
    except ValueError:
        pass
    logger.warning(f"忽略无效的 {DEV_BASE_ENV}，开发地址须为 localhost 或允许的本地 IPv4 HTTP(S) 地址")
    return None


class TrainingHub:
    def __init__(self, context: Context):
        node = context.get_node_data(AUTH_NODE_NAME) or {}
        config = node.get("attach") or {}
        token = configured_upload_token(config)
        if not isinstance(token, str) or token.strip() in ("", "{token}"):
            raise ValueError(TOKEN_REQUIRED_HINT)
        token = token.strip()
        if any(not 33 <= ord(char) <= 126 for char in token):
            raise ValueError("YuanHub 连接码格式无效，请重新复制")
        base_url = _development_base_url()
        self.dev_key = None
        handlers = [_NoRedirect(), request.HTTPSHandler(context=create_https_context())]
        if base_url is not None:
            self.dev_key = f"dev-{uuid.uuid5(uuid.NAMESPACE_URL, base_url).hex[:12]}"
            handlers.append(request.ProxyHandler({}))
            logger.info(f"正在使用开发地址 {base_url}")
        else:
            base_url = config.get("base_url", DEFAULT_BASE_URL)
            if not isinstance(base_url, str) or not trusted_base(base_url):
                raise ValueError("YuanHub 历练仅支持受信任的 HTTPS 服务地址")
        self.settings = UploadSettings(AUTO_UPLOAD_MODE, token, base_url.rstrip("/"))
        self.opener = request.build_opener(*handlers)

    def call(self, method: str, path: str, body: dict | None = None):
        req = request.Request(
            self.settings.base_url + path,
            data=json.dumps(body).encode("utf-8") if body is not None else None,
            headers={"Authorization": f"Bearer {self.settings.token}",
                     "Accept": "application/json", "Content-Type": "application/json"},
            method=method,
        )
        for attempt in range(2):
            try:
                try:
                    response = self.opener.open(req, timeout=10)
                except error.HTTPError as exc:
                    response = exc
                with response:
                    status = response.getcode()
                    raw = response.read(MAX_RESPONSE + 1)
            except (OSError, HTTPException):
                status, raw = 0, b""

            payload = None
            if raw and len(raw) <= MAX_RESPONSE:
                try:
                    payload = json.loads(raw)
                except (ValueError, UnicodeError):
                    pass
            if isinstance(payload, dict):
                api_status = payload.get("statusCode", payload.get("status_code"))
                if 200 <= status < 300 and type(api_status) is int and api_status >= 400:
                    status = api_status
            if 200 <= status < 300:
                if raw and not isinstance(payload, dict):
                    raise ValueError("YuanHub 响应不是有效的 JSON 对象")
                return payload
            if attempt == 0 and (status in (0, 408) or 500 <= status < 600):
                _retry_wait(attempt)
                continue
            error_body = payload if isinstance(payload, dict) else {}
            code = next((value.get("code") for value in (error_body.get("error"), error_body.get("data"), error_body)
                         if isinstance(value, dict) and isinstance(value.get("code"), str)), None)
            if code not in CONFLICT_MESSAGES and isinstance(error_body.get("message"), str):
                code = error_body["message"]
            raise HubError(method, status, code)

    def claim(self, body: dict) -> None:
        response = self.call("POST", BATCH_PATH, body) or {}
        batch = response.get("data", response)
        if not isinstance(batch, dict) or batch.get("status") != "claimed" or any(
            batch.get(key) != body[key] for key in ("execution_id", "instance_id", "group_id", "stage_level", "runs")
        ):
            raise ValueError("YuanHub 返回的领取批次与本地请求不一致")


@contextmanager
def _instance_journal(context: Context, dev_key: str | None):
    device = context.tasker.controller.uuid
    if not device:
        raise ValueError("无法识别当前游戏设备，请连接本实例设备后重试")
    instance_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"maayuan-training:{platform.node()}:{REPO_ROOT}:{device}"))
    PENDING_DIR.mkdir(parents=True, exist_ok=True)
    with (PENDING_DIR / f"{instance_id}.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("这个游戏设备已有 MaaYuan 历练任务在运行") from None
        journal_dir = PENDING_DIR / dev_key if dev_key else PENDING_DIR
        journal_dir.mkdir(exist_ok=True)
        yield instance_id, journal_dir / f"{instance_id}.json"


def _save_pending(path: Path, pending: dict) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(pending, file, ensure_ascii=False)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def _claim_pending(hub: TrainingHub, path: Path, body: dict) -> None:
    try:
        hub.claim(body)
    except HubError as exc:
        if exc.status in (409, 422):
            # 同一请求会返回原批次，明确的业务拒绝表示这次没有领到批次。
            path.unlink()
        raise


def _fixed_reward_plan(stage: TrainingStage) -> FixedRewardPlan:
    if stage.group == "experience":
        ids = ("bingshucanjuan", "bingshuquanjuan")
        counts = EXPERIENCE_REWARDS[stage.level - 1]
        channel = "历练-经验"
    else:
        start, counts = ELEMENT_REWARDS[stage.level - 1]
        ids = ELEMENT_ITEMS[stage.group][start:]
        channel = f"历练-{ELEMENT_GROUPS[stage.group]}"
    return FixedRewardPlan(channel, 1, tuple((item, count) for item, count in zip(ids, counts) if count))


def _save_result(path: Path, pending: dict, status: str, actual_runs: int, plan: FixedRewardPlan | None = None) -> None:
    pending["phase"] = "result_known"
    pending["result"] = {"status": status, "actual_runs": actual_runs}
    if plan is not None:
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        rewards = build_fixed_reward_results(replace(plan, sweep_count=actual_runs), _item_names())
        pending["inventory"] = build_exchange_document(
            rewards, pending["claim"]["execution_id"], timestamp, timestamp,
            plan.acquisition_channel, "reward_delta", None, pending["account_id"],
        )
    _save_pending(path, pending)


def _send_result(hub: TrainingHub, path: Path, pending: dict) -> bool:
    claim, result = pending["claim"], pending["result"]
    execution = claim["execution_id"]
    if str(uuid.UUID(execution)) != execution:
        raise ValueError("本地批次编号格式错误")
    conflict = False
    try:
        hub.call("PUT", f"{BATCH_PATH}/{execution}/result", result)
    except HubError as exc:
        if exc.status != 409:
            raise
        conflict = True
        logger.warning("YuanHub 已有不同的批次结果，请在网页核对")

    if result["status"] == "completed":
        suffix = f"-{hub.dev_key}" if hub.dev_key else ""
        report_path = REPO_ROOT / f"DailyRewards-历练-{pending['account_id']}-{claim['instance_id'][:8]}{suffix}.txt"
        document = pending["inventory"]
        append_inventory_report(report_path, document, "等待自动上报", skip_existing=True)
        try:
            uploaded = upload_inventory_document(document, hub.settings, opener=hub.opener)
            note = "自动上报失败，可手动导入本地报告" if conflict else "自动上报失败，将在下次任务启动时重试"
            try:
                update_upload_status(report_path, f"myshare:{execution}", "自动上报成功" if uploaded.success else note)
            except (ValueError, OSError) as exc:
                logger.warning(f"无法更新本地历练报告的上报状态，{exc}")
            if not uploaded.success:
                if not conflict:
                    raise HubError("库存上报", uploaded.status_code or 0, None)
                logger.warning(f"库存自动上报失败，{inventory_recovery_hint(uploaded)}。报告 {report_path}")
        finally:
            if conflict:
                path.unlink()
    if result["status"] != "completed" or not conflict:
        path.unlink()
    if conflict:
        return False
    if result["status"] == "uncertain":
        logger.warning("扫荡结果待确认，请在 YuanHub「培养储备」核对该批次")
        return False
    return True


def _recover_pending(hub: TrainingHub, path: Path, instance_id: str, account_id: str) -> bool:
    if not path.exists():
        return True
    pending = json.loads(path.read_text(encoding="utf-8"))
    claim = pending["claim"]
    if pending["account_id"] != account_id or claim["instance_id"] != instance_id:
        raise ValueError("本实例有其他账号的待回报批次，请恢复原账号连接码后重试")
    logger.info(f"补报上次 YuanHub 历练批次 {claim['execution_id']}")
    phase = pending["phase"]
    if phase == "claiming":
        _claim_pending(hub, path, claim)
    if phase in ("claiming", "claimed"):
        _save_result(path, pending, "not_started", 0)
    elif phase == "sweep_clicked":
        _save_result(path, pending, "uncertain", 0)
    elif phase != "result_known":
        raise ValueError("本地历练批次阶段无法恢复")
    return _send_result(hub, path, pending)


def _execute_plan(
    context: Context, hub: TrainingHub, path: Path, instance_id: str, account_id: str, *, dry_run: bool,
) -> None:
    response = hub.call("GET", RUN_PATH)
    data = response.get("data") if isinstance(response, dict) else None
    if not isinstance(data, dict):
        raise ValueError("无法读取 YuanHub 历练计划")
    run = data.get("run")
    if run is None or run["status"] in ("completed", "cancelled"):
        logger.info("YuanHub 当前没有进行中的历练计划")
        return
    if run["status"] != "active" or not isinstance(run["run_id"], str) or not run["run_id"]:
        raise ValueError("YuanHub 历练计划状态无效")
    if run.get("open_batch") is not None:
        logger.warning(CONFLICT_MESSAGES["batch_in_progress"])
        return

    visited_stage = False
    previous_sweeps: dict[str, tuple[int, int]] = {}
    for entry in run["entries"]:
        if context.tasker.stopping:
            return
        group, level = entry["group_id"], entry["stage_level"]
        limit = len(EXPERIENCE_LEVELS) if group == "experience" else len(ELEMENT_LEVELS)
        if (group != "experience" and group not in ELEMENT_GROUPS) or type(level) is not int or not 1 <= level <= limit:
            raise ValueError("YuanHub 历练条目包含无效的组别或层数")
        planned, completed = entry["planned_runs"], entry["completed_runs"]
        if type(planned) is not int or type(completed) is not int or not 0 <= completed <= planned:
            raise ValueError("YuanHub 历练条目次数无效")
        if completed == planned:
            continue

        stage = TrainingStage(group, level)
        plan = _fixed_reward_plan(stage)
        build_fixed_reward_results(plan, _item_names())
        if visited_stage:
            return_to_training_list(context)
        visited_stage = True
        try:
            state = open_training_stage(context, stage)
            remaining, available = read_training_allowance(context, stage) if state == stage.setup_node else (0, 0)
        except SweepError as exc:
            logger.warning(f"跳过{stage.label}，未能确认本次可扫荡次数，{exc}")
            continue

        if state == STAMINA_POPUP:
            logger.info("体力不足，结束 YuanHub 历练任务")
            return
        previous = previous_sweeps.pop(group, None)
        if previous is not None:
            previous_remaining, previous_actual = previous
            observed = previous_remaining - remaining
            if observed != previous_actual:
                logger.warning(f"{stage.label}所属历练的剩余次数减少了 {observed} 次，上批已回报 {previous_actual} 次")
        if remaining == 0:
            logger.info(f"{stage.label}今日剩余次数为 0，跳过")
            continue
        if available == 0:
            logger.info("体力不足，结束 YuanHub 历练任务")
            return

        runs = min(planned - completed, 6, available)
        body = {"run_id": run["run_id"], "execution_id": str(uuid.uuid4()), "instance_id": instance_id,
                "group_id": group, "stage_level": level, "runs": runs}
        pending = {"account_id": account_id, "phase": "claiming", "claim": body}
        _save_pending(path, pending)
        _claim_pending(hub, path, body)
        pending["phase"] = "claimed"
        _save_pending(path, pending)
        if dry_run:
            logger.info(f"【演练】已领取{stage.label} {runs} 次，正在核对扫荡按钮")

        try:
            start_box = prepare_training_sweep(context, stage, available, runs)
        except SweepError:
            if dry_run and context.tasker.stopping:
                return
            _save_result(path, pending, "not_started", 0)
            if _send_result(hub, path, pending):
                raise
            return
        if dry_run:
            if context.tasker.stopping:
                return
            _save_result(path, pending, "not_started", 0)
            if not _send_result(hub, path, pending):
                return
            logger.info(f"【演练】{stage.label}已确认 {runs} 次和开始扫荡按钮，已归还批次")
            continue

        pending["phase"] = "sweep_clicked"
        _save_pending(path, pending)
        try:
            actual, stamina_short = execute_training_sweep(context, start_box, runs)
        except SweepError as exc:
            logger.warning(f"{stage.label}的实际扫荡次数待确认，{exc}")
            _save_result(path, pending, "uncertain", 0)
            _send_result(hub, path, pending)
            return

        if actual:
            _save_result(path, pending, "completed", actual, plan)
        else:
            _save_result(path, pending, "not_started", 0)
        if not _send_result(hub, path, pending):
            return
        if actual:
            previous_sweeps[group] = (remaining, actual)
            logger.info(f"{stage.label}已扫荡 {actual} 次，YuanHub 计划和库存已更新")
        else:
            logger.info(f"{stage.label}未执行扫荡，已归还批次")
        if stamina_short:
            logger.info("体力不足，结束 YuanHub 历练任务")
            return

    if visited_stage and not context.tasker.stopping:
        try:
            return_to_training_list(context)
        except SweepError as exc:
            logger.warning(str(exc))


@AgentServer.custom_action("YuanHubTrainingRun")
class YuanHubTrainingRun(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        try:
            dry_run = _parse_params(argv.custom_action_param).get("dry_run", False)
            if not isinstance(dry_run, bool):
                raise ValueError("只演练、不扫荡的选项值无效")
            if dry_run:
                logger.info("【演练】将检查计划和扫荡按钮，归还本次领取的批次")
            hub = TrainingHub(context)
            with _instance_journal(context, hub.dev_key) as (instance_id, path):
                account = _parse_bound_account(json.dumps(hub.call("GET", ACCOUNT_PATH)))
                if _recover_pending(hub, path, instance_id, account.id):
                    _execute_plan(context, hub, path, instance_id, account.id, dry_run=dry_run)
            return CustomAction.RunResult(success=True)
        except (ValueError, RuntimeError, OSError) as exc:
            logger.warning(f"YuanHub 历练任务已结束，{exc}")
        except (KeyError, TypeError) as exc:
            logger.warning(f"YuanHub 历练任务已结束，计划或本地批次格式无效（{type(exc).__name__}）")
        return CustomAction.RunResult(success=False)
