# 四组 Harness 对比实验

从 [api.py](api.py) 的 `Experiment` 开始读。它只负责阶段顺序、输入和产物。CLI 和 [Colab](../../notebooks/harness_l4.ipynb) 都调用这组函数。新实验建立独立目录，保留上一批的代码、冻结基线和记录。

## 小额真实 API 验证

[DeepSeek CPU Notebook](../../notebooks/deepseek_cpu.ipynb) 使用 Colab 机密 `DEEPSEEK_API_KEY` 和临时随机标记。每次完整执行最多发出 11 次付费模型请求。R0 解析原生提案，官方 FreeHand 用 Bash 读取临时文件，G6 总控申请采样并派单，算子读取临时源码后提交原生 PatchRequest，总控核对 CPU 模拟回执并结束。脚本按实际 usage 结算。实测代码位于 [checks/live_api.py](checks/live_api.py)。

仅在需要真实服务验证时运行。此步骤不加载引擎或权重，也不替代 L4 预跑。首次授权超时且尚未发起请求时可重跑第二单元。如果已经产生记录，先用第三单元保存归档。每次独立实测使用新工作目录。

## 如何运行

准备一张独占的 NVIDIA L4、Linux、Python 3.11 及以上版本、Git 和匹配本机 CUDA 的 vLLM 0.19.1。实验需要独立可丢弃的运行环境。宿主须有权限为每个 FreeHand 会话分配临时 UID。不要在共享生产机上以 root 运行模型生成的代码。运行目录不要放在源码树里。一个控制器进程同时只运行一组，避免环境和 GPU 冲突。

在仓库根目录安装依赖。FreeHand 复用控制器的 Python。Colab 先用 --no-deps 安装固定版 FreeHand，再根据包元数据补齐缺失项，复用现有依赖版本。下面的独立 Linux 命令用 --target 安装完整依赖。两种方式都只为 CLI 子进程设置模块搜索路径。临时用户需要对这个目录和解释器有读取、遍历权限，不能有写权限。每次更换版本时选择空目录。

```bash
python -m pip install -r experiments/harness/requirements.txt
export RSI_FREEHAND_PACKAGES=/opt/redrsi-freehand
python -m pip install --target "$RSI_FREEHAND_PACKAGES" -r experiments/harness/requirements-freehand.txt
```

从安全凭据存储设置 `DEEPSEEK_API_KEY`。只在预跑和正式搜索中读取。先确认模型路径、GPU 和 API 服务可用。下例从仓库根目录运行，模型缓存可以复用，批次目录要选新的路径。

```python
import os
from pathlib import Path
from experiments.harness.api import Experiment, download_model

model = download_model(Path("/data/models"))
run = Experiment(Path("/data/runs/l4-001"), model)
baseline_sha = run.bootstrap()
run.pilot(os.environ["DEEPSEEK_API_KEY"])
run.search(os.environ["DEEPSEEK_API_KEY"])
report = run.retest()
```

可以从不同进程调用各阶段。比如复测时使用同一个模型目录和批次目录，执行 `python -m experiments.harness retest --batch /data/runs/l4-001 --model <模型快照目录>`。查看全部参数用 `python -m experiments.harness --help`。

| 阶段 | 工作 | 成功后检查 |
|---|---|---|
| bootstrap | 锁定环境、参考精度、图回放和五轮中位数 | protocol.json、bootstrap/reference_pack.json、baseline_pack.json |
| pilot | 真实工具链冒烟和四组小预算预跑 | pilot_ok.json |
| search | 每组以 600 万 Token 为停止阈值，冻结采纳版本 | 各组 shared_board.json、frozen.json、conversations.zip |
| retest | 从冻结版本独立启动引擎，测五轮和两种泛化负载 | ablation_result.json、report.html、results.zip |

## 一次候选如何进入评测

1. [config.py](config.py) 定义模型、负载、版本和预算。每个阶段核对代码摘要、设备和模型版本。[evaluation/controller.py](evaluation/controller.py) 将参数交给原生 [run_foreground](../../redrsi_serve/run.py)。它不启动第二个控制器，不接管 Notebook 的信号和 PID。
2. [gateway](gateway) 负责本地 API 代理、协议和计量。上游密钥只供网关访问。会话得到本机短期凭据。并发请求只预留输出上限，计费读取响应 usage。缺失时停止该组，末次和并发在途请求可能使实际值超过阈值。
3. R0 直接调原生调度器。外部 Agent 通过 [agents/inbox.py](agents/inbox.py) 查看已提交源码快照，提交微测或候选。[candidate.py](agents/candidate.py) 将请求转换为 PatchRequest。只有原生调度器能派发 GPU 工作，校验精度，并提交或回滚。
4. [agents/receipts.py](agents/receipts.py) 跟踪请求 ID 到最终回执。预算关闭后停止新模型请求，已接收的外部候选可继续评测。对话归档使用 [history.py](history.py) 的脱敏和票号校验，仍包含源码和可见对话，禁止公开上传。
5. [evaluation/retest.py](evaluation/retest.py) 只依赖冻结产物和引擎。[reporting](reporting) 汇总所有组共同到达的检查点、实际漂移和独立复测。

| 组 | 实现入口 | 并发和分工 |
|---|---|---|
| R0 | [原生调度](../../redrsi_serve/orchestration/scheduler.py) | 动态团队、原生工作流 |
| E12 | [FreeHand 团队](agents/freehand/team.py) | 调度、模型层、注意力和图执行各 3 名专家，共享黑板 |
| G1 | 同一 FreeHand 适配器 | 单会话 |
| G6 | [Swarm 团队](agents/swarm/team.py) | [总控](agents/swarm/host.py) 按事件规划研究，初始并发最多 4 名算子，最多扩到 11 名。[admission.py](agents/swarm/admission.py) 校验计划并去重 |

总控接收当前版本的运行状态、最近的 Profiling 证据、任务和回执，使用 plan 工具批量分配任务、取消、调整并发、申请采样或结束。采样申请由原生 GPU 线程合并，在评测窗口外执行。总控预算目标为组内 10%，队列不足时可共享余量。budget.json 的 role_tokens 记录实际用量。算子可提交启动配置或源码编辑，拒绝后允许基于回执修正一次。新版本会取消旧任务，已提交票据继续等待原生裁决。只有原生调度器能采纳或回滚。没有常驻审核者或择优角色。

G6 的调度代码直接调用 [OpenAI Swarm](https://github.com/openai/swarm/tree/6af0b4caf37dca4526dfd98e9fbd8ce36e7eeb22)，仅提供限定工具。上游代码及 MIT 许可证在 vendor 下。[FreeHand](https://github.com/microsoft/FreeHand/tree/6c7f58f374badb8b1636b99f519088097da3039f) 需要 Bash，使用独立低权限 CLI。vLLM 仍由原生引擎管理服务生命周期。修改分工只看 agents，修改模型协议只看 gateway，增加报表字段只看 reporting。禁止使 redrsi_serve 反向导入实验模块。

## 排错与验证

- 先看原始异常、运行目录和引擎日志末尾。FreeHand 出错时关注会话名、退出状态和脱敏 stderr。预算及上游拒绝看 budget_events.jsonl 和 api.jsonl。引擎日志只在本地查看，分享前移除凭据和原始推理信息。
- 用 req_id 串联 events.jsonl、scheduler_events.jsonl、attempts.jsonl 和共享看板。已提交、实际派发和最终采纳是三个不同事件。
- 失败后检查已有产物，禁止用重复运行覆盖失败记录。发生版本变更时使用新目录重新冻结基线。
- 代码验证与实验执行分开。开发环境从仓库根目录运行下列命令，Notebook 不包含这些检查。

```bash
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export NVIDIA_VISIBLE_DEVICES=void ASCEND_RT_VISIBLE_DEVICES='' PYTHONPATH=.
python3 -m unittest discover -s tests
./redrsi-serve demo --once
```

原生检查通过后可以继续验证实验适配层。以下命令在独立的临时目录安装依赖，模拟模型回复，不下载模型权重，不需要 API 密钥。安装依赖需要访问 PyPI 和 GitHub。

```bash
sandbox=$(mktemp -d)
export RSI_FREEHAND_PACKAGES="$sandbox/freehand"
python3 -m pip install --target "$sandbox/control" -r experiments/harness/requirements-control.txt
python3 -m pip install --target "$RSI_FREEHAND_PACKAGES" -r experiments/harness/requirements-freehand.txt
export PYTHONPATH=".:$sandbox/control"
python3 -m experiments.harness.checks.contracts
python3 -m experiments.harness.checks.flow
python3 -m experiments.harness.checks.integration
python3 -m experiments.harness.checks.swarm
python3 -m experiments.harness.checks.freehand
```
