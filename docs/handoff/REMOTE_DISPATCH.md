# 个人服务器上的 DeepSeek 任务怎样提交和恢复？（SOC-12、SOC-13）

**只在个人 Linux 服务器上使用。公司离线测试不需要这些步骤。** 不发送公司代码、版图、内部路径或凭据。这里只让 DeepSeek 读代码并给意见，修改、测试和提交由 Codex 另行处理。

| 工具 | 分工 |
|---|---|
| Linear | 保存任务要求和验收结论。SOC-13 是一个工单编号 |
| Orca | 打开远端独立工作目录，避免多个任务改动同一份文件 |
| Codex | 读工单、检查要交给模型的内容、复核结果 |
| DSH | DeepSeek 的命令行工具，执行一次只读审阅 |
| systemd 用户服务 | 在服务器上运行任务，提交端断开后可继续执行 |

已经有远端环境时直接看下文的“提交一次审阅”。最后两节是历史验证记录，无需为了日常使用主动断线。

## 连接方式和验收记录

无需将 Linear 密钥交给远程执行器。
Orca 自带的 Linear 客户端未单独登录，未启用自动轮询或 webhook。

### 已验证的连接

- Linux x64 使用与桌面版本一致的 Orca Server 1.4.322 完整发行包。
  仅绑定回环地址，通过 SSH 端口转发连接。独立 CLI 文件不包含完整服务端。
- 从 Linear 读取 SOC-12 后，通过配对环境执行 worktree create，
  使用 --linear-issue SOC-12、--setup skip 和独立分支 task/SOC-12。
- worktree show 返回 linkedLinearIssue 为 SOC-12，linkedItems 提供方为 linear。
- 远程终端的 DeepSeek 只读查询返回 task/SOC-12、1074cda 和 15 个根目录测试文件。
  另用 Git 核对三项结果一致，工作树无改动。文件数不代表通过的测试数。

## 恢复与使用边界

本地用 orca environment list 确认配对，再用 orca repo list --environment 环境名
确认远端实际可达。主机列表里的 SSH 别名与配对环境是两种入口。
SSH 隧道断开时先检查远端服务与回环监听，再恢复本机端口转发，不要重复分派。
本轮采用临时用户服务，尚未证明重启后可自动恢复。
只给执行器传经过检视的任务内容，不把工单文本直接拼入终端命令。
配对码、凭据、主机地址及终端原始日志不得纳入版本库。

## 提交一次审阅

提交时在同一文件系统的临时目录写齐请求、初始事件和状态，随后原子重命名。
发布前中断可用原键重新提交。若已发布但服务未启动，先查 status，再对 interrupted
任务执行 retry。旧脚本遗留的缺失状态文件的目录需人工核对，不自动覆盖。

仅用于个人 Linux 主机的隔离工作树。需 Python 3.10+、systemd 用户管理器、
已登录的 DSH 及其本地账号配置。不要上传内部资料。禁止将未审核的工单文本直接传给模型。
在 task/SOC-13 分支执行下列示例，其他工单替换编号。每次新任务使用新的后缀。

    printf '%s' 'Read only. Summarize the recovery test.' | python3 review_job.py submit SOC-13-example
    python3 review_job.py status SOC-13-example

第二条命令只查状态，重复查询不会重复派单。返回值依次是任务状态、尝试次数和系统服务状态。例如 `done 1 inactive` 表示第一次运行已退出，服务当前没有运行。

| 任务状态 | 应该怎么做 |
|---|---|
| starting / running | 正在启动或运行，稍后再查。只有确定不要结果时才取消 |
| done | 打开任务目录里的 `result-1.txt` 复核内容。若是第 2 次成功，读 `result-2.txt` |
| failed / interrupted | 先查日志，排除故障后才可重试 |
| cancelled | 已取消，不能用原键重试 |

**仅在明确要停止时执行** `python3 review_job.py cancel SOC-13-example`。

**仅在失败或中断且原因已排除时执行** `python3 review_job.py retry SOC-13-example`。

取消仅对启动中或运行中的任务生效，失败或中断后才允许显式重试，
最多三次尝试。每次运行上限 600 秒。无自动轮询、定时触发、自动提交或推送。
运行前复核分支与提交，未跟踪文件不受提交校验保护。只使用可信工作树。
DSH 采用只读模式和禁止交互批准的配置。只读模式不等于网络隔离。
按工单键去重，不识别不同键下的相同内容。done 仅代表进程成功退出，仍需独立复核。

状态目录为 ~/.local/state/litho-jobs/任务键。事件日志只含状态、时间和尝试次数，
请求和每次结果单独保存在私有文件中，可能包含敏感内容，不提交到 Git。
如连接中断，先查 status。未找到活动单元时会将遗留运行状态标记为 interrupted。
同一键的并发提交通过文件锁串行化，不能绕过已完成或已取消状态。

### 验证范围

- 在配对的 Orca 远端工作树运行 python3 check_review_job.py。该命令仅用测试进程，
  不调用模型。实测失败重试、成功去重、运行中拒绝重试、SIGKILL 中断识别、
  重新执行后取消、取消后拒绝重试及事件日志结构和权限均通过。
- 用实际 DSH 提交只读核查，提交端 SSH 在 running 时退出。新 SSH 连接读到
  done 和正确的 KILL、cancelled 2 inactive。错配工单分支被拒绝。无活动测试单元遗留。
- 服务由远端用户管理器托管，不要求提交客户端保持连接。测试期间其他会话仍可能在线。
  第一轮未启用 linger，最后活动登录退出后的验证见下文。

### 最后活动登录退出验收（通过）

linger 让用户退出登录后，系统仍保留该用户的服务管理器。经授权在个人服务器启用用户级 linger，验收后保留 Linger=yes。
临时断开 Orca SSH 转发，保留已有 closing 会话及其进程。SOC-13-linger1 的
offline.json 记录连续 20.42 秒未观察到活动登录，随后实际执行 DSH 核查。
执行阶段采样 15 次，耗时 7.56 秒，结果 verified。events.jsonl 显示首次尝试
依次进入 starting、running、done。模型返回 SOC13_OFFLINE 和 KILL，
与 check_review_job.py 的中断测试一致。恢复转发后确认 Orca 服务 active，
通过配对环境的 repo list 重新读到 TorchLitho-2.0。

check_logout.py 只用于 Linux 的 task/SOC-13 独立工作树。需要先确认用户管理器能够在退出登录后维持，
并取得连接维护窗口。探针不会修改登录策略，也不会断开任何其他用户的连接。
需从远端独立的用户服务运行，传入新的 SOC-13 任务键。它最多等待 180 秒，
只有 logind 连续采样 20 秒未发现该用户活动登录时才发起一次真实的只读 DSH 核查。
已进入 closing 的旧会话不计作活动登录。执行期间检测到新登录即不签发通过记录。
结果保存在对应任务目录的 offline.json。必须一起核查事件历史、模型返回和重新连接结果。
验证对象是最后一个活动登录退出后的任务，不覆盖机器重启。采样无法发现采样间隔内的瞬时连接。

python -m unittest test_logout 只运行模拟场景。测试通过不能替代真实断线验收。


[返回中文目录](../README.md)
