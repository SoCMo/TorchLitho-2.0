# SOC-12 远程工作树分派验收

本轮走 Codex 读取 Linear、Orca 创建原生远端工作树、DeepSeek 在远端终端执行、
Codex 复核后写回 Linear 的链路。无需将 Linear 密钥交给远程执行器。
Orca 自带的 Linear 客户端未单独登录，未启用自动轮询或 webhook。

## 验收证据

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
