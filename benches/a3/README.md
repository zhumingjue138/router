# A3 experiment kits: colocated workers and disaggregated P/D

这两个独立脚本包用于对比 Program+KV（`both`）和官方一致性 hash。本文是
2026-12-11 的发布入口；各包内带日期的说明、源码版本凭据和离线测试记录予以保留。

**这个分支用于保存实验脚本。实际测量的 Router 由包内构建器按固定提交单独构建，
不使用本分支 HEAD 编译出的 Router 代替。** 两套配置都要求已经安装并打好补丁的
vLLM 0.32.0 / vLLM Ascend 环境，控制器不会重装覆盖镜像里的 editable 源码。

| 项目 | 双混部 worker | P/D 分离（v6） |
| --- | --- | --- |
| 脚本包 | [a3-colocated-two-workers](a3-colocated-two-workers/README.txt) | [a3-pd-two-routers](a3-pd-two-routers/README.txt) |
| 完整步骤 | [STEP-BY-STEP.txt](a3-colocated-two-workers/STEP-BY-STEP.txt) | [STEP-BY-STEP.txt](a3-pd-two-routers/STEP-BY-STEP.txt) |
| 112 | 一个完整 TP4 / DP4 混部服务 | Prefill DP4 / PCP4 / TP1 |
| 113 | 一个完整 TP4 / DP4 混部服务 | Decode DP16 / TP1 |
| Router 目标 | 两个基础地址，各 4 个 DP，共 8 个目标 | 4 个 P 与 16 个 D 目标 |
| 跨机 KV 张量传输 | 无；每台独立完成 Prefill 和 Decode | 有；当前 worker 配置使用 Mooncake Hybrid Connector |
| 主入口 | `run_matrix.py` | `run_pd_matrix.py` |
| 结果根目录 | `$BLOG_ROOT/agentx-a3/colocated-two-workers` | `$BLOG_ROOT/agentx-a3/pd-two-routers` |

默认模型为 `/home/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8`，服务名 `dsv41`。
默认两台机器各使用 16 个 NPU 设备，容器均为 `router-blog-fix2`，业务 IP 为
`10.145.22.112` / `10.145.22.113`，网卡为 `enp196s0f0`。这些是可编辑的部署样例，
以各包的 `matrix.json`、实际启动命令和运行产物为准。

## 版本和前提

- `both`：`LiangTengwen/router` 固定到
  `52b3662db41b68275e174bc66e7291fe8da76e28`，版本字符串为 `0.1.17`。
- `consistent_hash`：官方 `vllm-project/router` 的 `v0.1.15`，提交
  `1fbcde7443d75b36befb61bc081f64c2a1f13a4b`。
- worker：vLLM `0.32.0`、匹配的 Ascend 环境、已应用所需 backport 并重建 Rust frontend；
  CLI 必须提供 `--grpc-port` 和 `--enable-prefill-progress`。
- 112 客户端：`agentx-harness==1.0.14`、`transformers==5.19.0`。
- 默认 AgentX 路径：`/usr/local/python3.12.16/bin/agentx`，填实际路径到 `matrix.json`。
- 宿主机和容器看到相同的部署绝对路径；两台容器均采用 host network，挂载模型和部署目录，
  映射全部所需 Ascend 设备。112 宿主机通过免密 SSH 控制 113 宿主机，再执行 `docker exec`。
- 矩阵控制器在 **112 宿主机**运行；worker、Router、AgentX 在容器内运行。

固定提交、来源链接和各阶段参数详见两个包的 `SOURCE-PINS.json` 与 `STEP-BY-STEP.txt`。
本目录不附带模型、证书、SSH 密钥、容器镜像或可执行二进制。

## 从仓库部署

克隆此个人分支：

```bash
git clone --branch a3-experiment-kits --single-branch \
  https://github.com/zhumingjue138/router.git "$HOME/router-a3-recipes"
export RECIPES="$HOME/router-a3-recipes/benches/a3"
```

在 112 宿主机选定真实的部署父目录。以下操作针对尚无同名脚本包的新目录；
已有运行中的包时，保留它并另选部署目录。

```bash
export BLOG_ROOT="/home/USER/router-blog"
mkdir -p "$BLOG_ROOT"
cp -a "$RECIPES/a3-colocated-two-workers" "$BLOG_ROOT/"
cp -a "$RECIPES/a3-pd-two-routers" "$BLOG_ROOT/"

ssh -p 22 -o BatchMode=yes root@10.145.22.113 true
scp -P 22 -r \
  "$BLOG_ROOT/a3-colocated-two-workers" \
  "$BLOG_ROOT/a3-pd-two-routers" \
  "root@10.145.22.113:$BLOG_ROOT/"
```

把 `USER` 换成实际目录；该目录必须已挂载到两台容器。修改 IP、网卡、容器名、模型或
客户端路径后，同步两台的脚本。两台使用的代码须一致。
不要直接在 `benches/a3` 内启动矩阵：包按部署父目录查找 Router 快照和存放结果。

先校验复制后的文件，再阅读目标包的完整步骤：

```bash
(cd "$BLOG_ROOT/a3-colocated-two-workers" && sha256sum -c SHA256SUMS)
(cd "$BLOG_ROOT/a3-pd-two-routers" && sha256sum -c SHA256SUMS)
```

构建 Router 要在 **112 容器**内执行。已有与提交、SHA256 凭据匹配的 v6 快照时，混部包
可以复用 `router-pd-bins`；缺少快照时按各包的 `build_routers.py` 步骤构建。
两种 Router 都需要二进制旁的 `.json` 构建凭据，不能只依据 `--version` 判断个人分支版本。

## 双混部：业务端口和首次验证

112 的 Router 必须能访问 113 的 HTTP `8900`、gRPC `18590`、KV 事件
`23500-23503`、重放 `23510-23513`。混部跨机传的是请求、响应、指标和缓存元数据，
不在两机之间复制 KV 张量；机内 TP / EP 通信仍需正常。

2026-12-11 的一次 warmup 失败记录显示，Router 访问远端 `18590` 发生连接错误；
113 当时只开放 `8900` 等端口，没有对应 gRPC / KV 事件放行。以下是限定来源为 112 的配置。
在 **113 宿主机**执行；同时写运行时和永久配置，无需 reload：

```bash
MIX_ZONE="$(sudo firewall-cmd --get-zone-of-interface=enp196s0f0)"
for MIX_PORT in 8900 18590 23500-23503 23510-23513; do
  MIX_RULE="rule family=\"ipv4\" source address=\"10.145.22.112/32\" port port=\"$MIX_PORT\" protocol=\"tcp\" accept"
  sudo firewall-cmd --zone="$MIX_ZONE" --add-rich-rule="$MIX_RULE"
  sudo firewall-cmd --permanent --zone="$MIX_ZONE" --add-rich-rule="$MIX_RULE"
done
sudo firewall-cmd --zone="$MIX_ZONE" --list-rich-rules
```

worker 停止后，端口拒绝连接不能用来判断运行时 gRPC 健康。启动检查中 worker 本机端口
可连，也不能替代从 112 容器检查远端 gRPC。先在 **112 宿主机**跑真实请求探针：

```bash
python3 -u "$BLOG_ROOT/a3-colocated-two-workers/run_matrix.py" \
  --arms both consistent_hash --concurrencies 8 --probe-only
```

两组应为 `probe_passed`。它要求 8 个健康 DP 目标、两台 worker 都收到成功请求，且
`both` 出现 Program transitions 和实际 KV placement hit。它不声称每个 DP rank 都有流量。
`--startup-check-only` 没有发送真实模型请求，不能替代这个探针。

## P/D 分离：先验证跨机 KV 传输

v6 的 Prefill / Decode 使用不同部署参数，不能沿用混部的两条 worker 命令。
P/D 的业务、事件、握手和动态 RPC 端口以
[分离包步骤第 2 节](a3-pd-two-routers/STEP-BY-STEP.txt)为准。

**业务 TCP 端口放通不代表跨机 KV 张量传输可用。** 当前脚本配置的 Mooncake Ascend
传输路径需要实际可用的 NPU 跨机互联和匹配配置。不能仅把 Router 的
`--kv-connector nixl` 换名字，就宣称 worker KV 已改走普通 TCP。这里的 Router 参数
用于选择 handoff JSON 交接路径，worker 的实际 connector 仍是 Mooncake Hybrid Connector。

在尚未验证硬件传输路径的机器上，先按完整步骤检查互联，再在 **112 宿主机**执行：

```bash
python3 -u "$BLOG_ROOT/a3-pd-two-routers/run_pd_matrix.py" \
  --arms both consistent_hash --concurrencies 8 --probe-only
```

必须同时得到正确回答和同一请求 ID 对应的 Decode 日志
`KV cache transfer for request ... took ...`；出现 `ret=-1`、传输超时或仅得到
SSE `[DONE]` 都不能作为传输成功。原 v6 在本文记录时尚无这两台机器的成功传输验收，
不能据此提交性能结论。

## 正式矩阵与清理

probe 通过后，在 **112 宿主机**选一套入口运行。默认先 `both` 的
C8 / C32 / C64 / C128，再跑 `consistent_hash` 的同四个并发，每组 profiling 3600 秒：

```bash
# 双混部
nohup python3 -u "$BLOG_ROOT/a3-colocated-two-workers/run_matrix.py" \
  --continue-on-error > "$BLOG_ROOT/colocated-controller.log" 2>&1 < /dev/null &

# 或 P/D 分离；不要与上面的矩阵同时占用同一套设备和端口
nohup python3 -u "$BLOG_ROOT/a3-pd-two-routers/run_pd_matrix.py" \
  --continue-on-error > "$BLOG_ROOT/pd-controller.log" 2>&1 < /dev/null &
```

每组冷启动 worker、Router、AgentX，结束后清理本组进程。失败时保存日志；
`--continue-on-error` 允许清理成功后跑下一组，清理失败仍会停止整个矩阵。
冷启动不包括清除 OS 文件缓存、编译缓存或下载的 trace 缓存。

进程清理由 `node_control.py` 核对 PID、启动时间和 boot ID，不执行全容器 `pkill`。
日志出现 `SIGTERM` 可能是客户端失败后的收尾；先看本组 `status.json` 和控制器错误，
不要单凭 shutdown 日志认定 worker 先崩溃。跨机日志排序前应换算时区并核对时钟偏差。

## CLI 和导出结果

每组保存 worker launch / rank command、`configuration.json`、`client-command.json`、
版本、原始日志、指标和 AgentX artifacts，具体位置见各包步骤。
混部包还支持 `show_commands.py RUN` 打印实际 CLI。

`latest-matrix.txt` 只是记录最近一次目录，导出旧结果时直接选择旧目录：

```bash
MATRIX="$BLOG_ROOT/agentx-a3/colocated-two-workers/matrix-YYYYMMDD-HHMMSS-ID"
python3 "$BLOG_ROOT/a3-colocated-two-workers/export_agentx_matrix.py" "$MATRIX" \
  --output "$MATRIX/metrics_by_scenario.csv" --require-complete
```

必须先给 `$MATRIX` 赋值，否则 `"$MATRIX/metrics_by_scenario.csv"` 会变成根目录路径。
包内 exporter 支持 `plan.json` 的 `relative_directory`，不会漏掉 `both/` 或
`consistent_hash/`。也可传某个场景目录，让它扫描其中各组；不要用未知版本的同名或
`_new.py` 脚本替代。输入是矩阵或场景目录，不是单组 `artifacts`。

CSV 每组一列。安装 `openpyxl` 后，把输出后缀改为 `.xlsx` 即按 C8 / C32 / C64 / C128
分别生成 sheet。同场景同并发的重复试验应分开导出。失败、未开始和缺失产物会保留诊断，
不填成零。

官方 `v0.1.15` 的普通 DP 模式 `/v1/models` 代理存在兼容问题。混部包直接检查两台
worker 的 `/v1/models` 和 Router 的 `/workers`，实际推理仍经过 Router。

## 离线验证与边界

在 Linux / WSL 的本目录运行：

```bash
python3 validate_kits.py
```

CSV 检查仅需标准库；XLSX 测试需要 `openpyxl==3.1.5`。组合验证入口要求 Linux / WSL：
P/D worker 的端口与 shell 测试依赖 POSIX 行为，进程清理测试依赖 `/proc` 与 POSIX 信号。
检查不会连接 A3、启动 Docker、
下载模型、运行 Router 或调用 AgentX 服务。

发布前从待上传副本重新执行的记录位于 [validation](validation/)。包内旧验证记录是
其各自日期的历史证据。**这些离线检查不是实机性能测试，端口规则修改后的混部复测与
P/D 成功传输验收仍需在目标机器完成。**
