A3 跨机 P/D worker：112 Prefill + 113 Decode（2026-12-08）

已由两台容器的 ip route get 确认：
  Prefill：10.145.22.112，网卡 enp196s0f0
  Decode：10.145.22.113，网卡 enp196s0f0
两台容器均使用此前的 --network=host、--ipc=host、全部 16 个逻辑 NPU。

这份包先提供独立的 P/D workers 和交接探测。旧的 run_matrix.py /
06_verify_and_run.sh 用于单机混部；跨机 P/D 的 Router/双机冷启动控制应另配置。
目标场景仍为：个人 Router 的 Program+KV（both）和官方 v0.1.15 consistent_hash。
当前包没有把未经验证的 Router 兼容参数标为可直接进行正式对照。

角色配置（依据官方 5.2 的 A3 W4A8 模板）：
  Prefill：DP4/PCP4/TP1，4 个独立 API，每个 DP rank 用 4 个 NPU
           NPU 0..3、4..7、8..11、12..15
           HTTP 7100..7103，gRPC 17100..17103
           batch tokens 8192，max seqs 16，memory utilization 0.9
           eager，prefix cache ON，SWA bounded replay ON，MegaMoE enable_fused_mc2=2
           MooncakeHybridConnector / kv_producer / KV base port 30000
           HCCL_BUFFSIZE=1024，HCCL_OP_EXPANSION_MODE=AIV
  Decode：DP16/PCP1/TP1，16 个独立 API，每个 DP rank 用 1 个 NPU（0..15）
           HTTP 7100..7115，gRPC 17100..17115
           batch tokens 512，max seqs 72，memory utilization 0.95
           async scheduling，FULL_DECODE_ONLY，prefix cache OFF，SWA replay OFF
           recompute_scheduler_enable=true
           MooncakeHybridConnector / kv_consumer / KV base port 30100
           HCCL_BUFFSIZE=4096

两侧 connector 里的拓扑都填写：
  prefill={dp_size:4,tp_size:1}, decode={dp_size:16,tp_size:1}
PCP4 用 --prefill-context-parallel-size 4 单独配置，不把 prefill.tp_size 写成 4。
两侧是各自的 DP 通信组，DP coordinator 都可用 12321，但地址分别是本机 IP。
跨机 KV 由 Mooncake 传输，不将 P 和 D 合并为一个 DP20 通信组。

2026-12-08 更正：两端默认 max-model-len=1048576，与官网 A3 P/D 模板一致。
初版沿用了混部的 150000，现已修正。已有旧包也可以在两端启动命令中显式加
--max-model-len 1048576。客户端 --max-context-length 是独立的输入筛选配置，
不自动继承 worker 值；正式 P/D 两种调度需明确使用相同 worker/client 限制。
与官网的逐项对照及实验额外参数见 CONFIG-NOTES.txt。
两侧都保留 DSpark=5、block size=128、Engram CPU offload + dp_shared_memory、
已应用的 PR68044、重建后的 Rust frontend、--enable-prefill-progress。
加入旧 A3 已验证的 pinned_reserve_segment_size_mb:256 和 language-model-only。
worker seed=1024（官方 P/D 模板）；客户端 replay seed 后续仍固定为 42。

操作前：两台都结束原有混部/其他占卡任务，这套配置会用满各自 16 个逻辑 NPU。

1. 把 a3-pd-worker-kit 放到两台的同一 BLOG_ROOT 下，例如：

    /home/xxx/router-blog/a3-pd-worker-kit

两台容器内先加载已经完成的模型环境；沿用旧的同路径模型：

    export BLOG_ROOT="/home/xxx/router-blog"
    source "$BLOG_ROOT/a3-second-host-kit/env.sh"
    export PD_KIT="$BLOG_ROOT/a3-pd-worker-kit"

    python3 -c 'from mooncake.engine import TransferEngine; print("Mooncake import OK")'
    test -x "$VLLM_RUST_FRONTEND_PATH"

镜像需已有 Ascend Mooncake 运行库；若 import 失败，先查看 image 内真实安装，
不要用 CUDA 版本的 Mooncake wheel 覆盖 Ascend 环境。来源参考官方 software stack。
本包不是新的模型/Python 环境安装包。

2. 在 112 的容器启动 Prefill：

    mkdir -p "$BLOG_ROOT/agentx-a3/pd"
    nohup bash "$PD_KIT/start_prefill.sh" \
      --output-root "$BLOG_ROOT/agentx-a3/pd/prefill-workers" \
      > "$BLOG_ROOT/agentx-a3/pd/prefill-controller.log" 2>&1 < /dev/null &

    tail -f "$BLOG_ROOT/agentx-a3/pd/prefill-controller.log"

3. 在 113 的容器启动 Decode：

    mkdir -p "$BLOG_ROOT/agentx-a3/pd"
    nohup bash "$PD_KIT/start_decode.sh" \
      --output-root "$BLOG_ROOT/agentx-a3/pd/decode-workers" \
      > "$BLOG_ROOT/agentx-a3/pd/decode-controller.log" 2>&1 < /dev/null &

    tail -f "$BLOG_ROOT/agentx-a3/pd/decode-controller.log"

每个 launcher 启动本机全组 DP ranks，--data-parallel-size-local 1 表示每个子进程
只服务自己的一个 DP rank；组内通信由统一的本角色地址/12321 协调。
启动消息 Workers launched 不代表模型已经 ready，请检查每个 API 和 rank 日志。
任一本地 rank 退出，launcher 会结束本机剩余进程。它不负责停止另一台节点。

4. 等待每个端口健康。从 Router 准备运行的容器查询两台：

    for port in $(seq 7100 7103); do
      curl --noproxy '*' -fsS --max-time 5 "http://10.145.22.112:$port/health" \
        && echo "Prefill $port ready"
    done
    for port in $(seq 7100 7115); do
      curl --noproxy '*' -fsS --max-time 5 "http://10.145.22.113:$port/health" \
        && echo "Decode $port ready"
    done

启动输出中的 Role directory 下有 rank-00.log 等文件、每个 rank 的完整命令 JSON、
plan.json、controller.pid、pids.json 及 worker-layout/ 实际布局观测。
P handshake 端口范围 30000..30015，D 30100..30115；还需保证 Mooncake 实际数据
传输端口/网络、HCCL、API/gRPC 通信畅通，不能只放行 HTTP 端口。

5. 先验证 worker 的真实返回交接字段，在能访问两台的容器执行：

    python3 "$PD_KIT/probe_handoff.py" \
      --output "$BLOG_ROOT/agentx-a3/pd/handoff-$(date +%Y%m%d-%H%M%S)"

该探测先请求 P0，然后把其真实 kv_transfer_params 送到 D0；保留两端返回 JSON
和 handoff-contract.json。它只做 worker 探测，不跑 AgentX，也不选择 Router 策略。
再结合 P/D transfer 日志或指标确认实际发生 KV 传输，不能只用 HTTP 200 证明。

6. Router 兼容性结论和下一步：

不能继续使用 mixed 的 --worker-urls / 全局 intra-node-data-parallel-size=4 命令。
P/D 模式要登记 4 个 Prefill API 与 16 个 Decode API，不能统一扩成 DP4。
先固定同一套两端 workers，再分别配 both 和 consistent_hash，保持同一客户端。

源码核对发现：
  - 官方 v0.1.15 的 --kv-connector mooncake 使用 bootstrap/transfer_id 交接；
    官网 Ascend MooncakeHybridConnector 返回 remote_host/port/request_id 等 pull
    元数据，不能仅因为名字含 Mooncake 就认为该命令可直接互通。
  - 个人 d6d2811 的 mooncake-v2 分支做严格 handoff 校验，额外要求
    remote_num_prompt_tokens 和非空块时的 remote_kv_lease_duration；当前 Ascend
    release 分支 Hybrid 返回字典并不提供这些同名字段。以本机实际 probe 为准。
  - 两个 Router 的通用 NIXL response-handoff 路径都可透传 kv_transfer_params，
    是可进一步验证的适配候选；这不表示实际传输 backend 改成了 NIXL。
    本包暂不把这个候选写成已经验证可用的正式启动命令。
  - 官网 Decode 关闭 prefix cache，KV-aware 的本地 prefix 收益主要来自 P 端；
    both 的 Program admission/binding 和 P KV-aware 需要按此 P/D 语义配置。
  - pd-prefill-bypass 不应直接沿用原来的 NIXL 配置，先验证所选传输路径及
    D 端缓存能力。当前 worker 模板保持官网 Decode prefix cache OFF。

交接探测与本机实际布局准备好后，才能确定两套 Router 的 P/D 配置与两机冷启动
控制流程。现有混部矩阵不应直接用来宣称完成跨机 P/D 的 cold start 对照。

7. 停止：向本次角色 Role directory/controller.pid 发送 SIGTERM；另一台也单独
停止。launcher 仅清理自己拥有的进程组，不执行全局 pkill 或清理别人的服务。
每组正式冷启动前，需同时重新启动 P、D 两侧和 Router/client。

可先加 --dry-run 生成配置，不加载模型；主入口 pd_workers.py 支持 --ip、
--interface、--max-model-len 等覆盖。包内 test_pd_workers.py 使用模拟进程，
不访问 NPU；真实两节点/传输/Router 性能尚未由本工具执行。

来源：
https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment
https://github.com/vllm-project/vllm-ascend/blob/releases/v0.32.0rc/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py
https://github.com/LiangTengwen/router/blob/d6d2811e386acc51dca5d5999b32aee568f6282f/src/routers/http/vllm_pd_router.rs
https://github.com/vllm-project/router/blob/v0.1.15/src/routers/http/vllm_pd_router.rs

2026-12-09 追加：启动端口诊断（v3 材料，不改 worker 拓扑/端口默认值）

v2 的端口预检查报 Address already in use 时没有打印端口号。
新版 pd_workers.py 会一次报告全部冲突的 TCP 端口，并在拉起任何 worker 之前退出。
可先运行：
  python3 "$PD_KIT/inspect_pd_ports.py" prefill
或在 D 节点运行：
  python3 "$PD_KIT/inspect_pd_ports.py" decode
该工具尝试绑定并立即释放空闲端口，读取冲突连接及可见 PID，不启动模型、不发信号。
若当前容器看不到持有 socket 的宿主机/其他容器 PID，需要到宿主机检查。
先确认占用者：仅结束自己不再使用的旧服务；不根据端口扫描结果批量 kill。
如果只冲突 DP RPC，可用 --dp-rpc-port 指定空闲端口，本角色所有 ranks 会保持一致。
HTTP/gRPC 也有 --http-base/--grpc-base；修改 HTTP 后要同步 Router 的对应地址列表。
KV/event/replay 端口在 v2/v3 中仍固定，不能用不存在的 CLI 参数直接覆盖。

2026-12-09 追加：可选 KV handshake 基址（v4 材料）

为绕开当前 112 上其他服务占用的 TCP 30000，Python launcher 新增 --kv-base-port。
不传参数时仍保持 P=30000、D=30100；每个角色预检查连续 16 个 handshake 端口。
仅在 112 的启动命令增加 --kv-base-port 31000，即使用 31000..31015。
该选项同步更新预检查、所有 rank 的 kv_transfer_config 和 plan.json 的 kv_base_port。
新的端口范围如被占用会在创建 worker 前报错退出；脚本不会结束现有服务。
113 Decode 保持原命令；Router HTTP 地址不变。
对当前 Router nixl 响应交接路径，remote_port 从 P 响应透传，无需配置 P 的固定 KV 端口。

只替换当前目录 pd_workers.py 即可通过 start_prefill.sh 使用新选项；诊断工具也可同步更新：
  python3 "$PD_KIT/inspect_pd_ports.py" prefill --kv-base-port 31000
  bash "$PD_KIT/start_prefill.sh" --model "$MODEL_PATH" --kv-base-port 31000 --dry-run

示例正式启动（112）：
  nohup bash "$PD_KIT/start_prefill.sh" \
    --model "$MODEL_PATH" --max-model-len 1048576 --kv-base-port 31000 \
    --output-root "$PD_ROOT/prefill-workers" > "$P_LAUNCH_LOG" 2>&1 < /dev/null &

只有 Python launcher 接受此参数；独立原始 prefill_cli.sh 的 JSON 仍采用默认 kv_port=30000，
直接运行原始 CLI 时应自行将 JSON 的 kv_port 修改为相同的新值。
本地验证仅确认配置传播和端口冲突处理；A3 模型加载与跨机数据传输仍未在本机执行。

2026-12-09 追加：v5 统一操作指南

后续新增的基线 Router 启动器已收进本包：start_pd_baseline_router.sh。
最新完整顺序请优先阅读 STEP-BY-STEP.txt，逐步标注 112/113、宿主机/容器、目的及通过标准。
它包含：P KV=31000、两台对端 TCP 运行时规则、后台 workers/Router、HTTP 与真实 KV 验证、
动态 TE RPC/ret=-1 诊断、正式冷启动、单组 AgentX C8 示例及 C32/C64/C128 的重启要求、归档与停止。
本 README 中较早命令作为历史记录保留；如与新指南中的当前路径/入口不同，以新指南为准。
现有用户已验证 HTTP 和 Router 健康，但最新跨机 KV 请求仍失败，不能把 v5 标成双机已跑通。
本包没有新增 both P/D 启动器或跨机自动矩阵控制器，也没有修改旧的混部矩阵脚本。
