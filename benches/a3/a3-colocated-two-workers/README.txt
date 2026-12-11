A3 双混部 worker 实验包 v1（2026-12-10）

先读 STEP-BY-STEP.txt，按“112 宿主机”的命令操作。

拓扑：
  AgentX -> Router（112 容器）
              |-> 112：一个完整 vLLM worker，TP4 / DP4，使用 16 个 NPU 设备
              |-> 113：一个完整 vLLM worker，TP4 / DP4，使用 16 个 NPU 设备
  Router 把两个基础地址各展开为 4 个本机 DP 目标，共 8 个目标。

这里的 worker 是一个 vllm serve 服务，服务内有 4 个 DP 实例。
每个实例独立完成 Prefill 和 Decode。两个 worker 使用相同模型和混部参数。
跨机流量是请求、响应、指标及 KV 事件元数据；本包不在两机之间复制 KV 张量。
本包不配置 Mooncake、P/D 分离和跨机 NPU RoCE。机内 TP/EP 通信仍需正常。
v6 的 PD 分离源文件和压缩包均未修改，也不作为本包的 Python 依赖。

默认矩阵：
  both：Program+KV，个人 Router 固定提交 52b3662db41b68275e174bc66e7291fe8da76e28
        版本字符串 vllm-router 0.1.17，两个 gRPC worker 地址。
  consistent_hash：官方 Router v0.1.15，固定提交 1fbcde7443d75b36befb61bc081f64c2a1f13a4b
        两个 HTTP worker 地址。
  每种策略依次 C8 / C32 / C64 / C128，共 8 组。每组重启两个 worker、Router、AgentX。

文件：
  matrix.json                  IP、容器、模型、AgentX、网卡等部署配置
  run_matrix.py                112 宿主机控制器：跨机启动、等待、验收、清理、归档
  run_both.sh                  仅跑 both（宿主机入口）
  run_consistent_hash.sh       仅跑一致性 hash（宿主机入口）
  mixed_config.py              两台混部 worker / Router / AgentX 的参数生成
  node_control.py              容器内子进程监督器、版本记录、端口与指标检查
  worker-audit/                采集实际混合 KV 布局，供 both 使用
  make_router_layout.py        校验布局与实际 hash 查询协议，拒绝猜测布局
  identity_adapter/            给 AgentX 请求附加 Program/session 身份
  run_client.py                隔离 AgentX IPC 临时目录，保存命令、环境、退出码
  probe_mixed.py               两台 worker 真实请求与 both 功能验收
  build_routers.py             可选：构建并校验固定 Router 二进制及凭据
  run_worker.py                手动模式：在某台容器内启动一个混部 worker
  start_router.py              手动模式：启动普通 worker 池 Router
  capture_metrics.py           手动模式：在 112 容器内读取两台 worker 指标
  show_commands.py             从某组运行产物打印实际 CLI
  export_agentx_matrix.py      每组一列 CSV；同并发一个 sheet 的 XLSX
  test_mixed.py                无硬件离线测试
  SOURCE-PINS.json             固定版本、接口来源
  validation.json / *.log      本地验证记录与未实机验证说明

默认 worker 参数（两台相同，详细 argv 以运行产物为准）：
  模型 /home/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8
  --served-model-name dsv41
  --tensor-parallel-size 4 --data-parallel-size 4 --enable-expert-parallel
  --max-model-len 150000 --max-num-batched-tokens 8192 --max-num-seqs 32
  --gpu-memory-utilization 0.9 --block-size 128 --quantization ascend
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
  --speculative-config '{"method":"dspark","num_speculative_tokens":5}'
  --async-scheduling --no-swa-bounded-replay
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
  --enable-prefix-caching --prefix-caching-hash-algo sha256_cbor
  --enable-prefill-progress
  DeepSeek V4.1 tokenizer/reasoning/tool parser；与旧混部脚本相同的 additional-config。
  V2 runner、Rust frontend；pinned_reserve_segment_size_mb:256。
  每个 worker 独立 KV 发布/重放端点和本次启动专属 topic。

默认 AgentX：
  agentx-harness 1.0.14，transformers 5.19.0，seed 42，每组 profiling 3600 秒。
  数据集 semianalysis_cc_traces_weka_062126，max-context-length 150000，export-level records。
  冒烟请求禁用 thinking 以检查答案；正式 AgentX 工作负载不加这个覆盖项。

验收：
  1. Router /workers 恰好有 8 个健康 regular 目标。
  2. 本组开始和结束的 vllm:request_success_total 差值，在两台 worker 上都 > 0。
  3. both 还必须出现 Program transitions 和 KV placement lookup 的 hit 计数。
  4. 正式运行必须有非空 AgentX 导出，且报告的请求错误率不大于 0。
  这些检查不代表每个 DP rank 都被选中过，也不要求两机流量各占 50%。

验证范围：本包做了命令生成、协议解析、结果导出及 Linux 进程清理的离线测试。
没有连接 A3、加载模型或完成实机性能实验。请先跑 STEP-BY-STEP.txt 中的 probe。
