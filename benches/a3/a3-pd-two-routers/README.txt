A3 双机 P/D：Program+KV（both）与一致性 hash
2026-12-09，独立于之前的单机混部脚本包。

先读本目录 STEP-BY-STEP.txt。矩阵控制器在 112 宿主机运行；worker、
Router、AgentX 都在容器内。两台容器名均为 router-blog-fix2。
112 通过 root@10.145.22.113:22 控制 Decode，需 SSH 公钥登录。

默认顺序：both C8/C32/C64/C128，然后 consistent_hash C8/C32/C64/C128。
每组重启 P、D、Router 和 AgentX。两台 worker 的配置保持一致。

Router 固定版本：
  both: LiangTengwen/router refactor-pd
        52b3662db41b68275e174bc66e7291fe8da76e28
        2026-12-09 10:31:59 +08:00，Cargo 版本仍为 0.1.17。
  consistent_hash: vllm-project/router v0.1.15
        1fbcde7443d75b36befb61bc081f64c2a1f13a4b

build_routers.py 在独立目录构建并保存带提交号的二进制快照、SHA256、
构建命令与版本凭据。不会替换旧混部 Router 的源码或二进制。
“同步今天的更新”通过构建上述固定提交实现；不会每组 git pull。

both 使用 native gRPC P/D + Program scheduling + P 端 KV-aware。
一致性 hash 使用官方 v0.1.15 HTTP P/D。两者 Router --kv-connector nixl
表示透传 pull handoff JSON；worker 真正使用 MooncakeHybridConnector。
不能把它随意改成 mooncake 或 mooncake-v2。

both 的 gRPC 端点分别固定 @0..3 / @0..15，全局 DP 上限设为16以通过
rank校验；显式绑定后只注册4P+16D。它不改变真实 worker 并行配置。
官方 HTTP 基线继续用全局 DP1 和20个独立 API URL。

P prefix cache 开启，D 关闭，沿用官方配置。D 不提供 prefix cache 命中，
其 KV 估价回退到负载；本包不将其描述为 D 端 prefix cache 复用。
今天新增的 WSPT pooled admission 显式关闭；如需测它，应新增实验配置。

本地检查覆盖配置、双机控制命令、失败处理、Linux 进程清理、版本固定。
当前环境没有连接这两台 A3，未代替你同步远程仓库、编译 ARM 二进制或
跑真实 P/D。先跑 --probe-only，匹配正确回答与 Decode 成功传输日志，
再开始正式矩阵。此前 112:16370 的 Mooncake RPC 不通必须先解决。
both 还检查 Router 的 Program prefill verified_work 指标；KV 发现失败而
一直使用 bounded_affinity 回退时会报错，不将这组标为成功。

主要入口：
  build_routers.py      两个 Router 分别构建，保留实际 Cargo 产物路径
  run_pd_matrix.py      两个场景共 8 组，宿主机统一控制
  run_both.sh          只跑 both 的四个并发
  run_consistent_hash.sh 只跑基线的四个并发
  start_router.py      容器内手动 Router 入口，可 nohup
  workers/            保留 v5 worker 启动器、审计钩子与历史操作说明
  export_agentx_matrix.py  每个场景一列；XLSX 按并发分 sheet
  SOURCE-PINS.json / validation.json / validation-tests.log / SHA256SUMS

workers/ 内旧 STEP-BY-STEP.txt 是 v5 基线的历史说明；本次双场景操作以
顶层 STEP-BY-STEP.txt 为准，不要混用旧单机 run_matrix.py。
