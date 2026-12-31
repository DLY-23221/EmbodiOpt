#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
case "${1:-}" in
    --help|-h) echo '离线  --check  --model-check  --sdk-check  --simulate  --replay 报告.zip  --maps  --stitch-maps  --bench  --timing-test  --box-test'
               echo '本地任务  --harness --help  ·  MCP 标准输入输出服务  --mcp --help'
               echo '本地助手  --agent --help  ·  实验室巡检  --lab --help  ·  设备只读预演  --preview --local-qwen'
               echo '椅子测距复核  --chair-review 任务目录'
               echo '侧墙诊断  --wall-audit 实验目录   逐帧数据可追加 --out 新文件.jsonl'
               echo '本机录制  --live 或 --preview 追加 --record-media --shot-every 3   离线导出  --export-media 实验目录'
               echo '连接设备  --preview  --live  --reverse-test --live。请先阅读 README.md。'; exit 0 ;;
esac
export PYTHONPATH="$PWD/src:$PWD/core:$PWD${PYTHONPATH:+:$PYTHONPATH}"
py="${AS2_PYTHON:-$PWD/.venv/bin/python}"
agent_py="${AS2_AGENT_PYTHON:-$PWD/.venv-agent/bin/python}"
if [[ "${1:-}" == --mcp ]]; then
    shift
    mcp_py="${AS2_MCP_PYTHON:-$PWD/.venv-mcp/bin/python}"
    if [[ ! -x "$mcp_py" ]]; then
        echo '请运行 bash scripts/setup_mcp.sh 安装本地 MCP 服务。' >&2
        exit 2
    fi
    exec "$mcp_py" -m as2_agent.agent.mcp_server "$@"
fi
if [[ "${1:-}" == --harness ]]; then
    shift
    if [[ "${1:-}" == skill && ( " $* " == *" --cloud "* || " $* " == *" --promote-from "* ||
          " $* " == *" --promote-from="* ) && -x "$agent_py" ]]; then
        py="$agent_py"
    fi
    if [[ ! -x "$py" ]]; then py=python3; fi
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    exec "$py" -m as2_agent.agent.harness "$@"
fi
if [[ "${1:-}" == --agent || "${1:-}" == --chair-review || ( "${1:-}" == --lab && "${2:-}" =~ ^(here|run|photos)$ ) ||
      ( ( "${1:-}" == --preview || "${1:-}" == --live ) && " $* " == *" --local-qwen "* ) ||
      ( "${1:-}" == --live && " $* " == *" --mission station "* && -n "${AS2_CART_VISIT:-}${AS2_HOME_VISIT:-}${AS2_STATION_VISIT:-}" && -x "$agent_py" ) ||
      ( " $* " == *" --mission "* && ( " $* " == *" --command pillar_front/"* || " $* " == *" --command open/"* ) ) ]]; then
    py="$agent_py"
    if [[ ! -x "$py" ]]; then
        echo '请先运行 bash scripts/setup_agent.sh 安装本地 Agent。' >&2
        exit 2
    fi
fi
if [[ ! -x "$py" ]]; then
    echo "请先运行 bash scripts/setup.sh cu128 或 bash scripts/setup.sh cpu。" >&2
    exit 2
fi
if [[ ( ( "${1:-}" == --lab && "${2:-}" =~ ^(references|relocalize)$ ) ||
        ( "${1:-}" == --preview && " $* " == *" --station-mode track "* ) ) &&
      -x "$agent_py" && -f weights/lightglue_superpoint/model.safetensors ]]; then
    py="$agent_py"
    export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# Keep the planner's small CUDA workspace from pinning the entire model allocation
# after unload. Respect explicit allocator settings and leave standalone follow alone.
if [[ "${1:-}" == --agent && -z "${PYTORCH_ALLOC_CONF:-}${PYTORCH_CUDA_ALLOC_CONF:-}" ]]; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi
export OPENVINO_TELEMETRY_OPTOUT=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=False
case "${1:-}" in
    --preview|--live|--check|--bench|--replay|--simulate)
        bash scripts/build_linkage.sh || echo '本机加速模块未全部编译成功，缺失部分使用 NumPy 或 SciPy。' >&2 ;;
esac
case "${1:-}" in
    --agent) shift; exec "$py" src/as2_agent/agent/runner.py "$@" ;;
    --lab) shift; exec "$py" src/as2_agent/inspection/lab85.py "$@" ;;
    --chair-review) shift; exec "$py" src/as2_agent/skills/chair_review81.py "$@" ;;
    --model-check)
        "$py" scripts/weights.py --check-only
        exec "$py" scripts/check_models.py ;;
    --wall-audit) shift; exec "$py" src/as2_agent/diagnostics/wall_audit70.py "$@" ;;
    --stitch-maps) shift; exec "$py" src/as2_agent/mapping/stitch76.py "$@" ;;
    --maps) exec "$py" src/as2_agent/diagnostics/inventory60.py ;;
    --export-media) shift; exec "$py" src/as2_agent/app/media66.py "$@" ;;
    --replay|--simulate) exec "$py" src/as2_agent/app/run50.py "$@" ;;
    --timing-test) exec "$py" src/as2_agent/diagnostics/bench62.py ;;
    --bench) shift; exec "$py" src/as2_agent/diagnostics/bench59.py "$@" ;;
    --box-test) exec "$py" src/as2_agent/diagnostics/check_box56.py ;;
    --check|--sdk-check)
        work="$(mktemp -d)"
        trap 'rm -rf -- "$work"' EXIT
        export HOME="$work" PYTHONDONTWRITEBYTECODE=1
        if [[ "$1" == --sdk-check ]]; then
            for child in core/rx43.py src/as2_agent/app/sport56.py; do
                "$py" -I -S "$child" check --interface lo --domain 0 --out "$work"
            done
            exit 0
        fi
        for suite in test_distribution test_harness test_memory test_review test_evolution test_skill_evolution test_reverse63 tests62 tests61 tests60 tests59 tests58 tests57 tests50 tests63 tests65 tests66 tests67 tests70 tests72 tests76 tests_agent77 tests_mission78 test_media66 tests_pose85 tests_semantic85 tests_report85 tests_inspect85 tests_follow_skill85 tests_lab85 tests_map86 tests96 tests_atlas_ui85; do
            "$py" "tests/$suite.py"
        done
        "$py" src/as2_agent/diagnostics/verify_strict32.py
        "$py" tests/tests_clearance85.py
        "$py" tests/tests_meeting85.py
        export PYTHONPATH="$PWD/src:$PWD/core:$PWD"
        "$py" tests/test_door_planning.py
        "$py" tests/test_meeting_vision.py
        "$py" tests/test_motion_replay.py
        "$py" tests/test_continuous85.py
        "$py" tests/test_rolling_search.py
        "$py" tests/test_swept_cells.py
        "$py" tests/test_task_loop.py
        "$py" tests/test_direct_input.py
        "$py" tests/test_mapping99.py
        "$py" tests/test_fullmap99.py
        "$py" tests/test_navigation99.py
        "$py" tests/test_stage6.py
        "$py" tests/test_cleanup99.py
        "$py" tests/test_clean_scans.py
        "$py" tests/test_semantic99.py
        "$py" tests/test_patrol99.py
        (cd core && "$py" -m unittest tests35 tests45 tests47 tests17)
        ;;
    --preview|--live|--reverse-test)
        if command -v pgrep >/dev/null && pgrep -u "$(id -u)" -f '(^|/|[[:space:]])(as2_(r[0-9_]+|rgb|box21)|app|core)/(run|preview49|preview50|sport[0-9]+|reverse63|box)[.]py([[:space:]]|$)' >/dev/null; then
            echo "请先退出其他 AS2 程序。" >&2
            exit 2
        fi
        if [[ "$1" == --reverse-test ]]; then
            shift
            exec "$py" -I -S -u src/as2_agent/app/reverse63.py "$@"
        fi
        exec "$py" src/as2_agent/app/preview50.py "$@" ;;

    *) echo '请运行 bash follow.sh --help 查看可用模式。' >&2; exit 2 ;;

esac
