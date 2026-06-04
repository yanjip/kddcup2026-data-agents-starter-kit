#!/usr/bin/env bash
set -euo pipefail

# 批量运行指定范围的任务
# 用法:
#   ./run_tasks.sh 1 10                  # 运行 task_1 到 task_10
#   ./run_tasks.sh 1 10 --config configs/aliyun.yaml  # 指定其他配置文件
#   ./run_tasks.sh 1 10 --config configs/yunwu.yaml --parallel  # 并行运行

usage() {
    echo "Usage: $0 <start> <end> [options]"
    echo ""
    echo "Arguments:"
    echo "  start         起始任务编号"
    echo "  end           结束任务编号"
    echo ""
    echo "Options:"
    echo "  --config PATH 配置文件路径 (默认: configs/aliyun.yaml)"
    echo "  --parallel    并行运行所有任务 (默认: 串行)"
    echo "  --dry-run     只打印命令, 不实际执行"
    echo ""
    echo "Examples:"
    echo "  $0 1 10                               # task_1 ~ task_10, 串行"
    echo "  $0 1 10 --config configs/yunwu.yaml    # 使用指定配置"
    echo "  $0 1 10 --parallel                     # 并行运行"
    exit 1
}

# 默认值
CONFIG="configs/aliyun.yaml"
PARALLEL=false
DRY_RUN=false

# 解析位置参数
if [ $# -lt 2 ]; then
    usage
fi

START=$1
END=$2
shift 2

# 解析可选参数
while [ $# -gt 0 ]; do
    case "$1" in
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --parallel)
            PARALLEL=true
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            usage
            ;;
    esac
done

# 验证参数
if [ "$START" -gt "$END" ]; then
    echo "Error: start ($START) must be <= end ($END)"
    exit 1
fi

if [ ! -f "$CONFIG" ]; then
    echo "Error: config file not found: $CONFIG"
    exit 1
fi

echo "=========================================="
echo " Task Range: task_${START} ~ task_${END}"
echo " Config:     $CONFIG"
echo " Mode:       $([ "$PARALLEL" = true ] && echo 'parallel' || echo 'serial')"
echo "=========================================="
echo ""

generate_commands() {
    for i in $(seq "$START" "$END"); do
        echo "uv run dabench run-task task_${i} --config ${CONFIG}"
    done
}

if [ "$DRY_RUN" = true ]; then
    echo "[Dry Run] Commands to be executed:"
    echo ""
    generate_commands
    exit 0
fi

# 计时
START_TIME=$(date +%s)

if [ "$PARALLEL" = true ]; then
    # 并行运行
    generate_commands | xargs -P 0 -I {} sh -c '{}'
else
    # 串行运行
    SUCCESS=0
    FAIL=0
    for i in $(seq "$START" "$END"); do
        echo "[$(date '+%H:%M:%S')] Running task_${i} ..."
        if uv run dabench run-task "task_${i}" --config "$CONFIG"; then
            echo "[$(date '+%H:%M:%S')] task_${i} completed successfully"
            SUCCESS=$((SUCCESS + 1))
        else
            echo "[$(date '+%H:%M:%S')] task_${i} FAILED"
            FAIL=$((FAIL + 1))
        fi
        echo ""
    done

    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    echo "=========================================="
    echo " Summary"
    echo "   Total:  $((SUCCESS + FAIL))"
    echo "   OK:     $SUCCESS"
    echo "   Failed: $FAIL"
    echo "   Time:   $((DURATION / 60))m $((DURATION % 60))s"
    echo "=========================================="
fi