#!/bin/bash

# 源目录和目标目录
SRC_DIR="/Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/demo_samples/input"
DEST_DIR="/Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/demo_samples/hard_input"

# 需要排除的task列表（agent能够简单应对的）
EXCLUDE_TASKS="57 54 51 50 48 46 44 42 34 29 28 24 23 22 20 19 17 14 12 11 8 7 6"

# 创建目标目录
mkdir -p "$DEST_DIR"

# 遍历源目录中的所有task_*目录
for src_task_dir in "$SRC_DIR"/task_*; do
    # 提取task编号
    task_name=$(basename "$src_task_dir")
    task_num=${task_name#task_}
    
    # 检查是否在排除列表中
    should_exclude=false
    for exclude_num in $EXCLUDE_TASKS; do
        if [ "$task_num" = "$exclude_num" ]; then
            should_exclude=true
            break
        fi
    done
    
    # 如果不在排除列表中，则复制
    if [ "$should_exclude" = false ]; then
        echo "Copying $task_name..."
        cp -r "$src_task_dir" "$DEST_DIR/"
    else
        echo "Skipping $task_name (excluded)"
    fi
done

echo "Done! Tasks copied to $DEST_DIR"
