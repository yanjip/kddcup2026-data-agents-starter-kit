## 修改总结

### 1. **新增 `save_result_to_file` 工具** (src/data_agent_baseline/tools/registry.py)
- 新增了 `_save_result_to_file` 函数，用于保存大型结果集
- 支持 CSV 和 JSON 格式
- 优先从环境变量 `TASK_OUTPUT_DIR` 中获取任务输出目录，确保文件被保存到正确的位置
- 新增了 `save_result_to_file` 工具到工具注册表

### 2. **更新提示词** (src/data_agent_baseline/agents/prompt.py)
- 在 `TABULAR_PROMPT` 中添加了规则 9，强调当结果集有 100 行或更多时，先使用 `save_result_to_file` 保存
- 在 `build_subagent_system_prompt()` 中也添加了同样的指导

### 3. **修改任务运行流程** (src/data_agent_baseline/run/runner.py)
- 更新 `_run_single_task_core` 函数，添加了 `task_output_dir` 参数
- 在运行任务前切换到任务输出目录，并设置环境变量 `TASK_OUTPUT_DIR`
- 任务结束后恢复原始工作目录和环境变量

### 4. **临时数据库文件统一存储** (src/data_agent_baseline/tools/sqlite.py)
- 修改了 `augment_sqlite_db` 函数
- 将临时数据库从系统临时目录改为项目根目录的 `db` 文件夹
- 使用 UUID 来避免不同运行之间的文件冲突

现在，`save_result_to_file` 工具会把文件保存到每个任务的正确输出目录中了！