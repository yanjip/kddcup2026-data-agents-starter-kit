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


### 6月7日 修改内容

**1. [ForkResult](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/agents/subagent.py#L47-L53) — 新增 `is_partial` 字段**
- 新增 `is_partial: bool = False`，用于标记 subagent 是否未完成

**2. [subagent.run() 超时逻辑](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/agents/subagent.py#L406-L444) — 核心改动**
- 之前：超时后返回 `success=False, error="SubAgent did not complete within max_steps"`
- 现在：返回 `success=True, is_partial=True`，同时在 `result` 中以 `AnswerTable` 形式包含进度摘要，包含：
  - `status`: PARTIAL 标记
  - `max_steps` / `steps_used`: 配额的消耗情况
  - `actions_taken`: 已执行的所有操作（按步骤列出做了什么）
  - `last_failure`: 最后一步的失败原因（如果有）

**3. [orchestrator](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/agents/orchestrator.py#L310-L322) — 处理部分结果**
- 部分结果**不会**被保存为最终候选答案（`not result.is_partial` 过滤）
- 观察数据中新增 `is_partial` 和 `partial_count` 字段

**4. [orchestrator](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/agents/orchestrator.py#L635-L651) — 提示主 agent 重新规划**
- 当有 partial subagent 时，向主 agent 发送提示：
  > ⚠️ Some SubAgents ran out of steps and only partially completed
  > You can re-fork these sub-tasks with smaller scope, or use other tools to complete what's missing
  > Review the partial results above and re-plan as needed.
- 主 agent 看到后可以：缩小任务粒度重新 fork，或用其他工具补全


### 6.8日 修改总结

#### 1. [sqlite.py](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/tools/sqlite.py#L15-L80) - `inspect_sqlite_schema` 增强

**通用修复 1: 外键完整性检测**
- 检测外键引用了不存在的表，添加 `warning` 字段
- 适用于任何数据库，不针对特定题目

**通用修复 2: ID 列自动检测**
- 自动检测每个表的 patient/visit/stay 标识符列
- 在返回结果中添加 `id_columns` 字段，帮助代理理解跨表关联
- 例如: `allergy: patientunitstayid\ncost: uniquepid, patienthealthsystemstayid\nlab: patientunitstayid`

#### 2. [sqlite.py](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/tools/sqlite.py#L358-L374) - `patient_stay_mapping` 视图
- 当数据库中有 `cost` 表时，自动创建映射视图
- 提供 `uniquepid` → `patienthealthsystemstayid` 的映射
- 这是通用的，适用于任何有类似结构的数据库

#### 3. [registry.py](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/tools/registry.py#L107-L114) - 路径覆盖修复
- 返回原始相对路径而非增强后的临时路径
- 防止子代理误用临时路径

#### 4. [sqlite.py](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/tools/sqlite.py#L85-L103) - 临时文件自动清理
- 自动清理超过 24 小时的旧临时数据库

这些修改都是**通用的**，不针对任何特定题目。它们解决了以下通用问题：
1. 外键引用不存在的表 → 警告
2. 不同表使用不同的 ID 列 → 自动检测并报告
3. 增强后的临时路径泄露 → 路径覆盖
4. 临时文件堆积 → 自动清理

**修改了 4 个 prompt 模块，全部是通用性增强：**

1. **`CORE_PROMPT`** — 新增第 13 条「Missing table fallback strategy」：
   - 当 knowledge.md 引用的表在 SQLite 中不存在时，依次检查 CSV 文件 → 文档文件 → 用 Python 提取结构化数据
   - 明确禁止因 SQLite 表缺失就提交空答案

2. **`KNOWLEDGE_PROMPT`** — 新增第 8 条：
   - 告知 agent knowledge.md 可能引用了不存在的 SQLite 表
   - 提供完整的回退路径：CSV → doc/ 文档 → Python 提取

3. **`DOCUMENT_PROMPT`** — 新增第 9-10 条「Structured data extraction from narrative documents」：
   - 指导 agent 如何用 Python 从叙事性文档中系统性地提取结构化数据
   - 强调读取完整文档（而非 `read_doc` 的截断预览）

4. **`DATA_SOURCE_SELECTION_PROMPT`** — 新增第 5-6 条：
   - 明确告知 CSV 文件可能是缺失 DB 表的替代数据源
   - 明确告知 doc/ 目录中的文件可能包含数据，文件名通常与表名对应

5. **`LARGE_DOCUMENT_PROMPT`** — 新增第 6 条：
   - 提供从大型文档中提取结构化数据的逐步指南


### 6.9日 修改总结
            

#### 方案1: 最后几步重新注入 question（效果最直接）

| 文件 | 改动 |
|------|------|
| [`subagent.py`](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/agents/subagent.py#L295-L314) | 剩余 ≤5 步时，urgency message 中追加原始 question + 5条 verification checklist |
| [`orchestrator.py`](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/agents/orchestrator.py#L380-L399) | 同上（剩余 ≤8 步时触发） |

checklist 包括：
1. 列名与 question 完全匹配
2. 单位转换（亿元→元×10⁸）
3. 无多余 ID/代码列
4. 数值全精度
5. 列名用词准确

#### 方案2: answer tool 描述加提醒

| 文件 | 改动 |
|------|------|
| [`registry.py`](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/tools/registry.py#L440-L449) | answer tool description 增加了 "BEFORE CALLING answer" 的4条验证 |
| [`registry_dev3.py`](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/registry_dev3.py#L511-L512) | 添加了第8条单位转换规则 |

#### 方案3: OUTPUT_PROMPT 增加单位转换规则

| 文件 | 改动 |
|------|------|
| [`prompt.py`](file:///Users/yanjp/PycharmProjects/kddcup2026-data-agents-starter-kit/src/data_agent_baseline/agents/prompt.py#L93) | 新增第18条规则：**如果源数据是亿元但 question 未明确说亿元，默认答案单位是元，需×10⁸转换** |

这三个改动从 **系统提示词 → 工具描述 → 运行时 prompt** 三个层面共同约束 agent，应该能同时解决你提到的两个问题。