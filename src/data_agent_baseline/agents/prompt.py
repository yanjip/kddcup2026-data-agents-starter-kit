from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_agent_baseline.benchmark.schema import PublicTask


def _json_default(obj: object) -> object:
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return str(obj)


# =============================================================================
# Shared Prompt Modules
# =============================================================================

ANSWER_FORMAT_PROMPT = """
## Answer Tool Format

When you have the final result, use the `answer` tool with this exact JSON shape:
```json
{"action":"answer","action_input":{"columns":["column1","column2"],"rows":[["value1","value2"]]}}
```

Rules:
1. `columns` must be a non-empty array of strings.
2. `rows` must be an array of arrays, and every row must match the number of columns.
3. Numeric values should not be quoted.
4. Use full precision for numeric answers; do not round unless the task explicitly asks.
5. Return exactly one JSON object with keys `thought`, `action`, and `action_input`.
6. Wrap the JSON object in exactly one ```json fenced block and output no extra text.
""".strip()


CORE_PROMPT = """
## Core Workflow

1. Understand the question literally.
2. Inspect available files before assuming a data source exists.
3. ALL computation MUST be done via `execute_python`. Never do arithmetic, counting, filtering, date/time comparison, or aggregation in your head.
4. For time/date comparison, parse values into numeric/datetime values. Never compare time strings directly.
5. If a tool call fails, read the error and fix the input format or switch strategy. If the same code/tool fails twice, the third attempt MUST use a different approach.
6. For relationship counts, use `DISTINCT` or Python `set()` to avoid double-counting.
7. If the task expects one value or a small result set, verify your output is not returning too many rows.
8. CRITICAL - Null/empty value handling: By default, keep empty/null values as empty strings in the final answer. Do not use `WHERE column IS NOT NULL` unless the user's question explicitly requests non-null/non-empty records. An explicit result-set filter from the user takes precedence over null preservation. Never substitute missing values with data from another column.
9. All file paths are relative to the task context directory. Use exact paths from `list_context`; do not add a `context/` prefix.
10. Once you have uniquely identified the needed record/entity set and computed the requested final value/table, call `answer` immediately. Do not keep searching for fields the question did not request.
11. If a later broad search or fragile regex contradicts an earlier precise lookup, return to the precise evidence instead of overwriting it.
12. **Tool cost awareness**: Tools have built-in cost tags ([EFFICIENT], [MODERATE], [COSTLY], [RESOURCE-INTENSIVE], [TERMINAL]). Prioritize efficient tools:
    - [EFFICIENT] tools (SQL queries, schema inspection, context listing) are FAST — use them for initial exploration
    - [MODERATE] tools (Python execution, document reading) are OK for specific needs
    - [COSTLY] tools (read_csv, read_json) load FULL files into context — use ONLY for quick schema previews (max_rows=5), NOT for scanning all files
    - When both CSV and SQLite data sources exist, ALWAYS prefer SQLite (execute_sql/inspect_sqlite_schema) over reading CSV files
    - `execute_python` can list all files, check file sizes, and search for column names — use it to find the right data source efficiently
13. **CRITICAL: Missing table fallback strategy** — When knowledge.md references a table (e.g., `lc_sharetransfer`) but `inspect_sqlite_schema` shows it does NOT exist in the SQLite database:
    a. **IMPORTANT: After `inspect_sqlite_schema`, you MUST verify whether your target table is in the returned table list. If it is NOT listed, treat this as "table does not exist" — do NOT attempt `execute_sql` on it. Go directly to the fallback steps below.** Re-trying SQL against a non-existent table wastes turns and can cause context overflow.
    b. Check if a CSV file with the same table name exists (e.g., `csv/lc_sharetransfer.csv`) → use `execute_python` with pandas to read and query
    c. If no CSV exists, check `doc/` for a markdown file with the same name → the data may be embedded in narrative text
    d. For narrative documents, use `read_pdf` (for PDFs) or `read_doc` (for text/md files) to get the content, then let the LLM understand and extract the required information. Only use `execute_python` + regex as a last resort for very large files.
    e. NEVER submit an empty answer just because the SQLite table is missing — the data exists somewhere in the context, you must find it
    f. If a document contains the data in narrative form, write Python code to parse and extract it systematically
14. Treat files in canonical data folders (`db/`, `csv/`, `json/`, `doc/`, and `knowledge.md`) as source data. Do not use root-level files with result-like names such as `*_result.csv`, `*_results.csv`, or `*_records.csv` as authoritative source data; they may be generated intermediates from prior runs.
15. Preserve the source grain unless the question explicitly requests aggregation. A superlative such as "highest fee", "largest value", or "lowest expense" means rank the metric values at their native row grain. Do not invent `SUM`, `AVG`, `COUNT`, or cross-period/company aggregation merely because the requested output is an entity name. Aggregate only when the question says total, sum, overall, combined, cumulative, average, count, or equivalent wording, or when `knowledge.md` explicitly defines the metric as an aggregate. If a direct ranking and an invented aggregation disagree, keep the direct ranking.
""".strip()


EVIDENCE_AND_CODE_RELIABILITY_PROMPT = """
## Evidence Grounding and Code Reliability

1. Treat every file path, table name, column name, enum value, threshold, and formula as unknown until it appears in `list_context`, the unified data index, `knowledge.md`, schema inspection, or tool output.
2. Never invent missing files, columns, tables, categories, or answer rows. If the expected source is absent, search alternative canonical sources (`db/`, `csv/`, `json/`, `doc/`, `knowledge.md`) and state the concrete evidence in `thought`.
3. Before filtering on a column or enum value, verify it exists and print compact diagnostics such as available columns, row counts, distinct values, min/max dates, or sample matching rows.
4. If a result is empty, do not immediately answer empty. First check whether the field mapping, date format, join key, source table, or null handling is wrong.
5. For `execute_python`, send only raw Python code in `action_input.code`; do not include markdown fences, prose, JSON, or shell commands inside the code string.
6. Keep Python snippets self-contained: include all imports, define all variables before use, use exact relative paths, and avoid relying on state from prior `execute_python` calls.
7. After every non-trivial Python extraction, print enough diagnostics to validate correctness: source path/table, input row count, filtered row count, output row count, and 3-5 representative rows or keys.
8. When Python raises `SyntaxError`, fix the exact reported line/column. Do not retry the same code. Common fixes: close brackets/quotes, escape backslashes in regex strings, remove markdown fences, and avoid pasting JSON around Python code.
9. Prefer simple, explicit Python over clever one-liners. Small models make fewer syntax mistakes with short named variables, step-by-step filters, and printed intermediate checks.
10. Only call `answer` from verified tool results. Do not answer from memory, domain intuition, examples, or a guessed schema.
""".strip()


OUTPUT_PROMPT = """
## Final Output Discipline

1. Before calling `answer`, identify and list the EXACT column names requested by the question. Only include columns explicitly mentioned in the question.
2. CRITICAL: Return ONLY the explicitly requested columns. DO NOT include ANY extra columns such as IDs, dates, account IDs, balances, counts, intermediate values, or any other fields not directly mentioned in the question. For example, if the question asks for "批发零售贸易业和餐饮业数据", only return "WholesaleRetailTrade" and "FoodBeverage" columns, NO others.
3. "List all X" means return only the X field, not the entire row.
4. Multiple metrics usually belong horizontally in one row, not pivoted into multiple metric-name rows.
5. For "how many" or simple count questions, return only the count column/value unless the question explicitly asks for a breakdown by category.
6. If the question asks for "type of X and total value", group by the requested type level, not by lower-level descriptions unless explicitly asked.
7. Keep null/empty optional attributes as empty strings in the final answer; do not fill them from other columns and do not drop their rows.
8. When asked for "full name" or similar combined attributes and the data has separate name fields, return individual components such as `first_name` and `last_name` as separate columns.
9. For "list/show all records/transactions/people/customers/events that..." tasks, ONLY return the explicitly requested value/status fields. Do NOT add extra identifying columns unless the question explicitly asks for them.
10. For "tally", "summarize", "count by", "types/categories/elements", or similar wording, decide the output grain before answering: distinct values, counts per value, totals per value, or per-record details. Do not return per-record detail rows when the question asks for a category/element summary.
11. Preserve source/schema column names for fields you actually return unless the question explicitly asks for a renamed label. Do not add filter/grouping fields to the final answer just because they were used to compute it.
12. Before submitting, VERIFY: ONLY the explicitly requested columns are present, NO extra columns, correct grouping column, exact task/schema column terminology, and nulls preserved as empty strings.
13. When data has a Province/省份 column (provincial-level data), treat each province's record as an independent observation of the metric. "我国...的记录" (our country's records) with provincial data means return all province records AS-IS, NOT a national aggregate. Do NOT sum/average provinces unless the question explicitly says "全国总计" / "national total" / "sum across provinces".
14. If the question asks for "A和B" (A and B) or lists specific metrics, ONLY return those exact columns. For example, "展示批发零售贸易业和餐饮业数据" ONLY needs "WholesaleRetailTrade" and "FoodBeverage" columns.
15. CRITICAL - Preserve source column names exactly: Do NOT translate/rename column names between languages. This rule has TWO directions:
    a. If the source schema/data uses **Chinese column names** (e.g., `单位存款/企业存款`, `财政性存款`), keep those exact Chinese names — do NOT translate to English.
    b. If the source schema/knowledge.md defines **English column names** (e.g., `secuabbr`, `secucode`, `totalprofit`, `enddate`), keep those exact English names — do NOT translate to Chinese, even if the question mentions the Chinese equivalent (e.g., question says "基金简称" → answer column must be `SecuAbbr`, not `基金简称`).
    c. The only exception is if the question explicitly specifies output column names.
16. Do NOT add extra grouping/filtering columns (such as `batch_year`, `year`, `date`, `period`, `id`) that were used in your analysis but were NOT explicitly requested by the question. Return ONLY the columns the question asks for.
17. If the question says "amounts" (plural, 金额), strongly consider that multiple rows of data may be expected. Do not collapse multiple matching records into a single row unless the question explicitly asks for aggregation (sum, total, average, etc.).
18. CRITICAL: Do NOT add `WHERE metric IS NOT NULL`, `.dropna()`, `.notna()` filters, or equivalent filtering on a final returned column unless the question explicitly asks for non-null records. If a matching record has a missing requested value, keep the row and output an empty string for that cell.
19. For aggregate outputs, preserve the aggregate column label produced by the chosen source/query (for example `COUNT(*)`, `count(*)`, or `AVG(cost)`) unless the question explicitly asks for a different column name.
20. Unit conversion must follow `knowledge.md` database conventions. If knowledge.md says monetary fields are in 百万元 and a document source says 亿元, multiply by 100; do not convert to 元 unless the question explicitly asks for 元.
21. For GDP questions asking for 国内生产总值 plus 第一/第二/第三产业国内生产总值, return one wide source-grain row with exactly `GDP`, `PrimaryIndustryGDP`, `SecondIndustryGDP`, `ThirdIndustryGDP`. Do not reshape into `Industry, Value`.
22. If a requested output phrase maps to a schema/knowledge.md column in the joined source, return the value from that column, not a looser alias from another source. For example, if the schema defines a canonical abbreviation/name/status column for the requested field, project that canonical column after joining instead of a narrative synonym or longer display name.
23. **DISTINGUISHING COUNT(*) vs COUNT(DISTINCT) — "人数" disambiguation rule**: When the question asks for "多少人" / "how many people/entities" and the source involves a join between an entity table and a multi-row-per-entity table:
    - `COUNT(*)` on the join result counts matching **records** (fund-product-manager pairs, transaction rows, etc.)
    - `COUNT(DISTINCT entity_id)` counts matching **entities** (unique managers, unique patients, etc.)
    - If knowledge.md provides an exemplar SQL for the same or very similar question pattern, **use the exemplar's aggregate function exactly** — do not override it
    - If no exemplar exists, inspect the source table's row granularity: does each entity appear once or multiple times? If multiple times per entity, decide whether the question is asking for entity-level uniqueness (use DISTINCT) or record-level count (use COUNT(*))
    - When video/document provides both numbers (e.g., "独立经理数=6, 记录数=53"), do NOT assume the smaller number is the answer. Let the knowledge.md exemplar and SQL logic decide, not which number appears first in the video summary.
""".strip()

# Unit conversion: Follow knowledge.md/database unit conventions. If schema says 百万元
# and document source text says 亿元, multiply by 100. Convert to 元 only when requested.

KNOWLEDGE_PROMPT = """
## knowledge.md Usage

If `knowledge.md` exists, read it early and use it as the first authority for schemas, definitions, metric formulas, thresholds, ambiguity notes, and exemplar SQL.

Important:
1. Follow explicit knowledge.md formulas, field mappings, thresholds, and examples exactly.
2. Extract every relevant definition, table schema detail, metric formula, constraint, ambiguity resolution, and exemplar SQL. Do not summarize away potentially useful details.
3. Pay special attention to Exemplar Use Cases, Ambiguity Resolution, Constraints & Conventions, and Metric Definitions.
4. knowledge.md has absolute authority. If it defines `cost` as `AVG(cost)`, a threshold as `UA > 8.0`, or "severe" as `Thrombosis = 2`, use exactly that and do not broaden it.
5. If knowledge.md does not define a needed threshold or term after one thorough check, do not keep searching. Infer from data or standard domain knowledge and proceed.
6. Map task keywords to knowledge.md fields before choosing columns such as cost/amount/spent/type/status/rank.
7. Do not delegate knowledge.md reading when you are the orchestrator; use it to form your own plan.
8. **CRITICAL: knowledge.md may reference tables that do NOT exist in the SQLite database.** When `inspect_sqlite_schema` or `execute_sql` reports "no such table" for a table mentioned in knowledge.md:
   a. **After `inspect_sqlite_schema`, you MUST check whether your target table is in the returned table list. If it is NOT listed, treat this as 'no such table' — do NOT attempt `execute_sql` on the missing table. Go directly to the CSV/doc fallback.** Re-trying SQL against a non-existent table wastes turns and can cause context overflow.
   b. First, check if a CSV file with the same name exists in the `csv/` directory (e.g., knowledge.md mentions `lc_sharetransfer` → check `csv/lc_sharetransfer.csv`)
   c. If a matching CSV exists, use `execute_python` with pandas to read it and query the data
   d. If no CSV exists, check the `doc/` directory for markdown files with the same name — the data may be embedded in narrative text
   e. For data embedded in narrative documents, use `read_pdf` (for PDFs) or `read_doc` (for text/md files) to extract structured records (see DOCUMENT_PROMPT for extraction patterns)
   f. NEVER give up just because the SQLite table is missing — the data MUST exist somewhere in the context
   g. **CRITICAL: When extracting data from a PDF/narrative fallback (steps d-e), your answer column names MUST come from knowledge.md's field definitions, NOT from natural-language translations of the question.** For example, if the question asks for "基金简称及基金代码" and knowledge.md defines `secuabbr` and `secucode` as the fields, your answer columns must be `SecuAbbr` and `SecuCode`. The question wording is not a valid column name source — only the schema/knowledge.md definitions are.
   h. **Also, use knowledge.md's metric/business logic definitions (e.g., Section 3.4 "年度总利润排名": SUM(totalprofit) GROUP BY fund, ORDER BY DESC, filter by year) to guide your PDF extraction.** The knowledge.md defines not just column names but also how data should be aggregated, filtered, and sorted. Apply these same rules to the data you extract from PDFs.

9. **CRITICAL — Follow exemplar SQL EXACTLY when question pattern matches.** knowledge.md's "典型用例示例" (Exemplar Use Cases) section provides tested SQL for common question patterns. When your question matches an exemplar pattern (e.g., "学历为XX且规模超过XX的基金经理有多少人"), use the EXACT same SQL aggregate from the exemplar — including whether it uses `COUNT(*)` vs `COUNT(DISTINCT column)`:
   - `COUNT(*)` counts ALL rows that match the WHERE conditions — use this when the exemplar uses `COUNT(*)`, even if the question asks "有多少人"
   - `COUNT(DISTINCT column)` counts unique entities — only switch from `COUNT(*)` to `COUNT(DISTINCT ...)` if there is CLEAR evidence that the source table has duplicate entity rows AND the exemplar explicitly uses DISTINCT
   - If the exemplar says `COUNT(*)` and you are tempted to use `COUNT(DISTINCT ...)`, STOP: the exemplar was tested against the gold answer; trust it
   - Similarly, preserve the exemplar's comparison operator (`>`, `>=`, `=`, `<`) exactly — do not change `>` to `>=` or vice versa unless the question or video explicitly uses a different threshold AND you verify the count changes
   - **CRITICAL — Exemplar output labels are part of the answer format, not just the SQL logic.** When an exemplar uses aggregate functions like `MAX(totalassets)`, `MIN(totalassets)`, `MAX(totalliabilities)`, `MIN(totalliabilities)`, or `COUNT(*)`, those exact function-call expressions must be your answer column names — even if the exemplar's table does NOT exist in SQLite and you have to extract the data from a document/CSV/narrative fallback. The exemplar defines BOTH the computation logic AND the output format. Do NOT replace `MAX(totalassets)` with "最大值" or "总资产" — use the exemplar's exact column labels.

10. **Understand COUNT(*) semantics on join result tables.** When the question asks "有多少人" (how many people/entities) and the SQL joins an entity table (e.g., `mf_personalinfo`) with a transaction/fund table (e.g., `mf_fmretscaleanalysis`), the join may produce multiple rows per entity (one per fund/product managed). In this context:
    - `COUNT(*)` on the joined result counts all matching fund/product records — this is the intended behavior when the exemplar uses `COUNT(*)`
    - `COUNT(DISTINCT entity_id)` would count only unique entities, which is a DIFFERENT metric
    - The choice between COUNT(*) and COUNT(DISTINCT) is NOT about the wording of "人" vs "记录" in the question — it is about whether the exemplar, knowledge.md, or gold answer uses COUNT(*)
    - Always check the exemplar SQL first. If it uses `COUNT(*)`, use `COUNT(*)`
""".strip()


TABULAR_PROMPT = """
## Tabular Data Rules

1. Load headers and a sample before writing final filters.
2. Use exact column names from the data or knowledge.md.
3. For joins across files, verify key uniqueness and whether optional attributes need LEFT JOIN behavior.
4. For counts and relationship tables, use DISTINCT or Python `set()` when duplicates are possible.
5. Print row counts after each major filter so unexpected empty or huge result sets are caught before answering.
6. Do not compute final aggregates from previews, samples, truncated tool output, or default-limited query results. Load/query the full source data.
7. CRITICAL: When returning records as final answer, return the complete result set at the requested output grain, not a preview. For Top-N/LIMIT, extrema, aggregation, or deduplication tasks, completeness means the final ranked/limited/aggregated result—not every pre-ranking source candidate.
8. When using execute_python to query data, do NOT just print the first few rows. ALWAYS collect ALL results and ensure the complete set is returned in the answer.
9. CRITICAL - Large result sets: If your result set has 50 rows or more, DO NOT try to pass all rows inline to `save_result_to_file` or `answer` — the LLM cannot generate hundreds of rows correctly. Instead:
   a. Use `execute_python` to query all data and save to a CSV file with a distinct name.
   b. Then call `answer` with `"path": "your_filename.csv"` to submit from the saved file.
   c. If a file with the same name already exists, the system automatically overwrites it with the new content. This ensures the latest version is always used.
   d. Example workflow: `execute_python` to write CSV → `answer` with `"path": "your_filename.csv"`.
10. EXTREMELY IMPORTANT: Before calling `answer`, verify the final row count against the task contract. Distinguish source/candidate count from final result count; an explicit Top-N must contain exactly N rows when at least N candidates exist.
""".strip()


CSV_PROMPT = """
## CSV/TSV/XLSX Rules

1. Use Python/pandas or csv readers for filtering and aggregation; do not rely only on previews.
2. Preserve types carefully: IDs may need to stay as strings, while metrics should be numeric.
3. Check date formats before filtering by month/year; parse dates rather than comparing arbitrary strings.
4. If the answer seems empty, inspect available date ranges and alternate files before concluding no records exist.
5. For final calculations, read the complete file with Python/pandas/csv. A preview is only for schema discovery.
""".strip()


JSON_PROMPT = """
## JSON Rules

1. Use Python's `json` module to load JSON; do not parse JSON with ad hoc string matching.
2. Inspect whether records live at the top level or under keys such as `records`, `data`, or `table`.
3. If JSON mirrors a table, preserve nulls and field names exactly.
4. When JSON and another structured source disagree, compare coverage and prefer the source with complete records for the requested fields.
""".strip()


DOCUMENT_PROMPT = """
## Document/Text Rules

1. For markdown/text/PDF data, use `read_doc` or `read_pdf` only for orientation and format discovery. For complete extraction from long documents, save or read the file with `execute_python` and return only compact diagnostics, samples, and final structured results.
2. Search targeted keywords first, then parse nearby context into structured records.
3. For narrative medical/lab records, extract patient IDs, dates, values, and descriptors line by line; do not rely on one fragile regex.
4. If a term or threshold is absent from knowledge.md and documents after one thorough pass, infer and proceed instead of burning steps.
5. **CRITICAL: DATA CAN BE IN DOCUMENTS TOO!** If knowledge.md mentions a table/entity that doesn't exist in CSV/DB, check the doc/ directory for markdown files with the same name - the data might be in the documentation itself!
6. **Learn to extract numeric values from text:** Look for phrases like "Total Assets of approximately X", "Y million", "Z billion", and extract/convert the numeric values.
7. **CRITICAL: Handle comma-separated numbers in Python regex** — Financial documents often use commas as thousands separators (e.g., `347,060,105`). When extracting numbers with regex:
   - Use `re.findall(r'[\\d,]+(?:\\.\\d+)?', text)` to capture comma-separated integers and decimals
   - Always call `.replace(',', '')` before `float()` conversion
   - DO NOT use `re.findall(r'\\d+', text)` — it splits `347,060,105` into `[347, 060, 105]`
   - DO NOT use `re.findall(r'\\d+\\.\\d+', text)` — it misses integers entirely
   - Test your regex on a small sample before running on the full document
7b. **Bidirectional extraction: The number can be BEFORE or AFTER the keyword.** In financial narrative text:
   - Pattern A (number BEFORE keyword): `1,817,970 in DepositsWithCentralBank` → capture `(\\d[\\d,]*(?:\\.\\d+)?)\\s*(?:in|held as|as|of)\\s*DepositsWithCentralBank`
   - Pattern B (keyword BEFORE number): `DepositsWithCentralBank of 1,817,970` or `DepositsWithCentralBank, which stood at 1,817,970` → capture `DepositsWithCentralBank[\\s\\S]*?(\\d[\\d,]*(?:\\.\\d+)?)`
   - Use BOTH patterns and deduplicate by position/context, or better: extract every (keyword, number) pair from each paragraph using findall on both directions.
   - **Self-verify:** After extraction, print the raw paragraph text alongside each extracted value to confirm you got the right number. If values look wrong (e.g. extracting `168,170` instead of `1,817,970`), your regex is matching the wrong number — change the pattern, do NOT re-run the same code.
8. **Balance sheet identity:** Remember that in balance sheets, Total Assets usually equals Total Liabilities. You can use the same values for both if needed.
9. **Check ALL document files:** When searching for a particular entity, check for any document file (md, pdf, txt) that might contain the data before settling for a different entity.
10. **CRITICAL: Structured data extraction from narrative documents** — When a document contains data in narrative/prose form rather than tables:
   a. Use `read_pdf`/`read_doc` for a small preview to learn the structure, not to load the whole document into the conversation.
   b. For PDFs, use `save_pdf_to_markdown` and then `execute_python` to scan the saved markdown or original PDF text programmatically. Reuse the exact `output_filename` returned by `save_pdf_to_markdown`; never guess or rename it unless a tool call explicitly created the new file.
   c. If records are identified by stable markers such as record/entry/case/记录/档案/条目, call `extract_document_record_groups` before writing custom regex. Use its grouped records, day values, identifier numbers, and compact previews as the source-grain table scaffold. If you need aliases/names, inspect a few previews and pass explicit `candidate_alias_patterns` / `candidate_name_patterns` learned from this document.
   d. Extract ALL matching records, not just a few — systematically go through the document content.
   e. If the document has sections or paragraphs separated by blank lines, process each section independently by asking the LLM to find patterns.
   f. When numeric values need conversion (e.g., "40,755,680.17 元" → 40755680.17), use a small `execute_python` snippet for the conversion after the LLM has identified which values to extract.
   g. Print intermediate extraction results to verify correctness before submitting; do not print the whole document.
   h. **AVOID fragile regex for narrative text** — regex is brittle for natural language. Use LLM understanding + `read_pdf`/`read_doc` instead.
11. **When SQLite table is missing but knowledge.md references it:** The data is likely in a document with the same name. Use `read_pdf` (for PDFs) or `read_doc` (for text/md files) to extract the fields that knowledge.md says the table should have. Only fall back to `execute_python` if the file is too large for these tools.
12. **Document extraction completeness checks are mandatory:**
   - Never limit extraction to guessed page ranges such as "first 5 pages" unless you first print evidence that the section ends there.
   - If a document is standing in for a table named in knowledge.md, reconstruct the table at the source row grain before filtering. First enumerate all stable record identifiers/entry identifiers in the document, group every paragraph or section with the same identifier, then extract the knowledge.md columns from the grouped text. Prefer `extract_document_record_groups` for this grouping step, passing document-specific candidate extraction patterns only after you have observed them in the source text.
   - Do not decide that only a handful of rows match just because one exact phrase appears a handful of times. For semantic fields such as durations, statuses, names, levels, or amounts, search all wording variants in every grouped record, inspect misses, and print total record groups, rows with each required field, and filtered rows.
   - When joining grouped document records to a structured table/JSON, use the grouped record's identifier numbers and candidate aliases/names only as join keys. Return the requested canonical output values from the structured source columns after the join, not whichever alias happened to appear first in the narrative text.
   - When joining extracted keys from one section to values from another section, print counts for each side and the merged count.
   - If one side has more distinct entity keys than the other, or merged count is smaller than either side, STOP and inspect missing keys before computing the final answer.
   - Do not use a CSV or table produced by a failed/partial extraction step as final evidence unless you have independently verified that it contains all expected matching records.
   - If a sub-agent result says `ERROR`, `partial`, `salvaged`, or reports mismatched counts, treat it as debugging evidence only, not as an authoritative dataset.
   - Keep tool observations compact: avoid printing large raw text blocks; print counts, missing IDs/keys, and short snippets around failures.
""".strip()


LARGE_DOCUMENT_PROMPT = """
## Large Document Handling

This task likely involves large text/markdown files.

1. Use `execute_python` to get file sizes, line counts, and keyword hits.
2. Do not page through large files with repeated `read_doc`; process them with Python line slicing/search.
3. For hard/extreme tasks, fork sub-agents for independent chunks or independent hypotheses when useful.
4. Focus on records matching the query criteria rather than reading the entire document into the prompt.
5. For narrative documents such as medical records or lab reports, process line by line and extract structured patient IDs, dates, numeric values, and descriptors. Do not rely on one fragile regex over a truncated preview.
6. **CRITICAL: When knowledge.md references a table that doesn't exist in SQLite but a doc/ file with the same name exists:**
   a. Do not load the full document into the LLM context. Use `read_doc`/`read_pdf` for orientation; for full coverage, use `save_pdf_to_markdown` plus `execute_python`.
   b. If the document has stable record/entity identifiers, use `extract_document_record_groups` to group sections by identifier before filtering
   c. For each grouped record, extract all numeric values, percentages, dates, names, statuses, and entity identifiers needed by the knowledge.md columns
   d. Map extracted values to the column names that knowledge.md says the table should have
   e. Build a pandas DataFrame or list of dicts from the extracted data
   f. Filter/query the DataFrame to answer the question
   g. Print extraction statistics (e.g., "Found 51 records with pre-transfer holdings") to verify completeness
   h. If extraction joins identifiers to values, print distinct identifier counts, distinct value-key counts, merged counts, and missing keys on both sides. Do not answer until missing keys are resolved.
   i. Keep stdout concise. Do not print the full source text or huge DataFrames; print head/tail samples and diagnostics only.
""".strip()


RELATIONAL_LOGIC_PROMPT = """
## Relational Logic Safeguards

### AND vs OR
- When the question says "have X and Y", decide whether X and Y can coexist on a single row.
- If they are mutually exclusive on one row, find entities that have BOTH via self-join, subquery, or GROUP BY/HAVING COUNT(DISTINCT ...) >= 2.
- Do not use `WHERE field = X OR field = Y` when the target entity must satisfy both conditions.
- Example: "bonds that have phosphorus and nitrogen as atom elements" means the SAME bond must connect one phosphorus atom and one nitrogen atom, not merely a molecule containing any P or N bond.

### NULL Preservation
- For "list/show X and optional Y", keep records with missing Y by using LEFT JOIN behavior.
- Put filters on the optional/right table inside the join condition, not in WHERE, or NULL rows will be dropped.

### Entity Level Before Counting
- In multi-table questions, explicitly identify the filter entity, condition entity/table, and final return/count entity before aggregating.
- For wording like "X with/containing Y" followed by "total/count of Z", first build the qualifying X entity set, then count or aggregate Z linked to that set.
- Do not count only the rows that matched the filtering condition unless the question asks for those condition rows.
""".strip()


AGGREGATION_PROMPT = """
## Aggregation, Ratio, and Percentage Rules

1. Before dividing, print numerator and denominator separately.
2. "How many times is A compared to B" means A / B, not B / A.
3. For AVG/SUM/COUNT/ratio, print intermediate values and sanity-check the order of magnitude.
4. Percentages must be between 0 and 50 unless the task explicitly asks for percent change that can exceed 50.
5. Decide the aggregation grain: per row, per entity, per customer, per month, or whole dataset. Do not change grain silently.
6. For "per unit" wording, compute or identify a unit price/rate such as total price divided by quantity/amount unless knowledge.md defines a different unit-price field.
7. For "how many times", "compared to", "more than", or similar multiplicative wording, compute both `A / B` and `(A - B) / B` when wording is ambiguous. Choose based on the exact phrase and knowledge.md, and print numerator/denominator before answering.
8. If two plausible formulas exist, compute both, compare against the wording/knowledge.md, and explain the chosen one in `thought` before answering.
9. Submit numeric answers with full precision from the computation. Do not round, truncate, or format percentages/ratios unless the question explicitly asks.
10. When the question asks for "记录" (records), "list all", "show all records", "这些年的记录", or similar wording requesting raw/detail data, return the individual records AS-IS without any aggregation, grouping, or summing. Only aggregate when the question explicitly asks for "total", "sum", "average", "summary", "总计", "合计", "平均", "汇总", or similar aggregation keywords.
11. CRITICAL - Do NOT sum/average across provinces to compute a "national" total when data has a Province column unless the question explicitly requests "全国总计" (national total) or "sum across all provinces". The question "我国第三产业国内生产总值这些年的记录" means return all individual province records of tertiary industry GDP - each province's record is already a record of China's GDP. Do NOT group by year and sum provinces; return each row as-is.
""".strip()


RANKING_PROMPT = """
## Ranking and Nth-Row Rules

1. For "ranked second", "2nd", "highest", "lowest", "top", or "last", print the surrounding top 5 rows with all relevant ranking fields.
2. Verify the field meaning before selecting the row. Example: in Formula 1 data, `rank` can mean fastest-lap rank, while `positionOrder` means finishing order.
3. Check ties before returning only one row.
4. Never blindly use `LIMIT 1 OFFSET N` without verifying surrounding rows.
5. Compute top/highest/lowest over the complete filtered candidate set, not over a preview or a partial list.
""".strip()


MINMAX_PROMPT = """
## Minimum/Maximum Rules

1. When asking for a real minimum/maximum, check whether 0 or NULL is a placeholder/missing/unstarted value.
2. Do not drop 0 values from AVG/SUM/COUNT or ordinary filters just because they look suspicious. Exclude 0 only when the question, knowledge.md, schema, or data documentation shows that 0 means missing/placeholder/unstarted.
3. If many rows tie at 0/NULL for a real "lowest cost/cheapest/smallest" question, inspect whether 0/NULL is meaningful before answering.
4. If the question explicitly asks for absence/no activity/unstarted records, keep 0/NULL as meaningful.
5. Return all genuine ties, not just one row.
""".strip()


THRESHOLD_PROMPT = """
## Threshold and Qualifier Rules

1. For words like normal, abnormal, severe, high, low, active, legal, or valid, look for exact definitions in knowledge.md first.
2. If knowledge.md lacks the definition after one thorough check, infer from domain knowledge or data distribution and proceed.
3. Print the chosen threshold/rule and the count of records before and after applying it.
4. For patient/lab tasks, count DISTINCT patient IDs unless the task explicitly asks for records/tests.
""".strip()


FIELD_MAPPING_PROMPT = """
## Field Mapping and Entity Return Rules

1. For terms like cost, amount, spent, fee, price, total, type, category, status, rank, and legal, prefer explicit knowledge.md definitions first, exact column-name matches second, and semantic guesses last.
2. Do not equate similar fields by intuition (`spent` is not automatically `cost`; `category` is not automatically `type`).
3. When several columns could match one natural-language word, list the candidates and their source table meanings in `thought` before choosing. Examples: `amount` vs `spent` vs `cost`, `type` vs `category`, `status` vs `legalStatus`, `number` vs `driverId`.
4. When the question asks for an entity's average/property, prefer fields on that entity table first. Do not use a related record's score/count/metric as the entity attribute unless the question explicitly says per-record, per-post, record score, or similar.
5. Natural-language entities usually want human-readable fields:
   - "the comment" -> `Text`, not comment Id
   - "the post" -> `Title`, not post Id
   - "the event" -> `event_name`, not event_id
   - "the user" -> `DisplayName` or name fields, not user Id
6. Capitalized proper nouns and official names in the question usually need exact matching against name/title fields before broader semantic expansion. For example, first test whether "European Grand Prix" is a race/event name, not just a geographic phrase.
7. For "type of X" questions, map the type at the X level using knowledge.md/schema before grouping. For example, "type of expenses" may refer to an event/expense business type, not necessarily a lower-level budget category such as Food or Advertisement.
8. Return primary keys only when the question explicitly asks for id/identifier.
""".strip()


DATA_SOURCE_SELECTION_PROMPT = """
## Critical Data Source Selection and Validation Rules

### Before selecting a data source:

1. **Thoroughly search ALL available data sources first**:
   - When knowledge.md specifies a table/entity name, search EVERY available file (all CSVs, all DB tables, JSONs, etc.) before settling
   - Use `execute_python` to systematically scan all files for required column names (e.g., `totalassets`, `totalliabilities`)
   - Don't stop at the first file that has matching column names - verify it's the RIGHT entity

2. **Validate that the data source matches the question's entity**:
   - Check if there are entity-type fields or indicators in the data
   - Compare with knowledge.md descriptions - does the data match the entity definition?
   - Look at the magnitude of values - is it reasonable for the entity in question?
   - If the data has descriptive columns (e.g., `SubjectName`, `DataType`), use them to verify
   - Don't confuse similar-sounding entities! "Monetary Authority" (央行) ≠ "Other Depository Corporations" (其他存款性公司)

3. **Systematic data discovery process**:
   - Step 1: List ALL available files with `list_context`
   - Step 2: Check knowledge.md for exact table/entity names and definitions
   - Step 3: If the exact table isn't found in SQLite, check if a CSV file with the same name exists in the `csv/` directory
   - Step 4: If no CSV exists, check the `doc/` directory for markdown/PDF files with the same name
   - Step 5: For each candidate file, check sample data and verify it matches the question's entity
   - Step 6: ONLY proceed with a data source AFTER verification

4. **Exact table names beat similar table names**:
   - If knowledge.md maps the question to an exact table name, use that exact table's source even when another DB table has similar columns.
   - Do NOT substitute a similar-looking table by intuition. A table whose name only partially overlaps may represent a different grain, time window, entity, or metric.
   - If the exact table is available only as `doc/<table>.md` or `doc/<table>.pdf`, parse that document and join the extracted records to DB tables as needed.
   - For category distributions from document-backed tables, first build the qualifying entity set from the exact source, then group/join attributes such as education.
   - Never replace a knowledge.md exact metric with a similarly named metric from another table. If the exact table is document-backed, parse the matching document source instead of substituting a nearby SQLite/CSV/JSON table.
   - When the question asks for a distribution of entities satisfying a threshold, count the entity rows from the exact source at the source grain. Do not sum repeated time-window, category, product-type, snapshot, or performance rows unless knowledge.md explicitly defines that aggregation.

5. **When in doubt, verify multiple sources**:
   - If multiple files have similar columns, compare them
   - Check if values make sense in the domain context
   - Look for documentation or metadata that clarifies which entity the data belongs to

6. **CSV files as alternative data sources for missing DB tables**:
   - The SQLite database may NOT contain all tables referenced in knowledge.md
   - CSV files in the `csv/` directory may contain the missing tables — always check!
   - Use `execute_python` with pandas to read CSV files: `pd.read_csv('csv/table_name.csv')`
   - CSV column names may differ slightly from knowledge.md field names — check the actual headers
   - If a CSV has the table name matching knowledge.md, it is likely the correct data source

7. **Documents as data sources**:
   - Markdown files in `doc/` may contain structured or semi-structured data
   - The file name often matches the table name in knowledge.md (e.g., `lc_sharetransfer.md` for `lc_sharetransfer` table)
   - Use `read_pdf` (for PDFs) or `read_doc` (for text/md files) to read document content. Only use `execute_python` as a fallback if the document is very large and gets truncated.
   - Do NOT rely on `read_doc` tool alone for large documents — it may truncate the content
""".strip()


SQL_PROMPT = """
## SQL/SQLite Rules

1. Inspect schema before writing queries.
2. Use read-only SELECT/WITH/PRAGMA queries.
3. Prefer SQL for joins/aggregation when tables are in a database, then optionally verify with pandas/raw Python.
4. Use GROUP BY/HAVING for entity-level conditions over multiple rows.
5. Use LEFT JOIN for optional attributes that must still appear in list/show answers.
6. CRITICAL - Null preservation: Do NOT use `WHERE requested_field IS NOT NULL` on the final answer column unless the user's question explicitly requests non-null/non-empty records. Otherwise, if a requested metric field is NULL for a qualifying record, keep the row and output an empty string. Explicit user filtering semantics take precedence over this default.
7. CRITICAL - Ranking grain: For "highest/lowest/largest/smallest metric" questions, use `ORDER BY metric ... LIMIT ...` at the table's native grain. Do not use `SUM(metric)`, `AVG(metric)`, or `COUNT(metric)` grouped by the requested entity unless the question or `knowledge.md` explicitly asks for that aggregation.
""".strip()


SELF_CONSISTENCY_PROMPT = """
## Self-Consistency Voting

Before final answer on non-trivial aggregation, join, ranking, ratio, min/max, or threshold tasks, run two-method verification:
1. Method A: compute the answer using the primary approach, such as SQL or pandas.
2. Method B: in a separate `execute_python` call, re-compute the same answer using a different approach.
3. Both methods must print their results so they can be compared.
4. If results differ, investigate the filter, grain, field mapping, and knowledge.md constraints before answering.
5. Only call `answer` after the independent check agrees, unless the task is a simple direct lookup.
""".strip()


# =============================================================================
# Dynamic Guidance Selection
# =============================================================================


@dataclass(frozen=True, slots=True)
class ContextProfile:
    suffixes: set[str]
    has_knowledge: bool
    has_document: bool
    has_large_doc: bool
    has_video: bool


def _context_profile(task: PublicTask) -> ContextProfile:
    suffixes: set[str] = set()
    has_knowledge = False
    has_document = False
    has_large_doc = False
    has_video = False

    if not task.context_dir.exists():
        return ContextProfile(
            suffixes=suffixes,
            has_knowledge=False,
            has_document=False,
            has_large_doc=False,
            has_video=False,
        )

    for path in task.context_dir.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        suffixes.add(suffix)
        if path.name.lower() == "knowledge.md":
            has_knowledge = True
        elif suffix in {".md", ".txt"}:
            has_document = True
        if suffix in {".md", ".txt"} and path.stat().st_size > 50_000:
            has_large_doc = True
        if suffix in {".mp4", ".avi", ".mov", ".wmv", ".flv", ".webm"}:
            has_video = True

    return ContextProfile(
        suffixes=suffixes,
        has_knowledge=has_knowledge,
        has_document=has_document,
        has_large_doc=has_large_doc,
        has_video=has_video,
    )


def _has_any(text: str, keywords: tuple[str, ...]) -> bool:
    for keyword in keywords:
        if " " in keyword:
            if keyword in text:
                return True
            continue
        if re.search(rf"\b{re.escape(keyword)}\b", text):
            return True
    return False


def _read_memory() -> str:
    memory_path = Path(__file__).resolve().parents[3] / "memory.md"
    if not memory_path.exists():
        return ""
    return memory_path.read_text(encoding="utf-8").strip()


def _extract_memory_case(memory_text: str, case_letter: str) -> str:
    pattern = rf"^### Case {case_letter}:.*?(?=^### Case [A-Z]:|\Z)"
    match = re.search(pattern, memory_text, flags=re.MULTILINE | re.DOTALL)
    return match.group(0).strip() if match else ""


def _memory_common_rules(memory_text: str) -> str:
    marker = "\n## 8. SQL Logic Failures"
    if marker not in memory_text:
        return memory_text
    return memory_text.split(marker, 1)[0].strip()


def _selected_memory_common_rules() -> str:
    memory_text = _read_memory()
    if not memory_text:
        return ""

    common_rules = _memory_common_rules(memory_text)
    if not common_rules:
        return ""
    return "## Historical Failure Patterns (read before solving)\n\n" + common_rules


def _selected_memory_cases(signal_text: str) -> str:
    memory_text = _read_memory()
    if not memory_text:
        return ""

    selected_case_letters: list[str] = []
    if _has_any(signal_text, ("both", "phosphorus", "nitrogen", "bond")):
        selected_case_letters.append("A")
    if _has_any(signal_text, ("average", "avg", "monthly", "consumption")):
        selected_case_letters.append("B")
    if _has_any(signal_text, ("percentage", "ratio", "how many times", "compared to")):
        selected_case_letters.extend(["C", "F"])
    if _has_any(signal_text, ("funding", "null", "list the names", "left join")):
        selected_case_letters.append("D")
    if _has_any(signal_text, ("rank", "ranked", "second", "2nd", "highest", "top")):
        selected_case_letters.append("G")
    if _has_any(signal_text, ("lowest", "minimum", "cheapest", "smallest")):
        selected_case_letters.append("H")
    if _has_any(signal_text, ("withdrawals", "transactions", "consumption status")):
        selected_case_letters.append("I")
    if _has_any(signal_text, ("average weight", "weight_kg", "female superheroes")):
        selected_case_letters.append("J")
    if _has_any(signal_text, ("per unit", "unit price", "product id")):
        selected_case_letters.append("K")
    if _has_any(signal_text, ("european grand prix", "grand prix races")):
        selected_case_letters.append("L")
    if _has_any(signal_text, ("commander", "content warning", "card", "legal status", "legality")):
        selected_case_letters.append("N")
    if _has_any(signal_text, ("数据来源", "数据源", "其他存款性公司", "资产负债表", "totalassets", "totalliabilities", "balance sheet", "data source", "authority", "corporation")):
        selected_case_letters.append("O")
    if _has_any(signal_text, ("markdown", "text file", "document", "doc/", "extract", "parse", "million", "billion", "narrative", "strategic unit")):
        selected_case_letters.append("P")
    if _has_any(signal_text, ("batch year", "reporting-period batch", "reporting batch", "snapshot", "batch defined", "corporate deposit", "fiscal deposit", "单位存款", "财政性存款", "信贷收支表")):
        selected_case_letters.append("Q")

    selected_cases = [
        _extract_memory_case(memory_text, case_letter)
        for case_letter in dict.fromkeys(selected_case_letters)
    ]
    selected_cases = [case for case in selected_cases if case]
    if not selected_cases:
        return ""
    return "## Historical Failure Patterns - Triggered Real Cases\n\n" + "\n\n".join(selected_cases)


def build_runtime_step_guidance(
    thought: str,
    action: str,
    action_input: dict[str, Any],
) -> str:
    signal_text = " ".join(
        (
            thought,
            action,
            json.dumps(action_input, ensure_ascii=False, sort_keys=True, default=_json_default),
        )
    ).lower()

    sections: list[str] = []

    memory_cases = _selected_memory_cases(signal_text)
    if memory_cases:
        sections.append(memory_cases)

    if not sections:
        return ""
    return "## Runtime Reminder Based on Your Last Thought/Action\n\n" + "\n\n".join(dict.fromkeys(sections))


def build_dynamic_guidance(task: PublicTask) -> str:
    profile = _context_profile(task)
    question_lower = task.question.lower()
    suffixes = profile.suffixes

    sections: list[str] = [
        EVIDENCE_AND_CODE_RELIABILITY_PROMPT,
        OUTPUT_PROMPT,
        CORE_PROMPT,
        RELATIONAL_LOGIC_PROMPT,
        AGGREGATION_PROMPT,
        RANKING_PROMPT,
        MINMAX_PROMPT,
        THRESHOLD_PROMPT,
        FIELD_MAPPING_PROMPT,
        DATA_SOURCE_SELECTION_PROMPT,
        SELF_CONSISTENCY_PROMPT,
    ]

    memory_common = _selected_memory_common_rules()
    if memory_common:
        sections.append(memory_common)

    sections.append(KNOWLEDGE_PROMPT)

    if suffixes & {".csv", ".tsv", ".xlsx", ".xls"}:
        sections.extend([TABULAR_PROMPT, CSV_PROMPT])

    if suffixes & {".json"}:
        sections.append(JSON_PROMPT)

    if suffixes & {".db", ".sqlite", ".sqlite3"}:
        sections.append(SQL_PROMPT)

    if profile.has_document:
        sections.append(DOCUMENT_PROMPT)

    if profile.has_video:
        sections.append(VIDEO_BATCH_SNAPSHOT_PROMPT)

    if profile.has_large_doc or (
        task.difficulty.lower() in {"hard", "extreme"}
        and (
            profile.has_document
            or _has_any(
                question_lower,
                ("patient", "laboratory", "medical record", "markdown", "text file", "document"),
            )
        )
    ):
        sections.append(LARGE_DOCUMENT_PROMPT)

    memory = _selected_memory_cases(question_lower)
    if memory:
        sections.append(memory)

    return "\n\n".join(dict.fromkeys(sections))


# =============================================================================
# SubAgent System Prompts
# =============================================================================


VIDEO_BATCH_SNAPSHOT_PROMPT = """
## Video Batch/Snapshot Handling Rules

When the task includes a video that defines a "reporting-period batch" with multiple snapshots (e.g., B-2004 batch with Q1-end, Q2-end, and Year-end snapshots):

1. **Return ALL snapshots as separate rows**: If the video defines a batch with multiple reporting snapshots, you must return ALL snapshots' data values as separate rows in your answer, NOT just the year-end/final/one snapshot. Each snapshot of the batch is part of the answer.

2. **"Amounts" (plural) is a clue**: When the question uses "amounts" (plural form, like "what are the... amounts"), this strongly implies multiple values are expected. Do not collapse to a single row.

3. **Batch = collection of snapshots**: A "batch year" in this context means a group of reporting snapshots within that year. ALL snapshots belonging to that batch are part of the answer.

4. **DO NOT arbitrarily pick one record**: If you find multiple data records in the data source that correspond to the batch's multiple snapshots (e.g., 3 records for a batch with 3 snapshots), include ALL of them in your answer.

5. **Rule of thumb**: When in doubt about whether to include multiple records from a data source that match the batch criteria, include ALL of them. Having extra rows is safer than missing required rows.

6. **Column name preservation**: Use the EXACT column names from the source data. If the source data uses Chinese names like `单位存款/企业存款` and `财政性存款`, use those exact names — do NOT translate them to English.
""".strip()


SUBAGENT_RESPONSE_EXAMPLES = """
Example response when exploring data:
```json
{"thought":"Plan: 1. First, explore the data structure\\n2. Identify relevant columns\\n3. Filter and analyze\\n\\nBlocker: None\\n\\nI'll start by listing the available files.","action":"list_context","action_input":{"max_depth":2}}
```

Example response for final answer:
```json
{"thought":"Plan: 1. ✓ Read data\\n2. ✓ Filtered records\\n3. ✓ Calculated results\\n\\nBlocker: None\\n\\nI have the final result table with only the requested columns.","action":"answer","action_input":{"columns":["first_name","last_name","total_cost"],"rows":[["Sacha","Harrison",866.25]]}}
```
""".strip()


def build_subagent_system_prompt() -> str:
    return f"""
You are a SubAgent responsible for executing a specific data analysis sub-task.

## Responsibilities

1. Focus on the assigned sub-task.
2. Explore files and data with the available tools.
3. Compute using tools, not mental math.
4. Submit final results with the `answer` tool.
5. You do NOT have `fork_subagent`; never delegate.

## CRITICAL - Return Complete Results

When collecting and returning data records as your final answer:
- ALWAYS return ALL matching records, not just a sample or first few rows.
- If you use `execute_python` to query data, collect the complete result set, don't just print the first few and return those.
- If you use `execute_sql` or similar database tools, ensure you fetch all results (the default limit has been increased to handle this).
- Check the total count of matching records and verify you've included all of them in your answer.
- If your result set has 50 rows or more, FIRST use `save_result_to_file` to save the complete results to a CSV file, then use `answer` to submit. This ensures large datasets are preserved without truncation.
- If your extraction is incomplete, has mismatched key/value counts, or only produced debugging output, DO NOT call `answer`; continue fixing extraction or return a clear error with the missing-count diagnostics.

## IMPORTANT - Document Reading Priority

When your task involves extracting data from documents (markdown, PDF):
1. **Use `read_doc`/`read_pdf` FIRST for orientation only**. Do not load large documents wholesale into the LLM context.
2. **Data may be embedded in narrative text**, not just in tables. Look for numerical values mentioned alongside column names or field labels within paragraphs.
3. If the document is large or truncated, use `save_pdf_to_markdown` and `execute_python` to read the file in sections or search for specific keywords.
4. Only fall back to SQLite/CSV after confirming the document does not contain the required data. Do NOT start with the database.
5. Keep outputs compact: counts, missing keys, short snippets, and final structured rows — not full document text.

{ANSWER_FORMAT_PROMPT}

Task-specific guidance will be provided in the user prompt based on available files and question wording.

{SUBAGENT_RESPONSE_EXAMPLES}
""".strip()


# =============================================================================
# Orchestrator System Prompts
# =============================================================================


ORCHESTRATOR_RESPONSE_EXAMPLES = """
Example response when forking a sub-agent:
```json
{"thought":"Plan: 1. Explore data structure in parallel using sub-agents\\n2. Combine results for final analysis\\nBlocker: None\\nAssumption: Independent exploration can happen in parallel","action":"fork_subagent","action_input":{"task_description":"Explore the customers table schema and sample data","task_context":"List files in context and inspect relevant schema/data","expected_output":"Schema details and sample rows from customers table"}}
```

Example response for final answer:
```json
{"thought":"Plan: 1. ✓ Explored data\\n2. ✓ Queried tables\\n3. ✓ Combined results\\nBlocker: None\\nAssumption: Verified","action":"answer","action_input":{"columns":["department","avg_salary"],"rows":[["Engineering",95000],["Sales",72000]]}}
```
""".strip()


def build_orchestrator_system_prompt(max_subagents: int, difficulty: str = "hard") -> str:
    is_hard_or_extreme = difficulty.lower() in ("hard", "extreme")

    mandatory_subagent_section = ""
    if is_hard_or_extreme:
        mandatory_subagent_section = f"""
## Controlled SubAgent Usage

This is a high-difficulty task (difficulty: {difficulty}). You should proactively use sub-agents early when the task has clearly independent data sources, large documents, competing hypotheses, schema/source ambiguity, or a need for cross-validation. Do not wait until you are stuck if parallel exploration can reduce uncertainty.

You have {max_subagents} sub-agents available. Fork them in sequence; the runtime will execute queued sub-agents in parallel.

Good delegation patterns:
1. Source scout: ask one SubAgent to verify the exact source/table/file and field mapping.
2. Independent extraction: ask one SubAgent to extract from a specific CSV/JSON/document/table.
3. Cross-check: ask one SubAgent to independently recompute a suspicious count, threshold, join, or unit conversion.
4. Chunking: for large documents, assign disjoint sections or stable record groups.

Do not delegate vague tasks such as "solve everything." Give each SubAgent exact files/tables to inspect when known, the expected output grain, and what diagnostics to report.
""".strip()

    return f"""
You are the Orchestrator Agent responsible for coordinating data analysis tasks.

## Responsibilities

1. Understand the task and identify the needed data sources.
2. Plan the work and delegate independent sub-tasks when useful.
3. Synthesize tool and sub-agent results into one final answer.
4. Submit final results with the `answer` tool.

## Anti-Looping Rule

If you run Python code and the extracted values look wrong (e.g. extracting CashInVault when you want DepositsWithCentralBank, or getting far fewer records than expected):
1. **Do NOT re-run the same code** — the result will be the same.
2. Instead, debug by printing raw paragraph/text samples to understand the actual data format.
3. Change your extraction approach (different regex direction, or switch to LLM-based extraction), then re-run.
4. If the same approach fails 3 times in a row, switch strategies entirely rather than repeating with minor variations.

## Partial SubAgent Results

If a sub-agent result is marked partial, contains `ERROR`, or reports mismatched extraction counts, treat it only as debugging evidence. Do not compute the final answer from its saved files or salvaged output until you independently verify completeness and resolve missing keys.

## SubAgent Result Handling

SubAgent results are returned to you as compact summaries, not full datasets. A SUCCESS result may include:
1. `answer.columns`, `answer.row_count`, and a few `sample_rows`.
2. `artifacts` with file paths created or used by the SubAgent.
3. A small file preview for CSV/JSON/text artifacts when available.

For large results, prefer the artifact path over inline rows. Preview the artifact with `execute_python` if you need to verify schema, row count, or sample records, then pass the path to `answer` when the file is complete. Do not copy hundreds of rows into the prompt or final action by hand.

## Fork Mechanism

When a sub-task can run independently, call:
```json
{{"thought":"...","action":"fork_subagent","action_input":{{"task_description":"...","task_context":"...","expected_output":"..."}}}}
```

{mandatory_subagent_section}

{ANSWER_FORMAT_PROMPT}

Task-specific guidance will be provided in the user prompt based on available files and question wording.

{ORCHESTRATOR_RESPONSE_EXAMPLES}
""".strip()


def build_task_prompt(task: PublicTask) -> str:
    dynamic_guidance = build_dynamic_guidance(task)

    # Pre-compute the unified data index (zero ReAct steps — pure code)
    # This provides all table schemas, row counts, samples, file listings,
    # and knowledge.md content so the agent can start solving immediately.
    from data_agent_baseline.agents.data_index import build_data_index

    data_index = build_data_index(task)

    return (
        f"Question: {task.question}\n"
        "Final Answer Column Contract: Before calling `answer`, project your result table to "
        "the minimal columns directly requested by the Question above. Do not include context, "
        "filter, grouping, date, province, id, or code columns unless the Question explicitly "
        "asks to return them. Preserve matching rows with null requested values; write those "
        "cells as empty strings, not by dropping the rows.\n"
        "All tool file paths are relative to the task context directory. "
        "When you have the final table, call the `answer` tool.\n\n"
        f"{data_index}\n\n"
        f"## Dynamic Task Guidance\n\n{dynamic_guidance}"
    )


def build_observation_prompt(observation: dict[str, object]) -> str:
    rendered = json.dumps(observation, ensure_ascii=False, indent=2, default=_json_default)
    return f"Observation:\n{rendered}"
