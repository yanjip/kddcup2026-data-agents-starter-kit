# Failure Patterns — DO NOT REPEAT

## 1. Always map question keywords to knowledge.md FIRST
- Before writing any query, map every keyword in the question to the exact definition in knowledge.md
- Pay special attention to: Metric Definitions, Ambiguity Resolution, and Exemplar Use Cases
- If knowledge.md does not contain the definition you need, **stop searching repeatedly** and infer from the actual data

## 2. Output columns must strictly match the question
- Return ONLY the columns explicitly requested. Never include intermediate calculation columns
- "List all X" means return ONLY the X column, not the entire row
- But when the task asks to list/show records, transactions, people, customers, or events matching conditions, keep the identifying columns needed to identify each returned row, plus the requested value/status fields
- Multiple metrics must be output horizontally (multiple columns in one row), never pivoted vertically (multiple rows)

## 3. Tool failure requires a strategy switch, not a retry
- **If the same code or tool fails twice, the third attempt MUST use a completely different approach**
- `execute_python` JSON parse error → check for nested double quotes in the code; switch to single quotes or triple quotes
- `execute_python` repeated failures → immediately switch to `read_doc`, `read_csv`, or SQL tools
- Never fall into the "try again and it might work" trap

## 4. Break every question into a three-step sanity check
- Filter: What am I filtering on?
- Compute: What am I calculating? (ratio? sum? average? count?)
- Return: What columns should I output?
- After each step, ask: does this literally match the wording of the question?

## 5. Be suspicious of zeros and anomalies
- When MIN/MAX returns 0, verify whether 0 is a real recorded value or a placeholder/missing-data marker
- Do NOT remove 0 values from averages/sums/counts unless knowledge.md, the schema, or the question explicitly says 0 means missing/invalid
- When the result row count is unexpectedly high or low, recheck the filtering conditions
- When more than half the returned values are null/empty, recheck the data source and join conditions

## 6. Code style rules for Python snippets
- Prefer single quotes `'` or triple quotes `"""` for strings inside Python code to avoid nested double-quote issues in JSON
- Do NOT use `subprocess.run` with grep to parse JSON files; use Python's built-in `json` module instead

## 7. Large document handling rules
- Do NOT repeatedly use `read_doc` with offset to "page through" a large file
- Use a single `execute_python` call for keyword scanning; if nothing is found, infer from what you already know
- Do NOT spend more than 3 steps on any single large document

## 8. SQL Logic Failures — Key Lessons

### Case A: AND vs OR confusion
- When question says "X and Y" for the same column, use self-join or HAVING COUNT(DISTINCT element) >= 2

### Case B: Aggregation denominator error
- When the wording asks for the average consumption of customers, do not aggregate the whole segment with `SUM(...) / 12`. Average at the customer/record grain first, then convert annual-to-monthly if needed. Sanity-check the order of magnitude.

### Case C: Percentage formula error
- For "A is faster than B by what percentage", use the slower/reference item B as the denominator unless the question explicitly says "relative to A".

### Case D: LEFT JOIN plus exact scope
- Parse scope and aggregation level before joining optional fields. For school name/funding outputs, prefer the official school/funding table or supplied final/result-style context file over a broad score table name field.

### Case F: Ratio numerator/denominator swapped
- "A compared to B" means A / B. Print both values before dividing, and resolve whether a possessive field means owned/cast-by versus received-on.

### Case G: Wrong row selected for ranking
- In Formula 1 `results`, `rank` is fastest-lap rank and `positionOrder` is finishing position. If the question says "driver who ranked second", use `rank = 2`; if it says "finished second", use `positionOrder = 2`.

### Case H: Wrong cost field selected
- For "lowest cost", prefer the literal `cost` field over budget `amount`, `spent`, or aggregate totals unless the question asks for total cost.

### Case I: Over-minimal output loses record identity
- Match the final output grain and columns to the question wording. Do not confuse computation columns with output columns. Use IDs, dates, account IDs, customer IDs, or helper fields internally, but do not submit them unless the question asks for them.

### Case J: Zero values wrongly dropped from averages
- Be suspicious of 0, but do not delete numeric 0 from AVG/SUM/COUNT unless knowledge.md, schema notes, or the question says 0 is missing/invalid.

### Case K: Unit price vs total price
- "per unit" usually means unit price/rate. Identify numerator and quantity denominator before filtering.

### Case L: Proper noun expanded into generic category
- Capitalized event/race/product names should be tested as exact names before semantic expansion.

### Case N: Commander legality field mapping
- For domain terms such as legal, legality, format, or status, prefer explicit schema/knowledge fields over convenient proxy columns.

### Case O: Wrong data source selection - confusing similar entities
- When knowledge.md specifies a particular table/entity name, **thoroughly search all available data sources** before settling for a similarly named but different entity.
- **ALWAYS check the doc/ directory for markdown files with names matching the entity/table name!**
- Before using a data source, VERIFY it matches the question's entity description.

### Case P: Extracting data from markdown documents
- When data is not in CSV/DB, you MUST learn to extract numeric values from text/documents.
- Use `read_doc` to get the text content, then use Python with regex or string searching to find the numeric values.
- Remember to handle unit conversions (million, billion, etc.)
- **Use ONE comprehensive `execute_python` call** to extract ALL data, not iterative refinement across multiple calls. Aim to extract everything in 1-2 calls max.
- **CRITICAL: Comma-separated numbers** — Financial values in narrative text often use commas as thousands separators (e.g., `347,060,105`). Your regex MUST handle commas:
  - Good: `re.findall(r'[\d,]+(?:\.\d+)?', text)` then `.replace(',', '')`
  - Bad: `re.findall(r'\d+\.\d+', text)` — this misses integer values entirely
  - Bad: `re.findall(r'[\d]+', text)` — this splits `347,060,105` into separate parts
- **Look for "of" patterns**: In English financial documents, look for patterns like:
  - "Total Assets of X" (value follows the word "of")
  - "valued at X"  
  - "approximately X million/billion"
  - "reaching X" / "grew to X" / "recorded at X"
- **One-shot strategy**: Use `re.findall(r'([\d,]+(?:\.\d+)?)\s*(million|billion)?', text, re.I)` to find all numbers with their unit suffix in one pass, then convert (million→*1e6, billion→*1e9) and find the max.
- **Date-value pairing**: Look for dates (`20XX-XX-XX`) and their nearby numeric values in paragraphs together. If the document is organized by entity/section, search for keywords like "Total Assets" and extract the value from the same sentence or paragraph.

### Case Q: Batch with multiple snapshots — return ALL snapshot records
- When a video defines a "reporting-period batch" with multiple snapshots (e.g., B-2004 batch with Q1-end, Q2-end, Year-end snapshots), you MUST return ALL snapshots' data values as separate rows in your answer.
- Do NOT pick only the year-end/final snapshot. ALL snapshots belonging to the batch are part of the answer.
- Use the EXACT column names from the source data (keep Chinese names like `单位存款/企业存款`, NOT English translations like `corporate_deposits`).
- Do NOT add extra grouping columns like `batch_year` that were not requested.
- The question using "amounts" (plural) is a clue that multiple rows are expected.
- Example: task_35 asked for corporate deposit and fiscal deposit amounts for B-2004 batch (3 snapshots), but the agent returned only year-end (1 row) instead of all 3 snapshot rows, used English column names instead of Chinese, and added an extra `batch_year` column.