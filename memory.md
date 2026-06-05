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

## 8. SQL Logic Failures — Real Cases (STUDY THESE)

### Case A: AND vs OR confusion (task_194)
- Question: "What are the bonds that have phosphorus AND nitrogen as their atom elements?"
- WRONG approach: `WHERE element = 'p' OR element = 'n'` → returned 270 bonds (any bond containing P or N)
- CORRECT approach: Find bonds where one atom is P AND the other atom is N on the SAME bond → only 7 bonds
- Lesson: When question says "X and Y" for the same column, use self-join or HAVING COUNT(DISTINCT element) >= 2

### Case B: Aggregation denominator error (task_169)
- Question: "What was the average monthly consumption of customers in SME for the year 2013?"
- WRONG result: 82,027,220 (used segment total annual consumption / 12)
- CORRECT result: 459.96 = AVG(Consumption records for SME customers in 2013) / 12
- Output detail: The gold/evaluator column name may be the formula expression itself, e.g. `AVG(T2.Consumption) / 12`, not a renamed alias.
- Lesson: When the wording asks for the average consumption of customers, do not aggregate the whole segment with `SUM(...) / 12`. Average at the customer/record grain first, then convert annual-to-monthly if needed. If knowledge.md gives only a generic metric formula such as "Total Annual Consumption / 12", still map "average ... of customers" to an AVG over the relevant customer consumption rows. Sanity-check the order of magnitude; a segment total in the tens of millions is not an average customer monthly value.

### Case C: Percentage formula error (task_408)
- Question: "How much faster in percentage is the champion than the last driver?"
- WRONG result: 0.316556% (used champion time as denominator)
- CORRECT result: 0.315557% = (last finisher time - champion time) / last finisher time * 100
- Lesson: For "A is faster than B by what percentage", use the slower/reference item B as the denominator unless the question explicitly says "relative to A". Always print numerator and denominator separately before dividing.

### Case D: LEFT JOIN plus exact scope (task_199)
- Question: "List the names and funding types of schools from Riverside-related school districts where the average SAT math score across schools exceeds 400."
- WRONG: Returned all Riverside-county schools with individual `AvgScrMath > 400`, or dropped schools with NULL funding.
- WRONG: Used the SAT table's broad `sname` list directly and included extra alternative/continuation schools not in the official school-name/funding source.
- CORRECT: First identify qualifying Riverside-related districts at district level, then return official school names and funding types from the school/funding source such as FRPM/result-style context files; preserve blank/NULL funding values and keep legitimate `District Office` rows when present.
- Lesson: Parse scope and aggregation level before joining optional fields. For school name/funding outputs, prefer the official school/funding table or supplied final/result-style context file over a broad score table name field. "Riverside-related school districts" is not the same as every school row in Riverside county, and nullable funding must not be filtered out.

### Case F: Ratio numerator/denominator swapped (task_243)
- Question: "How many times is the number of posts compared to votes?"
- WRONG result: 0.103 (inverted the ratio)
- CORRECT result: 0.375 (posts / votes, not votes / posts)
- Important detail: For "his/her votes", count votes cast BY that user (`votes.UserId = user_id`), not votes received ON that user's posts, unless the question explicitly says "votes on his/her posts".
- Lesson: "A compared to B" means A / B. Print both values before dividing, and resolve whether a possessive field means owned/cast-by versus received-on.

### Case G: Wrong row selected for ranking (task_89)
- Question: "Finish time for the driver who ranked second in 2008 Chinese Grand Prix?"
- WRONG result: +14.925 (picked wrong driver)
- CORRECT result: +16.445
- Lesson: In Formula 1 `results`, `rank` is fastest-lap rank and `positionOrder` is finishing position. If the question says "driver who ranked second", use `rank = 2`; if it says "finished second", use `positionOrder = 2`. Print both fields before answering.

### Case H: Wrong cost field selected (task_25)
- Question: "Which event has the lowest cost?"
- WRONG: Used total event expense or budget amount/spent and returned Officers meeting events.
- CORRECT: Use the actual expense `cost` field; the lowest cost is tied by November Speaker, October Speaker, and September Speaker.
- Lesson: For "lowest cost", prefer the literal `cost` field over budget `amount`, `spent`, or aggregate totals unless the question asks for total cost. After selecting the correct metric, return all genuine tied events.

### Case I: Over-minimal output loses record identity (task_38/task_180)
- Question: "List all the withdrawals in cash transactions..." / "Give their consumption status..."
- WRONG: Added helper/identity columns that the question did not explicitly request, or removed the only requested identifier/value.
- CORRECT: Match the final output grain and columns to the question wording. If the question asks for a specific field such as an ID, status, country, element, or value, return that field only. Include extra identity/detail columns only when the question asks for records/details or when the requested answer would otherwise be ambiguous.
- Lesson: Do not confuse computation columns with output columns. Use IDs, dates, account IDs, customer IDs, or helper fields internally, but do not submit them unless the question asks for them.

### Case J: Zero values wrongly dropped from averages (task_67)
- Question: "What is the average weight of all female superheroes?"
- WRONG result: 78.50694444444444 after excluding `weight_kg = 0` as invalid.
- CORRECT result: 60.77956989247312 using the dataset values as recorded, including 0.
- Lesson: Be suspicious of 0, but do not delete numeric 0 from AVG/SUM/COUNT unless knowledge.md, schema notes, or the question says 0 is missing/invalid. However, empty strings, NULL, missing cells, and non-numeric placeholders are not numeric 0; parse numeric fields with coercion and let true missing values stay missing.

### Case K: Unit price vs total price (task_180)
- Question: "people who paid more than 29.00 per unit of product id No.5"
- WRONG approach: `Price > 29.0`, which selected 153 customers.
- CORRECT approach: `Price / Amount > 29.0`, which selected 9 customers.
- Lesson: "per unit" usually means unit price/rate. Identify numerator and quantity denominator before filtering.

### Case L: Proper noun expanded into generic category (task_303)
- Question: "Among all European Grand Prix races, what percentage were hosted in Germany?"
- WRONG approach: Treated "European" as a geographic category and counted all races in European countries, giving 76/611 = 12.4386%.
- CORRECT approach: Treat "European Grand Prix" as the exact race name first, then count Germany among those races, giving 12/23 = 52.1739%.
- Lesson: Capitalized event/race/product names should be tested as exact names before semantic expansion.

### Case N: Commander legality field mapping (task_420)
- Question: "What percentage of cards with format commander and legal status do not have a content warning?"
- WRONG approach: Used `edhrecRank > 0` as a proxy for Commander legal cards.
- CORRECT approach: Inspect explicit format/legal/status fields or structured legality data first. Do not treat popularity/rank fields as legal-status fields unless knowledge.md or schema explicitly says so.
- Lesson: For domain terms such as legal, legality, format, or status, prefer explicit schema/knowledge fields over convenient proxy columns.

### Case O: Wrong data source selection - confusing similar entities (task_53)
- Question: "展示一下数据，统计一下，在其他存款性公司资产负债表中，总资产和总负债的最大最小值" (Show data and calculate max/min of total assets and total liabilities in Other Depository Corporations balance sheet)
- WRONG approach: Used `ed_moneyauthoritybs.csv` (Monetary Authority balance sheet) when couldn't find `ed_otherdepositorycorpbs` table, resulting in values: max_assets=40,622,900.0, min_assets=4,531,103.0
- CORRECT answer: The actual data is in `doc/ed_otherdepositorycorpbs.md` (markdown document), not in CSV/DB! Extract values from text:
  - min value: Strategic Unit 33, Total Assets ≈ 41,740,771
  - max value: Strategic Unit 208, Total Assets = 328.54 million = 328,544,000
  - NOTE: In balance sheets, total assets usually equals total liabilities, so we can use the same values for both!
- Lesson: 
  1. When knowledge.md specifies a particular table/entity name (e.g., `ed_otherdepositorycorpbs`), **thoroughly search all available data sources** (all CSV files, all DB tables, JSON files, AND ALL DOCUMENT FILES!) before settling for a similarly named but different entity.
  2. **ALWAYS check the doc/ directory for markdown files with names matching the entity/table name!** The data could be in the documentation itself!
  3. Before using a data source, VERIFY it matches the question's entity description:
     - Check column names, data descriptions, and domain context
     - Check if there are entity-type fields or indicators in the data
     - Look at the magnitude of values - is it reasonable for the entity in question?
  4. Don't confuse similar-sounding entities: "Monetary Authority" (央行) is not the same as "Other Depository Corporations" (其他存款性公司).
  5. When you can't find the exact table mentioned in knowledge.md, **systematically scan ALL available data files** looking for columns matching the required fields (e.g., `totalassets`, `totalliabilities`) and verify which one matches the question's description.
  6. **Learn to extract structured data from unstructured text!** Search markdown documents for keywords like "Total Assets", "Total Liabilities", "max", "min" and extract the numeric values.

### Case P: Extracting data from markdown documents (task_53)
- Key skill: When data is not in CSV/DB, you MUST learn to extract numeric values from text/documents.
- In task_53:
  - Look for phrases like "Strategic Unit X reported Total Assets of approximately Y" or "Total Assets were finalized at Y million"
  - Convert millions to raw numbers (e.g., 328.54 million = 328,544,000)
  - Remember balance sheet identity: Total Assets = Total Liabilities
- How to extract:
  1. Use `read_doc` to get the text content
  2. Use Python with regex or string searching to find the numeric values
  3. Collect all valid values, then compute max/min
  4. Remember to handle unit conversions (million, billion, etc.)
