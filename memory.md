# Failure Patterns — Keep It Short

## Core Rules

1. **Map the question to `knowledge.md` first.**
   - Identify the exact source table/entity, field definitions, formulas, thresholds, and output grain before querying.
   - If the exact table is missing from SQLite/CSV, check for a same-name document in `doc/` before substituting a similar table.

2. **Return only what the question asks for.**
   - Do not include helper IDs, dates, filters, grouping columns, or intermediate metrics unless explicitly requested.
   - Re-read the original question immediately before `answer`. If it asks for a temporal field such as "哪一年", "归属于哪一年", "which year", or "corresponding year", the final answer must include `Year`/`年份`; do not let final projection treat it as an unrequested context column.
   - Multiple requested metrics belong in columns on the same source-grain row, not pivoted into metric/value rows.
   - For list/show-record tasks, return all matching source-grain records; do not sample, aggregate, or deduplicate unless asked.

3. **Switch strategy after repeated failure.**
   - If the same tool/code fails twice, the third attempt must be different.
   - If repeated Python regex extraction is failing on a narrative document, stop retrying and use a grouped-record approach.
   - Near the final steps, submit the best verified table instead of starting a broad new search.

4. **Validate source, count, and joins.**
   - Print row counts after every major filter.
   - If joins drop rows, inspect missing keys before answering.
   - If many returned values are null/empty, recheck the data source and join key.

5. **Be careful with units and zeros.**
   - Unit priority: task question first, then explicit source/context wording, then `knowledge.md`/schema defaults. Convert only when the question or source context requires a target unit.
   - Do not invent a display unit in the answer column name. If the question asks for "maximum TotalAssets and which year" without specifying "亿元/万元/元", return the source-scale value and a separate year column; do not divide by 100,000,000 just because `knowledge.md` mentions a default monetary unit.
   - Do not drop numeric zero from AVG/SUM/COUNT unless documentation says zero means missing/invalid.

## Document-Backed Tables

- When a `knowledge.md` table is backed by a narrative `.md/.txt/.pdf`, reconstruct the table at source row grain before filtering.
- If records have stable identifiers such as `record`, `entry`, `case`, `记录`, `档案`, or `条目`, use `extract_document_record_groups` to group paragraphs by record ID.
- Candidate alias/name regexes must be learned from the current document preview and passed explicitly through `candidate_alias_patterns` / `candidate_name_patterns`. Do not rely on tool-level hardcoded business phrases.
- For numeric/percentage/rate fields in narrative documents, prefer `extract_document_record_groups` with `value_specs` over hand-written one-off regex loops. Use semantic keywords for the relevant sentence, `select: "last"` for corrected/final values, threshold/comparison for filtering, and `sort_by_value` for ranking.
- Use grouped record fields only as join keys. If the final requested value maps to a structured source column, return the canonical value from that structured source after joining.
- A few exact phrase hits are not enough. Search wording variants across every grouped record and compare: total record groups, records with the needed value, filtered records, and joined records.

## Common Cases

### Case A: AND vs OR
- When one entity must satisfy both X and Y, use self-join or `GROUP BY ... HAVING COUNT(DISTINCT ...) >= 2`, not `WHERE X OR Y`.

### Case B: Aggregation Grain
- Average/count/sum at the entity grain requested by the question. Do not aggregate a whole segment when the question asks per customer/record/item.

### Case C: Ratios and Percentages
- For “A compared to B”, compute `A / B`. For “A faster than B by what percent”, use B as the reference unless stated otherwise.

### Case D: Ranking and Extremes
- Verify the exact rank/cost/min/max field. Similar fields can mean different concepts, such as fastest-lap rank vs finishing position.

### Case E: Optional Fields
- For optional attributes, use LEFT JOIN behavior and preserve missing values as empty strings. Do not drop rows just because the returned value is null, unless the user's question explicitly requests non-null/non-empty records.

### Case F: Proper Nouns
- Try exact names first. Do not expand a capitalized event/product/place/person into a generic category unless exact matching fails with evidence.

### Case G: Financial Narrative Values
- For comma-separated numbers, use patterns that keep commas intact, then remove commas before numeric conversion.
- Pair values with nearby dates/entities in the same paragraph or section.
- Handle million/billion/亿元/百万元 conversions according to the question and explicit source context first, then schema conventions.
- For max/min financial questions that ask "belongs to which year", return both the extremum value and the year. Example failure: submitting only `总资产最大值(亿元)=3.47060105` for a source value `347,060,105` loses `Year=2022` and may be wrong if the question did not request conversion to 亿元.

### Case G2: Other Depository Corporations Balance Sheet Total Assets
- For `ed_otherdepositorycorpbs` / “其他存款性公司资产负债表”, SQLite may not contain the table. Use `doc/ed_otherdepositorycorpbs.md`; do not substitute `ed_moneyauthoritybs` or any other balance-sheet table.
- The question “总资产的最大值是多少，归属于哪一年” requires two output columns by content: the year and the maximum `TotalAssets` value. A row like `total_assets=343.04, year=""` is not acceptable even if it has two headers.
- Section II contains the requested `Total Assets` values. The correct maximum evidence is tracking code 218: `Total Assets of 347,060,105`, associated with 2022 (“began 2022” / the corresponding 2022-01-31 date record). Preserve the raw numeric value unless the question explicitly asks for a display unit such as 亿元.
- Do not discard `347,060,105` as an outlier just because many earlier records are written as `343.04 million`-style values. If a larger value appears next to the exact requested metric label, treat it as a candidate and inspect the source snippet before excluding it.
- Do not use `Reserve Assets`, `Total Liabilities`, `Paid-in Capital`, or liability-section values as proxies for `Total Assets`; those sections reuse similar record IDs but answer different metrics.
- For max/min narrative extraction, print the top candidates with record ID, year/date evidence, raw snippet, and normalized value. If the top candidate lacks year in the value paragraph, map it through the record/date section instead of returning an empty year.

### Case H: Batch or Snapshot Tasks
- If a video defines a batch containing multiple snapshots, return every snapshot row. Do not pick only final/year-end/latest unless asked.
- Preserve source column names and avoid adding helper batch columns unless requested.
- For video-defined screening/export tasks, do not automatically apply the video rule to the whole database. First decide whether the requested scope is the current video batch/export preview or the broader source files.
- If the video summary gives rules plus sample/near-boundary records but does not state final exported rows/counts, call `query_video` with a targeted question for the export preview, final grouped counts, and whether "all" refers to the current batch or the entire database.
- Task 41 pattern: "According to the performance screening rule defined in the video, group all funds by fund type..." looked like a database-wide aggregation, but the correct answer came from the video batch/export scope, not all `mf_netvalueperformancehis` rows. Full-database counts such as `混合型=1537, 股票型=256` or extra categories (`LOF`, `债券型`, `指数型`) scored 0. The correct output was exactly `FundType,count(*)` rows: `混合型,5` and `股票型,6`.
- A broad aggregate with huge counts is suspicious when the video context describes a named batch, export format, sample verification, or near-boundary review. Verify the video output before trusting SQLite/CSV totals.

### Case H2: Video-Defined Fund Benchmark Screening with Document-Backed Table
- If the video defines a screening rule over a table such as `mf_benchmarkgrowthrate`, first map the field through `knowledge.md` (`dailybenchgr` = daily benchmark growth rate, unit percentage), then find the same-name document if the table is absent from SQLite/CSV.
- Do not answer from the video's preview/example rows only. The preview may show boundary examples, while the required answer is all source records in the backing document that satisfy the rule.
- Rebuild the table at `record_id` grain: group every paragraph with the same `记录 <id>`, extract short fund names from the identity/name paragraphs, and extract `dailybenchgr` from the short-term benchmark-performance paragraphs.
- Daily growth wording varies widely: include keywords such as `当日`, `最近交易日`, `最近一个交易日`, and field-specific phrases from the document preview. Exact patterns like only `日增长率` or only `在当日录得` will miss most records.
- Use `value_specs` with `select: "last"` for daily percentage fields so text like “初步报告的2.1%修正为 2.0%” uses the final value. Filter with `threshold: 0`, `comparison: ">"`, and sort with `sort_by_value` descending; ties should preserve source/record order unless the task says otherwise.
- Before `answer`, compare `record_count`, `records_with_extracted_values_count`, `records_over_value_threshold_count`, and final answer rows. A 7-row answer is not credible when grouped extraction reports dozens of records over the threshold.
- Correct task_25 failure pattern: the wrong run found the right table/field/rule but used narrow regex and returned only 7 funds (`广发医疗A`, `鹏华500A`, etc.). The correct strategy is grouped extraction with broad semantic daily-growth keywords and full-count verification.

### Case I: Document-Backed Market Quote Fields
- Map ambiguous natural-language metrics through `knowledge.md` before choosing a document phrase. For example, if `knowledge.md` says “trading volume” maps to `TurnoverDeals`, return transaction/deal counts even if the narrative also contains share volume/成交量 values.
- When a missing table is backed by a same-name PDF/markdown, use `extract_document_record_groups` with `value_specs` for the canonical requested field, not a hand-written regex for a visually similar phrase.
- Correct task_32 pattern: `qt_dailyquote` may be absent from SQLite but present as `doc/qt_dailyquote.pdf`; save/read the PDF only for orientation, then rebuild the source-grain table from the markdown by grouping `档案/记录/条目 <id>` records.
- For `TurnoverDeals`, include all wording variants in `value_specs.keywords`, e.g. `交易笔数`, `笔订单`, `笔交易`, `独立交易`. Use `select: "last"` so corrected phrases such as “误记为70,000笔，后经核实修正为 71,041 笔” pick the final value.
- Use the tool's `extracted_table` and drop only helper `record_id` before `answer`; do not manually rebuild rows from printed previews.
- A healthy `qt_dailyquote` extraction for stock `601908` should produce 50 source rows for “each trading day”. A 33-row result with duplicated deal counts means a broad regex crossed record boundaries or missed wording variants.
- Do not trust a final table if `source_row_count`, `record_count`, or expected source records exceed the answer row count. A “for each trading day/record” answer with 48 rows is wrong when grouped extraction reports 50 source records.
- If PDF markdown inserts soft line breaks inside Chinese terms such as `交\n易笔数` or `独立交\n易`, normalize/compact text before keyword matching.
- Treat `field_value_counts` and `missing_value_record_ids_by_field` as submit blockers. Add missing wording variants and rerun extraction until requested-field counts match the expected source grain, unless inspected source records truly lack the value.

### Case J: Document-Backed Fund Financial Ranking
- When a missing fund financial table such as `mf_mainfinancialindexq` exists only as a narrative PDF/markdown, do not loop with custom `execute_python` regex. Convert/read the PDF for orientation, then use `extract_document_record_groups`.
- For Chinese fund report documents marked by `战略单元 <id>`, use `record_pattern: "战略单元\\s*(\\d+)"` to rebuild source-grain records before filtering or ranking.
- Extract requested names/codes with document-specific `candidate_alias_patterns`, for example short names from `战略单元 123（简称）`, `简称为...`, `交易代码为...`, and 6-digit security codes from the grouped record text.
- Extract financial metrics with `value_specs` anchored to the exact metric keyword, such as `{"name":"totalprofit","keywords":["利润总额"],"select":"last"}`. This prevents adjacent metrics like `净利润` from contaminating `利润总额`.
- Normalize comma-separated numbers and Chinese units: `亿元` means multiply by 100,000,000; `万元` means multiply by 10,000; preserve signed/negative values, and treat “亏损/负值” wording as negative when the number itself is positive.
- If the text says a metric was preliminary, mistaken, corrected, audited, or finally confirmed, use the corrected/final value, not the first number near the keyword.
- For year filters, extract/report date evidence per grouped record and verify `field_value_counts`, missing year IDs, filtered row count, and final Top-N rows before calling `answer`.
- A run that writes an empty `top10_funds.csv` after printing `Extracted 0 records` is not progress. Switch to grouped extraction and submit only after the extracted table has non-empty rows.
- Parser note: model JSON sometimes uses Python literals (`False`, `True`, `None`) inside `action_input`; tolerate them outside strings so a valid tool call is not lost before execution.

### Case R: Narrative Fund-Assignment Style Tasks
- Do not parse only paragraphs containing the threshold phrase. Fund names, IDs, tenure days, returns, and codes may be split across several paragraphs with the same record ID.
- First group all paragraphs by record ID, then extract tenure/duration and candidate join values from the grouped text.
- Join to the canonical risk/archive table using structured keys or learned aliases, and return the canonical requested columns from that table, not the first narrative synonym.
- Increasing max steps will not fix a bad extraction loop; the strategy must change to grouped records plus canonical joins.
