# BERTopic Analysis Summary

## Candidate Files
- `dropped_records.csv` (.csv): 0 行, 12 列, 列名=['id', 'reason_raw', 'reason_clean_basic', 'char_len', 'is_empty', 'is_too_short_lvl1', 'is_too_short_lvl2', 'is_low_info', 'is_exact_duplicate', 'exact_duplicate_freq', 'drop_flag', 'drop_reason']
  最优文本列 `reason_raw`，非空率=0.00%，长度P50=0，长度P90=0，重复率=0.00%
- `full_processed_output.csv` (.csv): 2777 行, 12 列, 列名=['id', 'reason_raw', 'reason_clean_basic', 'char_len', 'is_empty', 'is_too_short_lvl1', 'is_too_short_lvl2', 'is_low_info', 'is_exact_duplicate', 'exact_duplicate_freq', 'drop_flag', 'drop_reason']
  最优文本列 `reason_raw`，非空率=100.00%，长度P50=28，长度P90=80，重复率=22.11%
- `low_info_records.csv` (.csv): 0 行, 12 列, 列名=['id', 'reason_raw', 'reason_clean_basic', 'char_len', 'is_empty', 'is_too_short_lvl1', 'is_too_short_lvl2', 'is_low_info', 'is_exact_duplicate', 'exact_duplicate_freq', 'drop_flag', 'drop_reason']
  最优文本列 `reason_raw`，非空率=0.00%，长度P50=0，长度P90=0，重复率=0.00%
- `model_input_for_bertopic.csv` (.csv): 2163 行, 6 列, 列名=['reason_clean_basic', 'freq', 'char_len', 'is_too_short_lvl1', 'is_too_short_lvl2', 'is_low_info']
  最优文本列 `reason_clean_basic`，非空率=100.00%，长度P50=30，长度P90=82，重复率=0.00%
- `short_text_records.csv` (.csv): 65 行, 12 列, 列名=['id', 'reason_raw', 'reason_clean_basic', 'char_len', 'is_empty', 'is_too_short_lvl1', 'is_too_short_lvl2', 'is_low_info', 'is_exact_duplicate', 'exact_duplicate_freq', 'drop_flag', 'drop_reason']
  最优文本列 `reason_raw`，非空率=100.00%，长度P50=2，长度P90=4，重复率=80.00%
- `xunyuanliyou.csv` (.csv): 2777 行, 1 列, 列名=['cg_sourcingschema_sourcingbeizhu']
  未识别到合适文本列。

## Final Input Selection
- 最终选择的输入文件: `model_input_for_bertopic.csv`
- 最终选择的文本列: `reason_clean_basic`
- 选择原因: 文本列 `reason_clean_basic` 非空率高；文件结构更接近建模输入；包含 freq 辅助列；包含 char_len 辅助列；包含低信息标记列；已具备或接近可直接建模状态

## Modeling Readiness
- 结论: 可直接建模
- 输入文档总数: 2163
- 是否触发二次清洗: 否
- 清洗后空值占比: 0.00%
- 长度均值: 39.51
- 长度P10/P50/P90: 12/30/82
- 短文本占比(<=4字符): 0.60%
- 低信息文本占比: 0.00%
- Top10频次质量占比: 3.38%

## Topic Results
- 主题数量（不含 -1）: 26
- 噪声数量与占比: 622 / 28.76%
- 前10大主题规模:
  - Topic 0: Count=107, 0_原因 说明_说明  _说明_原因
  - Topic 1: Count=103, 1_系统 配件_配件 向_配件_  制动
  - Topic 2: Count=86, 2_波士顿_波士顿 项目_一次性_红线
  - Topic 3: Count=81, 3_项目 bom_bom 需求_bom_需求
  - Topic 4: Count=77, 4_- a352_列  _7 列_a352
  - Topic 5: Count=76, 5_系统 一致性_属于_部分 物料_该 部分
  - Topic 6: Count=74, 6_项目 采购_  通用_通用 项目_  长春
  - Topic 7: Count=72, 7_订货_订货 评审_询比 采购_供应商 发起
  - Topic 8: Count=69, 8_供应商 询_补料 裙板_比价_良好 的
  - Topic 9: Count=60, 9_备品_备品  _重庆 15ecp200181028_15ecp200181028
- 对当前 BERTopic 结果的判断: 噪声偏多，建议后续尝试 reduce_outliers。
- 下一步建议(update_topics): 保留接口，当前脚本未默认执行。若主题关键词中文表征不够稳定，建议后续使用 update_topics 优化关键词表示。
- 下一步建议(reduce_outliers): 保留接口，当前脚本未默认执行。若 Topic == -1 占比偏高，可尝试 reduce_outliers。
- 下一步建议(reduce_topics): 保留接口，当前脚本未默认执行。若主题过碎，可尝试 reduce_topics 压缩主题数。
