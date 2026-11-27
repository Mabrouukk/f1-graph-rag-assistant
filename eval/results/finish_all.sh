#!/bin/zsh
cd "/Users/mabrouk/Desktop/Milestone 3 ACL/eval"
PY=../.venv/bin/python
while pgrep -f "eval_llm.py --version 2" >/dev/null; do sleep 10; done
$PY eval_llm.py --version 2 > results/run_llm_v2_final.log 2>&1 && echo "STEP llm_v2 ok" || echo "STEP llm_v2 FAILED"
$PY eval_explanations.py > results/run_explanations.log 2>&1 && echo "STEP explanations ok" || echo "STEP explanations FAILED"
$PY error_analysis.py > /dev/null 2>results/err_ea.log && echo "STEP error_analysis ok" || echo "STEP error_analysis FAILED"
$PY plot_results.py > /dev/null 2>results/err_plot.log && echo "STEP plots ok" || echo "STEP plots FAILED"
$PY qualitative_sheet.py > results/qualitative_items.txt 2>&1 && echo "STEP qualitative ok" || echo "STEP qualitative FAILED"
echo "ALL DONE"
