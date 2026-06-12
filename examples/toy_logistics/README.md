玩具赛题:工厂生产调度
======================

一个极简的国赛风格赛题,用来验证 mcm 全流程跑得通。
问题涉及线性规划 + 灵敏度分析 + 蒙特卡洛模拟,覆盖国赛典型题型。

文件
----

  problem.md        赛题描述(3 个子问题)
  products.csv      3 种产品的利润与资源消耗
  resources.csv     2 种资源的日容量

试跑
----

  # 准备好 .env 里的 DEEPSEEK_API_KEY
  mcm start --slug toy_logistics \
            --problem examples/toy_logistics/problem.md \
            --data examples/toy_logistics/ \
            --budget 3 \
            --verbose

  # 中途可以 Ctrl+C,之后:
  mcm resume --slug toy_logistics

  # 看状态:
  mcm status --slug toy_logistics

  # 产出(在 ~/.mcm/workspace/toy_logistics/outputs/ 下):
  #   paper.tex    LaTeX 源码
  #   paper.pdf    最终 PDF(需要 pandoc + xelatex)
  #   figures/     所有图
  #   tables/      所有表的 CSV
  # 同时 ~/.mcm/workspace/toy_logistics/notebook.ipynb 是完整可复现代码

预期
----

  成本:~$0.5 - $2(具体取决于 LLM 返回长度 + 重试次数)
  耗时:3-10 分钟(大部分时间在建模 + 编码的 LLM 调用上)
  产出字数:3000-6000 字中文论文
