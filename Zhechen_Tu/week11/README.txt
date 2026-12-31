Zhechen Tu｜第十一周｜课程作业查漏技能

这门课每周用 GitHub PR 交作业。只看主分支会把待审批的作业误判成漏交。
我制作了 check-course-weeks，并用本地 Qwen2.5 和 Python harness 做补交前后对照。

运行结果
同一个问题“请检查截至第10周的课程作业有没有漏交，列出待审批的周次。”
第一次读取补交前保存的 GitHub 快照，唯一未找到的是 week08。
第二次实时查询 GitHub，week08 变为待审批，关联 PR #174。其余九周主分支已有。
对照记录截止第十周，便于在第十一周提交前复现。

加载与执行
harness.py 从 skills/check-course-weeks/SKILL.md 解析 YAML 元数据和正文，
将技能说明与自然语言问题一同传给 Ollama 的 qwen2.5:1.5b。模型返回工具和截止周。
harness 检查工具名与周数，只允许调用已注册的 scripts/check.py。程序按实际文件路径
归类，输出明细和需关注的周次。运行记录包含技能 SHA-256、模型名、计划和数据时间。
这是单技能运行器。脚本本身只读 GitHub，查询失败会退出，不会自动补交。

复现
在 week11 目录使用 Python 3.9 或更新版本。离线复核已保存的两次运行只需标准库。
  python3 verify.py
如需让模型重新加载技能，安装 PyYAML，启动 Ollama 并准备模型。
  python3 -m pip install -r requirements.txt
  ollama pull qwen2.5:1.5b
  python3 harness.py "请检查截至第10周的课程作业有没有漏交，列出待审批的周次。" --snapshot results/before.json
  python3 harness.py "请检查截至第10周的课程作业有没有漏交，列出待审批的周次。" --snapshot results/after.json
实时查询还需已登录的 GitHub CLI，省略 --snapshot 即可。
  python3 harness.py "请检查截至第11周的课程作业有没有漏交"
本机演示用 --port 11509 指向临时本地 Ollama 实例，默认端口 11434。
实际运行时可检查 plan.through 是否符合请求。模型可能误解中文数字，建议写阿拉伯数字。

边界
固定查询课程仓库 nlp-bpQPh/hub-uqEr 的 main、Zhechen_Tu 目录与 tuzhechen2005 的 PR。
只识别 weekNN 路径。主分支目录存在不能证明内容正确，也不能证明老师打分。
关闭但未合并且没有主分支目录的周次列为需复查。达到 200 个 PR 或文件列表不完整时会报错。
结果中的原始快照只保存周目录、PR 编号、状态、涉及周数与来源信息。
代码与运行核验由 Codex 协助完成。
