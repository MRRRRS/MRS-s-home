# 白酒行业年报问答知识库（作业三 · 方向 A）

把 10 家白酒上市公司的 **2025 年度报告全文**（来自巨潮资讯 cninfo）解析成 Markdown，
切块后建 **向量索引 + BM25 索引**，做一个能提问、答案逐句带出处（公司 / 章节 / 页码）的问答页面。

对应第三课「深度二到三」：知识放进库里检索。

## 语料

| 代码 | 公司 | 报告 |
|---|---|---|
| 600519 | 贵州茅台 | 2025 年年度报告 |
| 000858 | 五粮液 | 2025 年年度报告 |
| 000568 | 泸州老窖 | 2025 年年度报告 |
| 600809 | 山西汾酒 | 2025 年年度报告 |
| 002304 | 洋河股份 | 2025 年年度报告 |
| 000596 | 古井贡酒 | 2025 年年度报告 |
| 603369 | 今世缘 | 2025 年年度报告 |
| 603589 | 口子窖 | 2025 年年度报告 |
| 603198 | 迎驾贡酒 | 2025 年年度报告 |
| 600702 | 舍得酒业 | 2025 年年度报告 |

PDF 不入库（体积大且可复现），`scripts/01_download.py` 会按代码从 cninfo 重新下载，
清单写入 `data/manifest.json`。

## 流水线

```
cninfo PDF ──02_parse(MinerU)──▶ Markdown（保留 <!-- page N of M --> 页码锚点）
           ──03_index──▶ chunks.jsonl（约 800 字/块，重合 120 字）
                          ├── emb.npy     Qwen3-Embedding-0.6B，1024 维，归一化
                          └── bm25.json   jieba 分词倒排
           ──app/server──▶ 向量召回 30 + BM25 召回 30 → RRF 融合 → 取 6 块 → 带引用作答
                          （问题只点名一家公司时，按公司元数据过滤候选）
```

### 几个工程决定

- **表格按行列还原**：MinerU 对复杂表输出 HTML `<table>`，脚本把它摊成 `| 单元格 | 列 |` 的行文本，
  再按「表头 + 若干行」切开，保证每块都带表头，不会出现只剩数字的孤儿块。
- **切块带四个标签**：公司、章节路径（`第X节 / 管理层讨论与分析 / …`）、页码、块序号；
  拼进向量的文本前面加了「公司名 + 章节名」，这样「直销收入」这类同义不同名的行才分得清是谁的。
- **去掉页眉页脚**：每页重复出现的公司名+报告名、`12 / 143` 这类页码行按频次过滤，避免污染检索。
- **混合检索**：向量管语义相近，BM25 管「茅台」「直销」「合同负债」这类字面必须出现的词，
  两路各取 top 30 用 RRF 融合。财报里大量专有名词和科目名，单靠向量会漏。

## 跑起来

```bash
# 1. 环境（Python 3.12）
uv venv --python 3.12 .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt

# 2. 下载 + 解析（需要本地装好 MinerU 4.x：uv tool install "mineru>=4.0,<5"）
python scripts/01_download.py
python scripts/02_parse.py

# 3. 切块 + 建索引（首次会下载 Qwen3-Embedding-0.6B）
python scripts/03_index.py

# 4. 起服务
python app/server.py      # http://127.0.0.1:8000
```

配置：复制 `.env.example` 为 `.env`，填入 Anthropic 兼容接口的 `ANTHROPIC_BASE_URL` /
`ANTHROPIC_AUTH_TOKEN` / `ANTHROPIC_MODEL`。`.env` 已在 `.gitignore` 中。

## 目录

```
scripts/01_download.py   cninfo 抓取年报
scripts/02_parse.py      MinerU 解析成 Markdown
scripts/03_index.py      切块 + 向量 + BM25
scripts/04_eval.py       10 道题逐题记录
app/server.py            FastAPI：检索 + 生成
app/static/index.html    问答页面
eval/questions.json      题库
eval/run.md              逐题记录（跑完 04_eval.py 生成）
```

## 实验结果

10 道题，**4 全对 / 3 部分对 / 3 错**：

- 全对：Q1 茅台直销收入、Q2 泸州中高档酒、Q6 汾酒省外占比、Q8 口子窖产能
- 部分对：Q7 洋河销售费用率（费用对、营收没召回）、Q9 五粮液 vs 汾酒增速、Q10 舍得归因
- 翻车：Q3 / Q4 跨公司全景、Q5 今世缘省内收入（附注里有，没召回，答「未披露」）

逐题记录见 [`eval/run.md`](eval/run.md)（召回出处 + 完整回答），文件 `eval/run.json`；
页面截图在 `eval/screenshots/`；一页结论见 [`docs/结论.md`](docs/结论.md) 与 `docs/结论.pdf`。

### 关于 embedding 模型的取舍

课件推荐的是 Qwen3-Embedding-0.6B，本机 CPU 实测 **3.5 秒/块**，3238 块要跑约 3 小时；
换成 **bge-small-zh-v1.5** 后 **70 毫秒/块**，全库 185 秒。维度 1024→512，语义更粗，
靠 BM25 那条腿补。想换回来：

```bash
EMBED_MODEL="<Qwen3-Embedding-0.6B 路径>" python scripts/03_index.py
```

脚本会按模型自动切换查询侧指令（bge 用「为这个句子生成表示…」，Qwen3 用 Instruct 格式）。

## 已知局限

- 跨公司全景题（「十家里毛利率最高的是谁」）本质是聚合问题，top-6 检索只能捞到部分公司，
  这是向量 RAG 的结构性短板，第四课再用图/表格化回答解决。
- 出现「材料里没有」时要警惕：Q5 就是附注里明明有数、只是没召回，模型给了个看起来很像样的负答案。
  生产环境应当先做召回覆盖率检查，再让模型说「没有」。
- 表格的行列还原只处理规则的 `<tr>/<td>`，遇到 `rowspan/colspan` 复杂表头会错位。
- 年报的「母公司报表」和「合并报表」长得几乎一样，切块后表名可能落在前一块，模型有取错口径的风险。
