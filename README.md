# RAG-cy

企业文档 RAG 问答项目的核心代码版本：MinerU PDF 解析、Markdown 分块、DashScope Embedding、FAISS 检索、父文档检索、LLM 重排序及结构化问答。

## 文件结构

- `main.py`：命令行入口。
- `src/pipeline.py`：流程与运行配置（base / pdr / max）。
- `src/pdf_mineru.py`：PDF 解析与结果下载。
- `src/text_splitter.py`、`src/ingestion.py`：分块与索引。
- `src/retrieval.py`、`src/reranking.py`：检索与重排序。
- `src/questions_processing.py`、`src/prompts.py`：问题处理与结构化提示。
- `src/api_requests.py`、`src/api_request_parallel_processor.py`：模型调用与并行处理。

## 本地运行

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e . -r requirements.txt
cp .env.example .env
mkdir -p data/stock_data/pdf_reports
```

在 `.env` 中填写自己的服务密钥，在 `data/stock_data/pdf_reports/` 放置有权使用的 PDF。请从项目根目录执行：

```bash
python main.py generate-subset
python main.py run-all
python main.py ask "这份报告的主要内容是什么？" --config base
```

`run-all` 会调用外部解析及向量化服务；`ask` 会调用模型服务，需自行确保账户权限和额度。模型名及服务地址沿用本地代码，使用前请确认服务可用性；配置位于 `src/pipeline.py` 及相关 API 模块。

本仓库仅保存代码及配置模板，不包含密钥、PDF 原文、解析产物、索引、运行记录和界面截图。此版本保留原有代码行为，未完成依赖安装和端到端模型调用验证。

## 来源与许可

本项目基于 [IlyaRice/RAG-Challenge-2](https://github.com/IlyaRice/RAG-Challenge-2) 的代码进行本地改编，保留原始 MIT 许可证及版权声明。原项目的比赛成绩属于原作者，不代表本仓库的独立评测结果。
