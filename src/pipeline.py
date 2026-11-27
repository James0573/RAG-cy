# Qwen-Turbo API的基础限流设置为每分钟不超过500次API调用（QPM）。同时，Token消耗限流为每分钟不超过500,000 Tokens
from dataclasses import dataclass
from pathlib import Path
from pyprojroot import here
import os
import json
import pandas as pd
import shutil
import time
from dotenv import load_dotenv

# MinerU 路径：PDF -> Markdown
from src import pdf_mineru
from src.text_splitter import TextSplitter
from src.ingestion import VectorDBIngestor
from src.questions_processing import QuestionsProcessor

@dataclass
class PipelineConfig:
    """
    MinerU 管线的数据目录结构：

    root_path/
    ├── subset.csv              # 报告元数据，用于补充公司名称
    ├── questions.json          # 待处理的问题
    ├── answers[_配置后缀].json # 问题处理结果
    ├── debug_data/
    │   └── 03_reports_markdown/ # MinerU 转换后的 Markdown 报告
    │       ├── report_1.md
    │       └── report_2.md
    └── databases/
        ├── chunked_reports/     # Markdown 分块后的文档
        └── vector_dbs/          # 分块文档生成的向量数据库
    """
    def __init__(self, root_path: Path, subset_name: str = "subset.csv", questions_file_name: str = "questions.json", config_suffix: str = ""):
       
        self.root_path = root_path #总根目录

        self.subset_path = root_path / subset_name #元数据表格
        self.questions_file_path = root_path / "question" / questions_file_name #问题
        self.answers_file_path = root_path / "answers" / f"answers{config_suffix}.json"  #答案

        self.databases_path = root_path / "databases" # 数据库根目录
        self.vector_db_dir = self.databases_path / "vector_dbs" # 向量数据库
        self.documents_dir = self.databases_path / "chunked_reports" # 分块文档

        self.debug_data_path = root_path / "debug_data"
        self.reports_markdown_dirname = "03_reports_markdown" #markdown报告目录名
        self.reports_markdown_path = self.debug_data_path / self.reports_markdown_dirname



@dataclass
class RunConfig:
    # 运行流程参数配置
    parent_document_retrieval: bool = False #父文档检索
    llm_reranking: bool = False # LLM重排序，若为True，则在检索后使用LLM对top_n_retrieval结果进行重排序
    llm_reranking_sample_size: int = 30 # LLM重排序采样大小
    top_n_retrieval: int = 10 # 检索的top n文档数量
    parallel_requests: int = 1 # 并行的数量，需要限制，否则qwen-turbo会超出阈值
    pipeline_details: str = "" # 管线详细信息
    submission_file: bool = True # 是否生成提交文件
    # 其他参数
    full_context: bool = False # 是否使用完整上下文
    api_provider: str = "dashscope" # API提供商，支持 "dashscope" 或 "openai"
    answering_model: str = "qwen3.7-plus" # gpt-4o-mini-2024-07-18 or "gpt-4o-2024-08-06"
    config_suffix: str = "" # 配置后缀

class Pipeline:
    def __init__(self, root_path: Path, subset_name: str = "subset.csv", questions_file_name: str = "questions.json", run_config: RunConfig = RunConfig()):
        # 初始化主流程，加载路径和配置
        load_dotenv(root_path / ".env")
        self.run_config = run_config
        self.paths = self._initialize_paths(root_path, subset_name, questions_file_name)
        self._convert_json_to_csv_if_needed()

    def _initialize_paths(self, root_path: Path, subset_name: str, questions_file_name: str) -> PipelineConfig: 
        """根据配置初始化所有路径"""
        return PipelineConfig(
            root_path=root_path,
            subset_name=subset_name,
            questions_file_name=questions_file_name,
            config_suffix=self.run_config.config_suffix
        )

    def _convert_json_to_csv_if_needed(self):
        """
        检查是否存在subset.json且无subset.csv，若是则自动转换为CSV。
        """
        json_path = self.paths.root_path / "subset.json"
        csv_path = self.paths.root_path / "subset.csv"
        
        if json_path.exists() and not csv_path.exists():
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                
                df = pd.DataFrame(data)
                
                df.to_csv(csv_path, index=False)
                
            except Exception as e:
                print(f"Error converting JSON to CSV: {str(e)}")

    def export_reports_to_markdown(self, file_name):
        """
        【MinerU 路径】
        使用 pdf_mineru.py，将指定 PDF 文件转换为 Markdown，
        并放到 reports_markdown_dirname 目录下。
        :param file_name: PDF 文件名（如 '【财报】中芯国际：中芯国际2024年年度报告.pdf'）
        """
        # 调用 pdf_mineru 获取 task_id 并下载、解压
        print(f"开始处理: {file_name}")
        export_result = pdf_mineru.export_pdf_to_markdown(file_name)
        if export_result is None:
            print("未找到 markdown 文件")
            return
        markdown, pages = export_result
        # 目标目录
        os.makedirs(self.paths.reports_markdown_path, exist_ok=True)
        # 目标文件名为原始 file_name，扩展名改为 .md
        base_name = os.path.splitext(file_name)[0]
        target_path = os.path.join(self.paths.reports_markdown_path, f"{base_name}.md")
        with open(target_path, "w", encoding="utf-8") as md_file:
            md_file.write(markdown)
        pages_path = os.path.join(self.paths.reports_markdown_path, f"{base_name}.pages.json")
        with open(pages_path, "w", encoding="utf-8") as pages_file:
            json.dump({"pages": pages}, pages_file, ensure_ascii=False, indent=2)
        print(f"已合并 Markdown 并保存到 {target_path}")

    def chunk_reports(self):
        """
        【MinerU 后续流程】
        读取 MinerU 输出的 Markdown 报告并分块，便于后续向量化和检索。
        """
        text_splitter = TextSplitter()
        # 只处理 markdown 文件，输入目录为 reports_markdown_path，输出目录为 documents_dir
        print(f"开始分割 {self.paths.reports_markdown_path} 目录下的 markdown 文件...")
        # 自动传入 subset.csv 路径，便于补充 company_name 字段
        text_splitter.split_markdown_reports(
            all_md_dir=self.paths.reports_markdown_path,
            output_dir=self.paths.documents_dir,
            subset_csv=self.paths.subset_path
        )
        print(f"分割完成，结果已保存到 {self.paths.documents_dir}")

    def create_vector_dbs(self):
        """从分块报告创建向量数据库"""
        input_dir = self.paths.documents_dir
        output_dir = self.paths.vector_db_dir
        
        vdb_ingestor = VectorDBIngestor()
        vdb_ingestor.process_reports(input_dir, output_dir)
        print(f"Vector databases created in {output_dir}")
    
    def process_reports(self):
        """
        处理 MinerU 已转换的 Markdown 报告，主要流程：
        1. 对报告进行分块
        2. 创建向量数据库
        """
        print("开始处理报告流程...")
        
        print("步骤1：报告分块...")
        self.chunk_reports()
        
        print("步骤2：创建向量数据库...")
        self.create_vector_dbs()
        
        print("报告处理流程已成功完成！")
        
    def _get_next_available_filename(self, base_path: Path) -> Path:
        """
        获取下一个可用的文件名，如果文件已存在则自动添加编号后缀。
        例如：若answers.json已存在，则返回answers_01.json等。
        """
        if not base_path.exists():
            return base_path
            
        stem = base_path.stem
        suffix = base_path.suffix
        parent = base_path.parent
        
        counter = 1
        while True:
            new_filename = f"{stem}_{counter:02d}{suffix}"
            new_path = parent / new_filename
            
            if not new_path.exists():
                return new_path
            counter += 1

    def process_questions(self):
        # 处理所有问题，生成答案文件
        processor = QuestionsProcessor(
            vector_db_dir=self.paths.vector_db_dir,
            documents_dir=self.paths.documents_dir,
            questions_file_path=self.paths.questions_file_path,
            new_challenge_pipeline=True,
            subset_path=self.paths.subset_path,
            parent_document_retrieval=self.run_config.parent_document_retrieval,
            llm_reranking=self.run_config.llm_reranking,
            llm_reranking_sample_size=self.run_config.llm_reranking_sample_size,
            top_n_retrieval=self.run_config.top_n_retrieval,
            parallel_requests=self.run_config.parallel_requests,
            api_provider=self.run_config.api_provider,
            answering_model=self.run_config.answering_model,
            full_context=self.run_config.full_context            
        )
        
        output_path = self._get_next_available_filename(self.paths.answers_file_path)
        
        _ = processor.process_all_questions(
            output_path=str(output_path),
            submission_file=self.run_config.submission_file,
            pipeline_details=self.run_config.pipeline_details
        )
        print(f"Answers saved to {output_path}")

    def answer_single_question(self, question: str, kind: str = "string"):
        """
        单条问题即时推理，返回结构化答案（dict）。
        kind: 支持 'string'、'number'、'boolean'、'names' 等
        """
        t0 = time.time()
        print("[计时] 开始初始化 QuestionsProcessor ...")
        processor = QuestionsProcessor(
            vector_db_dir=self.paths.vector_db_dir,
            documents_dir=self.paths.documents_dir,
            questions_file_path=None,  # 单问无需文件
            new_challenge_pipeline=True,
            subset_path=self.paths.subset_path,
            parent_document_retrieval=self.run_config.parent_document_retrieval,
            llm_reranking=self.run_config.llm_reranking,
            llm_reranking_sample_size=self.run_config.llm_reranking_sample_size,
            top_n_retrieval=self.run_config.top_n_retrieval,
            parallel_requests=1,
            api_provider=self.run_config.api_provider,
            answering_model=self.run_config.answering_model,
            full_context=self.run_config.full_context
        )
        t1 = time.time()
        print(f"[计时] QuestionsProcessor 初始化耗时: {t1-t0:.2f} 秒")
        print("[计时] 开始调用 process_single_question ...")
        answer = processor.process_single_question(question, kind=kind)
        t2 = time.time()
        print(f"[计时] process_single_question 推理耗时: {t2-t1:.2f} 秒")
        print(f"[计时] answer_single_question 总耗时: {t2-t0:.2f} 秒")
        return answer


#——————————问答运行配置————————————
#基础配置
base_config = RunConfig(
    parallel_requests=10,
    llm_reranking=False,
    parent_document_retrieval=False,
    submission_file=True,
    pipeline_details="MinerU + vDB + Router + SO CoT; llm = qwen3.7-plus",
    api_provider="dashscope",
    answering_model="qwen3.7-plus",
    config_suffix="_base"
)

# 父文档检索配置
parent_document_retrieval_config = RunConfig(
    parent_document_retrieval=True,
    parallel_requests=20,
    submission_file=True,
    pipeline_details="MinerU + vDB + Router + Parent Document Retrieval + SO CoT; llm = qwen3.7-plus",
    api_provider="dashscope",
    answering_model="qwen3.7-plus",
    config_suffix="_pdr"
)

# 最大配置
max_config = RunConfig(
    parent_document_retrieval=True,
    llm_reranking=True,
    parallel_requests=4,
    submission_file=True,
    pipeline_details="MinerU + vDB + Router + Parent Document Retrieval + reranking + SO CoT; llm = qwen3.7-plus",
    api_provider="dashscope",
    answering_model="qwen3.7-plus",
    config_suffix="_max"
)


configs = {"base": base_config,
           "pdr": parent_document_retrieval_config,
           "max": max_config}


# 你可以直接在本文件中运行任意方法：
# python .\src\pipeline.py
# 只需取消你想运行的方法的注释即可
# 你也可以修改 run_config 以尝试不同的配置
if __name__ == "__main__":
    # 设置数据集根目录（此处以 test_set 为例）
    root_path = here() / "data" / "stock_data"
    run_config = max_config  # 可切换为 base_config 或 parent_document_retrieval_config
     # 初始化主流程，使用推荐的最佳配置
    pipeline = Pipeline(root_path=root_path, run_config=run_config)
    print('root_path:', root_path, 'run_config:', run_config)
   
   
    
    print('将pdf转化为纯markdown文本')
    # 【MinerU 路径入口】取消下一行注释，先将 PDF 转换为 Markdown。
    pipeline.export_reports_to_markdown('【财报】中芯国际：中芯国际2024年年度报告.pdf')

    # 【MinerU 后续步骤】读取 MinerU 生成的 Markdown，分块并输出到 databases/chunked_reports
    print('将规整后报告分块，便于后续向量化，输出到 databases/chunked_reports')
    pipeline.chunk_reports() 
    
    # 从分块报告创建向量数据库，输出到 databases/vector_dbs
    print('从分块报告创建向量数据库，输出到 databases/vector_dbs')
    pipeline.create_vector_dbs()     
    
    # 处理问题并生成答案，具体逻辑取决于 run_config
    # 默认questions.json
    print('处理问题并生成答案，具体逻辑取决于 run_config')
    pipeline.process_questions() 
    
    print('完成')
