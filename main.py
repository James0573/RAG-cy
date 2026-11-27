import click
import csv
import hashlib
import json
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    message=r'.*has conflict with protected namespace "model_".*',
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"All support for the `google\.generativeai` package has ended.*",
    category=FutureWarning,
)

from src.pipeline import Pipeline, configs

def get_data_root():
    """Prefer the stock-data workspace when running from the project root."""
    cwd = Path.cwd()
    stock_data = cwd / "data" / "stock_data"
    if stock_data.exists():
        return stock_data
    return cwd

@click.group()
def cli():
    """Pipeline command line interface for processing PDF reports and questions."""
    pass

#————————————minerU处理md——————————————
@cli.command()
@click.argument('file_name')
def export_mineru(file_name):
    """一个PDF → MinerU Markdown """
    root_path = get_data_root()
    pipeline = Pipeline(root_path)
    click.echo(f"Converting {file_name} with MinerU...")
    pipeline.export_reports_to_markdown(file_name)

@cli.command()
def process_reports():
    """已有 Markdown → 分块 JSON → FAISS 向量库"""
    root_path = get_data_root()
    pipeline = Pipeline(root_path)
    click.echo("Processing MinerU Markdown reports...")
    pipeline.process_reports()
    
@cli.command()
def export_all_mineru():
    """所有PDF → MinerU Markdown """
    root_path = get_data_root()
    pipeline = Pipeline(root_path)
    pdf_dir = root_path / "pdf_reports"
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        raise click.ClickException(f"No PDF files found in {pdf_dir}")

    for pdf_path in pdf_paths:
        click.echo(f"Converting {pdf_path.name} with MinerU...")
        pipeline.export_reports_to_markdown(pdf_path.name)

@cli.command()
def run_all():
    """PDF → MinerU Markdown → 分块 JSON → FAISS 向量库"""
    root_path = get_data_root()
    pipeline = Pipeline(root_path)
    pdf_dir = root_path / "pdf_reports"
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        raise click.ClickException(f"No PDF files found in {pdf_dir}")

    for pdf_path in pdf_paths:
        click.echo(f"Converting {pdf_path.name} with MinerU...")
        pipeline.export_reports_to_markdown(pdf_path.name)

    pipeline.process_reports()



@cli.command()
def generate_subset():
    """根据 pdf_reports 自动生成 subset.csv 的基本元数据。"""
    root_path = get_data_root()
    pdf_dir = root_path / "pdf_reports"
    subset_path = root_path / "subset.csv"
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        raise click.ClickException(f"No PDF files found in {pdf_dir}")

    with subset_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["company_name", "file_name", "sha1"])
        writer.writeheader()
        for pdf_path in pdf_paths:
            if "中芯国际" in pdf_path.stem:
                company_name = "中芯国际"
            else:
                company_name = pdf_path.stem
            sha1 = hashlib.sha1(pdf_path.read_bytes()).hexdigest()
            writer.writerow({
                "company_name": company_name,
                "file_name": pdf_path.name,
                "sha1": sha1,
            })

    click.echo(f"Generated {subset_path} with {len(pdf_paths)} PDF records.")


#——————————————提问————————————————
#提问示例：python main.py ask "中芯国际2023年一季报的净利润是多少？" --kind number --config pdr
@cli.command()
@click.argument("question", required=False)
@click.option("--kind", type=click.Choice(["string", "number", "boolean", "names"]), default="string", help="选择已有的答案 Prompt 类型")
@click.option("--config", type=click.Choice(["base", "pdr", "max"]), default="base", help="选择检索配置")
def ask(question, kind, config):
    """在终端检索并回答一个或多个问题。"""
    root_path = get_data_root()
    subset_path = root_path / "subset.csv"
    if not subset_path.exists():
        raise click.ClickException(
            f"Missing {subset_path}. Run 'python main.py generate-subset' first."
        )

    pipeline = Pipeline(root_path, run_config=configs[config])

    def answer_one(text):
        click.echo("Retrieving and generating answer...")
        result = pipeline.answer_single_question(text, kind=kind)
        click.echo(json.dumps(result, ensure_ascii=False, indent=2))

    if question:
        answer_one(question)
        return

    click.echo("Enter questions; press Enter on a blank line to exit.")
    while True:
        text = input("问题> ").strip()
        if not text:
            break
        try:
            answer_one(text)
        except Exception as exc:
            click.echo(f"Error: {exc}", err=True)

@cli.command()
@click.option('--config', type=click.Choice(['base', 'pdr', 'max']), default='base', help='Configuration preset to use')
def process_questions(config):
    """批量处理 questions.csv 中的问题，并将结果输出到 answers.csv。"""
    root_path = get_data_root()
    run_config = configs[config]
    pipeline = Pipeline(root_path, run_config=run_config)
    
    click.echo(f"Processing questions (config={config})...")
    pipeline.process_questions()

if __name__ == '__main__':
    cli()