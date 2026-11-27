import requests
import time
import zipfile
import os
import shutil
import json
from pathlib import Path
from dotenv import load_dotenv
try:
    from pypdf import PdfReader
except ImportError:
    from PyPDF2 import PdfReader

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
api_key = os.getenv("MINERU_API_KEY")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MINERU_TEMP_DIR = PROJECT_ROOT / "data" / "stock_data" / "mineru_temp"
MINERU_ZIP_DIR = MINERU_TEMP_DIR / "zip"
MINERU_EXTRACT_DIR = MINERU_TEMP_DIR / "extract"

MINERU_ZIP_DIR.mkdir(parents=True, exist_ok=True)
MINERU_EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

def get_task_id(file_name, page_ranges=None):
    if not api_key:
        raise RuntimeError("请设置 MINERU_API_KEY 环境变量")

    url='https://mineru.net/api/v4/extract/task'
    header = {
        'Content-Type':'application/json',
        "Authorization":f"Bearer {api_key}"
    }

    candidates = [
        Path(file_name),
        Path.cwd() / "data" / "stock_data" / "pdf_reports" / file_name,
        Path(__file__).resolve().parent.parent / "data" / "stock_data" / "pdf_reports" / file_name,
    ]
    local_pdf = next((path for path in candidates if path.is_file()), None)

    if local_pdf:
        upload_url = 'https://mineru.net/api/v4/file-urls/batch'
        file_config = {
            "name": local_pdf.name,
            "is_ocr": True,
        }
        if page_ranges:
            file_config["page_ranges"] = page_ranges

        upload_payload = {
            "files": [file_config],
            "enable_formula": False,
        }
        res = requests.post(upload_url, headers=header, json=upload_payload)
        res.raise_for_status()
        result = res.json()
        print(result)
        if result.get("code") not in (0, None):
            raise RuntimeError(result)

        data = result["data"]
        batch_id = data["batch_id"]
        file_urls = data["file_urls"]
        with local_pdf.open("rb") as pdf_file:
            put_res = requests.put(file_urls[0], data=pdf_file)
            put_res.raise_for_status()
        print(f"已上传本地 PDF: {local_pdf}")
        return batch_id

    raise FileNotFoundError(
        f"未找到本地 PDF: {file_name}\n"
        f"请放到 data/stock_data/pdf_reports/，或传入完整本地路径"
    )

def get_result(task_id):
    url = f'https://mineru.net/api/v4/extract-results/batch/{task_id}'
    header = {
        'Content-Type':'application/json',
        "Authorization":f"Bearer {api_key}"
    }

    while True:
        res = requests.get(url, headers=header)
        payload = res.json()
        print(payload)
        if payload.get("code") not in (0, None):
            print(f"任务查询失败: {payload}")
            return None

        data = payload["data"]
        extract_results = data.get("extract_result", [])
        if not extract_results:
            print("任务未完成，等待5秒后重试...")
            time.sleep(5)
            continue

        result = extract_results[0]
        state = result.get("state")
        err_msg = result.get("err_msg", "")
        # 如果任务还在进行中，等待后重试
        if state in ['waiting-file', 'uploading', 'pending', 'running']:
            print("任务未完成，等待5秒后重试...")
            time.sleep(5)
            continue
        # 如果有错误，输出错误信息
        if err_msg:
            print(f"任务出错: {err_msg}")
            return None
        # 如果任务完成，下载文件
        if state == 'done':
            full_zip_url = result.get('full_zip_url')
            if full_zip_url:
                local_filename = MINERU_ZIP_DIR / f"{task_id}.zip"
                print(f"开始下载: {full_zip_url}")
                r = requests.get(full_zip_url, stream=True)
                with open(local_filename, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                print(f"下载完成，已保存到: {local_filename}")
                # 下载完成后自动解压
                extract_dir = MINERU_EXTRACT_DIR / task_id
                shutil.rmtree(extract_dir, ignore_errors=True)
                unzip_file(local_filename, extract_dir)
                return local_filename
            else:
                print("未找到 full_zip_url，无法下载。")
                return None
        # 其他未知状态
        print(f"未知状态: {state}")
        return None

def export_pdf_to_markdown(file_name, page_size=20):
    """按页分段解析长 PDF，再合并为一个 Markdown 文本。"""
    candidates = [
        Path(file_name),
        Path.cwd() / "data" / "stock_data" / "pdf_reports" / file_name,
        Path(__file__).resolve().parent.parent / "data" / "stock_data" / "pdf_reports" / file_name,
    ]
    local_pdf = next((path for path in candidates if path.is_file()), None)
    if local_pdf is None:
        raise FileNotFoundError(f"未找到本地 PDF: {file_name}")

    page_count = len(PdfReader(str(local_pdf)).pages)
    combined_parts = []
    all_pages = []

    for start in range(1, page_count + 1, page_size):
        end = min(start + page_size - 1, page_count)
        page_ranges = f"{start}-{end}"
        print(f"开始解析页码范围: {page_ranges}")
        task_id = get_task_id(local_pdf, page_ranges)
        print(f"task_id: {task_id}")
        zip_path = get_result(task_id)
        if zip_path is None:
            return None

        extract_dir = MINERU_EXTRACT_DIR / task_id
        md_path = extract_dir / "full.md"
        if md_path.is_file():
            combined_parts.append(f"<!-- Pages {page_ranges} -->\n")
            combined_parts.append(md_path.read_text(encoding="utf-8"))

        content_list_paths = list(extract_dir.glob("*_content_list.json"))
        if content_list_paths:
            with content_list_paths[0].open("r", encoding="utf-8") as content_file:
                content_items = json.load(content_file)

            page_texts = {}
            for item in content_items:
                if not isinstance(item, dict):
                    continue
                local_page_idx = item.get("page_idx")
                if not isinstance(local_page_idx, int):
                    continue

                text = item.get("text")
                if not text:
                    text_parts = []
                    for key in ("table_body", "table_caption", "image_caption", "text"):
                        value = item.get(key)
                        if isinstance(value, str) and value.strip():
                            text_parts.append(value.strip())
                    text = "\n".join(text_parts)
                if not isinstance(text, str) or not text.strip():
                    continue

                real_page = start + local_page_idx
                page_texts.setdefault(real_page, [])
                page_texts[real_page].append(text.strip())

            for real_page in sorted(page_texts):
                all_pages.append({
                    "page": real_page,
                    "text": "\n\n".join(page_texts[real_page]),
                })

        shutil.rmtree(extract_dir, ignore_errors=True)
        try:
            Path(zip_path).unlink()
        except FileNotFoundError:
            pass

    if not combined_parts:
        print("所有页码段均未生成 Markdown")
        return None

    return "\n\n".join(combined_parts), all_pages

# 解压zip文件的函数
def unzip_file(zip_path, extract_dir=None):
    """
    解压指定的zip文件到目标文件夹。
    :param zip_path: zip文件路径
    :param extract_dir: 解压目标文件夹，默认为zip同名目录
    """
    if extract_dir is None:
        extract_dir = zip_path.rstrip('.zip')
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print(f"已解压到: {extract_dir}")

if __name__ == "__main__":
    file_name = 'example.pdf'
    task_id = get_task_id(file_name)
    print('task_id:',task_id) 
    get_result(task_id)
