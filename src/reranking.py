import os
import time
from dotenv import load_dotenv
from openai import OpenAI
import requests
import src.prompts as prompts
from concurrent.futures import ThreadPoolExecutor
from requests.exceptions import RequestException


# JinaReranker：基于Jina API的重排器，适用于多语言场景
class JinaReranker:
    def __init__(self):
        # 初始化Jina重排API地址和请求头
        self.url = 'https://api.jina.ai/v1/rerank'
        self.headers = self.get_headers()
        
    def get_headers(self):
        # 加载Jina API密钥，组装请求头
        load_dotenv()
        jina_api_key = os.getenv("JINA_API_KEY")    
        headers = {'Content-Type': 'application/json',
                   'Authorization': f'Bearer {jina_api_key}'}
        return headers
    
    def rerank(self, query, documents, top_n = 10):
        # 调用Jina API进行重排，返回top_n相关文档
        data = {
            "model": "jina-reranker-v2-base-multilingual",
            "query": query,
            "top_n": top_n,
            "documents": documents
        }

        response = requests.post(url=self.url, headers=self.headers, json=data)

        return response.json()

# LLMReranker：基于大模型的重排器，支持单条和批量重排
class LLMReranker:
    def __init__(self, provider: str = "dashscope"):
        # 支持 openai/dashscope，默认 dashscope
        self.provider = provider.lower()
        self.llm = self.set_up_llm()
        self.dashscope_rerank_url = (
            "https://cn-beijing.maas.qianwenaiapi.com/api/v1/"
            "services/rerank/text-rerank/text-rerank"
        )
        self.dashscope_api_key = os.getenv("DASHSCOPE_API_KEY")
        self.system_prompt_rerank_single_block = prompts.RerankingPrompt.system_prompt_rerank_single_block
        self.system_prompt_rerank_multiple_blocks = prompts.RerankingPrompt.system_prompt_rerank_multiple_blocks
        self.schema_for_single_block = prompts.RetrievalRankingSingleBlock
        self.schema_for_multiple_blocks = prompts.RetrievalRankingMultipleBlocks
      
    def set_up_llm(self):
        # 根据 provider 初始化 LLM 客户端
        load_dotenv()
        if self.provider == "openai":
            return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif self.provider == "dashscope":
            import dashscope
            dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")
            dashscope.base_http_api_url = "https://cn-beijing.maas.qianwenaiapi.com/api/v1"
            return dashscope
        else:
            raise ValueError(f"不支持的 LLM provider: {self.provider}")

    def _dashscope_rerank(self, query: str, documents: list, top_n: int) -> list:
        """Call the DashScope text rerank endpoint and normalize ranked results."""
        if not self.dashscope_api_key:
            raise RuntimeError("未找到 DASHSCOPE_API_KEY，请在项目根目录的 .env 中配置")

        last_error = None
        for attempt in range(3):
            try:
                response = requests.post(
                    url=self.dashscope_rerank_url,
                    headers={
                        "Authorization": f"Bearer {self.dashscope_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": "qwen3.7-text-rerank",
                        "input": {
                            "query": query,
                            "documents": documents,
                        },
                        "parameters": {
                            "top_n": top_n,
                            "return_documents": True,
                        },
                    },
                    timeout=60,
                )
                response.raise_for_status()
                break
            except RequestException as exc:
                last_error = exc
                if attempt < 2:
                    print(f"重排 API 连接失败，{attempt + 1}/3 次重试...")
                    time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError(f"重排 API 多次连接失败: {last_error}") from last_error
        result = response.json()

        if "output" in result:
            ranked_items = result["output"].get("results", [])
        else:
            ranked_items = result.get("results", [])

        normalized = []
        for item in ranked_items:
            normalized.append({
                "index": item.get("index", item.get("document", {}).get("index")),
                "relevance_score": float(item.get("relevance_score", 0.0)),
                "document": item.get("document"),
            })

        normalized.sort(
            key=lambda item: item["index"] if item["index"] is not None else len(documents)
        )
        return normalized
    
    def get_rank_for_single_block(self, query, retrieved_document):
        # 针对单个文本块，调用LLM进行相关性评分
        user_prompt = f'/nHere is the query:/n"{query}"/n/nHere is the retrieved text block:/n"""/n{retrieved_document}/n"""/n'
        if self.provider == "openai":
            completion = self.llm.beta.chat.completions.parse(
                model="gpt-4o-mini-2024-07-18",
                temperature=0,
                messages=[
                    {"role": "system", "content": self.system_prompt_rerank_single_block},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=self.schema_for_single_block
            )
            response = completion.choices[0].message.parsed
            response_dict = response.model_dump()
            return response_dict
        elif self.provider == "dashscope":
            rankings = self._dashscope_rerank(query, [retrieved_document], top_n=1)
            relevance_score = rankings[0]["relevance_score"] if rankings else 0.0
            return {"relevance_score": relevance_score, "reasoning": "DashScope rerank"}
        else:
            raise ValueError(f"不支持的 LLM provider: {self.provider}")

    def get_rank_for_multiple_blocks(self, query, retrieved_documents):
        # 针对多个文本块，批量调用LLM进行相关性评分
        formatted_blocks = "\n\n---\n\n".join([f'Block {i+1}:\n\n"""\n{text}\n"""' for i, text in enumerate(retrieved_documents)])
        user_prompt = (
            f"Here is the query: \"{query}\"\n\n"
            "Here are the retrieved text blocks:\n"
            f"{formatted_blocks}\n\n"
            f"You should provide exactly {len(retrieved_documents)} rankings, in order."
        )
        if self.provider == "openai":
            completion = self.llm.beta.chat.completions.parse(
                model="gpt-4o-mini-2024-07-18",
                temperature=0,
                messages=[
                    {"role": "system", "content": self.system_prompt_rerank_multiple_blocks},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=self.schema_for_multiple_blocks
            )
            response = completion.choices[0].message.parsed
            response_dict = response.model_dump()
            return response_dict
        elif self.provider == "dashscope":
            rankings = self._dashscope_rerank(
                query=query,
                documents=retrieved_documents,
                top_n=len(retrieved_documents),
            )
            score_by_index = {
                item["index"]: item["relevance_score"]
                for item in rankings
                if item["index"] is not None
            }
            block_rankings = []
            for index in range(len(retrieved_documents)):
                block_rankings.append({
                    "relevance_score": score_by_index.get(index, 0.0),
                    "reasoning": "DashScope rerank",
                })
            return {"block_rankings": block_rankings}
        else:
            raise ValueError(f"不支持的 LLM provider: {self.provider}")

    @staticmethod
    def _normalize_scores(documents: list) -> list:
        normalized_documents = [document.copy() for document in documents]
        scores = [float(document.get("distance", 0.0)) for document in normalized_documents]
        min_score = min(scores) if scores else 0.0
        max_score = max(scores) if scores else 0.0

        for document, score in zip(normalized_documents, scores):
            if max_score == min_score:
                document["normalized_vector_score"] = 1.0
            else:
                document["normalized_vector_score"] = round(
                    (score - min_score) / (max_score - min_score),
                    4,
                )
        return normalized_documents

    @staticmethod
    def _normalize_relevance_score(score) -> float:
        try:
            return max(0.0, min(1.0, float(score)))
        except (TypeError, ValueError):
            return 0.0

    def rerank_documents(self, query: str, documents: list, documents_batch_size: int = 4, llm_weight: float = 0.7):
        """
        使用多线程并行方式对多个文档进行重排。
        结合向量相似度和LLM相关性分数，采用加权平均融合。
        参数：
            query: 查询语句
            documents: 待重排的文档列表，每个元素需包含'text'和'distance'
            documents_batch_size: 每批送入LLM的文档数
            llm_weight: LLM分数权重（0-1），其余为向量分数权重
        返回：
            按融合分数降序排序的文档列表
        """
        documents = self._normalize_scores(documents)

        # 按batch分组
        doc_batches = [documents[i:i + documents_batch_size] for i in range(0, len(documents), documents_batch_size)]
        vector_weight = 1 - llm_weight
        
        if documents_batch_size == 1:
            def process_single_doc(doc):
                # 单文档重排
                try:
                    ranking = self.get_rank_for_single_block(query, doc['text'])
                    relevance_score = ranking["relevance_score"]
                except Exception as exc:
                    print(f"重排失败，回退到向量分数: {exc}")
                    relevance_score = doc["normalized_vector_score"]
                
                doc_with_score = doc.copy()
                doc_with_score["relevance_score"] = self._normalize_relevance_score(
                    relevance_score
                )
                doc_with_score["combined_score"] = round(
                    llm_weight * doc_with_score["relevance_score"] +
                    vector_weight * doc["normalized_vector_score"],
                    4
                )
                return doc_with_score

            # 多线程并行处理，max_workers=1 保证 dashscope LLM 串行调用，避免 QPS 超限
            with ThreadPoolExecutor(max_workers=1) as executor:
                all_results = list(executor.map(process_single_doc, documents))
                
        else:
            def process_batch(batch):
                # 批量重排
                texts = [doc['text'] for doc in batch]
                try:
                    rankings = self.get_rank_for_multiple_blocks(query, texts)
                except Exception as exc:
                    print(f"重排批次失败，回退到向量分数: {exc}")
                    rankings = {
                        "block_rankings": [
                            {
                                "relevance_score": doc["normalized_vector_score"],
                                "reasoning": "Fallback to vector score",
                            }
                            for doc in batch
                        ]
                    }
                results = []
                block_rankings = rankings.get('block_rankings', [])
                
                if len(block_rankings) < len(batch):
                    print(f"\nWarning: Expected {len(batch)} rankings but got {len(block_rankings)}")
                    for i in range(len(block_rankings), len(batch)):
                        doc = batch[i]
                        print(f"Missing ranking for document on page {doc.get('page', 'unknown')}:")
                        print(f"Text preview: {doc['text'][:100]}...\n")
                    
                    for _ in range(len(batch) - len(block_rankings)):
                        block_rankings.append({
                            "relevance_score": 0.0, 
                            "reasoning": "Default ranking due to missing LLM response"
                        })
                
                for doc, rank in zip(batch, block_rankings):
                    doc_with_score = doc.copy()
                    doc_with_score["relevance_score"] = self._normalize_relevance_score(
                        rank["relevance_score"]
                    )
                    doc_with_score["combined_score"] = round(
                        llm_weight * doc_with_score["relevance_score"] +
                        vector_weight * doc["normalized_vector_score"],
                        4
                    )
                    results.append(doc_with_score)
                return results

            # 多线程并行处理，max_workers=1 保证 dashscope LLM 串行调用，避免 QPS 超限
            with ThreadPoolExecutor(max_workers=1) as executor:
                batch_results = list(executor.map(process_batch, doc_batches))
            
            # 扁平化结果
            all_results = []
            for batch in batch_results:
                all_results.extend(batch)
        
        # 按融合分数降序排序
        all_results.sort(key=lambda x: x["combined_score"], reverse=True)
        return all_results
