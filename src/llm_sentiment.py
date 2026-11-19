"""LLM 新闻情绪打分 - 用 ModelScope Qwen 替代简单词频"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
import json
from dotenv import load_dotenv

# 加载 .env
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
if os.path.exists(env_path):
    load_dotenv(env_path)

# 也尝试从 rag-finance-qa 加载
rag_env = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "rag-finance-qa", ".env")
if os.path.exists(rag_env):
    load_dotenv(rag_env)


def get_api_config():
    """获取 ModelScope API 配置"""
    api_key = os.environ.get("MODELSCOPE_API_KEY", "")
    if not api_key:
        # 尝试从 .env 文件读取
        for env_file in [env_path, rag_env]:
            if os.path.exists(env_file):
                with open(env_file) as f:
                    for line in f:
                        if line.startswith("MODELSCOPE_API_KEY="):
                            api_key = line.split("=", 1)[1].strip()
                            break
        if not api_key:
            return None, None

    api_url = "https://api-inference.modelscope.cn/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    return api_url, headers


def llm_sentiment_batch(texts, batch_size=5):
    """
    用 LLM 批量打分

    返回: list of float (-1.0 ~ +1.0)
    """
    api_url, headers = get_api_config()
    if not api_url:
        print("  [WARN] ModelScope API 未配置，回退到词频打分")
        return [simple_sentiment(t) for t in texts]

    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_text = "\n".join(f"{j+1}. {t[:200]}" for j, t in enumerate(batch))

        prompt = f"""你是一个金融新闻情绪分析专家。请对以下每条新闻的情绪进行打分。

评分标准：
- +1.0: 极度利好（涨停、重大突破、超预期盈利）
- +0.5: 温和利好（小幅上涨、业绩增长）
- 0.0: 中性（无明显情绪倾向）
- -0.5: 温和利空（小幅下跌、业绩下滑）
- -1.0: 极度利空（暴跌、重大风险、违约）

请严格按JSON数组格式返回，每个元素格式为 {{"score": 数值, "reason": "一句话理由"}}。

新闻列表：
{batch_text}"""

        payload = {
            "model": "Qwen/Qwen3-8B",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 1000,
            "stream": True,
        }

        try:
            # api-inference.modelscope.cn 是境内端点：显式禁代理
            resp = requests.post(api_url, headers=headers, json=payload, timeout=30,
                                 stream=True, proxies={"http": None, "https": None})
            content = ""
            for line in resp.iter_lines():
                if line:
                    line = line.decode("utf-8")
                    if line.startswith("data: "):
                        data = line[6:]
                        if data.strip() == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            content += delta.get("content", "")
                        except json.JSONDecodeError:
                            pass

            # 解析 JSON
            # 找到 JSON 数组
            start = content.find("[")
            end = content.rfind("]") + 1
            if start >= 0 and end > start:
                scores_data = json.loads(content[start:end])
                for item in scores_data:
                    score = float(item.get("score", 0))
                    results.append(max(-1.0, min(1.0, score)))
            else:
                # 解析失败，回退
                results.extend([simple_sentiment(t) for t in batch])

        except Exception as e:
            print(f"  [WARN] LLM 情绪打分失败: {e}")
            results.extend([simple_sentiment(t) for t in batch])

    return results


def simple_sentiment(text):
    """简单词频情绪打分（回退方案）"""
    pos_words = ["涨", "利好", "突破", "新高", "增长", "盈利", "牛市", "反弹",
                  "上调", "买入", "强势", "放量", "涨停", "利润", "分红", "超预期"]
    neg_words = ["跌", "利空", "破位", "新低", "下降", "亏损", "熊市", "暴跌",
                  "下调", "卖出", "弱势", "缩量", "跌停", "违约", "风险", "爆雷"]

    pos = sum(1 for w in pos_words if w in text)
    neg = sum(1 for w in neg_words if w in text)
    total = pos + neg
    if total == 0:
        return 0.0
    return round((pos - neg) / total, 4)


def score_news_sentiment(news_list):
    """
    对新闻列表打分

    news_list: [{"title": ..., "summary": ...}, ...]
    返回: list of float
    """
    texts = [f"{n.get('title', '')} {n.get('summary', '')}" for n in news_list]

    # 如果有 API，用 LLM 打分
    api_url, _ = get_api_config()
    if api_url:
        print(f"  用 LLM (Qwen3-8B) 对 {len(texts)} 条新闻打分...")
        return llm_sentiment_batch(texts)
    else:
        print(f"  用词频法对 {len(texts)} 条新闻打分...")
        return [simple_sentiment(t) for t in texts]


if __name__ == "__main__":
    # 测试
    test_news = [
        {"title": "贵州茅台三季度净利润增长15%，超市场预期", "summary": ""},
        {"title": "恒大地产债务违约，面临清算风险", "summary": ""},
        {"title": "A股今日横盘整理，成交量萎缩", "summary": ""},
    ]
    scores = score_news_sentiment(test_news)
    for news, score in zip(test_news, scores):
        print(f"  {news['title'][:30]}... → {score:+.2f}")
