import os
import chromadb
from chromadb.utils import embedding_functions
from modelscope import snapshot_download
from openai import OpenAI
from dotenv import load_dotenv

# 加载 .env 文件中的变量到环境变量中
load_dotenv()

API_KEY = os.environ.get("API_KEY")
BASE_URL = os.environ.get("BASE_URL")
if not API_KEY or not BASE_URL:
    raise RuntimeError("请先设置环境变量 API_KEY 和 BASE_URL")

llm_client = OpenAI(api_key=API_KEY, base_url=BASE_URL) # 创建一个API客户端

# 启动时打开向量数据库
# 加载模型
model_dir = snapshot_download("Qwen/Qwen3-Embedding-0.6B")
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=model_dir,
)
# 打开chroma数据库
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(
    name="example_product_docs",
    embedding_function=embed_fn,
)

# 检索功能封装为函数
def retrieve(query, top_k=3):
    """对一条查询返回 top-k 相关文档（带 metadata）""" # 使用"""注释其中内容可以被工具自动提取，且在 IDE 里有提示
    results = collection.query(query_texts=[query], n_results=top_k)
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    return [
        {"title": m["title"], "url": m["url"], "text": t} # 创建列表，其中每个元素是一条检索结果
        for m, t in zip(metas, docs)
    ]

def build_system_prompt(retrieved_docs):
    """把检索到的片段 + metadata 拼进 system prompt"""
    blocks = [
    f"[{d['title']}]({d['url']})\n{d['text']}"
    for d in retrieved_docs
    ]

    context = "\n\n".join(blocks) #把三条检索拼起来，中间空一行

    return (
    "你是产品客服助手，请基于下面「参考资料」回答用户问题。\n"
    "如果参考资料里没有答案，明确告诉用户「文档中没有相关信息」，不要编造。\n"
    "回答末尾用 Markdown 链接列出引用的文档标题。\n\n"
    f"参考资料：\n{context}"
    )

print("输入消息开始聊天，输入 q 退出\n")
while True:
    user_input = input("你: ")
    if user_input.strip() == "q":
        break

    # 先 RAG 检索，再调 LLM
    retrieved = retrieve(user_input)
    print(f"  [检索] 命中 {[d['title'] for d in retrieved]}")

    messages = [
        {"role": "system", "content": build_system_prompt(retrieved)},
        {"role": "user", "content": user_input},
    ]
    response = llm_client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=messages,
        extra_body={"thinking": {"type": "disabled"}},
    )
    print(f"AI: {response.choices[0].message.content}\n")

# 本项目未记录聊天历史，只是简单实现了一个学习版 RAG 架构，历史的实现见chatbot-with-tool项目。