import sys
import chromadb
from chromadb.utils import embedding_functions
from modelscope import snapshot_download

if len(sys.argv) < 2:
    print("用法：python search.py <查询语句>")
    sys.exit(1)
query = sys.argv[1]

# 加载同一个 embedding 模型用来编码查询
model_dir = snapshot_download("Qwen/Qwen3-Embedding-0.6B")
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=model_dir,
)

# 打开之前建好的索引（同一个路径 + 同一个 collection 名）
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(
    name="example_product_docs",
    embedding_function=embed_fn,
)

# 一行搞定检索：传入查询文本，自动编码成向量并返回 top-k 最相似的文档。将编码查询 + 算相似度 + 排序 + 返回 metadata整套流程封装好了
# query_texts=[query]不用再encode，因为在chroma中之前收到文本就就用 embed_fn 生成 embedding。
results = collection.query(query_texts=[query], n_results=3)

# 取出本次查询的结果
docs = results["documents"][0]
metas = results["metadatas"][0]
dists = results["distances"][0]

print(f"\n查询：{query}")
for rank, (text, meta, dist) in enumerate(zip(docs, metas, dists), 1):
    # cosine 距离 = 1 - cosine 相似度
    similarity = 1 - dist
    print(f"  Top {rank} 相似度 {similarity:.3f}")
    print(f"    标题：{meta['title']}")
    print(f"    链接：{meta['url']}")
    print(f"    片段：{text}")