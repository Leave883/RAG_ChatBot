import chromadb
from chromadb.utils import embedding_functions
from modelscope import snapshot_download

# 复用之前下好的 Qwen3-Embedding 模型权重
model_dir = snapshot_download("Qwen/Qwen3-Embedding-0.6B")
# SentenceTransformerEmbeddingFunction 是 Chroma 提供的一个适配器
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=model_dir,
)

# 创建一个本地持久化的向量数据库，存储路径是 ./chroma_db
client = chromadb.PersistentClient(path="./chroma_db")

# Chroma 默认用 L2 距离计算相似度，这里改成余弦距离算法，以和之前手搓版本保持一致

collection = client.get_or_create_collection(
    name="example_product_docs",
    embedding_function=embed_fn,
    configuration={"hnsw": {"space": "cosine"}}, # 这里改为使用余弦距离
)

# 还是前面那 8 段文档片段，复制过来
documents = [
    {
        "title": "Pro 订阅",
        "url": "https://docs.example.com/billing/pro",
        "text": "Pro 订阅分为月度和年度两种。月度 38 元，年度 388 元，年度比月度便宜约 15%。订阅可随时取消，取消后保留至当期结束。",
    },
    {
        "title": "免费版限制",
        "url": "https://docs.example.com/billing/free-limits",
        "text": "免费版用户每月最多创建 3 个项目，单个项目大小不超过 100MB。需要更多额度需升级到 Pro 订阅。",
    },
    {
        "title": "数据导出",
        "url": "https://docs.example.com/data/export",
        "text": "在「设置 → 数据」页面可以一键导出全部账户数据，导出格式为 JSON 压缩包。导出请求会在 24 小时内通过邮件发送下载链接。",
    },
    {
        "title": "账户注销",
        "url": "https://docs.example.com/account/deletion",
        "text": "进入「设置 → 账户」点击「永久删除账户」即可注销。注销后账户数据保留 30 天，期间登录可恢复，30 天后彻底清除无法找回。",
    },
    {
        "title": "修改邮箱地址",
        "url": "https://docs.example.com/account/email",
        "text": "在「设置 → 账户 → 登录邮箱」处可更换邮箱，需要原邮箱和新邮箱各点击一次确认链接才能生效。",
    },
    {
        "title": "重置密码",
        "url": "https://docs.example.com/account/reset-password",
        "text": "登录页点击「忘记密码」，输入注册邮箱即可收到重置链接。重置链接 30 分钟内有效，过期后需重新申请。",
    },
    {
        "title": "API 速率限制",
        "url": "https://docs.example.com/api/rate-limit",
        "text": "免费版每分钟最多 60 次 API 请求，Pro 用户每分钟 600 次。超过限制会返回 429 状态码，建议客户端做指数退避重试。",
    },
    {
        "title": "团队协作",
        "url": "https://docs.example.com/team/collaboration",
        "text": "Pro 用户可以创建团队空间，邀请成员协同编辑。团队空间下的项目对所有成员可见，权限分为只读、可写、管理员三档。",
    },
]

# 批量写入：documents（正文）、metadatas（元数据）、ids 三者按位置对应
# Chroma 内部会自动调用 embed_fn 把 documents 编码成向量
collection.add(
    documents=[d["text"] for d in documents],
    metadatas=[{"title": d["title"], "url": d["url"]} for d in documents],
    ids=[f"doc-{i}" for i in range(len(documents))], # 每条生成唯一的id，以便查询、更新、删除
)

print(f"写入完成，集合大小：{collection.count()}")