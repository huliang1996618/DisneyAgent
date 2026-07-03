import os
import json
import numpy as np
import faiss
import dashscope
from openai import OpenAI
from http import HTTPStatus
from typing import Any

# ==========================================
# 1. 配置与客户端初始化
# ==========================================
# 强烈建议从环境变量中读取 API Key，不要硬编码在代码中
# os.environ["DASHSCOPE_API_KEY"] = "your-dashscope-api-key-here"
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")

# 设置 DashScope SDK 的全局 API Key
dashscope.api_key = DASHSCOPE_API_KEY

# 初始化 OpenAI 兼容模式的客户端（用于后续调用 LLM）
# 阿里云 DashScope 提供了一个兼容 OpenAI 的接口
client = OpenAI(
    api_key=DASHSCOPE_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# ==========================================
# 2. 全局参数与文件路径
# ==========================================
# 使用的多模态嵌入模型名称
MULTIMODAL_EMBEDDING_MODEL = "tongyi-embedding-vision-plus"
# 预构建好的 FAISS 索引文件路径
INDEX_FILE = "../disney_index.faiss"
# 对应的元数据信息文件路径
METADATA_FILE = "../disney_metadata.json"

# ==========================================
# 3. 意图检测关键字与阈值
# ==========================================
# 识别用户是否想要查看图片的关键词
IMAGE_KEYWORDS = ["图片", "海报", "照片", "看看", "长什么样", "图"]
# 识别用户是否想要查看视频的关键词
VIDEO_KEYWORDS = ["视频", "录像", "影片", "看一下", "播放"]
# 图片和视频匹配的向量距离阈值（距离越小，相似度越高）
MEDIA_DISTANCE_THRESHOLD = 3.0


# ==========================================
# 4. 工具函数：加载索引与元数据
# ==========================================
def load_index():
    """
    加载 FAISS 向量索引文件和对应的元数据 JSON 文件
    """
    # 使用 faiss 读取索引
    index = faiss.read_index(INDEX_FILE)
    # 打开并加载元数据文件
    with open(METADATA_FILE, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    # 打印当前索引中包含的数据条数
    print(f"已加载索引: {index.ntotal} 条记录")
    return index, metadata


# ==========================================
# 5. 核心函数：计算文本嵌入向量
# ==========================================
def get_text_embedding(text):
    """
    调用 DashScope 多模态嵌入模型，将文本转化为向量
    """
    # 调用 DashScope 的 MultiModalEmbedding 接口
    resp = dashscope.MultiModalEmbedding.call(
        model=MULTIMODAL_EMBEDDING_MODEL,
        input=[{'text': text}]  # 输入文本数据
    )
    # 检查请求状态码是否成功
    if resp.status_code != HTTPStatus.OK:
        # 如果失败，抛出自定义异常
        raise Exception(f"Embedding失败: {resp.message}")
    # 提取并返回文本对应的向量（第一个结果）
    return resp.output['embeddings'][0]['embedding']


# ==========================================
# 6. 辅助函数：距离转相似度与意图检测
# ==========================================
def distance_to_similarity(distance):
    """
    L2距离转相似度（范围在 0-1 之间），值越大表示越相似
    """
    return 1 / (1 + distance)


def detect_media_intent(query):
    """
    检测用户的 query 文本中是否包含图片或视频的检索意图
    """
    # 先将查询转为小写，避免大小写敏感的问题
    query_lower = query.lower()
    # 检查是否包含图片关键词
    want_image = any(kw in query_lower for kw in IMAGE_KEYWORDS)
    # 检查是否包含视频关键词
    want_video = any(kw in query_lower for kw in VIDEO_KEYWORDS)
    return want_image, want_video


# ==========================================
# 7. 检索函数：搜索并打印详细结果
# ==========================================
def search_with_details(query, index, metadata):
    """
    在向量数据库中检索并打印详细的相似度结果
    """
    # 打印分割线和当前查询内容
    print(f"\n{'=' * 60}")
    print(f"Query: {query}")
    print('=' * 60)

    # 获取查询文本的向量
    query_vec = np.array([get_text_embedding(query)]).astype('float32')

    # 检索所有数据（index.ntotal 表示检索整个索引库）
    # 返回的结果包含：距离列表(distances) 和 对应的索引列表(indices)
    distances, indices = index.search(query_vec, index.ntotal)

    print(f"\n相似度排名 (越大越相似):")
    print("-" * 80)
    # 打印表头（格式化输出：排名、ID、类型、相似度、距离、内容）
    print(f"{'排名':4s} {'ID':4s} {'类型':6s} {'相似度':8s} {'距离':8s} 内容")
    print("-" * 80)

    results = []
    # 遍历检索结果
    """
    indices：形状是 (1, 总数)，indices[0] 包含了所有匹配到的向量在数据库里的 ID （例如：[10, 50, 3, 101, ...]）。
    'distances：形状是 (1, 总数)，distances[0] 包含了每个 ID 对应的向量距离 （例如：[0.12, 0.45, 0.78, 0.89, ...]）。
    你无法单独依靠 ID 列表或者距离列表中的哪一个，因为它们是分开的。
    zip(indices[0], distances[0]) 的作用就是把这两个“排好序”的列表一左一右“捏”在一起，变成一个个成对的元组。
    IDs = [10, 50, 3]
    Dists = [0.12, 0.45, 0.78]

    # 使用 zip 之后变成了一个迭代器，依次产出：
    # (10, 0.12)
    # (50, 0.45)
    # (3, 0.78)
    # 这样就能把每个文本的 ID 和它对应的距离绑定在一起了！
    """
    for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
        # 如果索引为 -1，表示 FAISS 未检索到有效数据，直接跳过
        if idx == -1:
            continue

        # 取出当前 ID 对应的元数据
        m = metadata[idx]
        # 计算相似度
        sim = distance_to_similarity(dist)
        # 截取内容预览的前 45 个字符，并替换换行符
        content_preview = m['content'][:45].replace('\n', ' ')
        # 读取数据类型（text, image, video 等）
        type_tag = m['type']

        # 根据数据类型添加特殊的标记
        marker = ""
        if type_tag == "image":
            marker = " <-- 图片"
        elif type_tag == "video":
            marker = " <-- 视频"

        # 打印一行详细记录
        print(f"{rank + 1:4d} {idx:4d} [{type_tag:5s}] {sim:6.4f} {dist:8.4f} {content_preview}...{marker}")

        # 将有效结果存入列表，供后续 RAG 流程使用
        results.append({"id": idx, "distance": dist, "similarity": sim, "metadata": m})

    return results


# ==========================================
# 8. RAG 主流程：检索增强生成
# ==========================================
def rag_ask(query, index, metadata, k=3):
    """
    RAG问答主函数：支持文本/图片/视频关键词检测与输出
    """
    # 第一步：执行向量检索，获取排序后的相关结果
    results = search_with_details(query, index, metadata)

    # 第二步：检测用户的意图
    want_image, want_video = detect_media_intent(query)
    print(f"\n意图检测: 需要图片={want_image}, 需要视频={want_video}")

    # 第三步：提取前 k 个文本类型的检索结果（用于构建 LLM 背景知识）
    top_results = [r for r in results if r["metadata"]["type"] == "text"][:k]

    # 第四步：处理图片匹配需求
    matched_image = None
    if want_image:
        # 筛选出图片且距离小于阈值的记录
        image_results = [r for r in results if
                         r["metadata"]["type"] == "image" and r["distance"] < MEDIA_DISTANCE_THRESHOLD]
        if image_results:
            # 按照向量距离升序排序（距离越小越匹配）
            image_results.sort(key=lambda x: x["distance"])
            matched_image = image_results[0]  # 取最匹配的一个（Top1）
            print(f"  -> 匹配到图片: {matched_image['metadata']['path']} (距离: {matched_image['distance']:.4f})")

    # 第五步：处理视频匹配需求
    matched_video = None
    if want_video:
        # 筛选出视频且距离小于阈值的记录
        video_results = [r for r in results if
                         r["metadata"]["type"] == "video" and r["distance"] < MEDIA_DISTANCE_THRESHOLD]
        if video_results:
            # 按照向量距离升序排序（距离越小越匹配）
            video_results.sort(key=lambda x: x["distance"])
            matched_video = video_results[0]  # 取最匹配的一个（Top1）
            print(f"  -> 匹配到视频: {matched_video['metadata']['url']} (距离: {matched_video['distance']:.4f})")

    # 第六步：构建 Prompt（提示词）
    print(f"\n选取Top-{k}文本构建Prompt:")
    for r in top_results:
        print(f" - {r['metadata']['content'][:50]}... (相似度: {r['similarity']:.4f})")

    # 构建 Context 字符串，将前 k 条文本知识拼接
    context_str = ""
    for i, r in enumerate(top_results):
        m = r["metadata"]
        context_str += f"背景知识 {i + 1} (来源: {m['source']}, 相似度: {r['similarity']:.4f}):\n{m['content']}\n\n"

    # 组装最终发送给大模型的 Prompt 文本
    prompt = f"""
你是一个迪士尼客服助手。请根据以下背景知识回答用户问题。

{context_str}

用户的问题：{query}
"""

    # 第七步：调用大语言模型 (LLM) 生成回答
    print("\n调用LLM生成答案...")
    completion = client.chat.completions.create(
        model="qwen-flash",  # 使用 DashScope 提供的 qwen-flash 模型（轻量版）
        messages=[
            {"role": "system", "content": "你是一个迪士尼客服助手。"},  # 设定系统角色
            {"role": "user", "content": prompt}  # 发送构建好的完整 Prompt
        ]
    )
    # 提取大模型的输出结果
    answer = completion.choices[0].message.content

    # 第八步：在最终答案后追加匹配到的图片或视频链接
    if matched_image:
        answer += f"\n\n[相关图片]: {matched_image['metadata']['path']}"
    if matched_video:
        answer += f"\n\n[相关视频]: {matched_video['metadata']['url']}"

    # 打印最终答案
    print(f"\n最终答案:\n{answer}")
    return answer


# ==========================================
# 9. 示例运行入口
# ==========================================
if __name__ == "__main__":
    try:
        # 加载数据
        idx, meta = load_index()

        # 测试示例 1：询问文本知识
        print("\n--- 测试文本查询 ---")
        rag_ask("迪士尼乐园几点开门？", idx, meta)

        # 测试示例 2：询问图片（包含意图关键词）
        print("\n\n--- 测试图片查询 ---")
        rag_ask("我想看看迪士尼的城堡长什么样", idx, meta)

    except Exception as e:
        print(f"运行出错: {e}")