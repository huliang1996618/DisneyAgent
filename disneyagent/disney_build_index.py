# -------------------------- 1. 导入需要用到的工具库 --------------------------
# 导入操作系统相关功能，用于文件/文件夹操作
import os
# 导入json工具，用于存储和读取索引元数据
import json
# 导入base64编码工具，用于把图片/视频转成模型能识别的格式
import base64
# 导入日志工具，用于打印程序运行信息、报错信息
import logging
# 导入数值计算库，用于处理向量数据
import numpy as np
# 导入FAISS库，用于构建向量检索索引
import faiss
# 导入python-docx工具，用于解析Word文档
from docx import Document
# 导入进度条工具，让处理文件时显示进度
from tqdm import tqdm
# 导入环境变量工具，用于读取API密钥
from dotenv import load_dotenv
# 导入通义千问SDK，用于调用多模态嵌入模型
import dashscope
# 导入HTTP状态码，用于判断API调用是否成功
from http import HTTPStatus
# 导入文本切分工具，用于把长文本切成小段
from langchain_text_splitters import RecursiveCharacterTextSplitter
# -------------------------- 2. 基础配置初始化 --------------------------
# 加载.env文件中的环境变量（比如API密钥）
load_dotenv()

# 1. 准备一段文本
text = "Python Poetry PyCharm Windows11 WordCloud Environment Package Dependency"


# 配置日志输出格式
logging.basicConfig(
    # 日志级别：INFO，打印普通运行信息
    level=logging.INFO,
    # 日志格式：时间 - 级别 - 内容
    format='%(asctime)s - %(levelname)s - %(message)s',
    # 日志同时输出到文件和控制台
    handlers=[logging.FileHandler('build_index.log'), logging.StreamHandler()]
)
# 创建日志对象，用于后续打印日志
logger = logging.getLogger(__name__)

# -------------------------- 3. 核心参数配置（可修改） --------------------------
# 从环境变量中获取通义千问API密钥
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
# 判断：如果没有API密钥，直接报错退出
if not DASHSCOPE_API_KEY:
    raise ValueError("错误：请在.env文件中设置'DASHSCOPE_API_KEY'环境变量。")

# 给通义千问SDK设置API密钥
dashscope.api_key = DASHSCOPE_API_KEY

# 定义知识库根文件夹名称
DOCS_DIR = "disney_knowledge_base"
# 定义图片文件夹路径（根文件夹下的images）
IMG_DIR = os.path.join(DOCS_DIR, "images")
# 定义本地视频文件夹路径（新增功能）
VIDEO_DIR = os.path.join(DOCS_DIR, "videos")
# 定义使用的多模态嵌入模型名称
MULTIMODAL_EMBEDDING_MODEL = "tongyi-embedding-vision-plus"

# 定义输出文件名称
INDEX_FILE = "disney_index.faiss"  # FAISS索引文件
METADATA_FILE = "disney_metadata.json"  # 元数据文件
CACHE_FILE = "processing_cache.json"  # 处理缓存文件（避免重复处理）

# 文本切分参数（长文本切块大小）
CHUNK_SIZE = 500  # 每个文本块最大500字符
CHUNK_OVERLAP = 50  # 文本块重叠50字符，保证语义连贯

# 支持的图片格式集合
SUPPORTED_IMAGE_FORMATS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp'}
# 支持的视频格式集合
SUPPORTED_VIDEO_FORMATS = {'.mp4', '.avi', '.mov', '.mkv'}

# 在线视频知识库列表（可以添加多个视频）
VIDEO_KNOWLEDGE = [
    {
        "url": "https://dataset-1255932437.cos.ap-nanjing.myqcloud.com/mp4/car.mp4",
        "description": "汽车剐蹭视频"
    }
]


# -------------------------- 4. 功能函数定义 --------------------------
# 函数作用：解析Word文档，提取文本+表格，返回纯文本
# 参数：file_path = Word文件路径
def parse_docx(file_path):
    """解析DOCX文件，提取文本和表格（转换为Markdown）"""
    try:
        # 打开Word文档
        doc = Document(file_path)
        # 创建空列表，存储提取的所有内容
        all_text = []

        # 遍历Word中的所有段落
        for para in doc.paragraphs:
            # 判断：段落文本不为空才添加
            if para.text.strip():
                all_text.append(para.text.strip())

        # 遍历Word中的所有表格
        for table in doc.tables:
            # 创建空列表，存储转换后的Markdown表格
            md_table = []
            # 提取表格第一行作为表头
            header = [cell.text.strip() for cell in table.rows[0].cells]
            # 拼接Markdown表头格式
            md_table.append("| " + " | ".join(header) + " |")
            # 拼接Markdown分割线
            md_table.append("|" + "---|" * len(header))
            # 遍历表格剩余行（表体）
            for row in table.rows[1:]:
                row_data = [cell.text.strip() for cell in row.cells]
                md_table.append("| " + " | ".join(row_data) + " |")
            # 把转换后的表格添加到内容列表
            all_text.append("\n".join(md_table))

        # 把所有内容用换行拼接，返回最终文本
        return "\n\n".join(all_text)
    # 捕获异常：如果解析失败，打印错误并返回空字符串
    except Exception as e:
        logger.error(f"解析Word文档失败 {file_path}: {str(e)}")
        return ""


# 函数作用：把长文本切成语义完整的小文本块
# 参数：text = 长文本
def split_text(text):
    """使用递归字符切分器，优先在语义边界切分"""
    # 创建文本切分器对象
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,  # 块大小
        chunk_overlap=CHUNK_OVERLAP,  # 重叠大小
        # 切分优先级：先分段→分句→分词，保证语义完整
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        length_function=len  # 用字符长度计算
    )
    # 执行切分，返回文本块列表
    return text_splitter.split_text(text)


# 函数作用：调用模型，把文本转换成向量
# 参数：text = 文本内容
def get_text_embedding(text):
    """获取文本嵌入向量"""
    try:
        # 调用通义千问多模态嵌入API
        resp = dashscope.MultiModalEmbedding.call(
            model=MULTIMODAL_EMBEDDING_MODEL,  # 指定模型
            input=[{'text': text}]  # 输入文本
        )
        # 判断：API调用失败，抛出异常
        if resp.status_code != HTTPStatus.OK:
            raise Exception(f"API返回错误: {resp.message}")
        # 调用成功，返回文本向量
        return resp.output['embeddings'][0]['embedding']
    # 捕获异常：调用失败，打印错误并返回空
    except Exception as e:
        logger.error(f"文本嵌入失败: {str(e)}")
        return None


# 函数作用：调用模型，把图片转换成向量
# 参数：image_path = 图片路径
def get_image_embedding(image_path):
    """获取图片嵌入向量"""
    try:
        # 打开图片文件，以二进制读取
        with open(image_path, "rb") as f:
            # 把图片转成base64编码
            base64_image = base64.b64encode(f.read()).decode('utf-8')

        # 获取图片后缀名（小写）
        ext = os.path.splitext(image_path)[1].lower().lstrip('.')
        # 兼容：jpg → jpeg
        if ext == 'jpg':
            ext = 'jpeg'

        # 判断：图片格式不支持，抛出异常
        if ext not in ['jpeg', 'png', 'gif', 'bmp']:
            raise Exception(f"不支持的图片格式: {ext}")

        # 拼接模型要求的图片数据格式
        image_data = f"data:image/{ext};base64,{base64_image}"

        # 调用API获取图片向量
        resp = dashscope.MultiModalEmbedding.call(
            model=MULTIMODAL_EMBEDDING_MODEL,
            input=[{'image': image_data}]
        )
        if resp.status_code != HTTPStatus.OK:
            raise Exception(f"API返回错误: {resp.message}")
        return resp.output['embeddings'][0]['embedding']
    except Exception as e:
        logger.error(f"图片嵌入失败 {image_path}: {str(e)}")
        return None


# 函数作用：调用模型，把视频转换成向量（支持在线URL+本地文件）
# 参数：video_source=视频路径/URL，is_url=是否为在线链接
def get_video_embedding(video_source, is_url=True):
    """获取视频嵌入向量（支持URL和本地文件）"""
    try:
        # 如果是在线视频，直接用URL
        if is_url:
            input_data = [{'video': video_source}]
        # 如果是本地视频，转base64编码
        else:
            with open(video_source, "rb") as f:
                base64_video = base64.b64encode(f.read()).decode('utf-8')
            ext = os.path.splitext(video_source)[1].lower().lstrip('.')
            input_data = [{'video': f"data:video/{ext};base64,{base64_video}"}]

        # 调用API获取视频向量
        resp = dashscope.MultiModalEmbedding.call(
            model=MULTIMODAL_EMBEDDING_MODEL,
            input=input_data
        )
        if resp.status_code != HTTPStatus.OK:
            raise Exception(f"API返回错误: {resp.message}")

        # 获取视频所有帧的向量
        embeddings = resp.output['embeddings']
        # 如果有多帧向量，取平均值作为最终向量
        if len(embeddings) > 1:
            vectors = [np.array(e['embedding']) for e in embeddings]
            return np.mean(vectors, axis=0).tolist()
        # 只有一帧，直接返回
        return embeddings[0]['embedding']
    except Exception as e:
        logger.error(f"视频嵌入失败 {video_source}: {str(e)}")
        return None


# 函数作用：加载处理缓存，避免重复处理文件
def load_cache():
    """加载处理缓存"""
    # 如果缓存文件存在，读取并返回
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    # 不存在，返回空字典
    return {}


# 函数作用：保存缓存文件
# 参数：cache = 缓存数据
def save_cache(cache):
    """保存处理缓存"""
    with open(CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


# 函数作用：获取文件修改时间，作为文件唯一标识
# 参数：file_path = 文件路径
def get_file_hash(file_path):
    """获取文件修改时间作为简单的哈希值"""
    return str(os.path.getmtime(file_path))


# -------------------------- 5. 主函数：构建并保存向量索引 --------------------------
def build_and_save():
    """构建并保存FAISS索引和元数据"""
    # 打印日志：开始构建索引
    logger.info(f"开始构建索引，切分参数: chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}")

    # 自动创建图片/视频文件夹（不存在则创建）
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    # 创建空列表：存储所有元数据（文本/图片/视频的信息）
    metadata_store = []
    # 创建空列表：存储所有向量数据
    all_vectors = []
    # 文档ID计数器，从0开始
    doc_id = 0

    # 加载之前的处理缓存
    cache = load_cache()
    # 创建新缓存，用于本次处理
    new_cache = {}

    # ====================== 第一步：处理Word文档 ======================
    logger.info("开始处理Word文档...")
    # 获取根文件夹下所有.docx文件（排除隐藏文件）
    doc_files = [f for f in os.listdir(DOCS_DIR) if f.endswith(".docx") and not f.startswith('.')]

    # 遍历所有Word文件，带进度条
    for filename in tqdm(doc_files, desc="处理Word文档"):
        # 拼接文件完整路径
        file_path = os.path.join(DOCS_DIR, filename)
        # 获取文件修改时间（用于判断是否修改过）
        file_hash = get_file_hash(file_path)

        # 判断：文件未修改，跳过处理
        if filename in cache and cache[filename] == file_hash:
            logger.info(f"跳过未修改的文档: {filename}")
            continue

        # 打印日志：开始处理当前文档
        logger.info(f"处理文档: {filename}")
        # 调用函数解析Word文档
        full_text = parse_docx(file_path)
        # 判断：文档为空，跳过
        if not full_text:
            logger.warning(f"文档 {filename} 为空或解析失败，跳过")
            continue

        # 调用函数切分长文本
        chunks = split_text(full_text)
        logger.info(f"文档长度: {len(full_text)} 字符，切分为 {len(chunks)} 个chunk")

        # 遍历所有文本块
        for chunk in chunks:
            # 调用函数获取文本向量
            vector = get_text_embedding(chunk)
            # 判断：向量获取成功
            if vector is not None:
                # 构建元数据
                metadata = {
                    "id": doc_id,  # 唯一ID
                    "source": filename,  # 来源文件
                    "type": "text",  # 类型：文本
                    "content": chunk  # 文本内容
                }
                # 把向量添加到向量列表
                all_vectors.append(vector)
                # 把元数据添加到元数据列表
                metadata_store.append(metadata)
                # ID自增
                doc_id += 1

        # 更新缓存：标记当前文件已处理
        new_cache[filename] = file_hash

    # ====================== 第二步：处理图片文件 ======================
    logger.info("开始处理图片文件...")
    # 获取图片文件夹下所有支持格式的图片
    img_files = [f for f in os.listdir(IMG_DIR)
                 if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGE_FORMATS
                 and not f.startswith('.')]

    # 遍历所有图片，带进度条
    for filename in tqdm(img_files, desc="处理图片"):
        file_path = os.path.join(IMG_DIR, filename)
        file_hash = get_file_hash(file_path)

        # 未修改则跳过
        if filename in cache and cache[filename] == file_hash:
            logger.info(f"跳过未修改的图片: {filename}")
            continue

        logger.info(f"处理图片: {filename}")
        # 获取图片向量
        vector = get_image_embedding(file_path)
        if vector is not None:
            metadata = {
                "id": doc_id,
                "source": filename,
                "type": "image",  # 类型：图片
                "content": f"图片: {filename}"
            }
            all_vectors.append(vector)
            metadata_store.append(metadata)
            doc_id += 1

        new_cache[filename] = file_hash

    # ====================== 第三步：处理视频文件 ======================
    logger.info("开始处理视频文件...")

    # 子步骤1：处理在线视频
    for video_info in tqdm(VIDEO_KNOWLEDGE, desc="处理在线视频"):
        url = video_info["url"]
        description = video_info["description"]

        # 已处理则跳过
        if url in cache:
            logger.info(f"跳过已处理的视频: {description}")
            continue

        logger.info(f"处理视频: {description}")
        # 获取在线视频向量
        vector = get_video_embedding(url, is_url=True)
        if vector is not None:
            metadata = {
                "id": doc_id,
                "source": url,
                "type": "video",  # 类型：视频
                "content": description
            }
            all_vectors.append(vector)
            metadata_store.append(metadata)
            doc_id += 1

        new_cache[url] = "processed"

    # 子步骤2：处理本地视频
    video_files = [f for f in os.listdir(VIDEO_DIR)
                   if os.path.splitext(f)[1].lower() in SUPPORTED_VIDEO_FORMATS
                   and not f.startswith('.')]

    for filename in tqdm(video_files, desc="处理本地视频"):
        file_path = os.path.join(VIDEO_DIR, filename)
        file_hash = get_file_hash(file_path)

        if filename in cache and cache[filename] == file_hash:
            logger.info(f"跳过未修改的视频: {filename}")
            continue

        logger.info(f"处理视频: {filename}")
        # 获取本地视频向量
        vector = get_video_embedding(file_path, is_url=False)
        if vector is not None:
            metadata = {
                "id": doc_id,
                "source": filename,
                "type": "video",
                "content": f"视频: {filename}"
            }
            all_vectors.append(vector)
            metadata_store.append(metadata)
            doc_id += 1

        new_cache[filename] = file_hash

    # ====================== 第四步：构建FAISS索引 ======================
    # 判断：没有处理任何内容，退出程序
    if not all_vectors:
        logger.error("没有成功处理任何内容，无法构建索引")
        return

    logger.info(f"构建FAISS索引，共 {len(all_vectors)} 个向量")
    # 把向量列表转成numpy数组（FAISS要求格式）
    vectors_np = np.array(all_vectors, dtype=np.float32)
    # 获取向量维度
    dimension = vectors_np.shape[1]

    # 创建FAISS索引（L2距离算法）
    index = faiss.IndexFlatL2(dimension)
    # 把所有向量添加到索引中
    index.add(vectors_np)

    # 备份旧的索引/元数据文件
    if os.path.exists(INDEX_FILE):
        os.rename(INDEX_FILE, f"{INDEX_FILE}.bak")
    if os.path.exists(METADATA_FILE):
        os.rename(METADATA_FILE, f"{METADATA_FILE}.bak")

    # 保存FAISS索引到本地文件
    faiss.write_index(index, INDEX_FILE)
    # 保存元数据到本地JSON文件
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(metadata_store, f, ensure_ascii=False, indent=2)

    # 保存本次处理的缓存
    save_cache(new_cache)

    # 打印日志：构建完成
    logger.info(f"索引构建完成！共处理 {doc_id} 个条目")
    logger.info(f"索引文件: {INDEX_FILE}")
    logger.info(f"元数据文件: {METADATA_FILE}")


# -------------------------- 6. 程序入口 --------------------------
# 判断：当前文件是主程序运行时，执行主函数
if __name__ == "__main__":
    # 调用函数，开始构建向量索引
    build_and_save()