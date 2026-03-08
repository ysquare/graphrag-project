# GraphRAG with Milvus GPU - 多配置方案

支持 **云服务** 和 **本地** LLM/Embedding 配置的 GraphRAG 系统，使用 GPU 加速的 Milvus 进行向量存储。

## 🚀 快速开始

### 默认配置

**默认配置方案：cloud** (远程 LLM + Embedding + Milvus GPU)

- 如果不指定 `--profile` 参数，系统将默认使用 `cloud` 配置
- 如需使用本地配置，明确指定 `--profile local`

### 1. 选择配置方案

本项目支持两种配置方案：

| 配置方案 | LLM | Embedding | 速度 | 隐私 | 成本 | 推荐用途 |
|---------|-----|-----------|-------|---------|------|----------|
| **cloud** (默认) | OpenAI (gpt-4o-mini) | OpenAI (text-embedding-3-small) | ⚡ 最快 | ❌ 数据离线 | 💰 API 费用 | 生产环境、速度优先 |
| **local** | LM Studio (Qwen3.5-27B) | LM Studio (bge-m3) | 🐢 较慢 | ✅ 100% 本地 | 🆓 免费 | 隐私敏感、离线环境 |

### 2. 初始设置

#### 云服务配置方案
```bash
# 复制模板并添加你的 OpenAI API 密钥
cp .env.cloud.example .env.cloud
# 编辑 .env.cloud 并添加：OPENAI_API_KEY=sk-your-key-here
```

#### 本地配置方案
```bash
# 复制模板（本地 LM Studio 通常无需修改）
cp .env.local.example .env.local
```

### 3. 启动 Milvus GPU（两种配置都需要）

```bash
# 使用 GPU 支持启动 Milvus
docker compose -f docker-compose.milvus-gpu.yml up -d

# 验证运行状态
docker compose -f docker-compose.milvus-gpu.yml logs -f milvus-standalone
```

**重要提示：** 确保 `docker-compose.milvus-gpu.yml` 第 58 行包含：
```yaml
command: ["milvus", "run", "standalone"]
```

### 4. 启动 LM Studio（仅本地配置方案）

```bash
# 打开 LM Studio 应用程序
# 加载模型：Qwen3.5-27B-GGUF
# 启动服务器配置：
#   - 模型：Qwen3.5-27B-GGUF (Q4_K_M)
#   - 上下文长度：16000+
#   - 服务器端口：1234
#   - CORS：启用

# 在另一个 LM Studio 实例中加载 embedding 模型：
#   - 模型：text-embedding-bge-m3
#   - 服务器端口：1234（同一服务器处理两个模型）
```

### 5. 生成配置文件

```bash
# 为你的配置方案生成 settings 文件
uv run generate_settings.py --profile cloud   # 或 --profile local
```

这将创建 `settings.cloud.yaml` 或 `settings.local.yaml`。

## 📖 使用方法

### 索引构建

从源文档构建知识图谱：

```bash
# 使用默认配置（cloud）- 推荐！
python run.py index

# 使用本地配置
python run.py --profile local index

# 或直接使用 GraphRAG
uv run graphrag index --root . --config settings.cloud.yaml
uv run graphrag index --root . --config settings.local.yaml
```

### 查询

对索引的数据提问：

```bash
# 使用默认配置（cloud）查询
python run.py query "三个精灵的名字是什么？"

# 使用本地配置查询
python run.py --profile local query "Tiny Tim 是谁？"

# 全局搜索（社区级主题）
python run.py --profile cloud query "救赎主题" --method global

# 本地搜索（实体聚焦）
python run.py --profile local query "Scrooge 的性格" --method local

# 漂移搜索（模式发现）
python run.py --profile cloud query "Scrooge 如何改变？" --method drift
```

### 性能基准测试

对比不同配置方案的性能：

```bash
python run.py --profile cloud benchmark
python run.py --profile local benchmark

# 或直接运行
uv run benchmark_performance.py
```

## 📁 项目结构

```
graphrag-project/
├── profiles/                    # 配置方案文件
│   ├── cloud.yaml              # 云服务 API 设置
│   └── local.yaml              # 本地 LLM 设置
├── .env.cloud.template          # 云服务环境变量模板
├── .env.local.template          # 本地环境变量模板
├── profile_loader.py            # 配置方案管理
├── generate_settings.py         # 从配置方案生成 GraphRAG 设置
├── run.py                       # 主运行脚本（使用这个！）
├── benchmark_performance.py     # 性能基准测试
├── simple_search_comparison.py  # 搜索方法对比
├── settings.cloud.yaml          # 生成的云服务设置（运行 generate_settings.py 后）
├── settings.local.yaml          # 生成的本地设置（运行 generate_settings.py 后）
├── docker-compose.milvus-gpu.yml # Milvus GPU Docker 配置
├── input/                       # 源文档
│   └── *.txt                   # 将你的文本文件放在这里
├── output/                      # 索引数据
│   ├── cloud/                  # 云服务配置方案输出
│   └── local/                  # 本地配置方案输出
└── cache/                       # 缓存的 embedding 和响应
    ├── cloud/
    └── local/
```

## 🔧 配置

### 配置方案自定义

编辑 `profiles/cloud.yaml` 或 `profiles/local.yaml` 进行自定义：

```yaml
llm:
  model: "your-model-name"          # 更改模型
  temperature: 0.0                  # 调整创造性
  max_tokens: 4000                  # 响应长度
  timeout: 300                      # 请求超时（仅本地）

embeddings:
  model: "your-embedding-model"     # 更改 embedding 模型
  dimensions: 1536                  # embedding 维度

vector_database:
  collection_name: "your_collection" # Milvus 集合名称
  gpu_enabled: true                  # GPU 加速
```

### 环境变量

**云服务 (.env.cloud):**
```bash
OPENAI_API_KEY=sk-your-key-here
```

**本地 (.env.local):**
```bash
LMSTUDIO_HOST=localhost
LMSTUDIO_PORT=1234
LMSTUDIO_API_KEY=lm-studio
MILVUS_HOST=localhost
MILVUS_PORT=19530
```

## 🐳 Docker

### 启动 Milvus GPU

```bash
# 启动
docker compose -f docker-compose.milvus-gpu.yml up -d

# 查看日志
docker compose -f docker-compose.milvus-gpu.yml logs -f milvus-standalone

# 停止
docker compose -f docker-compose.milvus-gpu.yml down
```

### GPU 配置

编辑 `docker-compose.milvus-gpu.yml` 更改 GPU 设置：

```yaml
environment:
  - CUDA_VISIBLE_DEVICES=0    # 使用指定 GPU (0, 1, 等)
```

双 GPU 配置使用 `docker-compose.milvus-gpu-dual.yml`。

## 📊 性能对比

基于 590 个实体的基准测试结果：

| 操作 | 云服务配置 | 本地配置 | 性能比 |
|-----------|--------------|---------------|-------|
| **Embedding** | 0.1-0.3s | 2.1s | 慢 10 倍 |
| **向量搜索** | 0.05-0.1s | 0.38s | 慢 5 倍 |
| **总查询时间** | ~0.3s | ~2.5s | **慢 8 倍** |

### 何时使用哪种配置方案

**使用云服务配置方案当：**
- ✅ 速度至关重要
- ✅ 中小型数据集（< 10 万实体）
- ✅ 不介意 API 费用
- ✅ 无严格隐私要求

**使用本地配置方案当：**
- ✅ 隐私至关重要（数据保留在本地）
- ✅ 成本考虑（无 API 费用）
- ✅ 大型数据集（> 10 万实体，GPU 优势明显）
- ✅ 需要离线运行
- ✅ 可接受较慢的性能

## 🔍 搜索方法

GraphRAG 提供 4 种搜索方法：

### 1. 基本搜索（默认）
直接文本和事实检索。
```bash
python run.py --profile cloud query "三个精灵的名字是什么？"
```

### 2. 本地搜索
聚焦实体及其关系。
```bash
python run.py --profile cloud query "Tiny Tim 是谁？" --method local
```

### 3. 全局搜索
社区级主题和模式。
```bash
python run.py --profile cloud query "关于救赎的主要信息是什么？" --method global
```

### 4. 漂移搜索
模式发现和时间变化。
```bash
python run.py --profile cloud query "Scrooge 的性格如何改变？" --method drift
```

详见 [SEARCH_METHODS_COMPARISON.md](SEARCH_METHODS_COMPARISON.md) 获取详细对比。

## 🛠️ 故障排除

### Milvus 问题

**问题：** Milvus 容器未启动
**解决方案：** 在 docker-compose 文件第 58 行添加：
```yaml
command: ["milvus", "run", "standalone"]
```

**问题：** 未检测到 GPU
**解决方案：**
```bash
# 验证 GPU 可用
nvidia-smi

# 检查 docker-compose 中的 CUDA_VISIBLE_DEVICES
# 应该是：CUDA_VISIBLE_DEVICES=0（或你的 GPU ID）
```

### LM Studio 问题

**问题：** 连接被拒绝
**解决方案：**
1. 验证 LM Studio 服务器运行在端口 1234
2. 检查 CORS 是否启用
3. 测试：`curl http://localhost:1234/v1/models`

### 配置方案问题

**问题：** 环境文件未找到
**解决方案：**
```bash
cp .env.cloud.template .env.cloud   # 云服务配置方案
cp .env.local.template .env.local   # 本地配置方案
```

**问题：** 设置文件未找到
**解决方案：**
```bash
uv run generate_settings.py --profile <cloud|local>
```

## 📚 高级用法

### 切换配置方案

```bash
# 通过环境变量设置默认配置方案
export GRAPHRAG_PROFILE=cloud   # Linux/Mac
set GRAPHRAG_PROFILE=cloud      # Windows

# 现在可以省略 --profile 标志
python run.py index
python run.py query "你的问题"
```

### 自定义配置方案

在 `profiles/` 中创建自己的配置方案：

```yaml
# profiles/custom.yaml
profile:
  name: "custom"
  description: "我的自定义配置"
  env_file: ".env.custom"

llm:
  type: "openai_compatible"
  api_key: "your-key"
  model: "your-model"
  base_url: "http://your-endpoint"

embeddings:
  type: "openai_compatible"
  api_key: "your-key"
  model: "your-embedding-model"
  base_url: "http://your-endpoint"

vector_database:
  type: "milvus"
  uri: "http://localhost:19530"
  collection_name: "graphrag_custom"
  gpu_enabled: true
```

然后生成设置：
```bash
uv run generate_settings.py --profile custom
```

### 批量查询

创建脚本运行多个查询：

```python
from run import ProfileConfig, query_with_profile

profile = ProfileConfig("cloud")

queries = [
    "三个精灵的名字是什么？",
    "Tiny Tim 是谁？",
    "关于救赎的主要信息是什么？",
]

for query in queries:
    print(f"\n查询: {query}")
    query_with_profile(profile, query, [])
```

## 📖 更多文档

- [SEARCH_METHODS_COMPARISON.md](SEARCH_METHODS_COMPARISON.md) - 详细搜索方法指南
- [ACTUAL_RESULTS.md](ACTUAL_RESULTS.md) - 真实查询结果和分析
- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - 完整项目文档

## 🤝 贡献

欢迎提交问题和功能请求！

## 📄 许可证

本项目仅供教育和研究目的使用。

---

**最后更新：** 2026-03-08
