# Medical LLM Blindspot Detector

医疗LLM知识盲区检测与可视化系统 — 将医疗知识覆盖边界测试集建模为可枚举的知识域，用语义熵+自我评估+探测式黑盒测试系统性检测医疗LLM在各个知识域的能力边界，输出「盲区地图」可视化，帮助临床决策者知晓AI的适用边界。

## 核心功能

- **知识域体系建模**：将医疗知识建模为层级结构（科室→疾病→药物/操作）
- **语义熵测量**：通过多次采样测量答案语义一致性，检测不确定性
- **自我评估置信度**：让LLM对自身回答进行元认知标注
- **探测式黑盒测试**：系统性探测LLM在各知识域的能力边界
- **盲区分析引擎**：计算各知识域盲区评分，分类错误类型
- **可视化仪表盘**：雷达图、热力图等可视化展示盲区分布

## 技术栈

- **Python**：核心引擎（知识域建模、探测引擎、分析引擎）
- **TypeScript/Node.js**：CLI工具和Web可视化
- **FastAPI**：REST API服务
- **D3.js**：数据可视化

## 项目结构

```
medical-llm-blindspot-detector/
├── src/
│   ├── knowledge_domain/    # 知识域数据模型
│   ├── probe_engine/        # LLM探测引擎
│   ├── analysis/           # 盲区分析引擎
│   ├── storage/            # 结果存储层
│   ├── api/                # FastAPI服务器
│   ├── cli/                # TypeScript CLI
│   └── web/                # Web仪表盘
├── data/                   # 数据目录
├── tests/                  # 测试文件
└── package.json
```

## 快速开始

### 安装

```bash
# Python依赖
pip install -r requirements.txt

# Node.js依赖
npm install
```

### 使用CLI

```bash
# 列出知识域
npx blindspot domain list

# 运行探测
npx blindspot probe run --domain <domain_id>

# 分析盲区
npx blindspot analyze run --probe-id <probe_id>

# 生成报告
npx blindspot report generate --probe-id <probe_id>
```

### 启动Web仪表盘

```bash
npx blindspot web start
```

## 支持的LLM提供商

- OpenAI GPT
- Anthropic Claude
- 本地模拟（Mock模式）

## 许可证

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |