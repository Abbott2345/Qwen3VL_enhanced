## 项目架构
Qwen3VL-Enhanced/
├── data/
│   ├── raw/                  # 存放原始数据集 (e.g., YouCook2, Charades-STA)
│   │   ├── youcook2/
│   │   └── ...
│   └── processed/            # 存放预处理后的数据 (e.g., 格式化后的标注文件)
│       └── vtg_instruction_data.json
│
├── configs/
│   ├── base_config.yaml      # 基础配置文件，包含共享参数 (路径, 模型名等)
│   └── experiments/
│       └── tslanet_finetune_v1.yaml # 针对特定实验的配置文件
│
├── src/
│   ├── __init__.py
│   ├── models/               # 存放所有模型定义
│   │   ├── __init__.py
│   │   ├── custom_qwen3vl.py # 核心文件：继承并修改Qwen3-VL模型
│   │   └── tslanet.py        # 创新点3：实现TSLANet模型
│   │
│   ├── data_utils/           # 存放数据处理相关代码
│   │   ├── __init__.py
│   │   ├── custom_processor.py # 创新点2：实现包含绝对时间令牌的处理器
│   │   └── video_dataset.py    # PyTorch的Dataset/DataLoader实现
│   │
│   └── utils/                # 存放通用工具函数
│       ├── __init__.py
│       └── helpers.py        # 例如日志记录、模型保存等辅助函数
│
├── scripts/
│   ├── download_data.sh      # (可选) 下载原始数据的脚本
│   └── preprocess_data.py    # 将原始数据处理成指令微调格式的脚本
│
├── train.py                  # 主训练脚本
├── evaluate.py               # 评估模型性能的脚本
├── inference.py              # 对单个视频进行推理演示的脚本
│
├── requirements.txt          # 项目依赖
├── README.md                 # 项目说明文档
└── .gitignore                # Git忽略文件