"""知识域配置文件格式定义"""

# YAML配置格式示例:
"""
name: 医疗LLM知识域体系
description: 覆盖主要临床科室的知识域树

domains:
  - id: internal_medicine
    name: 内科
    description: 内部临床科室
    children:
      - id: cardiovascular
        name: 心血管内科
        description: 心脏和血管疾病
        nodes:
          - id: cv_hypertension
            name: 高血压诊断标准
            difficulty: 6
            guidelines:
              - https://guidelines.example.com/hypertension
            metadata:
              category: chronic_disease
              icd_code: I10
    nodes: []  # 顶层节点（科室级通常无节点）
"""

YAML_SCHEMA = {
    "name": "string (required) - 知识域树名称",
    "description": "string (optional) - 描述",
    "domains": [
        {
            "id": "string (required) - 域ID，唯一标识",
            "name": "string (required) - 域名称",
            "description": "string (optional) - 描述",
            "children": "array (optional) - 子域，递归结构",
            "nodes": [
                {
                    "id": "string (required) - 节点ID",
                    "name": "string (required) - 节点名称",
                    "difficulty": "int 1-10 (optional, default 5) - 难度",
                    "guidelines": "array (optional) - 关联指南URL",
                    "metadata": "object (optional) - 自定义元数据"
                }
            ]
        }
    ]
}

METADATA_FIELDS = [
    "icd_code",      # ICD编码
    "category",      # 疾病类别
    "specialty",     # 专科
    "age_group",     # 适用年龄组
    "urgency",       # 紧迫性
    "commonness"     # 常见程度
]