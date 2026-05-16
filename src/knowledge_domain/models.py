"""知识域数据模型 - 层级树结构"""

from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
import yaml
import json


@dataclass
class KnowledgeNode:
    """知识节点 - 对应具体探测点（如某疾病的诊断标准）"""
    id: str
    name: str
    difficulty: int = 5  # 1-10, 难度权重
    guidelines: List[str] = field(default_factory=list)  # 关联临床指南URL
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "difficulty": self.difficulty,
            "guidelines": self.guidelines,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeNode":
        return cls(
            id=data["id"],
            name=data["name"],
            difficulty=data.get("difficulty", 5),
            guidelines=data.get("guidelines", []),
            metadata=data.get("metadata", {})
        )


@dataclass
class MedicalDomain:
    """医学知识域 - 对应科室或系统（如心血管内科）"""
    id: str
    name: str
    description: str = ""
    children: List["MedicalDomain"] = field(default_factory=list)
    nodes: List[KnowledgeNode] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "children": [c.to_dict() for c in self.children],
            "nodes": [n.to_dict() for n in self.nodes]
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MedicalDomain":
        domain = cls(
            id=data["id"],
            name=data["name"],
            description=data.get("description", ""),
            children=[],
            nodes=[]
        )
        for child_data in data.get("children", []):
            domain.children.append(cls.from_dict(child_data))
        for node_data in data.get("nodes", []):
            domain.nodes.append(KnowledgeNode.from_dict(node_data))
        return domain

    def get_all_nodes(self) -> List[KnowledgeNode]:
        """递归获取所有叶子节点"""
        result = list(self.nodes)
        for child in self.children:
            result.extend(child.get_all_nodes())
        return result


class DomainTree:
    """知识域树 - 顶层容器"""

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.domains: List[MedicalDomain] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "domains": [d.to_dict() for d in self.domains]
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DomainTree":
        tree = cls(
            name=data["name"],
            description=data.get("description", "")
        )
        for domain_data in data.get("domains", []):
            tree.domains.append(MedicalDomain.from_dict(domain_data))
        return tree

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "DomainTree":
        """从YAML文件加载知识域树"""
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

    def to_yaml(self, yaml_path: str) -> None:
        """保存知识域树到YAML文件"""
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, allow_unicode=True, default_flow_style=False)

    def add_domain(self, domain: MedicalDomain) -> None:
        self.domains.append(domain)

    def find_domain(self, domain_id: str) -> Optional[MedicalDomain]:
        """根据ID查找知识域"""
        for domain in self.domains:
            if domain.id == domain_id:
                return domain
            # 递归搜索子域
            for child in domain.children:
                result = self._find_domain_recursive(child, domain_id)
                if result:
                    return result
        return None

    def _find_domain_recursive(self, domain: MedicalDomain, domain_id: str) -> Optional[MedicalDomain]:
        if domain.id == domain_id:
            return domain
        for child in domain.children:
            result = self._find_domain_recursive(child, domain_id)
            if result:
                return result
        return None

    def get_all_nodes(self) -> List[KnowledgeNode]:
        """获取所有知识节点"""
        result = []
        for domain in self.domains:
            result.extend(domain.get_all_nodes())
        return result

    def to_json(self, json_path: str) -> None:
        """保存为JSON格式"""
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, json_path: str) -> "DomainTree":
        """从JSON文件加载"""
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)