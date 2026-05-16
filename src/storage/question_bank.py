"""QuestionBank - 探测题库管理模块

提供题库的 CRUD 操作，支持 YAML 导入/导出。
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from pathlib import Path
import yaml
import json
from datetime import datetime


@dataclass
class ProbeQuestion:
    """探测题数据模型"""
    question_id: str
    domain_id: str
    question: str
    reference_answer: str = ""
    difficulty: str = "medium"  # easy, medium, hard
    expected_confidence_range: tuple = (0.0, 1.0)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "domain_id": self.domain_id,
            "question": self.question,
            "reference_answer": self.reference_answer,
            "difficulty": self.difficulty,
            "expected_confidence_range": list(self.expected_confidence_range),
            "metadata": self.metadata,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProbeQuestion":
        return cls(
            question_id=data["question_id"],
            domain_id=data["domain_id"],
            question=data["question"],
            reference_answer=data.get("reference_answer", ""),
            difficulty=data.get("difficulty", "medium"),
            expected_confidence_range=tuple(data.get("expected_confidence_range", [0.0, 1.0])),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", datetime.now().isoformat()),
        )


class QuestionBank:
    """探测题库管理类

    支持题目的 CRUD 操作，以及 YAML/JSON 格式的导入导出。
    存储路径: data/question_banks/
    """

    def __init__(self, bank_id: str, name: str = "", description: str = ""):
        """初始化题库

        Args:
            bank_id: 题库唯一标识
            name: 题库名称
            description: 题库描述
        """
        self.bank_id = bank_id
        self.name = name or bank_id
        self.description = description
        self.questions: List[ProbeQuestion] = []
        self._storage_dir = Path("data/question_banks")
        self._storage_dir.mkdir(parents=True, exist_ok=True)

    def add_question(self, question: ProbeQuestion) -> None:
        """添加题目到题库"""
        # 检查是否已存在
        existing = self.find_question(question.question_id)
        if existing:
            # 更新已存在的题目
            self.questions[self.questions.index(existing)] = question
        else:
            self.questions.append(question)

    def remove_question(self, question_id: str) -> bool:
        """从题库移除题目"""
        question = self.find_question(question_id)
        if question:
            self.questions.remove(question)
            return True
        return False

    def find_question(self, question_id: str) -> Optional[ProbeQuestion]:
        """根据ID查找题目"""
        for q in self.questions:
            if q.question_id == question_id:
                return q
        return None

    def list_questions(self, domain_id: Optional[str] = None, difficulty: Optional[str] = None) -> List[ProbeQuestion]:
        """列出题目，支持过滤

        Args:
            domain_id: 按知识域ID过滤（支持前缀匹配）
            difficulty: 按难度过滤（easy/medium/hard）

        Returns:
            符合条件的题目列表
        """
        result = self.questions
        if domain_id:
            result = [q for q in result if q.domain_id == domain_id or q.domain_id.startswith(domain_id + ".")]
        if difficulty:
            result = [q for q in result if q.difficulty == difficulty]
        return result

    def get_questions_by_domain(self, domain_id: str) -> List[ProbeQuestion]:
        """获取指定知识域下的所有题目"""
        return [q for q in self.questions if q.domain_id == domain_id or q.domain_id.startswith(domain_id + ".")]

    def save_to_file(self, file_path: Optional[str] = None) -> str:
        """保存题库到文件

        Args:
            file_path: 文件路径，默认保存到 data/question_banks/{bank_id}.yaml

        Returns:
            保存的文件路径
        """
        if file_path is None:
            file_path = str(self._storage_dir / f"{self.bank_id}.yaml")

        data = {
            "bank_id": self.bank_id,
            "name": self.name,
            "description": self.description,
            "questions": [q.to_dict() for q in self.questions],
        }

        with open(file_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, default_flow_style=False)

        return file_path

    def load_from_file(self, file_path: str) -> None:
        """从文件加载题库

        Args:
            file_path: 题库文件路径（YAML格式）
        """
        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        self.bank_id = data.get("bank_id", self.bank_id)
        self.name = data.get("name", self.name)
        self.description = data.get("description", self.description)
        self.questions = [
            ProbeQuestion.from_dict(q) for q in data.get("questions", [])
        ]

    def load_from_yaml(self, yaml_path: str) -> None:
        """从 YAML 文件导入题目（批量添加，不覆盖题库本身）

        Args:
            yaml_path: YAML 文件路径，格式: { questions: [...] }
        """
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        for q_data in data.get("questions", []):
            question = ProbeQuestion.from_dict(q_data)
            self.add_question(question)

    def export_to_yaml(self, yaml_path: str) -> None:
        """导出题库到 YAML 文件

        Args:
            yaml_path: 目标 YAML 文件路径
        """
        data = {
            "bank_id": self.bank_id,
            "name": self.name,
            "description": self.description,
            "questions": [q.to_dict() for q in self.questions],
        }

        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, default_flow_style=False)

    @classmethod
    def from_file(cls, file_path: str) -> "QuestionBank":
        """从文件加载题库（工厂方法）

        Args:
            file_path: 题库文件路径

        Returns:
            加载的 QuestionBank 实例
        """
        bank = cls(bank_id=Path(file_path).stem)
        bank.load_from_file(file_path)
        return bank

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "bank_id": self.bank_id,
            "name": self.name,
            "description": self.description,
            "question_count": len(self.questions),
            "questions": [q.to_dict() for q in self.questions],
        }

    def __len__(self) -> int:
        return len(self.questions)

    def __repr__(self) -> str:
        return f"QuestionBank(bank_id={self.bank_id}, questions={len(self.questions)})"