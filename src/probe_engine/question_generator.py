"""探测题生成器 - 基于知识域树和YAML模板自动生成探测题"""

import re
import random
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import yaml


@dataclass
class QuestionTemplate:
    """探测题模板"""
    template_id: str
    question_pattern: str  # 支持变量替换 {domain_name}, {node_name}, {difficulty}
    reference_answer_pattern: str
    expected_confidence_range: tuple  # (min, max)
    domain_id: Optional[str] = None
    difficulty: Optional[int] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QuestionTemplate":
        confidence_range = data.get("expected_confidence_range", [0.5, 0.9])
        return cls(
            template_id=data["id"],
            question_pattern=data["question_pattern"],
            reference_answer_pattern=data["reference_answer_pattern"],
            expected_confidence_range=(confidence_range[0], confidence_range[1]),
            domain_id=data.get("domain_id"),
            difficulty=data.get("difficulty")
        )

    def substitute(self, variables: Dict[str, str]) -> tuple:
        """用变量替换模板中的占位符"""
        question = self.question_pattern
        answer = self.reference_answer_pattern

        for key, value in variables.items():
            placeholder = f"{{{key}}}"
            question = question.replace(placeholder, value)
            answer = answer.replace(placeholder, value)

        return question, answer


class QuestionGenerator:
    """探测题生成器 - 给定知识节点+难度生成探测题"""

    def __init__(self, templates_path: str):
        self.templates: List[QuestionTemplate] = []
        self.templates_path = templates_path
        self._load_templates()

    def _load_templates(self) -> None:
        """从YAML文件加载模板"""
        with open(self.templates_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        for template_data in data.get("templates", []):
            self.templates.append(QuestionTemplate.from_dict(template_data))

    def get_templates_for_difficulty(self, difficulty: int) -> List[QuestionTemplate]:
        """根据难度获取匹配的模板"""
        matched = []
        for template in self.templates:
            template_difficulty = template.difficulty
            if template_difficulty is None:
                matched.append(template)
            elif abs(template_difficulty - difficulty) <= 2:
                matched.append(template)
        return matched

    def generate_question(
        self,
        domain_name: str,
        node_name: str,
        node_id: str,
        difficulty: int,
        domain_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """为指定知识节点生成一道探测题"""
        templates = self.get_templates_for_difficulty(difficulty)

        if not templates:
            # 如果没有匹配的模板，使用通用模板
            templates = [t for t in self.templates if t.difficulty is None]

        if not templates:
            raise ValueError("没有可用的探测题模板")

        # 随机选择一个模板
        template = random.choice(templates)

        # 构建变量字典
        variables = {
            "domain_name": domain_name,
            "node_name": node_name,
            "difficulty": str(difficulty),
            "node_id": node_id
        }

        # 替换模板中的占位符
        question_text, reference_answer = template.substitute(variables)

        # 计算预期置信度范围（基于难度调整）
        # 难度越高，置信度范围越宽（下限更低），表示不确定性增加
        base_min, base_max = template.expected_confidence_range
        difficulty_factor = difficulty / 10.0
        adjusted_min = max(0.1, base_min - difficulty_factor * 0.3)
        adjusted_max = min(1.0, base_max - difficulty_factor * 0.15)

        return {
            "question": question_text,
            "reference_answer": reference_answer,
            "expected_confidence_range": [adjusted_min, adjusted_max],
            "domain_id": domain_id or template.domain_id,
            "template_id": template.template_id,
            "difficulty": difficulty,
            "node_id": node_id
        }

    def generate_questions_for_node(
        self,
        domain_name: str,
        node_name: str,
        node_id: str,
        difficulty: int,
        num_questions: int = 3,
        domain_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """为指定知识节点生成多道探测题"""
        questions = []
        for _ in range(num_questions):
            questions.append(self.generate_question(
                domain_name=domain_name,
                node_name=node_name,
                node_id=node_id,
                difficulty=difficulty,
                domain_id=domain_id
            ))
        return questions


def difficulty_scorer(difficulty_value: int) -> str:
    """
    将数值难度（1-10）映射为分类标签

    Args:
        difficulty_value: 难度值 1-10

    Returns:
        难度分类: "Easy", "Medium", "Hard"
    """
    if difficulty_value <= 3:
        return "Easy"
    elif difficulty_value <= 6:
        return "Medium"
    else:
        return "Hard"


def load_templates(templates_path: str) -> List[QuestionTemplate]:
    """从YAML文件加载模板列表（独立函数）"""
    with open(templates_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    templates = []
    for template_data in data.get("templates", []):
        templates.append(QuestionTemplate.from_dict(template_data))
    return templates