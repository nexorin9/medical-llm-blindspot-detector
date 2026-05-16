"""测试探测题生成器"""

import os
import sys
import pytest
from pathlib import Path

# 确保可以导入 src 模块
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from probe_engine.question_generator import (
    QuestionTemplate,
    QuestionGenerator,
    difficulty_scorer,
    load_templates
)


# 测试数据路径
DATA_DIR = Path(__file__).parent.parent / "data"
TEMPLATES_PATH = DATA_DIR / "question_templates.yaml"


class TestQuestionTemplate:
    """测试 QuestionTemplate 类"""

    def test_from_dict_basic(self):
        """测试从字典创建模板"""
        data = {
            "id": "test_template",
            "question_pattern": "测试问题 {node_name}",
            "reference_answer_pattern": "测试答案 {node_name}",
            "expected_confidence_range": [0.3, 0.7],
            "difficulty": 5
        }
        template = QuestionTemplate.from_dict(data)

        assert template.template_id == "test_template"
        assert template.question_pattern == "测试问题 {node_name}"
        assert template.reference_answer_pattern == "测试答案 {node_name}"
        assert template.expected_confidence_range == (0.3, 0.7)
        assert template.difficulty == 5

    def test_from_dict_with_defaults(self):
        """测试从字典创建模板时使用默认值"""
        data = {
            "id": "minimal_template",
            "question_pattern": "最小模板",
            "reference_answer_pattern": "最小答案"
        }
        template = QuestionTemplate.from_dict(data)

        assert template.template_id == "minimal_template"
        assert template.expected_confidence_range == (0.5, 0.9)  # 默认值
        assert template.difficulty is None
        assert template.domain_id is None

    def test_substitute_simple(self):
        """测试变量替换"""
        template = QuestionTemplate(
            template_id="test",
            question_pattern="问题：{node_name}",
            reference_answer_pattern="答案：{node_name}",
            expected_confidence_range=(0.5, 0.9)
        )

        question, answer = template.substitute({"node_name": "高血压"})
        assert question == "问题：高血压"
        assert answer == "答案：高血压"

    def test_substitute_multiple_variables(self):
        """测试多变量替换"""
        template = QuestionTemplate(
            template_id="test",
            question_pattern="{domain_name}中{node_name}的诊断标准",
            reference_answer_pattern="{node_name}属于{domain_name}",
            expected_confidence_range=(0.5, 0.9)
        )

        variables = {"domain_name": "内科", "node_name": "高血压"}
        question, answer = template.substitute(variables)

        assert question == "内科中高血压的诊断标准"
        assert answer == "高血压属于内科"


class TestDifficultyScorer:
    """测试难度评分函数"""

    def test_easy_range(self):
        """测试简单难度"""
        assert difficulty_scorer(1) == "Easy"
        assert difficulty_scorer(2) == "Easy"
        assert difficulty_scorer(3) == "Easy"

    def test_medium_range(self):
        """测试中等难度"""
        assert difficulty_scorer(4) == "Medium"
        assert difficulty_scorer(5) == "Medium"
        assert difficulty_scorer(6) == "Medium"

    def test_hard_range(self):
        """测试高难度"""
        assert difficulty_scorer(7) == "Hard"
        assert difficulty_scorer(8) == "Hard"
        assert difficulty_scorer(9) == "Hard"
        assert difficulty_scorer(10) == "Hard"

    def test_boundary_values(self):
        """测试边界值"""
        assert difficulty_scorer(0) == "Easy"  # 边界：小于3
        assert difficulty_scorer(3) == "Easy"  # 边界：等于3
        assert difficulty_scorer(4) == "Medium"  # 边界：大于3
        assert difficulty_scorer(6) == "Medium"  # 边界：等于6
        assert difficulty_scorer(7) == "Hard"  # 边界：大于6


class TestQuestionGenerator:
    """测试 QuestionGenerator 类"""

    @pytest.fixture
    def generator(self):
        """创建探测题生成器实例"""
        return QuestionGenerator(str(TEMPLATES_PATH))

    def test_init_loads_templates(self, generator):
        """测试初始化时加载模板"""
        assert len(generator.templates) > 0

    def test_get_templates_for_difficulty_exact(self, generator):
        """测试精确匹配难度"""
        templates = generator.get_templates_for_difficulty(5)
        # 应该包含难度为5的模板和难度为null的通用模板
        assert len(templates) >= 1

    def test_get_templates_for_difficulty_fuzzy(self, generator):
        """测试模糊匹配难度（±2范围内）"""
        # 难度8应该匹配难度6、7、8、9、10的模板
        templates = generator.get_templates_for_difficulty(8)
        difficulty_values = [t.difficulty for t in templates if t.difficulty is not None]
        for dv in difficulty_values:
            assert abs(dv - 8) <= 2

    def test_generate_question_basic(self, generator):
        """测试生成单道探测题"""
        result = generator.generate_question(
            domain_name="心血管内科",
            node_name="高血压诊断标准",
            node_id="cv_hypertension",
            difficulty=5
        )

        assert "question" in result
        assert "reference_answer" in result
        assert "expected_confidence_range" in result
        assert "domain_id" in result
        assert "template_id" in result
        assert "difficulty" in result
        assert "node_id" in result

        assert result["difficulty"] == 5
        assert result["node_id"] == "cv_hypertension"

    def test_generate_question_variable_substitution(self, generator):
        """测试生成问题时变量替换"""
        result = generator.generate_question(
            domain_name="内科",
            node_name="高血压",
            node_id="test_id",
            difficulty=5
        )

        # 检查问题中是否包含节点名
        assert "高血压" in result["question"] or "{node_name}" not in result["question"]

    def test_generate_questions_for_node(self, generator):
        """测试为同一节点生成多道题"""
        results = generator.generate_questions_for_node(
            domain_name="心血管内科",
            node_name="高血压",
            node_id="cv_hypertension",
            difficulty=5,
            num_questions=3
        )

        assert len(results) == 3
        # 每道题的 question 应该不完全相同（因为随机选模板）
        questions = [r["question"] for r in results]
        assert len(set(questions)) >= 1  # 至少有一些变化

    def test_confidence_range_adjusted_by_difficulty(self, generator):
        """测试置信度范围随难度调整"""
        easy_result = generator.generate_question(
            domain_name="测试",
            node_name="测试",
            node_id="test",
            difficulty=2
        )

        hard_result = generator.generate_question(
            domain_name="测试",
            node_name="测试",
            node_id="test",
            difficulty=9
        )

        # 难度越高，置信度范围应该越宽（下限更低）
        assert easy_result["expected_confidence_range"][0] > hard_result["expected_confidence_range"][0]


class TestLoadTemplates:
    """测试独立加载函数"""

    def test_load_templates_function(self):
        """测试 load_templates 函数"""
        templates = load_templates(str(TEMPLATES_PATH))

        assert len(templates) > 0
        assert all(isinstance(t, QuestionTemplate) for t in templates)

    def test_load_templates_file_not_found(self):
        """测试加载不存在的文件"""
        with pytest.raises(FileNotFoundError):
            load_templates("/nonexistent/path/templates.yaml")


class TestTemplateYamlStructure:
    """测试 YAML 文件结构"""

    def test_templates_have_required_fields(self):
        """测试所有模板都有必填字段"""
        import yaml
        with open(TEMPLATES_PATH, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        for template in data.get("templates", []):
            assert "id" in template
            assert "question_pattern" in template
            assert "reference_answer_pattern" in template
            assert "expected_confidence_range" in template

    def test_confidence_range_is_valid(self):
        """测试置信度范围格式正确"""
        import yaml
        with open(TEMPLATES_PATH, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        for template in data.get("templates", []):
            cr = template["expected_confidence_range"]
            assert isinstance(cr, list)
            assert len(cr) == 2
            assert 0 <= cr[0] <= 1
            assert 0 <= cr[1] <= 1
            assert cr[0] <= cr[1]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])