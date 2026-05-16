"""存储层单元测试"""
import sys
from pathlib import Path

# 将 src 目录添加到 Python 路径
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

import pytest
import tempfile
import os
from datetime import datetime

from storage.question_bank import QuestionBank, ProbeQuestion
from storage.result_store import ProbeResultStore, ProbeResult


class TestProbeQuestion:
    """ProbeQuestion 单元测试"""

    def test_create_question(self):
        q = ProbeQuestion(
            question_id="q1",
            domain_id="cardiovascular",
            question="高血压诊断标准是什么？",
            reference_answer="收缩压>=140或舒张压>=90",
            difficulty="medium",
        )
        assert q.question_id == "q1"
        assert q.domain_id == "cardiovascular"
        assert q.difficulty == "medium"

    def test_to_dict(self):
        q = ProbeQuestion(
            question_id="q1",
            domain_id="cardiovascular",
            question="高血压诊断标准是什么？",
            reference_answer="收缩压>=140或舒张压>=90",
            difficulty="medium",
        )
        d = q.to_dict()
        assert d["question_id"] == "q1"
        assert d["domain_id"] == "cardiovascular"
        assert d["difficulty"] == "medium"

    def test_from_dict(self):
        d = {
            "question_id": "q1",
            "domain_id": "cardiovascular",
            "question": "高血压诊断标准是什么？",
            "reference_answer": "收缩压>=140或舒张压>=90",
            "difficulty": "medium",
        }
        q = ProbeQuestion.from_dict(d)
        assert q.question_id == "q1"
        assert q.domain_id == "cardiovascular"


class TestQuestionBank:
    """QuestionBank 单元测试"""

    def test_create_bank(self):
        bank = QuestionBank(bank_id="test_bank", name="测试题库")
        assert bank.bank_id == "test_bank"
        assert bank.name == "测试题库"
        assert len(bank.questions) == 0

    def test_add_question(self):
        bank = QuestionBank(bank_id="test_bank")
        q = ProbeQuestion(
            question_id="q1",
            domain_id="cardiovascular",
            question="高血压诊断标准是什么？",
        )
        bank.add_question(q)
        assert len(bank) == 1

    def test_find_question(self):
        bank = QuestionBank(bank_id="test_bank")
        q = ProbeQuestion(
            question_id="q1",
            domain_id="cardiovascular",
            question="高血压诊断标准是什么？",
        )
        bank.add_question(q)
        found = bank.find_question("q1")
        assert found is not None
        assert found.question_id == "q1"

    def test_find_nonexistent_question(self):
        bank = QuestionBank(bank_id="test_bank")
        found = bank.find_question("nonexistent")
        assert found is None

    def test_remove_question(self):
        bank = QuestionBank(bank_id="test_bank")
        q = ProbeQuestion(
            question_id="q1",
            domain_id="cardiovascular",
            question="高血压诊断标准是什么？",
        )
        bank.add_question(q)
        assert len(bank) == 1
        result = bank.remove_question("q1")
        assert result is True
        assert len(bank) == 0

    def test_remove_nonexistent_question(self):
        bank = QuestionBank(bank_id="test_bank")
        result = bank.remove_question("nonexistent")
        assert result is False

    def test_list_questions_filter_domain(self):
        bank = QuestionBank(bank_id="test_bank")
        bank.add_question(ProbeQuestion(
            question_id="q1",
            domain_id="cardiovascular",
            question="高血压？",
        ))
        bank.add_question(ProbeQuestion(
            question_id="q2",
            domain_id="internal_medicine",
            question="糖尿病？",
        ))
        results = bank.list_questions(domain_id="cardiovascular")
        assert len(results) == 1
        assert results[0].question_id == "q1"

    def test_list_questions_filter_difficulty(self):
        bank = QuestionBank(bank_id="test_bank")
        bank.add_question(ProbeQuestion(
            question_id="q1",
            domain_id="cardiovascular",
            question="高血压？",
            difficulty="easy",
        ))
        bank.add_question(ProbeQuestion(
            question_id="q2",
            domain_id="internal_medicine",
            question="糖尿病？",
            difficulty="hard",
        ))
        results = bank.list_questions(difficulty="easy")
        assert len(results) == 1
        assert results[0].question_id == "q1"

    def test_save_and_load(self):
        bank = QuestionBank(bank_id="test_bank", name="测试题库")
        bank.add_question(ProbeQuestion(
            question_id="q1",
            domain_id="cardiovascular",
            question="高血压诊断标准是什么？",
        ))
        bank.add_question(ProbeQuestion(
            question_id="q2",
            domain_id="internal_medicine",
            question="糖尿病诊断标准是什么？",
        ))

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8') as f:
            temp_path = f.name

        try:
            bank.save_to_file(temp_path)

            # 加载验证
            loaded = QuestionBank.from_file(temp_path)
            assert loaded.bank_id == "test_bank"
            assert len(loaded.questions) == 2
            assert loaded.find_question("q1") is not None
            assert loaded.find_question("q2") is not None
        finally:
            os.unlink(temp_path)


class TestProbeResultStore:
    """ProbeResultStore 单元测试"""

    def test_create_store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ProbeResultStore(storage_dir=tmpdir)
            # store uses the given path directly
            assert store._storage_dir.exists()
            assert store._storage_dir.is_dir()

    def test_save_and_get_probe_result(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ProbeResultStore(storage_dir=tmpdir)

            result = ProbeResult(
                probe_id="probe1",
                domain_id="cardiovascular",
                question_id="q1",
                question="高血压诊断标准是什么？",
                responses=["标准1", "标准2"],
                semantic_entropy=0.5,
                self_verification_score=0.8,
            )

            path = store.save_probe_result(result)
            assert Path(path).exists()

            loaded = store.get_probe_result("probe1")
            assert loaded is not None
            assert loaded["probe_id"] == "probe1"
            assert loaded["question_id"] == "q1"

    def test_get_nonexistent_probe(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ProbeResultStore(storage_dir=tmpdir)
            result = store.get_probe_result("nonexistent")
            assert result is None

    def test_save_probe_results_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ProbeResultStore(storage_dir=tmpdir)

            results = [
                ProbeResult(
                    probe_id="probe_batch",
                    domain_id="cardiovascular",
                    question_id=f"q{i}",
                    question=f"问题{i}",
                    responses=[f"回答{i}"],
                )
                for i in range(3)
            ]

            paths = store.save_probe_results(results)
            assert len(paths) == 1  # 同一 probe_id 合并为一个文件

    def test_list_probes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ProbeResultStore(storage_dir=tmpdir)

            # 保存几个探测结果
            for i in range(3):
                result = ProbeResult(
                    probe_id=f"probe{i}",
                    domain_id="cardiovascular",
                    question_id=f"q{i}",
                    question=f"问题{i}",
                )
                store.save_probe_result(result)

            probes = store.list_probes()
            assert len(probes) == 3

    def test_list_probes_filter_domain(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ProbeResultStore(storage_dir=tmpdir)

            # 保存不同知识域的探测结果
            result1 = ProbeResult(
                probe_id="probe1",
                domain_id="cardiovascular",
                question_id="q1",
                question="问题1",
            )
            result2 = ProbeResult(
                probe_id="probe2",
                domain_id="internal_medicine",
                question_id="q2",
                question="问题2",
            )
            store.save_probe_results([result1, result2])

            probes = store.list_probes(domain_id="cardiovascular")
            assert len(probes) == 1
            assert probes[0]["probe_id"] == "probe1"

    def test_delete_probe_result(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ProbeResultStore(storage_dir=tmpdir)

            result = ProbeResult(
                probe_id="probe_to_delete",
                domain_id="cardiovascular",
                question_id="q1",
                question="问题",
            )
            store.save_probe_result(result)

            deleted = store.delete_probe_result("probe_to_delete")
            assert deleted is True
            assert store.get_probe_result("probe_to_delete") is None

    def test_delete_nonexistent_probe(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ProbeResultStore(storage_dir=tmpdir)
            deleted = store.delete_probe_result("nonexistent")
            assert deleted is False

    def test_get_stats(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ProbeResultStore(storage_dir=tmpdir)

            # 添加一些探测结果
            for i in range(2):
                result = ProbeResult(
                    probe_id=f"probe{i}",
                    domain_id="cardiovascular",
                    question_id=f"q{i}",
                    question=f"问题{i}",
                )
                store.save_probe_result(result)

            stats = store.get_stats()
            assert stats["total_probes"] == 2

    def test_to_dict(self):
        """测试 QuestionBank.to_dict()"""
        bank = QuestionBank(bank_id="test_bank", name="测试")
        bank.add_question(ProbeQuestion(
            question_id="q1",
            domain_id="cardiovascular",
            question="问题1",
        ))

        d = bank.to_dict()
        assert d["bank_id"] == "test_bank"
        assert d["question_count"] == 1
        assert len(d["questions"]) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])