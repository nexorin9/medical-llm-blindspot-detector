"""知识域模型单元测试"""
import sys
from pathlib import Path

# 将 src 目录添加到 Python 路径
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

import pytest
import tempfile
import os
from pathlib import Path

from knowledge_domain.models import (
    KnowledgeNode, MedicalDomain, DomainTree
)


class TestKnowledgeNode:
    def test_create_node(self):
        node = KnowledgeNode(
            id="test_node",
            name="测试节点",
            difficulty=7,
            guidelines=["https://example.com/guide"],
            metadata={"category": "test"}
        )
        assert node.id == "test_node"
        assert node.name == "测试节点"
        assert node.difficulty == 7

    def test_to_dict(self):
        node = KnowledgeNode(
            id="test_node",
            name="测试节点",
            difficulty=5,
            guidelines=["https://example.com"],
            metadata={"key": "value"}
        )
        data = node.to_dict()
        assert data["id"] == "test_node"
        assert data["name"] == "测试节点"
        assert data["difficulty"] == 5

    def test_from_dict(self):
        data = {
            "id": "test_node",
            "name": "测试节点",
            "difficulty": 6,
            "guidelines": [],
            "metadata": {}
        }
        node = KnowledgeNode.from_dict(data)
        assert node.id == "test_node"
        assert node.difficulty == 6


class TestMedicalDomain:
    def test_create_domain(self):
        domain = MedicalDomain(
            id="test_domain",
            name="测试域",
            description="测试用医学域"
        )
        assert domain.id == "test_domain"
        assert len(domain.children) == 0
        assert len(domain.nodes) == 0

    def test_add_nodes(self):
        domain = MedicalDomain(id="d1", name="域1")
        node1 = KnowledgeNode(id="n1", name="节点1", difficulty=5)
        node2 = KnowledgeNode(id="n2", name="节点2", difficulty=7)
        domain.nodes.extend([node1, node2])
        assert len(domain.nodes) == 2

    def test_to_dict(self):
        domain = MedicalDomain(id="d1", name="域1", description="描述")
        node = KnowledgeNode(id="n1", name="节点1", difficulty=5)
        domain.nodes.append(node)
        data = domain.to_dict()
        assert data["id"] == "d1"
        assert len(data["nodes"]) == 1

    def test_get_all_nodes(self):
        parent = MedicalDomain(id="parent", name="父域")
        child = MedicalDomain(id="child", name="子域")
        node1 = KnowledgeNode(id="n1", name="节点1")
        node2 = KnowledgeNode(id="n2", name="节点2")
        child.nodes.append(node1)
        parent.children.append(child)
        parent.nodes.append(node2)

        all_nodes = parent.get_all_nodes()
        assert len(all_nodes) == 2


class TestDomainTree:
    def test_create_tree(self):
        tree = DomainTree(name="医学知识树", description="测试树")
        assert tree.name == "医学知识树"
        assert len(tree.domains) == 0

    def test_add_domain(self):
        tree = DomainTree(name="树")
        domain = MedicalDomain(id="d1", name="域1")
        tree.add_domain(domain)
        assert len(tree.domains) == 1

    def test_find_domain(self):
        tree = DomainTree(name="树")
        domain = MedicalDomain(id="d1", name="域1")
        tree.add_domain(domain)

        found = tree.find_domain("d1")
        assert found is not None
        assert found.id == "d1"

        not_found = tree.find_domain("nonexistent")
        assert not_found is None

    def test_yaml_roundtrip(self):
        tree = DomainTree(name="测试树", description="用于测试YAML读写")
        domain = MedicalDomain(id="d1", name="域1")
        node = KnowledgeNode(id="n1", name="节点1", difficulty=5)
        domain.nodes.append(node)
        tree.add_domain(domain)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8') as f:
            yaml_path = f.name

        try:
            tree.to_yaml(yaml_path)

            loaded_tree = DomainTree.from_yaml(yaml_path)
            assert loaded_tree.name == "测试树"
            assert len(loaded_tree.domains) == 1
            assert loaded_tree.domains[0].id == "d1"
            assert len(loaded_tree.domains[0].nodes) == 1
        finally:
            os.unlink(yaml_path)

    def test_json_roundtrip(self):
        tree = DomainTree(name="JSON测试树")
        domain = MedicalDomain(id="d1", name="域1")
        node = KnowledgeNode(id="n1", name="节点1")
        domain.nodes.append(node)
        tree.add_domain(domain)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json_path = f.name

        try:
            tree.to_json(json_path)

            loaded_tree = DomainTree.from_json(json_path)
            assert loaded_tree.name == "JSON测试树"
            assert len(loaded_tree.domains) == 1
        finally:
            os.unlink(json_path)

    def test_get_all_nodes(self):
        tree = DomainTree(name="树")
        d1 = MedicalDomain(id="d1", name="域1")
        d2 = MedicalDomain(id="d2", name="域2")
        n1 = KnowledgeNode(id="n1", name="节点1")
        n2 = KnowledgeNode(id="n2", name="节点2")
        n3 = KnowledgeNode(id="n3", name="节点3")

        child = MedicalDomain(id="d1c", name="子域")
        child.nodes.append(n2)
        d1.children.append(child)
        d1.nodes.append(n1)
        d2.nodes.append(n3)

        tree.add_domain(d1)
        tree.add_domain(d2)

        all_nodes = tree.get_all_nodes()
        assert len(all_nodes) == 3