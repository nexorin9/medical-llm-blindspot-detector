"""ProbeResultStore - 探测结果存储和查询模块

提供探测结果的持久化和查询功能。
"""

from typing import List, Optional, Dict, Any
from pathlib import Path
import json
import yaml
from datetime import datetime
from dataclasses import dataclass, field


@dataclass
class ProbeResult:
    """探测结果数据模型"""
    probe_id: str
    domain_id: str
    question_id: str
    question: str
    responses: List[str] = field(default_factory=list)
    semantic_entropy: Optional[float] = None
    self_verification_score: Optional[float] = None
    error: Optional[str] = None
    execution_time: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "domain_id": self.domain_id,
            "question_id": self.question_id,
            "question": self.question,
            "responses": self.responses,
            "semantic_entropy": self.semantic_entropy,
            "self_verification_score": self.self_verification_score,
            "error": self.error,
            "execution_time": self.execution_time,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProbeResult":
        return cls(
            probe_id=data["probe_id"],
            domain_id=data["domain_id"],
            question_id=data["question_id"],
            question=data["question"],
            responses=data.get("responses", []),
            semantic_entropy=data.get("semantic_entropy"),
            self_verification_score=data.get("self_verification_score"),
            error=data.get("error"),
            execution_time=data.get("execution_time", 0.0),
            timestamp=data.get("timestamp", datetime.now().isoformat()),
            metadata=data.get("metadata", {}),
        )


class ProbeResultStore:
    """探测结果存储类

    提供探测结果的保存、查询和管理功能。
    存储路径: data/probes/
    """

    def __init__(self, storage_dir: Optional[str] = None):
        """初始化结果存储

        Args:
            storage_dir: 存储目录路径，默认 data/probes/
        """
        self._storage_dir = Path(storage_dir or "data/probes")
        self._storage_dir.mkdir(parents=True, exist_ok=True)

    def _get_probe_path(self, probe_id: str) -> Path:
        """获取探测结果的存储路径"""
        return self._storage_dir / f"{probe_id}.json"

    def save_probe_result(self, result: ProbeResult) -> str:
        """保存单个探测结果

        Args:
            result: ProbeResult 对象

        Returns:
            保存的文件路径
        """
        file_path = self._get_probe_path(result.probe_id)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
        return str(file_path)

    def save_probe_results(self, results: List[ProbeResult]) -> List[str]:
        """批量保存探测结果

        Args:
            results: ProbeResult 对象列表

        Returns:
            保存的文件路径列表
        """
        # 按 probe_id 分组
        probe_groups: Dict[str, List[ProbeResult]] = {}
        for result in results:
            if result.probe_id not in probe_groups:
                probe_groups[result.probe_id] = []
            probe_groups[result.probe_id].append(result)

        # 保存每个探测ID的结果
        saved_paths = []
        for probe_id, group in probe_groups.items():
            # 保存为合并的结果文件
            merged_data = {
                "probe_id": probe_id,
                "results": [r.to_dict() for r in group],
                "count": len(group),
                "timestamp": datetime.now().isoformat(),
            }
            file_path = self._storage_dir / f"{probe_id}.json"
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(merged_data, f, ensure_ascii=False, indent=2)
            saved_paths.append(str(file_path))

        return saved_paths

    def get_probe_result(self, probe_id: str) -> Optional[Dict[str, Any]]:
        """获取探测结果

        Args:
            probe_id: 探测ID

        Returns:
            探测结果字典，无则返回 None
        """
        file_path = self._get_probe_path(probe_id)
        if not file_path.exists():
            return None

        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_probes(self, domain_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """列出所有探测记录

        Args:
            domain_id: 可选，按知识域过滤

        Returns:
            探测记录列表（摘要信息）
        """
        probes = []
        for file_path in sorted(self._storage_dir.glob("*.json")):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # 如果指定了 domain_id，进行过滤
                if domain_id:
                    results = data.get("results", [])
                    if not any(r.get("domain_id", "").startswith(domain_id) for r in results):
                        continue
                probes.append({
                    "probe_id": data.get("probe_id"),
                    "count": data.get("count", 0),
                    "timestamp": data.get("timestamp", ""),
                })
            except Exception:
                continue
        return probes

    def get_probe_results_by_domain(self, domain_id: str) -> List[Dict[str, Any]]:
        """获取指定知识域的所有探测结果

        Args:
            domain_id: 知识域ID

        Returns:
            该知识域下的所有探测结果
        """
        results = []
        for file_path in self._storage_dir.glob("*.json"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for result in data.get("results", []):
                    if result.get("domain_id", "").startswith(domain_id):
                        result["probe_id"] = data.get("probe_id")
                        results.append(result)
            except Exception:
                continue
        return results

    def delete_probe_result(self, probe_id: str) -> bool:
        """删除探测结果

        Args:
            probe_id: 探测ID

        Returns:
            是否成功删除
        """
        file_path = self._get_probe_path(probe_id)
        if file_path.exists():
            file_path.unlink()
            return True
        return False

    def export_to_yaml(self, probe_id: str, yaml_path: str) -> bool:
        """导出探测结果为 YAML 格式

        Args:
            probe_id: 探测ID
            yaml_path: 目标文件路径

        Returns:
            是否成功导出
        """
        result = self.get_probe_result(probe_id)
        if not result:
            return False

        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(result, f, allow_unicode=True, default_flow_style=False)
        return True

    def get_stats(self) -> Dict[str, Any]:
        """获取存储统计信息

        Returns:
            统计信息字典
        """
        files = list(self._storage_dir.glob("*.json"))
        total_results = 0
        for file_path in files:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                total_results += data.get("count", 0)
            except Exception:
                continue

        return {
            "total_probes": len(files),
            "total_results": total_results,
            "storage_dir": str(self._storage_dir),
        }

    def __repr__(self) -> str:
        stats = self.get_stats()
        return f"ProbeResultStore(probes={stats['total_probes']}, results={stats['total_results']})"