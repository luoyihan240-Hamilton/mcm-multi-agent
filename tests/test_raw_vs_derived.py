"""Tests for P1-6: raw vs derived data origin tracking and warnings."""

from pathlib import Path

import pytest

from mcm.runtime.data_spec import DataFileSpec, DataSpec, DomainRules
from mcm.runtime.models import Budget, PaperState, ProblemSpec, SubProblem, ProblemType
from mcm.runtime.orchestrator import _check_raw_vs_derived


def _make_state(
    sub_statements: list[tuple[str, str]],
    data_files: list[DataFileSpec],
) -> PaperState:
    subs = [
        SubProblem(
            id=sid,
            statement=stmt,
            problem_types=[ProblemType.OTHER],
        )
        for sid, stmt in sub_statements
    ]
    spec = DataSpec(data_files=data_files, domain=DomainRules(domain="test"))
    return PaperState(
        paper_slug="p16-test",
        workspace="/tmp/p16",
        budget=Budget(paper_slug="p16-test", budget_limit_usd=1.0),
        problem=ProblemSpec(
            title="test",
            background="bg",
            sub_problems=subs,
        ),
        data_spec=spec.model_dump(),
    )


class TestOriginFields:
    def test_default_origin_is_unknown(self):
        f = DataFileSpec(path="/x.parquet")
        assert f.origin == "unknown"
        assert f.derived_from == []
        assert f.derive_recipe == ""

    def test_raw_file(self):
        f = DataFileSpec(path="/raw.parquet", origin="raw")
        assert f.origin == "raw"

    def test_derived_file_with_recipe(self):
        f = DataFileSpec(
            path="/seal.parquet",
            origin="derived",
            derived_from=["/minute.parquet"],
            derive_recipe="aggregate first_seal_hhmm per stock_code+date",
        )
        assert f.origin == "derived"
        assert f.derived_from == ["/minute.parquet"]

    def test_raw_derived_helpers(self):
        ds = DataSpec(data_files=[
            DataFileSpec(path="/a.parquet", origin="raw"),
            DataFileSpec(path="/b.parquet", origin="derived"),
            DataFileSpec(path="/c.parquet", origin="unknown"),
        ])
        assert len(ds.raw_files()) == 1
        assert len(ds.derived_files()) == 1

    def test_prompt_markdown_shows_origin(self):
        ds = DataSpec(data_files=[
            DataFileSpec(path="/d.parquet", role="封板时间", origin="derived",
                         derived_from=["/minute.parquet"],
                         derive_recipe="聚合封板时刻"),
        ])
        md = ds.to_prompt_markdown()
        assert "派生数据" in md
        assert "/minute.parquet" in md
        assert "聚合封板时刻" in md


class TestCheckRawVsDerived:
    def test_no_warning_when_raw_available(self):
        state = _make_state(
            [("Q4", "试使用全部A股某日的分时数据及相关日交易数据")],
            [
                DataFileSpec(path="/minute.parquet", origin="raw",
                             role="1分钟bar数据"),
            ],
        )
        warnings = _check_raw_vs_derived(state)
        assert warnings == []

    def test_warning_when_only_derived(self):
        state = _make_state(
            [("Q4", "试使用全部A股某日的分时数据及相关日交易数据")],
            [
                DataFileSpec(path="/seal_times.parquet", origin="derived",
                             role="封板时间表",
                             derived_from=["/minute.parquet"],
                             derive_recipe="从分钟数据聚合"),
            ],
        )
        warnings = _check_raw_vs_derived(state)
        assert len(warnings) == 1
        assert "Q4" in warnings[0]
        assert "派生" in warnings[0]

    def test_no_warning_when_no_keyword_in_statement(self):
        state = _make_state(
            [("Q1", "使用近一年的股市全部A股日交易数据")],
            [
                DataFileSpec(path="/daily.parquet", origin="raw", role="日线"),
            ],
        )
        warnings = _check_raw_vs_derived(state)
        assert warnings == []

    def test_warning_when_no_file_at_all(self):
        state = _make_state(
            [("Q4", "使用分钟数据分析封板时间")],
            [
                DataFileSpec(path="/daily.parquet", origin="raw", role="日线"),
            ],
        )
        warnings = _check_raw_vs_derived(state)
        assert len(warnings) == 1
        assert "未提供" in warnings[0]

    def test_no_data_spec_no_warnings(self):
        state = PaperState(
            paper_slug="empty",
            workspace="/tmp/empty",
            budget=Budget(paper_slug="empty", budget_limit_usd=1.0),
            problem=ProblemSpec(
                title="t", background="b",
                sub_problems=[SubProblem(id="Q1", statement="分时数据",
                                         problem_types=[ProblemType.OTHER])],
            ),
        )
        assert _check_raw_vs_derived(state) == []

    def test_multiple_subs_multiple_warnings(self):
        state = _make_state(
            [
                ("Q3", "使用日交易数据"),
                ("Q4", "使用分时数据分析"),
            ],
            [
                DataFileSpec(path="/seal.parquet", origin="derived",
                             role="封板", derived_from=["/分钟.parquet"],
                             derive_recipe="聚合"),
            ],
        )
        warnings = _check_raw_vs_derived(state)
        assert any("Q4" in w for w in warnings)
        assert not any("Q3" in w for w in warnings)


class TestPaperStateRawDataWarnings:
    def test_field_exists_and_defaults_empty(self):
        state = PaperState(
            paper_slug="w",
            workspace="/tmp/w",
            budget=Budget(paper_slug="w", budget_limit_usd=1.0),
        )
        assert state.raw_data_warnings == []

    def test_round_trip(self, tmp_path: Path):
        state = PaperState(
            paper_slug="w2",
            workspace=str(tmp_path),
            budget=Budget(paper_slug="w2", budget_limit_usd=1.0),
            raw_data_warnings=["Q4 uses derived data"],
        )
        state.save()
        reloaded = PaperState.load(tmp_path / "paper_state.json")
        assert reloaded.raw_data_warnings == ["Q4 uses derived data"]
