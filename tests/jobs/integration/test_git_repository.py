import pytest

from scientific_personalization.jobs.run_manifest import GitRepository, SourceRevision

pytestmark = pytest.mark.integration


class TestReadingTheRevision:
    def test_outside_a_repository_the_revision_is_unknown(self, tmp_path):
        assert GitRepository(tmp_path).read_revision() == SourceRevision(
            commit=None, has_uncommitted_changes=None
        )

    def test_inside_this_repository_a_commit_is_found(self, repository_root):
        assert GitRepository(repository_root).read_revision().commit
