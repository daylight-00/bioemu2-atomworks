from pathlib import Path

import pytest
from bioemu2 import MSA, Protein, System

from bioemu2_atomworks.data.loading import parse_structure

DATA = Path(__file__).parent / "data"


@pytest.fixture(autouse=True, scope="session")
def local_caches(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("BIOEMU2_CCD_CACHE", str(DATA / "ccd"))
        patch.setenv(
            "BIOEMU2_TEMPLATE_CACHE", str(tmp_path_factory.mktemp("templates"))
        )
        patch.delenv("BIOEMU2_EMBEDS_CACHE", raising=False)
        patch.setenv("HF_HUB_OFFLINE", "1")
        yield


@pytest.fixture(scope="session")
def parsed():
    from functools import cache

    @cache
    def get(key):
        return parse_structure(next(DATA.glob(key + ".*")))

    return get


@pytest.fixture
def reference():
    def read(key):
        system = System.from_yaml(DATA / "gold" / (key + ".yaml"))
        msa = MSA(
            {
                c: ">query\n" + e.sequence + "\n"
                for e in system.entities
                if isinstance(e, Protein)
                for c in e.asym_ids
            }
        )
        return system, msa

    return read
