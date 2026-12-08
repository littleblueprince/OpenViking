# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0

from unittest.mock import AsyncMock

import pytest

from benchmark.RAG.scripts.browsecomp_tools import ROOT, scope, scoped


@pytest.mark.parametrize("uri", ["", "viking://", "viking://resources/", ROOT])
def test_corpus_aliases(uri):
    assert scope(uri) == ROOT


@pytest.mark.parametrize("uri", [ROOT + "-other", ROOT + "/%252e%252e/x", ROOT + "/%5Cx"])
def test_outside_corpus(uri):
    with pytest.raises(ValueError):
        scope(uri)


@pytest.mark.asyncio
async def test_read_aliases_and_search_mode():
    handler = AsyncMock()
    await scoped("read", handler)(uri=[ROOT + "/a", ROOT + "/b"])
    handler.assert_awaited_once_with(uri=[ROOT + "/a", ROOT + "/b"])
    with pytest.raises(ValueError):
        await scoped("read", handler)(uris=[ROOT + "/a", "viking://user"])
    with pytest.raises(ValueError):
        await scoped("search", handler)(query="test", mode="context")
    await scoped("find", handler)(query="test")
    handler.assert_awaited_with(query="test", target_uri=ROOT)
