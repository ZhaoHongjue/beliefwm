"""Reading a dataset's post embeddings.

An embedding store is a directory ``datasets/<name>/embeddings/<stem>/`` whose
arrays are row-aligned with the processed file ``<stem>.jsonl``:

* ``embeddings.npy``   -- ``(N, D)`` sentence embeddings (float16)
* ``time.npy``         -- ``(N,)`` int64 epoch seconds
* ``userid_codes.npy`` -- ``(N,)`` int64 author codes into ``userid_vocab``
* ``userid_vocab.npy`` -- ``(U,)`` author ids (code ``k`` is ``userid_vocab[k]``)
* ``manifest.json``    -- embedding model, dimension, dtype, counts, source file

The embedding matrix is memory-mapped by default, so reading a window's rows
loads only those rows from disk.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from beliefwm.data.load.windows import WindowSlice, iter_windows

EMBEDDINGS_FILE: Final = "embeddings.npy"
TIME_FILE: Final = "time.npy"
USERID_CODES_FILE: Final = "userid_codes.npy"
USERID_VOCAB_FILE: Final = "userid_vocab.npy"
MANIFEST_FILE: Final = "manifest.json"


@dataclass(frozen=True, slots=True)
class EmbeddingManifest:
    """What an embedding store holds and where it came from.

    Attributes:
        model_name: Sentence-embedding model id.
        dimension: Embedding width ``D``.
        count: Number of rows ``N``.
        num_users: Number of distinct authors ``U``.
        source: The processed file the store was built from.
    """

    model_name: str
    dimension: int
    count: int
    num_users: int
    source: str

    @classmethod
    def read(cls, path: Path) -> EmbeddingManifest:
        """Read a ``manifest.json``.

        Raises:
            ValueError: If a field is missing or has the wrong type.
        """
        raw = json.loads(path.read_text(encoding="utf-8"))
        try:
            return cls(
                model_name=str(raw["model_name"]),
                dimension=int(raw["dimension"]),
                count=int(raw["count"]),
                num_users=int(raw["num_users"]),
                source=str(raw["source"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path} is not a valid embedding manifest") from error


@dataclass(frozen=True, slots=True)
class EmbeddingStore:
    """A loaded embedding store.

    Attributes:
        directory: The store's directory.
        embeddings: ``(N, D)`` embedding matrix (memory-mapped unless loaded fully).
        times: ``(N,)`` epoch seconds.
        userid_codes: ``(N,)`` author codes.
        userid_vocab: ``(U,)`` author ids.
        manifest: The store's manifest.
    """

    directory: Path
    embeddings: NDArray[np.floating[Any]]
    times: NDArray[np.int64]
    userid_codes: NDArray[np.int64]
    userid_vocab: NDArray[np.str_]
    manifest: EmbeddingManifest

    @classmethod
    def load(cls, directory: Path, *, mmap: bool = True) -> EmbeddingStore:
        """Load the store in ``directory``.

        Args:
            directory: The store's directory.
            mmap: Memory-map the embedding matrix instead of reading it into RAM.

        Raises:
            ValueError: If the arrays disagree on the number of rows.
        """
        store = cls(
            directory=directory,
            embeddings=np.load(directory / EMBEDDINGS_FILE, mmap_mode="r" if mmap else None),
            times=np.load(directory / TIME_FILE),
            userid_codes=np.load(directory / USERID_CODES_FILE),
            userid_vocab=np.load(directory / USERID_VOCAB_FILE),
            manifest=EmbeddingManifest.read(directory / MANIFEST_FILE),
        )
        rows = {store.embeddings.shape[0], store.times.size, store.userid_codes.size}
        if len(rows) != 1:
            raise ValueError(f"{directory}: embeddings, times and author codes differ in length")
        return store

    @property
    def count(self) -> int:
        """Number of posts in the store."""
        return int(self.times.size)

    def userids(self, rows: NDArray[np.int64]) -> list[str]:
        """The author ids of the given rows."""
        return [str(user) for user in self.userid_vocab[self.userid_codes[rows]]]

    def windows(self, width: str | int, origin: int | None = None) -> list[WindowSlice]:
        """The store's non-empty time windows of ``width`` (e.g. ``"1d"``), oldest first."""
        return list(iter_windows(self.times, width, origin))

    def rows(self, rows: NDArray[np.int64]) -> NDArray[np.floating[Any]]:
        """Read the embeddings of the given rows into RAM."""
        return np.asarray(self.embeddings[rows])
