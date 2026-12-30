# Copyright (c) 2026 Tencent Inc.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import stat
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Literal, overload

from ._exceptions import VolumeNotFoundError, VolumePathNotFoundException

if TYPE_CHECKING:
    from ._volume import Volume, VolumeEntryStat


class FileType(str, Enum):
    FILE = "file"
    DIR = "dir"


@dataclass
class FileEntry:
    """Volume-relative listing entry. Owner and group are numeric IDs in string form."""

    name: str
    type: FileType
    path: str
    size: int
    mode: int
    permissions: str
    owner: str
    group: str
    modified_time: float
    symlink_target: str | None

    @classmethod
    def _from_stat(cls, entry: VolumeEntryStat) -> FileEntry:
        from ._volume import VolumeFileType

        kind = {
            VolumeFileType.FILE: stat.S_IFREG,
            VolumeFileType.DIRECTORY: stat.S_IFDIR,
            VolumeFileType.SYMLINK: stat.S_IFLNK,
            VolumeFileType.UNKNOWN: 0,
        }[entry.type]
        return cls(
            name=entry.name,
            type=FileType.DIR if entry.type == VolumeFileType.DIRECTORY else FileType.FILE,
            path=entry.path.lstrip("/"),
            size=entry.size,
            mode=entry.mode,
            permissions=stat.filemode(kind | stat.S_IMODE(entry.mode)),
            owner=str(entry.uid),
            group=str(entry.gid),
            modified_time=entry.mtime.timestamp(),
            symlink_target=entry.target,
        )


def _content_path(path: str) -> str:
    if not isinstance(path, str) or path.startswith("/"):
        raise ValueError("expected a volume-relative POSIX path")
    if "\x00" in path or "\\" in path or any(s in (".", "..") for s in path.split("/")):
        raise ValueError("volume path must not contain NUL, backslash, '.' or '..' segments")
    return "/" + path


class VolumeFiles:
    """Read files already committed to the volume backend using volume-relative paths."""

    def __init__(self, volume: Volume):
        self._volume = volume

    @overload
    def read(
        self, path: str, format: Literal["text"] = "text", *, user: str | None = None, **opts
    ) -> str: ...

    @overload
    def read(
        self, path: str, format: Literal["bytes"], *, user: str | None = None, **opts
    ) -> bytes: ...

    @overload
    def read(
        self, path: str, format: Literal["stream"], *, user: str | None = None, **opts
    ) -> Iterator[bytes]: ...

    def read(
        self,
        path: str,
        format: Literal["text", "bytes", "stream"] = "text",
        *,
        user: str | None = None,
        **opts,
    ) -> str | bytes | Iterator[bytes]:
        """Read text, raw bytes, or a stream of byte chunks using volume credentials."""
        if user is not None:
            raise ValueError("direct volume reads do not support a sandbox user")
        return self._volume.read_file(_content_path(path), format, **opts)

    def list(self, path: str = "", **opts) -> list[FileEntry]:
        """List the directory at path, defaulting to the volume root."""
        return [
            FileEntry._from_stat(entry) for entry in self._volume.list(_content_path(path), **opts)
        ]

    def exists(self, path: str, **opts) -> bool:
        """Return False for a missing path and propagate a missing volume."""
        try:
            self._volume.get_info(_content_path(path), **opts)
        except VolumeNotFoundError:
            # A missing volume also inherits from VolumePathNotFoundException.
            raise
        except VolumePathNotFoundException:
            return False
        return True
