from __future__ import annotations

import datetime
from unittest.mock import MagicMock, patch

import pytest

from cubesandbox import (
    AuthenticationException,
    FileEntry,
    FileType,
    Volume,
    VolumeException,
    VolumeFileType,
    VolumeInfo,
    VolumeNotFoundException,
    VolumePathNotFoundException,
)
from cubesandbox._config import Config

ENTRY = {
    "name": "a.txt",
    "type": "file",
    "path": "/dir/a.txt",
    "size": 5,
    "mode": 0o640,
    "uid": 0,
    "gid": 0,
    "atime": "2026-01-02T03:04:05.123456789Z",
    "mtime": "2026-01-02T03:04:05Z",
    "ctime": "2026-01-02T03:04:05Z",
}


def _volume(token: str = "vol-token") -> Volume:
    return Volume("vol-1", "vol-1", token, config=Config(api_url="http://api", request_timeout=7))


def _response(status: int = 200, *, json=None, content: bytes = b"") -> MagicMock:
    resp = MagicMock()
    resp.ok = status < 400
    resp.status_code = status
    resp.json.return_value = json
    resp.content = content
    resp.text = content.decode()
    resp.iter_content.return_value = iter([content[:2], content[2:]])
    resp.__enter__.return_value = resp
    return resp


def test_read_file_formats_use_the_volume_token():
    vol = _volume()
    with patch("requests.Session.get", return_value=_response(content="héllo".encode())) as get:
        assert vol.read_file("/dir/a.txt") == "héllo"
        assert vol.read_file("/dir/a.txt", format="bytes") == "héllo".encode()
        assert b"".join(vol.read_file("/dir/a.txt", format="stream")) == "héllo".encode()

    url = get.call_args.args[0]
    kwargs = get.call_args.kwargs
    assert url == "http://api/volumecontent/vol-1/file"
    assert kwargs["params"] == {"path": "/dir/a.txt"}
    assert kwargs["headers"] == {"Authorization": "Bearer vol-token"}
    assert kwargs["stream"] is True
    assert kwargs["timeout"] == (7, 60.0)


def test_stream_request_starts_on_iteration():
    with patch("requests.Session.get", return_value=_response(content=b"data")) as get:
        chunks = _volume().read_file("/a", format="stream")
        get.assert_not_called()
        assert b"".join(chunks) == b"data"


def test_list_and_get_info_parse_entries():
    vol = _volume()
    with patch("requests.Session.get", return_value=_response(json=[ENTRY])) as get:
        [entry] = vol.list("/dir", depth=2)
    assert get.call_args.args[0] == "http://api/volumecontent/vol-1/dir"
    assert get.call_args.kwargs["params"] == {"path": "/dir", "depth": 2}
    assert entry.type is VolumeFileType.FILE
    assert entry.mode == 0o640
    assert entry.atime == datetime.datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=datetime.timezone.utc)

    with patch("requests.Session.get", return_value=_response(json=ENTRY)) as get:
        assert vol.get_info("/dir/a.txt").path == "/dir/a.txt"
    assert get.call_args.args[0] == "http://api/volumecontent/vol-1/path"


def test_class_level_list_still_lists_volumes():
    with patch("requests.Session.get", return_value=_response(json=[{"volumeID": "v", "name": "v"}])) as get:
        [info] = Volume.list(config=Config(api_url="http://api"))
    assert get.call_args.args[0] == "http://api/volumes"
    assert info.volume_id == "v"


def test_errors_distinguish_volume_and_path():
    vol = _volume()
    missing_path = _response(404, json={"code": "404", "message": "path not found"})
    with patch("requests.Session.get", return_value=missing_path):
        assert vol.exists("/nope") is False
        with pytest.raises(VolumePathNotFoundException):
            vol.read_file("/nope")
    missing_volume = _response(404, json={"code": "404", "message": "volume not found"})
    with patch("requests.Session.get", return_value=missing_volume):
        assert vol.exists("/a") is False
        with pytest.raises(VolumeNotFoundException) as err:
            vol.read_file("/a")
    assert isinstance(err.value, VolumePathNotFoundException)
    assert not isinstance(err.value, VolumeException)
    with patch("requests.Session.get", return_value=_response(400, json={"code": "400", "message": "invalid path"})):
        with pytest.raises(VolumeException):
            vol.read_file("/a")
    expired = _response(401, json={"code": "401", "message": "invalid or expired volume token"})
    with patch("requests.Session.get", return_value=expired), pytest.raises(AuthenticationException):
        vol.list("/")


def test_read_text_replaces_invalid_utf8():
    resp = _response()
    resp.content = b"a\xffb"
    with patch("requests.Session.get", return_value=resp):
        assert _volume().read_file("/a") == "a\ufffdb"


def test_equality_ignores_the_reissued_token():
    assert _volume("tok-a") == _volume("tok-b")
    assert hash(_volume("tok-a")) == hash(_volume("tok-b"))
    assert _volume("tok-a") == VolumeInfo(volume_id="vol-1", name="vol-1")


def test_content_requires_a_token():
    with patch("requests.Session.get") as get, pytest.raises(AuthenticationException):
        _volume(token="").read_file("/a")
    get.assert_not_called()


@pytest.mark.parametrize(
    "call",
    [
        lambda v: v.write_file("/a", b"x"),
        lambda v: v.make_dir("/d"),
        lambda v: v.update_metadata("/a", mode=0o644),
        lambda v: v.remove("/a"),
    ],
)
def test_write_methods_are_not_supported(call):
    with pytest.raises(NotImplementedError):
        call(_volume())


def test_volume_files_list_returns_reusable_relative_paths():
    volume = _volume()
    entries = [
        dict(ENTRY, name="reports", path="/reports", type="directory", mode=0o755),
        dict(ENTRY, name="summary.txt", path="/summary.txt", uid=42, gid=23),
        dict(ENTRY, name="latest", path="/latest", type="symlink", target="summary.txt", mode=0o777),
    ]
    with patch("requests.Session.get", return_value=_response(json=entries)) as get:
        directory, summary, link = volume.files.list()
    assert get.call_args.kwargs["params"] == {"path": "/"}
    assert directory.type is FileType.DIR and directory.permissions == "drwxr-xr-x"
    assert summary == FileEntry(
        name="summary.txt", type=FileType.FILE, path="summary.txt", size=5, mode=0o640,
        permissions="-rw-r-----", owner="42", group="23",
        modified_time=datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc).timestamp(),
        symlink_target=None,
    )
    assert link.symlink_target == "summary.txt" and link.permissions == "lrwxrwxrwx"
    with patch("requests.Session.get", return_value=_response(content=b"abc")) as get:
        assert volume.files.read(summary.path) == "abc"
    assert get.call_args.kwargs["params"] == {"path": "/summary.txt"}


def test_volume_files_nested_list_forwards_depth_and_timeout():
    volume = _volume()
    with patch("requests.Session.get", return_value=_response(json=[ENTRY])) as get:
        [entry] = volume.files.list("dir", depth=2, request_timeout=3)
    assert entry.path == "dir/a.txt"
    assert get.call_args.kwargs["params"] == {"path": "/dir", "depth": 2}
    assert get.call_args.kwargs["timeout"] == 3
    with patch("requests.Session.get", return_value=_response(json=ENTRY)) as get:
        assert volume.files.exists(entry.path, request_timeout=4)
    assert get.call_args.kwargs["params"] == {"path": "/dir/a.txt"}
    assert get.call_args.kwargs["timeout"] == 4


def test_volume_files_read_bytes_and_stream():
    volume = _volume()
    with patch("requests.Session.get", return_value=_response(content=b"\x00abc")) as get:
        assert volume.files.read("reports/data.bin", format="bytes") == b"\x00abc"
        chunks = volume.files.read("reports/data.bin", format="stream")
        assert iter(chunks) is chunks
        assert b"".join(chunks) == b"\x00abc"
    assert get.call_args.kwargs["params"] == {"path": "/reports/data.bin"}
    assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer vol-token"}


def test_volume_files_exists_uses_gateway_errors():
    volume = _volume()
    with patch("requests.Session.get", return_value=_response(json=ENTRY)):
        assert volume.files.exists("dir/a.txt")
    with patch("requests.Session.get", return_value=_response(404, json={"message": "path not found"})):
        assert not volume.files.exists("missing")
    with patch("requests.Session.get", return_value=_response(404, json={"message": "volume not found"})):
        with pytest.raises(VolumeNotFoundException):
            volume.files.exists("missing")
        assert not volume.exists("/missing")
    with patch("requests.Session.get", return_value=_response(401, json={"message": "expired"})):
        with pytest.raises(AuthenticationException):
            volume.files.exists("missing")


@pytest.mark.parametrize("path", ["/file", "../file", "dir/../file", "dir/./file", "a\\b", "a\x00b"])
def test_volume_files_rejects_invalid_paths_before_transport(path):
    volume = Volume("vol-test", "test")
    with patch.object(volume, "_content") as content:
        for operation in (volume.files.read, volume.files.list, volume.files.exists):
            with pytest.raises(ValueError):
                operation(path)
        content.assert_not_called()
