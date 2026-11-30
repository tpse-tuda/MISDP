"""Tests for misdp.io.write_text_atomic (#69)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from misdp.io import write_text_atomic
from misdp.io.textfile import _names_a_descriptor

POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="no FIFOs or /dev")
TEXT = "line é\nend\n"


def test_writes_utf8_with_lf(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    assert write_text_atomic(str(target), TEXT) == target
    assert target.read_bytes() == TEXT.encode("utf-8")  # no "\r\n" on Windows


def test_replaces_an_existing_file_and_leaves_no_temp_file(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    target.write_text("old, longer than the new text\n", encoding="utf-8")
    write_text_atomic(target, TEXT)
    assert target.read_bytes() == TEXT.encode("utf-8")
    assert [p.name for p in tmp_path.iterdir()] == ["out.txt"]


@POSIX_ONLY  # on Windows, tmp_path plus 255 characters exceeds MAX_PATH
def test_writes_a_name_of_255_bytes(tmp_path: Path) -> None:
    # the temporary name embedded the whole target name, 14 bytes longer (#230)
    target = tmp_path / ("a" * 251 + ".txt")
    target.write_text("old\n", encoding="utf-8")
    write_text_atomic(target, TEXT)
    assert target.read_bytes() == TEXT.encode("utf-8")
    assert [p.name for p in tmp_path.iterdir()] == [target.name]


@POSIX_ONLY
def test_keeps_the_permission_bits_of_an_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)
    write_text_atomic(target, TEXT)
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


@POSIX_ONLY
def test_the_temporary_file_is_never_wider_than_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #327: the text went into a file with the default mode (0644) before the old
    # mode 0600 was copied, so other users could read it meanwhile
    if sys.platform == "win32":  # skipped there; tells mypy --platform win32
        return
    target = tmp_path / "secret.cbf"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o600)
    seen: list[int] = []
    fchmod = os.fchmod

    def spy(fd: int, mode: int) -> None:
        seen.append(stat.S_IMODE(os.fstat(fd).st_mode))
        fchmod(fd, mode)

    monkeypatch.setattr(os, "fchmod", spy)
    umask = os.umask(0o022)  # the old code then wrote into a 0644 file
    try:
        write_text_atomic(target, TEXT)
    finally:
        os.umask(umask)
    assert seen == [0o600]
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


@POSIX_ONLY
def test_keeps_the_group_of_an_existing_file(tmp_path: Path) -> None:
    # #327: the new file got the folder's (macOS) or the process's (Linux) group
    if sys.platform == "win32":  # skipped there; tells mypy --platform win32
        return
    target = tmp_path / "shared.cbf"
    target.write_text("old\n", encoding="utf-8")
    others = [g for g in os.getgroups() if g != target.stat().st_gid]
    if not others:
        pytest.skip("the user is in only one group")
    os.chown(target, -1, others[0])
    target.chmod(0o640)
    write_text_atomic(target, TEXT)
    assert target.stat().st_gid == others[0]
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


@POSIX_ONLY
def test_without_the_old_group_its_rights_are_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #327 review: a 0660 file whose group the user is not in must not become
    # readable and writable by the folder's group
    target = tmp_path / "shared.cbf"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o660)
    real_stat = os.stat
    # resolved before the patch: Path.resolve calls os.stat on Python 3.12
    resolved = os.fspath(target.resolve())

    def stat_with_other_group(path: Any, *args: Any, **kwargs: Any) -> Any:
        result = real_stat(path, *args, **kwargs)
        if os.fspath(path) != resolved:
            return result
        fields = list(result)
        fields[stat.ST_GID] = result.st_gid + 1  # a group the user is not in
        return os.stat_result(fields)

    def refuse(*args: Any) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "stat", stat_with_other_group)
    monkeypatch.setattr(os, "fchown", refuse)
    write_text_atomic(target, TEXT)
    monkeypatch.undo()
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert target.read_text(encoding="utf-8") == TEXT


@POSIX_ONLY
def test_group_and_mode_are_set_on_the_open_file_not_by_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #335: chown, copymode and chmod by path follow a symlink that another user
    # put in place of the closed temporary file, so a file of the victim's got the
    # mode and group of the target
    target = tmp_path / "shared.cbf"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"called by path: {args}")

    for module, name in [(os, "chown"), (os, "chmod"), (os, "lchown")]:
        monkeypatch.setattr(module, name, refuse)
    monkeypatch.setattr(shutil, "copymode", refuse)
    write_text_atomic(target, TEXT)
    monkeypatch.undo()
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert target.read_text(encoding="utf-8") == TEXT


@POSIX_ONLY
def test_a_new_file_gets_the_mode_open_gives(tmp_path: Path) -> None:
    umask = os.umask(0o022)
    os.umask(umask)
    target = tmp_path / "new.cbf"
    write_text_atomic(target, TEXT)
    assert stat.S_IMODE(target.stat().st_mode) == 0o666 & ~umask


@POSIX_ONLY
def test_writes_into_a_fifo_instead_of_replacing_it(tmp_path: Path) -> None:
    if sys.platform == "win32":  # skipped there; tells mypy --platform win32
        return
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    received: list[bytes] = []
    reader = threading.Thread(
        target=lambda: received.append(fifo.read_bytes()), daemon=True
    )
    reader.start()  # opening a FIFO for writing blocks until a reader opens it
    write_text_atomic(fifo, TEXT)
    reader.join(timeout=10)
    assert received == [TEXT.encode("utf-8")]
    assert stat.S_ISFIFO(fifo.stat().st_mode)  # still the pipe, not a regular file


@POSIX_ONLY
def test_writes_into_a_symlink_to_a_fifo(tmp_path: Path) -> None:
    # /dev/stdout and >(...) are such links (on Linux to /proc/self/fd/N)
    if sys.platform == "win32":  # skipped there; tells mypy --platform win32
        return
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    link = tmp_path / "link"
    link.symlink_to(fifo)
    received: list[bytes] = []
    reader = threading.Thread(
        target=lambda: received.append(fifo.read_bytes()), daemon=True
    )
    reader.start()
    write_text_atomic(link, TEXT)
    reader.join(timeout=10)
    assert received == [TEXT.encode("utf-8")]
    assert link.is_symlink() and stat.S_ISFIFO(fifo.stat().st_mode)


@POSIX_ONLY
@pytest.mark.skipif(not os.path.exists("/dev/null"), reason="no /dev/null")
def test_writes_into_dev_null() -> None:
    assert write_text_atomic("/dev/null", TEXT) == Path("/dev/null")
    assert stat.S_ISCHR(os.stat("/dev/null").st_mode)


@POSIX_ONLY
def test_writes_into_dev_stdout_redirected_to_a_file(tmp_path: Path) -> None:
    # misdp ... -o /dev/stdout >> out.txt: the shell's file must get the text, not be
    # replaced (Linux) or make the temporary file fail in /dev/fd (macOS)
    out = tmp_path / "out.txt"
    out.write_bytes(b"kept\n")  # opened with ">>" below
    code = "import misdp.io\nmisdp.io.write_text_atomic('/dev/stdout', 'hi\\n')"
    with out.open("ab") as handle:
        subprocess.run([sys.executable, "-c", code], stdout=handle, check=True)
    assert out.read_bytes() == b"kept\nhi\n"
    assert [p.name for p in tmp_path.iterdir()] == ["out.txt"]


@POSIX_ONLY
def test_writes_into_a_symlink_to_dev_stdout_redirected_to_a_file(
    tmp_path: Path,
) -> None:
    # the link was not seen as a descriptor: ENOENT in /dev/fd on macOS, and on Linux
    # (/dev/stdout -> /proc/self/fd/1 -> out.txt) out.txt would be replaced (#232)
    out = tmp_path / "out.txt"
    out.write_bytes(b"kept\n")  # opened with ">>" below
    link = tmp_path / "link"
    link.symlink_to("/dev/stdout")
    code = f"import misdp.io\nmisdp.io.write_text_atomic({str(link)!r}, 'hi\\n')"
    with out.open("ab") as handle:
        subprocess.run([sys.executable, "-c", code], stdout=handle, check=True)
    assert out.read_bytes() == b"kept\nhi\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["link", "out.txt"]


def _through_a_directory_link(tmp_path: Path) -> str:
    # x/l is a/b/l, whose "../../chain2" counts from a/b, not from x (#239 review)
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "l").symlink_to("../../chain2")
    (tmp_path / "chain2").symlink_to("/dev/stdout")
    (tmp_path / "x").symlink_to("a/b")
    return str(tmp_path / "x" / "l")


def _into_a_link_to_dev_fd(tmp_path: Path) -> str:
    (tmp_path / "d").symlink_to("/dev/fd")
    return str(tmp_path / "d" / "1")


@POSIX_ONLY
@pytest.mark.parametrize(
    "make_path",
    [_through_a_directory_link, _into_a_link_to_dev_fd, lambda _: "//dev/stdout"],
    ids=["x/l -> a/b/l -> ../../chain2", "d/1 with d -> /dev/fd", "//dev/stdout"],
)
def test_writes_into_stdout_reached_through_a_directory_redirected_to_a_file(
    tmp_path: Path, make_path: Callable[[Path], str]
) -> None:
    # the walk resolved ".." and directory links lexically: the #232 failure
    out = tmp_path / "out.txt"
    out.write_bytes(b"kept\n")  # opened with ">>" below
    path = make_path(tmp_path)
    code = f"import misdp.io\nmisdp.io.write_text_atomic({path!r}, 'hi\\n')"
    with out.open("ab") as handle:
        subprocess.run([sys.executable, "-c", code], stdout=handle, check=True)
    assert out.read_bytes() == b"kept\nhi\n"


@POSIX_ONLY
@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("/dev/stdout", True),
        ("/dev/fd/1", True),
        ("/proc/self/fd/1", True),
        ("/proc/thread-self/fd/1", True),
        ("/proc/42/fd/1", True),
        ("/proc/42/task/43/fd/1", True),  # where /proc/thread-self points
        ("/proc/self/task/43/fd/1", True),
        ("/proc/42/task/43/cwd/model.cbf", False),
        ("/proc/self/cwd/model.cbf", False),  # a regular file, not a descriptor
        ("/proc/42/root/tmp/model.cbf", False),
    ],
)
def test_a_link_names_a_descriptor_only_through_an_fd_path(
    tmp_path: Path, target: str, expected: bool
) -> None:
    # any "/proc/" target counted, so a link through /proc/self/cwd was appended to
    link = tmp_path / "link"
    link.symlink_to(target)
    assert _names_a_descriptor(link) is expected


@POSIX_ONLY
@pytest.mark.skipif(not os.path.isdir("/proc/self/cwd"), reason="no /proc (Linux)")
def test_replaces_a_file_behind_a_link_through_proc_self_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "model.cbf"
    target.write_text("old\n", encoding="utf-8")
    link = tmp_path / "out.cbf"
    link.symlink_to("/proc/self/cwd/model.cbf")
    write_text_atomic(link, TEXT)
    assert target.read_bytes() == TEXT.encode("utf-8")  # replaced, not appended to
    assert link.is_symlink()


@POSIX_ONLY
def test_a_symlink_loop_is_refused(tmp_path: Path) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    with pytest.raises(OSError):
        write_text_atomic(loop, TEXT)
    assert loop.is_symlink()


def test_a_directory_is_refused(tmp_path: Path) -> None:
    # IsADirectoryError on every platform, before a temporary file exists (#231)
    folder = tmp_path / "folder"
    folder.mkdir()
    with pytest.raises(IsADirectoryError) as caught:
        write_text_atomic(folder, TEXT)
    assert caught.value.filename == str(folder)  # as open() names it
    assert list(folder.iterdir()) == []
    assert [p.name for p in tmp_path.iterdir()] == ["folder"]


def test_the_root_directory_is_refused() -> None:
    # "/" has no name for a temporary file: ValueError from with_name (#231)
    with pytest.raises(IsADirectoryError):
        write_text_atomic(Path(Path.cwd().anchor), TEXT)


def test_a_missing_root_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # a drive root that does not exist (Windows "Z:\\") has no mode and no name (#231)
    root = Path(Path.cwd().anchor)
    stat_of = os.stat

    def missing_root(path: object, *args: object, **kwargs: object) -> os.stat_result:
        if Path(str(path)) == root:
            raise FileNotFoundError(2, "No such file or directory")
        return stat_of(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "stat", missing_root)
    with pytest.raises(IsADirectoryError):
        write_text_atomic(root, TEXT)


def test_a_read_only_file_is_refused_with_its_name(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(stat.S_IREAD)
    try:
        if os.access(target, os.W_OK):
            pytest.skip("running with privileges that ignore read-only files")
        with pytest.raises(PermissionError) as caught:
            write_text_atomic(target, TEXT)
        assert caught.value.filename == str(target)  # as open() names it
    finally:
        target.chmod(stat.S_IREAD | stat.S_IWRITE)


# -- paths that open(path, "w") refuses (#247), errors that name them (#255) -------


@POSIX_ONLY  # Windows removes "nope\.." from the path before it looks (untested)
def test_a_missing_directory_before_dot_dot_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # realpath dropped "nope/..", so a read-only file was replaced (#247)
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "file"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o444)
    with pytest.raises(FileNotFoundError) as caught:
        write_text_atomic("nope/../file", TEXT)
    assert caught.value.filename == "nope/../file"
    with pytest.raises(FileNotFoundError):
        open("nope/../file", "w")  # noqa: SIM115 - the reference behaviour
    assert target.read_text(encoding="utf-8") == "old\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o444
    assert [p.name for p in tmp_path.iterdir()] == ["file"]


@POSIX_ONLY  # what Windows does with a trailing backslash is untested
@pytest.mark.parametrize("exists", [False, True])
def test_a_trailing_slash_is_refused_unless_it_names_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exists: bool
) -> None:
    # Path() drops the slash, so new.cbf/ was created as a file (#247)
    monkeypatch.chdir(tmp_path)
    if exists:
        (tmp_path / "new.cbf").write_text("old\n", encoding="utf-8")
    # the classes the docstring names; Linux's open says IsADirectoryError for both
    with pytest.raises(NotADirectoryError if exists else FileNotFoundError) as caught:
        write_text_atomic("new.cbf/", TEXT)
    assert caught.value.filename == "new.cbf/"
    with pytest.raises(OSError):
        open("new.cbf/", "w")  # noqa: SIM115 - the reference behaviour
    if exists:
        assert (tmp_path / "new.cbf").read_text(encoding="utf-8") == "old\n"
    assert [p.name for p in tmp_path.iterdir()] == (["new.cbf"] if exists else [])


@POSIX_ONLY  # symlinks need privileges on Windows
def test_an_error_names_the_path_given_not_the_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # x -> a/b, so x/.. is a, and a/x does not exist (#255)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "x").symlink_to("a/b")
    with pytest.raises(FileNotFoundError) as caught:
        write_text_atomic("./x/../x/l", TEXT)
    assert caught.value.filename == "./x/../x/l"
    assert ".tmp" not in str(caught.value)


@POSIX_ONLY
def test_a_dangling_link_into_a_missing_folder_names_the_link(tmp_path: Path) -> None:
    # the error came from creating the temporary file in the missing folder (#255)
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "missing" / "file")
    with pytest.raises(FileNotFoundError) as caught:
        write_text_atomic(link, TEXT)
    assert caught.value.filename == str(link)
    assert not (tmp_path / "missing").exists()


@POSIX_ONLY
def test_a_read_only_folder_is_refused_with_the_files_name(tmp_path: Path) -> None:
    folder = tmp_path / "ro"
    folder.mkdir()
    folder.chmod(0o555)
    try:
        if os.access(folder, os.W_OK):
            pytest.skip("running with privileges that ignore read-only folders")
        with pytest.raises(PermissionError) as caught:
            write_text_atomic(folder / "new.txt", TEXT)
        assert caught.value.filename == str(folder / "new.txt")
    finally:
        folder.chmod(0o755)


def test_an_empty_path_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "" passed as a root, and the temporary file went into the parent of the cwd;
    # a read-only parent then gave PermissionError (review of #280)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    with pytest.raises(FileNotFoundError) as caught:
        write_text_atomic("", TEXT)
    assert caught.value.filename == ""
    with pytest.raises(FileNotFoundError):
        open("", "w")  # noqa: SIM115 - the reference behaviour
    assert [p.name for p in tmp_path.iterdir()] == ["cwd"]
    assert list(cwd.iterdir()) == []


@POSIX_ONLY  # what Windows does with a trailing backslash is untested
def test_a_directory_is_refused_with_the_path_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # it was named "sub", while a missing "./missing/" kept its slash (review of #280)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    with pytest.raises(IsADirectoryError) as caught:
        write_text_atomic("./sub/", TEXT)
    assert caught.value.filename == "./sub/"


@POSIX_ONLY  # chmod 0o444 is the read-only attribute on Windows; untested there
def test_a_read_only_file_is_refused_with_the_path_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "ro.txt"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o444)
    try:
        if os.access(target, os.W_OK):
            pytest.skip("running with privileges that ignore read-only files")
        with pytest.raises(PermissionError) as caught:
            write_text_atomic("./ro.txt", TEXT)
        assert caught.value.filename == "./ro.txt"
    finally:
        target.chmod(0o644)


@POSIX_ONLY
def test_a_read_only_fifo_is_refused_with_the_path_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the direct write named the path as Path() printed it (review of #280)
    if sys.platform == "win32":  # skipped there; tells mypy --platform win32
        return
    monkeypatch.chdir(tmp_path)
    os.mkfifo(tmp_path / "fifo", 0o444)
    if os.access(tmp_path / "fifo", os.W_OK):
        pytest.skip("running with privileges that ignore read-only files")
    with pytest.raises(PermissionError) as caught:
        write_text_atomic("./fifo", TEXT)  # refused before open waits for a reader
    assert caught.value.filename == "./fifo"


@POSIX_ONLY  # symlinks need privileges on Windows (untested)
@pytest.mark.parametrize(
    ("links", "path"),
    [
        ([("link", "nope/../file")], "link"),
        ([("link", "missing/")], "link"),
        # the second link of a chain goes through the missing folder
        ([("sub/l2", "nope/../../file"), ("link", "sub/l2")], "link"),
        ([("link", "{tmp}/nope/../file")], "link"),  # absolute text
        # d/lk lies in real/inner, so its text needs real/nope, not nope
        ([("d", "real/inner"), ("d/lk", "../nope/../../file")], "d/lk"),
    ],
)
def test_a_link_whose_text_goes_through_a_missing_folder_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    links: list[tuple[str, str]],
    path: str,
) -> None:
    # realpath dropped "nope/.." from the link's text, so a read-only file was
    # replaced and became writable (#289)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "real" / "inner").mkdir(parents=True)
    target = tmp_path / "file"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o444)
    for name, text in links:
        (tmp_path / name).symlink_to(text.format(tmp=tmp_path))
    before = sorted(p.name for p in tmp_path.rglob("*"))
    with pytest.raises(FileNotFoundError) as caught:
        write_text_atomic(path, TEXT)
    assert caught.value.filename == path
    with pytest.raises(OSError):  # Linux: IsADirectoryError for "missing/"
        open(path, "w")  # noqa: SIM115 - the reference behaviour
    assert target.read_text(encoding="utf-8") == "old\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o444
    assert sorted(p.name for p in tmp_path.rglob("*")) == before


@POSIX_ONLY
def test_a_link_chain_through_existing_folders_creates_its_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # link -> sub/l2 -> ../new: open() creates new, and so does write_text_atomic
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "l2").symlink_to("../new")
    (tmp_path / "link").symlink_to("sub/l2")
    assert write_text_atomic("link", TEXT) == Path("link")
    assert (tmp_path / "new").read_text(encoding="utf-8") == TEXT
    assert (tmp_path / "link").is_symlink()
