"""Write a text file atomically (UTF-8, LF line endings)."""

from __future__ import annotations

import contextlib
import errno
import os
import re
import secrets
import stat
from collections.abc import Iterator
from pathlib import Path

__all__ = ["write_text_atomic"]

_SEPARATORS = tuple(sep for sep in (os.sep, os.altsep) if sep)

# /dev/fd/N and /proc/<self, thread-self or pid>[/task/<tid>]/fd/N; not all of /proc,
# whose /proc/self/cwd/... and /proc/<pid>/root/... reach regular files
_DESCRIPTOR = re.compile(r"/dev/fd/|/proc/(self|thread-self|\d+)(/task/\d+)?/fd/")


def write_text_atomic(path: str | os.PathLike[str], text: str) -> Path:
    r"""Write ``text`` to ``path`` (UTF-8, LF) so that the file is never left partial.

    The text goes to a new temporary file in the same directory, which then replaces the
    target in one ``os.replace`` step. If anything fails, the old file stays as it was
    and the temporary file is removed. A symlink is followed (its target is replaced,
    not the link), an existing file keeps its permission bits and, where the user may
    set it, its group (otherwise the group's rights are dropped; the temporary file is
    readable by its owner only until then; ACLs, extended attributes and the owner are
    not copied), and a read-only file is refused as ``open(path, "w")`` would refuse it.
    Unlike ``open``, it also needs write permission on the folder, for the temporary
    file and the replace step: a writable file in a folder you cannot write to is
    refused with ``PermissionError`` and left as it was (#295). A directory is refused
    with ``IsADirectoryError`` on every platform, and an empty path with
    ``FileNotFoundError``, as ``open`` gives. The paths ``open`` refuses although the
    file could be found another way are refused with an ``OSError`` too: a folder on the
    way that does not exist (``nope/../file`` with ``nope`` missing:
    ``FileNotFoundError``) and a trailing separator after a name that is no directory
    (``new.cbf/``: ``FileNotFoundError`` if it does not exist, ``NotADirectoryError`` if
    it is a file; Linux's ``open`` gives ``IsADirectoryError`` for both). The same holds
    for the text of each symbolic link on the way (a dangling ``link -> nope/../file``
    or ``link -> missing/``: ``FileNotFoundError``; Linux's ``open`` gives
    ``IsADirectoryError`` for the second, #289). Every ``OSError`` that
    ``write_text_atomic`` raises or re-raises names ``path`` as given, never the
    temporary file (#247, #255).

    A FIFO, a character device such as ``/dev/null``, and a path that names an
    open file descriptor (``/dev/stdout``, ``/dev/fd/N``, ``/proc/self/fd/N``, the paths
    of ``>(...)``) are written directly instead: replacing them would turn a pipe or
    device into a regular file, or replace the file the shell redirected to.

    Parameters
    ----------
    path : str or path-like
        Target file; it is overwritten.
    text : str
        The text. ``"\n"`` is written as is on every platform.

    Returns
    -------
    pathlib.Path
        ``path`` as a ``Path``.

    Raises
    ------
    OSError
        The file cannot be written; the subclass and ``errno`` are kept.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     target = write_text_atomic(Path(tmp) / "a.txt", "x = 1\n")
    ...     target.read_bytes()
    b'x = 1\n'
    """
    raw = os.fspath(path)  # Path() would drop a trailing slash
    if not raw:  # Path("") is the cwd, whose temporary file would go into its parent
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), raw)
    target = Path(path)
    try:
        mode = os.stat(raw).st_mode  # follows links, also /proc/self/fd/N on Linux
    except FileNotFoundError:
        # open() resolves the path as given; realpath below does not (#247)
        if target.name:  # not a root; that one is refused as a directory below
            _refuse_missing_folders(raw)
        mode = 0  # created below
    if stat.S_ISFIFO(mode) or stat.S_ISCHR(mode) or _names_a_descriptor(target):
        # no atomic replace: the reader gets the text as it is written. "a", not "w":
        # Linux reopens /dev/stdout with O_TRUNC, which would empty a ">>" file
        with _naming(raw), open(raw, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        return target
    real = Path(os.path.realpath(target))
    # before the temporary file: it would go into the parent. A root ("/", a drive
    # that does not exist) has no name for it, and with_name would raise ValueError
    if stat.S_ISDIR(mode) or not real.name:
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), raw)
    exists = stat.S_ISREG(mode)
    if exists and not os.access(real, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), raw)
    # at most 32 characters of the name: the whole name could exceed NAME_MAX (#230)
    # (32 characters are at most 128 UTF-8 bytes)
    temp = real.with_name(f".{real.name[:32]}.{secrets.token_hex(4)}.tmp")
    # an existing file's text never sits in a file that more users can read: owner
    # only until its group and mode are copied (#327); a new file gets open()'s mode
    bits = 0o600 if exists else 0o666
    # newline="\n": no "\r\n" on Windows (W9, pitfall 11); "x": never reuse a file
    with _naming(raw):
        handle = open(  # noqa: SIM115 (the with below closes it)
            temp,
            "x",
            encoding="utf-8",
            newline="\n",
            opener=lambda name, flags: os.open(name, flags, bits),
        )
    try:
        with _naming(raw):
            with handle:
                handle.write(text)
                if exists:
                    _copy_group_and_mode(handle.fileno(), os.stat(real))
            os.replace(temp, real)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return target


def _copy_group_and_mode(fd: int, old: os.stat_result) -> None:
    """Give the open temporary file ``fd`` the group and mode of the old file.

    By descriptor, not by path: after the file is closed, another user who may write
    to the folder could put a symlink in its place, and a call by path would change
    the link's target (#335). Without ``fchown`` (Windows) the group stays; without
    ``fchmod`` (Windows before Python 3.13) the owner-only mode stays.
    """
    if hasattr(os, "fchown"):
        # best effort: a group the user is not in is refused
        with contextlib.suppress(OSError):
            os.fchown(fd, -1, old.st_gid)
    if hasattr(os, "fchmod"):
        mode = stat.S_IMODE(old.st_mode)  # after fchown, which may clear bits
        if hasattr(os, "fchown") and os.fstat(fd).st_gid != old.st_gid:
            mode &= ~0o070  # the old group's rights must not go to another group
        os.fchmod(fd, mode)


def _refuse_missing_folders(raw: str) -> None:
    """Raise ``FileNotFoundError`` for ``raw`` if ``open(raw, "w")`` cannot create it.

    ``raw`` does not exist. The kernel resolves it and the text of each dangling
    link on the way as written, so ``nope/../file`` needs ``nope``, which
    ``realpath`` drops (#247, #289), and ``new.cbf/`` names a missing directory.
    """
    name = raw
    # 40 links at most, as Linux allows; os.stat in the caller already refused a loop
    for _ in range(40):
        if name.endswith(_SEPARATORS):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), raw)
        with _naming(raw):
            os.stat(os.path.dirname(name) or os.curdir)
        if not os.path.islink(name):
            return
        # the link's text relative to its folder as written: no normpath, keep ".."
        name = os.path.join(os.path.dirname(name), os.readlink(name))


@contextlib.contextmanager
def _naming(path: str) -> Iterator[None]:
    """Re-raise an ``OSError`` with ``path``, the path the caller passed (#255).

    The error of a temporary file or a parent folder then names that path, as
    ``open`` does, not a file the caller never asked for.
    """
    try:
        yield
    except OSError as exc:
        raise type(exc)(exc.errno, exc.strerror, path) from exc


def _names_a_descriptor(path: Path) -> bool:
    """Return whether ``path``, or a link on its way, names an open file descriptor."""
    if os.name != "posix":
        return False
    name = os.fspath(path)
    # each link of the chain, not only the end: realpath of a link to /dev/stdout is
    # /dev/fd/1 (macOS) or the file the shell redirected to (Linux), #232.
    # 40 links at most, as Linux allows; os.stat in the caller already refused a loop
    try:
        for _ in range(40):
            # the directory part as the kernel resolves it: ".." after a directory
            # link, a link d -> /dev/fd in d/1, and the "//" of //dev/stdout
            name = os.path.join(
                os.path.realpath(os.path.dirname(name)), os.path.basename(name)
            )
            if name in ("/dev/stdin", "/dev/stdout", "/dev/stderr") or (
                _DESCRIPTOR.match(name)
            ):
                return True
            name = os.path.join(os.path.dirname(name), os.readlink(name))
    # not a link (readlink), or realpath's getcwd after the cwd was deleted
    except OSError:
        return False
    return False
