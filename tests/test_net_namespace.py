#!/usr/bin/env python3

# Copyright (c) 2009, Giampaolo Rodola'. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be
# found in the LICENSE file.

"""Tests for net_namespace_snapshot() and the snapshot-aware
net_connections() APIs (Linux only).

The synthetic tests build a fake procfs tree (PIDs, ns/net identities,
fd symlinks and net/{tcp,udp} tables) so that multi-namespace
collection, generation changes and parse failures can be exercised
deterministically. The integration tests use the real /proc.
"""

import os
import shutil
import socket
from unittest import mock

import psutil
from psutil import LINUX

from . import PsutilTestCase
from . import create_sockets
from . import pytest
from . import retry_on_failure

pytestmark = pytest.mark.skipif(
    not LINUX, reason="net_namespace_snapshot() is Linux only"
)

TCP_HEADER = (
    "  sl  local_address rem_address   st tx_queue rx_queue tr "
    "tm->when retrnsmt   uid  timeout inode\n"
)
UDP_HEADER = (
    "  sl  local_address rem_address   st tx_queue rx_queue tr "
    "tm->when retrnsmt   uid  timeout inode ref pointer drops\n"
)


def tcp_content(rows):
    """*rows*: list of (laddr, raddr, status, inode)."""
    out = TCP_HEADER
    for i, (laddr, raddr, status, inode) in enumerate(rows):
        out += (
            f"{i:4d}: {laddr} {raddr} {status} 00000000:00000000 "
            f"00:00000000 00000000     0        0 {inode} 1 00000000 "
            "20 4 28 10 -1\n"
        )
    return out


def udp_content(rows):
    """*rows*: list of (laddr, raddr, inode)."""
    out = UDP_HEADER
    for i, (laddr, raddr, inode) in enumerate(rows):
        out += (
            f"{i:4d}: {laddr} {raddr} 07 00000000:00000000 "
            f"00:00000000 00000000     0        0 {inode} 1 00000000 0\n"
        )
    return out


def hexaddr(port):
    return f"0100007F:{port:04X}"


def anyaddr():
    return "00000000:0000"


def stat_content(pid, starttime, ppid=1):
    fields = ["0"] * 40
    fields[0] = "S"
    fields[1] = str(ppid)
    fields[19] = str(starttime)
    fields[36] = "0"
    return f"{pid} (proc{pid}) " + " ".join(fields) + "\n"


class _FakeProcfs:
    """Builds a fake procfs tree and patches ns/net stat() results.

    *procs* maps a PID to a dict with keys:
      start    -- starttime (ticks) written to /proc/<pid>/stat
      ns       -- (st_dev, st_ino) returned for /proc/<pid>/ns/net
      tcp      -- list of (laddr, raddr, status, inode)
      udp      -- list of (laddr, raddr, inode)
      fds      -- list of socket inodes exposed as /proc/<pid>/fd/<n>
    """

    def __init__(self, path, procs):
        self.path = path
        self.procs = procs
        self._write()

    def _write(self):
        os.makedirs(self.path, exist_ok=True)
        with open(os.path.join(self.path, "stat"), "w") as f:
            f.write("btime 1700000000\n")
        for pid, info in self.procs.items():
            pdir = os.path.join(self.path, str(pid))
            os.makedirs(os.path.join(pdir, "ns"), exist_ok=True)
            os.makedirs(os.path.join(pdir, "net"), exist_ok=True)
            os.makedirs(os.path.join(pdir, "fd"), exist_ok=True)
            with open(os.path.join(pdir, "stat"), "w") as f:
                f.write(stat_content(pid, info["start"]))
            with open(os.path.join(pdir, "ns", "net"), "w") as f:
                f.write("")
            with open(os.path.join(pdir, "net", "tcp"), "w") as f:
                f.write(tcp_content(info.get("tcp", [])))
            with open(os.path.join(pdir, "net", "udp"), "w") as f:
                f.write(udp_content(info.get("udp", [])))
            for fd, inode in enumerate(info.get("fds", [])):
                os.symlink(
                    f"socket:[{inode}]", os.path.join(pdir, "fd", str(fd))
                )

    def stat_patcher(self):
        fake = {pid: info["ns"] for pid, info in self.procs.items()}
        real_stat = os.stat

        def stat(path, *args, **kwargs):
            if isinstance(path, str) and path.endswith("/ns/net"):
                for pid, ns in fake.items():
                    if path.endswith(f"/{pid}/ns/net"):
                        return mock.Mock(st_dev=ns[0], st_ino=ns[1])
            return real_stat(path, *args, **kwargs)

        return mock.patch.object(os, "stat", stat)


class TestSnapshotSynthetic(PsutilTestCase):
    def setUp(self):
        self.tmp = self.get_testfn()
        os.makedirs(self.tmp)
        self.addCleanup(self._restore)

    def _restore(self):
        psutil.PROCFS_PATH = "/proc"
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _collect(self, procs, pids_override=None):
        fake = _FakeProcfs(self.tmp, procs)
        psutil.PROCFS_PATH = self.tmp
        with fake.stat_patcher():
            if pids_override is not None:
                with mock.patch.object(
                    psutil._psplatform, "pids", lambda: pids_override
                ):
                    return psutil.net_namespace_snapshot()
            return psutil.net_namespace_snapshot()

    # --- collection ---------------------------------------------------

    def test_basic_two_namespaces(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
            200: {
                "start": 200,
                "ns": (1, 222),
                "tcp": [],
                "udp": [(hexaddr(53), anyaddr(), 6000)],
                "fds": [6000],
            },
        }
        snap = self._collect(procs)
        assert snap.missing_namespaces == frozenset()
        assert snap.incomplete_pids == frozenset()
        rows = psutil.net_connections("inet4", snapshot=snap)
        assert len(rows) == 2
        namespaces = {ns for ns, _ in rows}
        assert namespaces == {(1, 111), (1, 222)}
        for ns, conn in rows:
            assert conn.pid in {100, 200}
            assert conn.fd >= 0
        # kind filtering
        tcp = psutil.net_connections("tcp4", snapshot=snap)
        udp = psutil.net_connections("udp4", snapshot=snap)
        assert all(c.type == socket.SOCK_STREAM for _, c in tcp)
        assert all(c.type == socket.SOCK_DGRAM for _, c in udp)

    def test_cross_namespace_holder(self):
        # inode 7000 is a TCP socket of namespace A but it is held by
        # a process living in namespace B.
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(81), anyaddr(), "0A", 7000)],
                "udp": [],
                "fds": [],
            },
            200: {
                "start": 200,
                "ns": (1, 222),
                "tcp": [],
                "udp": [],
                "fds": [7000],
            },
        }
        snap = self._collect(procs)
        rows = psutil.net_connections("inet4", snapshot=snap)
        assert len(rows) == 1
        assert rows[0][0] == (1, 111)
        assert rows[0][1].pid == 200
        assert rows[0][1].fd == 0
        # Process.net_connections() picks it up although the holder is
        # in another namespace.
        p200 = psutil.Process(200)
        sel = p200.net_connections("inet4", snapshot=snap)
        assert len(sel) == 1
        assert sel[0][0] == (1, 111)
        assert sel[0][1].fd == 0
        p100 = psutil.Process(100)
        assert p100.net_connections("inet4", snapshot=snap) == []

    def test_unattributed_rows(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [
                    (hexaddr(80), anyaddr(), "0A", 5000),
                    (hexaddr(81), anyaddr(), "0A", 0),
                ],
                "udp": [],
                "fds": [],
            },
        }
        snap = self._collect(procs)
        rows = psutil.net_connections("tcp4", snapshot=snap)
        assert len(rows) == 2
        for _, conn in rows:
            assert conn.pid is None
            assert conn.fd == -1

    def test_duplicate_inode_is_not_trusted(self):
        # The same non-zero inode appears in two namespaces: it cannot
        # be trusted and gets no owner.
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
            200: {
                "start": 200,
                "ns": (1, 222),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
        }
        snap = self._collect(procs)
        for _, conn in psutil.net_connections("inet4", snapshot=snap):
            assert conn.pid is None
            assert conn.fd == -1

    def test_zero_inode_is_not_trusted(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [],
                "udp": [(hexaddr(53), anyaddr(), 0)],
                "fds": [],
            },
        }
        snap = self._collect(procs)
        rows = psutil.net_connections("udp4", snapshot=snap)
        assert len(rows) == 1
        assert rows[0][1].pid is None
        assert rows[0][1].fd == -1

    def test_multiple_holders_one_row_each(self):
        # A socket shared by two processes (e.g. inherited across
        # fork) must yield one row per (pid, fd) holder.
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
            200: {
                "start": 200,
                "ns": (1, 111),
                "tcp": [],
                "udp": [],
                "fds": [5000],
            },
        }
        snap = self._collect(procs)
        rows = psutil.net_connections("tcp4", snapshot=snap)
        assert len(rows) == 2
        assert {(c.pid, c.fd) for _, c in rows} == {(100, 0), (200, 0)}
        # Each process selects only its own row.
        psutil.PROCFS_PATH = self.tmp
        p = psutil.Process(200)
        sel = p.net_connections("tcp4", snapshot=snap)
        assert len(sel) == 1
        # Process tuples carry no pid field, only the fd.
        assert sel[0][1].fd == 0

    def test_same_pid_two_fds_same_inode(self):
        # The same process holding the same socket via two fds gets two
        # rows, one per fd.
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000, 5000],
            },
        }
        snap = self._collect(procs)
        rows = psutil.net_connections("tcp4", snapshot=snap)
        assert len(rows) == 2
        assert {c.fd for _, c in rows} == {0, 1}
        assert {c.pid for _, c in rows} == {100}

    # --- missing namespaces -------------------------------------------

    def test_missing_namespace_when_both_tables_unreadable(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
        }
        fake = _FakeProcfs(self.tmp, procs)
        self.addCleanup(setattr, psutil, "PROCFS_PATH", "/proc")
        psutil.PROCFS_PATH = self.tmp
        real_open = open

        def open_mock(name, *args, **kwargs):
            if isinstance(name, str) and name.endswith(
                ("/net/tcp", "/net/udp")
            ):
                raise FileNotFoundError(name)
            return real_open(name, *args, **kwargs)

        with fake.stat_patcher(), mock.patch(
            "builtins.open", side_effect=open_mock
        ):
            snap = psutil.net_namespace_snapshot()
        assert snap.missing_namespaces == frozenset({(1, 111)})
        assert psutil.net_connections("inet4", snapshot=snap) == []

    def test_partial_tables_do_not_leak(self):
        # TCP is readable but UDP is not. The namespace is missing and
        # its (perfectly readable) TCP rows must not be delivered.
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [(hexaddr(53), anyaddr(), 6000)],
                "fds": [5000, 6000],
            },
        }
        fake = _FakeProcfs(self.tmp, procs)
        self.addCleanup(setattr, psutil, "PROCFS_PATH", "/proc")
        psutil.PROCFS_PATH = self.tmp
        real_open = open

        def open_mock(name, *args, **kwargs):
            if isinstance(name, str) and name.endswith("/net/udp"):
                raise PermissionError(name)
            return real_open(name, *args, **kwargs)

        with fake.stat_patcher(), mock.patch(
            "builtins.open", side_effect=open_mock
        ):
            snap = psutil.net_namespace_snapshot()
        assert snap.missing_namespaces == frozenset({(1, 111)})
        assert psutil.net_connections("inet4", snapshot=snap) == []

    def test_parse_failure_marks_namespace_missing(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
        }
        fake = _FakeProcfs(self.tmp, procs)
        # Corrupt the TCP table after the fixture was written.
        with open(os.path.join(self.tmp, "100", "net", "tcp"), "w") as f:
            f.write(TCP_HEADER + "garbage line\n")
        self.addCleanup(setattr, psutil, "PROCFS_PATH", "/proc")
        psutil.PROCFS_PATH = self.tmp
        with fake.stat_patcher():
            snap = psutil.net_namespace_snapshot()
        assert snap.missing_namespaces == frozenset({(1, 111)})
        assert psutil.net_connections("inet4", snapshot=snap) == []

    def test_fallback_to_other_representative(self):
        # Two processes share namespace (1, 111). The first one's UDP
        # table is unreadable, so its whole (TCP, UDP) pair is rejected
        # and the second representative supplies both tables. Tables of
        # the two attempts must not be mixed.
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [(hexaddr(53), anyaddr(), 6000)],
                "fds": [5000, 6000],
            },
            101: {
                "start": 101,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [(hexaddr(53), anyaddr(), 6000)],
                "fds": [5000, 6000],
            },
        }
        fake = _FakeProcfs(self.tmp, procs)
        psutil.PROCFS_PATH = self.tmp
        real_open = open

        def open_mock(name, *args, **kwargs):
            if (
                isinstance(name, str)
                and name.endswith("/net/udp")
                and "/100/" in name
            ):
                raise PermissionError(name)
            return real_open(name, *args, **kwargs)

        with fake.stat_patcher(), mock.patch(
            "builtins.open", side_effect=open_mock
        ):
            snap = psutil.net_namespace_snapshot()
        assert snap.missing_namespaces == frozenset()
        rows = psutil.net_connections("inet4", snapshot=snap)
        # Both owners are recorded, each socket exactly once.
        assert len(rows) == 4
        assert {c.pid for _, c in rows} == {100, 101}

    def test_no_mixing_across_representatives(self):
        # The first representative only manages to hand out its TCP
        # table; its UDP read fails. The second representative's UDP
        # table has different content. The delivered TCP+UDP pair must
        # come from the second representative only.
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [(hexaddr(53), anyaddr(), 6000)],
                "fds": [],
            },
            101: {
                "start": 101,
                "ns": (1, 111),
                "tcp": [(hexaddr(81), anyaddr(), "0A", 7000)],
                "udp": [(hexaddr(54), anyaddr(), 8000)],
                "fds": [],
            },
        }
        fake = _FakeProcfs(self.tmp, procs)
        psutil.PROCFS_PATH = self.tmp
        real_open = open

        def open_mock(name, *args, **kwargs):
            if (
                isinstance(name, str)
                and name.endswith("/net/udp")
                and "/100/" in name
            ):
                raise PermissionError(name)
            return real_open(name, *args, **kwargs)

        with fake.stat_patcher(), mock.patch(
            "builtins.open", side_effect=open_mock
        ):
            snap = psutil.net_namespace_snapshot()
        rows = psutil.net_connections("inet4", snapshot=snap)
        assert {(c.type, c.laddr.port) for _, c in rows} == {
            (socket.SOCK_STREAM, 81),
            (socket.SOCK_DGRAM, 54),
        }

    def test_incomplete_pid_fds_are_dropped(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
        }
        fake = _FakeProcfs(self.tmp, procs)
        psutil.PROCFS_PATH = self.tmp
        real_listdir = os.listdir

        def listdir(path):
            if isinstance(path, str) and path.endswith("/100/fd"):
                raise PermissionError(path)
            return real_listdir(path)

        with fake.stat_patcher(), mock.patch.object(os, "listdir", listdir):
            snap = psutil.net_namespace_snapshot()
        assert snap.incomplete_pids == frozenset({100})
        # The namespace is still collected because PID 100's generation
        # and namespace are known; only its fd attribution is dropped.
        assert snap.missing_namespaces == frozenset()
        rows = psutil.net_connections("inet4", snapshot=snap)
        assert len(rows) == 1
        assert rows[0][1].pid is None
        assert rows[0][1].fd == -1

    def test_generation_change_while_reading_fds(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
        }
        fake = _FakeProcfs(self.tmp, procs)
        self.addCleanup(setattr, psutil, "PROCFS_PATH", "/proc")
        psutil.PROCFS_PATH = self.tmp
        orig = psutil._pslinux._read_starttime
        state = {"n": 0}

        def flaky(procfs_path, pid):
            state["n"] += 1
            # first call: phase 1 identity, second call: fd re-validation
            if state["n"] >= 2:
                return orig(procfs_path, pid) + 999.0
            return orig(procfs_path, pid)

        with fake.stat_patcher(), mock.patch.object(
            psutil._pslinux, "_read_starttime", flaky
        ):
            snap = psutil.net_namespace_snapshot()
        assert 100 in snap.incomplete_pids
        # Its fd attribution is dropped and, because no representative
        # can be re-validated, the namespace is missing.
        assert snap.missing_namespaces == frozenset({(1, 111)})

    def test_unknown_namespace_pid_is_incomplete(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
        }
        fake = _FakeProcfs(self.tmp, procs)
        self.addCleanup(setattr, psutil, "PROCFS_PATH", "/proc")
        psutil.PROCFS_PATH = self.tmp
        real_stat = os.stat

        def stat(path, *args, **kwargs):
            if isinstance(path, str) and path.endswith("/100/ns/net"):
                raise FileNotFoundError(path)
            return real_stat(path, *args, **kwargs)

        with mock.patch.object(os, "stat", stat):
            snap = psutil.net_namespace_snapshot()
        assert snap.incomplete_pids == frozenset({100})
        # The namespace is unknown, hence it cannot be delivered.
        assert psutil.net_connections("inet4", snapshot=snap) == []

    # --- snapshot semantics -------------------------------------------

    def test_snapshot_is_stable_after_delivery(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
        }
        snap = self._collect(procs)
        before = psutil.net_connections("inet4", snapshot=snap)
        # Mutating the procfs and the PROCFS_PATH must not affect the
        # delivered snapshot.
        with open(os.path.join(self.tmp, "100", "net", "tcp"), "w") as f:
            f.write(TCP_HEADER)
        psutil.PROCFS_PATH = "/proc"
        after = psutil.net_connections("inet4", snapshot=snap)
        assert before == after

    def test_process_selection_uses_generation(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
        }
        fake = _FakeProcfs(self.tmp, procs)
        self.addCleanup(setattr, psutil, "PROCFS_PATH", "/proc")
        psutil.PROCFS_PATH = self.tmp
        with fake.stat_patcher():
            snap = psutil.net_namespace_snapshot()
            p = psutil.Process(100)
            assert p.net_connections("inet4", snapshot=snap) != []
            # Simulate a PID reuse: same PID, different start time.
            p._ident = (p.pid, p._ident[1] + 1.0)
            assert p.net_connections("inet4", snapshot=snap) == []

    def test_process_selection_uses_procfs_path(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [(hexaddr(80), anyaddr(), "0A", 5000)],
                "udp": [],
                "fds": [5000],
            },
        }
        fake = _FakeProcfs(self.tmp, procs)
        self.addCleanup(setattr, psutil, "PROCFS_PATH", "/proc")
        psutil.PROCFS_PATH = self.tmp
        with fake.stat_patcher():
            snap = psutil.net_namespace_snapshot()
        # A Process created from a different procfs source must not
        # match the snapshot rows.
        psutil.PROCFS_PATH = "/proc"
        p = psutil.Process(os.getpid())
        assert p.net_connections("inet4", snapshot=snap) == []

    # --- argument validation ------------------------------------------

    def test_bad_kind_with_snapshot(self):
        procs = {
            100: {
                "start": 100,
                "ns": (1, 111),
                "tcp": [],
                "udp": [],
                "fds": [],
            },
        }
        fake = _FakeProcfs(self.tmp, procs)
        psutil.PROCFS_PATH = self.tmp
        with fake.stat_patcher():
            snap = psutil.net_namespace_snapshot()
            p = psutil.Process(100)
        for kind in ["inet", "inet6", "tcp", "udp", "all", "unix", "???"]:
            with self.subTest(kind=kind):
                with pytest.raises(ValueError):
                    psutil.net_connections(kind, snapshot=snap)
                with pytest.raises(ValueError):
                    p.net_connections(kind, snapshot=snap)

    def test_bad_snapshot_value(self):
        for value in [1, "x", object(), [], {}]:
            with self.subTest(value=value):
                with pytest.raises(ValueError):
                    psutil.net_connections("inet4", snapshot=value)
                with pytest.raises(ValueError):
                    psutil.Process().net_connections(
                        "inet4", snapshot=value
                    )

    def test_snapshot_not_available_off_linux(self):
        with mock.patch.object(psutil, "LINUX", False):
            with pytest.raises(NotImplementedError):
                psutil.net_namespace_snapshot()
            with pytest.raises(NotImplementedError):
                psutil.net_connections("inet4", snapshot=object())
            with pytest.raises(NotImplementedError):
                psutil.Process().net_connections("inet4", snapshot=object())

    def test_none_snapshot_keeps_legacy_behavior(self):
        assert psutil.net_connections("inet4", snapshot=None) == (
            psutil.net_connections("inet4")
        )


class TestSnapshotIntegration(PsutilTestCase):
    """Exercise the snapshot against the real /proc."""

    @retry_on_failure()
    def test_self_sockets(self):
        before = psutil.Process().net_connections("inet4")
        with create_sockets():
            snap = psutil.net_namespace_snapshot()
            assert isinstance(snap.missing_namespaces, frozenset)
            assert isinstance(snap.incomplete_pids, frozenset)
            rows = psutil.net_connections("inet4", snapshot=snap)
            for _, conn in rows:
                assert conn.family == socket.AF_INET
                assert conn.type in {socket.SOCK_STREAM, socket.SOCK_DGRAM}
            own = [
                r for r in rows if r[1].pid == os.getpid()
            ]
            assert own
            # Every socket of this process must be found in the snapshot.
            own_laddrs = {(c.type, c.laddr) for _, c in own}
            for conn in psutil.Process().net_connections("inet4"):
                if conn.fd == -1:
                    continue
                assert (conn.type, conn.laddr) in own_laddrs
            # Filtered kinds
            tcp = psutil.net_connections("tcp4", snapshot=snap)
            udp = psutil.net_connections("udp4", snapshot=snap)
            assert all(c.type == socket.SOCK_STREAM for _, c in tcp)
            assert all(c.type == socket.SOCK_DGRAM for _, c in udp)
            assert len(tcp) + len(udp) == len(rows)
        assert psutil.Process().net_connections("inet4") == before

    @retry_on_failure()
    def test_process_snapshot_matches_live(self):
        with create_sockets():
            snap = psutil.net_namespace_snapshot()
            p = psutil.Process()
            live = p.net_connections("inet4")
            snap_cons = p.net_connections("inet4", snapshot=snap)
            live_set = {
                (c.fd, c.family, c.type, c.laddr, c.raddr, c.status)
                for c in live
                if c.fd != -1
            }
            snap_set = {
                (c.fd, c.family, c.type, c.laddr, c.raddr, c.status)
                for _, c in snap_cons
            }
            assert live_set <= snap_set
            for ns, conn in snap_cons:
                assert isinstance(ns, tuple) and len(ns) == 2

    def test_own_namespace_is_present(self):
        snap = psutil.net_namespace_snapshot()
        st = os.stat(f"/proc/{os.getpid()}/ns/net")
        own = (st.st_dev, st.st_ino)
        # If our own namespace could be collected it must appear; if it
        # could not, it must be reported as missing instead.
        rows = psutil.net_connections("inet4", snapshot=snap)
        assert own in snap.missing_namespaces or any(
            ns == own for ns, _ in rows
        )


class TestProcessNetConnectionsLegacy(PsutilTestCase):
    def test_snapshot_keyword_default(self):
        # The new keyword defaults to None and preserves old results.
        p = psutil.Process()
        assert p.net_connections("inet4") == p.net_connections(
            "inet4", snapshot=None
        )
