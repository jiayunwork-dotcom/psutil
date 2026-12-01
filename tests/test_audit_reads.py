#!/usr/bin/env python3

# Copyright (c) 2009, Giampaolo Rodola'. All rights reserved.
# Use of this source code is governed by a BSD-style license that can be
# found in the LICENSE file.

"""Tests for the identity-audited read mode:

  * Process.audit_reads()
  * Process.as_dict(...) under audit
  * psutil.process_iter(audit=True)

The audit mode binds the four read-only getters (exe, cmdline, uids,
open_files) to the exact process a Process instance was created for,
identified by (PID, start time since boot), and detects PID reuse /
disappearance via pre/post read identity checks.
"""

import os
import threading
from unittest import mock

import psutil
from psutil import LINUX
from psutil import AccessDenied
from psutil import NoSuchProcess
from psutil import ZombieProcess
from psutil._pslinux import Process as LinuxProcess

from . import PsutilTestCase
from . import pytest

pytestmark = pytest.mark.skipif(
    not LINUX, reason="audit_reads() is implemented on Linux only"
)

AUDIT_ATTRS = ["exe", "cmdline", "uids", "open_files"]


class TestAuditReads(PsutilTestCase):
    def setUp(self):
        self.subp = self.spawn_subproc()
        self.p = psutil.Process(self.subp.pid)

    def tearDown(self):
        try:
            self.subp.kill()
            self.subp.wait(timeout=5)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # happy path
    # ------------------------------------------------------------------

    def test_audited_reads_match_normal(self):
        exe = self.p.exe()
        cmdline = self.p.cmdline()
        uids = self.p.uids()
        open_files = self.p.open_files()
        with self.p.audit_reads():
            assert self.p.exe() == exe
            assert self.p.cmdline() == cmdline
            assert self.p.uids() == uids
            assert sorted(self.p.open_files()) == sorted(open_files)

    def test_audited_as_dict(self):
        with self.p.audit_reads():
            d = self.p.as_dict(attrs=AUDIT_ATTRS)
        assert set(d) == set(AUDIT_ATTRS)
        assert isinstance(d["exe"], str)
        assert isinstance(d["cmdline"], list)
        assert d["uids"].real == self.p.uids().real
        assert isinstance(d["open_files"], list)

    def test_audited_as_dict_tuple_attrs(self):
        with self.p.audit_reads():
            d = self.p.as_dict(("exe", "uids"))
        assert set(d) == {"exe", "uids"}

    def test_audit_context_is_reusable_and_cleans_up(self):
        for _ in range(3):
            with self.p.audit_reads():
                assert self.p.cmdline()
            assert not hasattr(self.p._audit_tls, "stack")
        # normal (non-audited) calls keep working afterwards
        assert self.p.name()

    def test_session_released_on_exception(self):
        with pytest.raises(NoSuchProcess):
            with self.p.audit_reads():
                with mock.patch.object(
                    LinuxProcess, "audit_starttime",
                    side_effect=NoSuchProcess(self.p.pid),
                ):
                    self.p.cmdline()
        assert not hasattr(self.p._audit_tls, "stack")

    # ------------------------------------------------------------------
    # argument validation
    # ------------------------------------------------------------------

    def test_as_dict_bad_attrs_raises_value_error(self):
        bad_attrs = [
            None, [], (), ["name"], ["pid"], ["exe", "name"], "exe",
            {"exe"}, frozenset({"exe"}), [1], ("uids", 3), [b"exe"],
        ]
        for attrs in bad_attrs:
            with self.subTest(attrs=attrs):
                with self.p.audit_reads():
                    with pytest.raises(ValueError):
                        self.p.as_dict(attrs=attrs)

    def test_process_iter_bad_audit_type(self):
        for audit in [1, 0, 2, "True", "yes", None, [], ()]:
            with self.subTest(audit=audit):
                with pytest.raises(ValueError):
                    psutil.process_iter(audit=audit)

    def test_process_iter_audit_bad_attrs(self):
        for attrs in [None, [], (), ["name"], {"exe"}]:
            with self.subTest(attrs=attrs):
                with pytest.raises(ValueError):
                    psutil.process_iter(audit=True, attrs=attrs)

    def test_audit_not_available_off_linux(self):
        with mock.patch.object(psutil, "LINUX", False):
            with pytest.raises(NotImplementedError):
                self.p.audit_reads()
            with pytest.raises(NotImplementedError):
                psutil.process_iter(audit=True, attrs=["exe"])
            # audit=False keeps the historical behavior
            it = psutil.process_iter()
            assert hasattr(it, "__next__")

    # ------------------------------------------------------------------
    # identity checks
    # ------------------------------------------------------------------

    def test_dead_process_at_entry(self):
        subp = self.spawn_subproc()
        pid = subp.pid
        subp.kill()
        subp.wait(timeout=5)
        with pytest.raises(NoSuchProcess):
            psutil.Process(pid)
        # A stale wrapper (e.g. Popen with _ignore_nsp) must also fail
        # at audit entry.
        stale = psutil.Process.__new__(psutil.Process)
        stale._init(pid, _ignore_nsp=True)
        with pytest.raises(NoSuchProcess):
            with stale.audit_reads():
                stale.cmdline()
        assert not hasattr(stale._audit_tls, "stack")

    def test_identity_mismatch_at_entry_is_nsp(self):
        # Mimic tests/test_process.py::test_reused_pid: the Process
        # was created for a process whose start time no longer matches.
        self.p._ident = (self.p.pid, self.p._ident[1] + 1000.0)
        with pytest.raises(NoSuchProcess):
            with self.p.audit_reads():
                self.p.cmdline()
        assert not hasattr(self.p._audit_tls, "stack")

    def test_replacement_detected_after_read(self):
        orig = LinuxProcess.audit_starttime
        state = {"n": 0}

        def flaky(self):
            state["n"] += 1
            if state["n"] >= 2:  # pre-read check passed, post fails
                return orig(self) + 999.0
            return orig(self)

        with mock.patch.object(LinuxProcess, "audit_starttime", flaky):
            with self.p.audit_reads():
                with pytest.raises(NoSuchProcess):
                    self.p.cmdline()

    def test_as_dict_discards_whole_dict_on_replacement(self):
        orig = LinuxProcess.audit_starttime
        state = {"n": 0}

        def flaky(self):
            state["n"] += 1
            if state["n"] >= 3:  # entry + pre-field1 + post-field1
                raise NoSuchProcess(self.pid, self._name)
            return orig(self)

        with mock.patch.object(LinuxProcess, "audit_starttime", flaky):
            with self.p.audit_reads():
                with pytest.raises(NoSuchProcess):
                    self.p.as_dict(attrs=AUDIT_ATTRS)

    def test_identity_access_denied_propagates(self):
        # At entry.
        with mock.patch.object(
            LinuxProcess, "audit_starttime",
            side_effect=AccessDenied(self.p.pid),
        ):
            with pytest.raises(AccessDenied):
                with self.p.audit_reads():
                    pass
        assert not hasattr(self.p._audit_tls, "stack")

        # Mid-batch, inside as_dict: must not be backfilled by ad_value.
        orig = LinuxProcess.audit_starttime
        state = {"n": 0}

        def flaky_ad(platform_proc):
            state["n"] += 1
            if state["n"] == 1:
                return orig(platform_proc)
            raise AccessDenied(platform_proc.pid, platform_proc._name)

        with mock.patch.object(LinuxProcess, "audit_starttime", flaky_ad):
            with self.p.audit_reads():
                with pytest.raises(AccessDenied):
                    self.p.as_dict(attrs=["exe", "cmdline"], ad_value="AD")
                with pytest.raises(AccessDenied):
                    self.p.cmdline()

    # ------------------------------------------------------------------
    # field-level error handling / ad_value
    # ------------------------------------------------------------------

    def test_field_access_denied_single_call_propagates(self):
        with mock.patch.object(
            LinuxProcess, "audit_uids",
            side_effect=AccessDenied(self.p.pid),
        ):
            with self.p.audit_reads():
                with pytest.raises(AccessDenied):
                    self.p.uids()

    def test_as_dict_ad_value_backfill(self):
        with mock.patch.object(
            LinuxProcess, "audit_uids",
            side_effect=AccessDenied(self.p.pid),
        ):
            with self.p.audit_reads():
                d = self.p.as_dict(
                    attrs=["exe", "uids"], ad_value="AD_VALUE"
                )
        assert d["uids"] == "AD_VALUE"
        assert isinstance(d["exe"], str)

    def test_as_dict_zombie_backfill(self):
        with mock.patch.object(
            LinuxProcess, "cmdline",
            side_effect=ZombieProcess(self.p.pid),
        ):
            with self.p.audit_reads():
                d = self.p.as_dict(
                    attrs=["cmdline", "exe"], ad_value=0
                )
        assert d["cmdline"] == 0
        assert isinstance(d["exe"], str)

    # ------------------------------------------------------------------
    # cache isolation
    # ------------------------------------------------------------------

    def test_outer_oneshot_cache_not_used(self):
        real_uids = self.p.uids()
        sentinel = psutil._ntuples.puids(4321, 4321, 4321)
        with self.p.oneshot():
            assert self.p.uids() == real_uids  # populate caches
            with self.p.audit_reads():
                with mock.patch.object(
                    LinuxProcess, "audit_uids", return_value=sentinel
                ):
                    assert self.p.uids() == sentinel
                    d = self.p.as_dict(attrs=["uids"])
                    assert d["uids"] == sentinel
            # Outer oneshot cache is untouched and still serves.
            assert self.p.uids() == real_uids
        assert not hasattr(self.p, "_cache")

    def test_exe_instance_cache_bypassed(self):
        real_exe = self.p.exe()
        assert self.p._exe == real_exe
        with self.p.audit_reads():
            with mock.patch.object(
                LinuxProcess, "exe", return_value="/fake/audit/exe"
            ):
                assert self.p.exe() == "/fake/audit/exe"
        # The pre-audit cached value is still returned afterwards.
        assert self.p.exe() == real_exe

    # ------------------------------------------------------------------
    # nesting and concurrency
    # ------------------------------------------------------------------

    def test_nested_audit_reuses_identity(self):
        orig_ident = self.p._ident
        with self.p.audit_reads():
            # Mutating the wrapper identity after the outer session
            # bound it must not affect nested audits.
            self.p._ident = (self.p.pid, orig_ident[1] + 99999.0)
            with self.p.audit_reads():
                assert self.p.cmdline() == psutil.Process(
                    self.p.pid
                ).cmdline()
                d = self.p.as_dict(attrs=["exe"])
                assert d["exe"]
            assert len(self.p._audit_tls.stack) == 1
        assert not hasattr(self.p._audit_tls, "stack")

    def test_concurrent_audits_same_process(self):
        p = psutil.Process()
        errors = []
        barrier = threading.Barrier(8)

        def worker():
            try:
                barrier.wait()
                for _ in range(20):
                    with p.audit_reads():
                        a = p.cmdline()
                        b = p.uids()
                        d = p.as_dict(attrs=AUDIT_ATTRS)
                        assert d["cmdline"] == a
                        assert d["uids"] == b
            except Exception as err:  # noqa: BLE001
                errors.append(err)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        assert not hasattr(p._audit_tls, "stack")

    def test_concurrent_audit_sessions_clean_up_independently(self):
        p = psutil.Process()
        errors = []
        entered = threading.Event()
        release = threading.Event()

        def holder():
            try:
                with p.audit_reads():
                    entered.set()
                    assert release.wait(5)
                    p.cmdline()
            except Exception as err:  # noqa: BLE001
                errors.append(err)

        t1 = threading.Thread(target=holder)
        t2 = threading.Thread(target=holder)
        t1.start()
        t2.start()
        assert entered.wait(2)
        release.set()
        t1.join(5)
        t2.join(5)
        assert not t1.is_alive() and not t2.is_alive()
        assert not errors, errors

    # ------------------------------------------------------------------
    # process_iter(audit=True)
    # ------------------------------------------------------------------

    def test_process_iter_audit_rows(self):
        rows = list(
            psutil.process_iter(audit=True, attrs=AUDIT_ATTRS)
        )
        assert rows
        pids = [r.pid for r in rows]
        assert pids == sorted(pids)
        assert len(pids) == len(set(pids))
        assert len(rows) == len(psutil.pids())
        self_row = [r for r in rows if r.pid == os.getpid()]
        assert len(self_row) == 1
        info = self_row[0].info
        assert set(info) == set(AUDIT_ATTRS)
        assert info["uids"] == psutil.Process().uids()
        # Audit rows are fresh objects not shared with the _pmap cache.
        for r in rows:
            cached = psutil._pmap.get(r.pid)
            assert cached is None or cached is not r

    def test_process_iter_audit_ad_value(self):
        rows = list(
            psutil.process_iter(
                audit=True, attrs=["exe", "cmdline"], ad_value="X"
            )
        )
        assert rows
        assert all(set(r.info) == {"exe", "cmdline"} for r in rows)

    def test_delivered_info_not_mutated_by_later_scans(self):
        rows = list(
            psutil.process_iter(audit=True, attrs=AUDIT_ATTRS)
        )
        target = next(r for r in rows if r.pid == os.getpid())
        snapshot = dict(target.info)
        list(psutil.process_iter(attrs=["name", "exe"]))
        list(psutil.process_iter(audit=True, attrs=["exe", "cmdline"]))
        assert target.info == snapshot

    def test_close_audit_iterator_does_not_affect_others(self):
        it = psutil.process_iter(audit=True, attrs=["exe"])
        next(it)
        it.close()
        assert list(psutil.process_iter(audit=True, attrs=["cmdline"]))
        assert list(psutil.process_iter(attrs=["name"]))
        psutil.process_iter.cache_clear()

    def test_audit_iter_skips_replaced_pid_and_next_round_sees_it(self):
        target = self.subp.pid
        orig_pids = psutil._psplatform.pids
        orig_st = LinuxProcess.audit_starttime
        state = {"replace_once": True}

        def patched_pids():
            return sorted(set(orig_pids() + [target]))

        def patched_st(self):
            if self.pid == target and state["replace_once"]:
                return orig_st(self) + 777.0
            return orig_st(self)

        with mock.patch.object(psutil._psplatform, "pids", patched_pids), \
                mock.patch.object(LinuxProcess, "audit_starttime", patched_st):
            round1 = list(
                psutil.process_iter(audit=True, attrs=AUDIT_ATTRS)
            )
            assert all(r.pid != target for r in round1)
            state["replace_once"] = False
            round2 = list(
                psutil.process_iter(audit=True, attrs=AUDIT_ATTRS)
            )
            assert any(r.pid == target for r in round2)

    def test_audit_iter_skips_dead_pid(self):
        subp = self.spawn_subproc()
        pid = subp.pid
        subp.kill()
        subp.wait(timeout=5)
        orig_pids = psutil._psplatform.pids
        with mock.patch.object(
            psutil._psplatform, "pids",
            lambda: sorted(set(orig_pids() + [pid])),
        ):
            rows = list(psutil.process_iter(audit=True, attrs=["exe"]))
        assert all(r.pid != pid for r in rows)

    def test_classic_process_iter_unchanged(self):
        rows = list(psutil.process_iter(attrs=["name"]))
        assert rows
        assert all(hasattr(r, "info") and "name" in r.info for r in rows)
        assert psutil._pmap
        psutil.process_iter.cache_clear()
        assert psutil._pmap == {}
