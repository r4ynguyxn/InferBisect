"""Windows-only managed process with suspended creation and kill-on-close Job Object.

The suspended child cannot create descendants before assignment. If the controller
crashes between CreateProcess and AssignProcessToJobObject, a suspended orphan may
remain; the child has not executed user code in that window.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
from ctypes import wintypes
from pathlib import Path
from typing import BinaryIO, Mapping

if sys.platform == "win32":
    import _winapi
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    HANDLE = wintypes.HANDLE
    DWORD = wintypes.DWORD
    SIZE_T = ctypes.c_size_t
    ULONG_PTR = ctypes.c_size_t

    class BasicLimit(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", DWORD),
            ("MinimumWorkingSetSize", SIZE_T),
            ("MaximumWorkingSetSize", SIZE_T),
            ("ActiveProcessLimit", DWORD),
            ("Affinity", ULONG_PTR),
            ("PriorityClass", DWORD),
            ("SchedulingClass", DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [
            (name, ctypes.c_uint64)
            for name in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        ]

    class ExtendedLimit(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimit),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", SIZE_T),
            ("JobMemoryLimit", SIZE_T),
            ("PeakProcessMemoryUsed", SIZE_T),
            ("PeakJobMemoryUsed", SIZE_T),
        ]

    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = HANDLE
    kernel.SetInformationJobObject.argtypes = [HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.AssignProcessToJobObject.argtypes = [HANDLE, HANDLE]
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.IsProcessInJob.argtypes = [HANDLE, HANDLE, ctypes.POINTER(wintypes.BOOL)]
    kernel.IsProcessInJob.restype = wintypes.BOOL
    kernel.TerminateJobObject.argtypes = [HANDLE, wintypes.UINT]
    kernel.TerminateJobObject.restype = wintypes.BOOL
    kernel.ResumeThread.argtypes = [HANDLE]
    kernel.ResumeThread.restype = DWORD
    kernel.WaitForSingleObject.argtypes = [HANDLE, DWORD]
    kernel.WaitForSingleObject.restype = DWORD
    kernel.GetExitCodeProcess.argtypes = [HANDLE, ctypes.POINTER(DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL

_launch_lock = threading.Lock()
KILL_ON_CLOSE = 0x2000
WAIT_TIMEOUT = 258
CREATE_SUSPENDED = 0x00000004
CREATE_NO_WINDOW = 0x08000000
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
CREATE_UNICODE_ENVIRONMENT = 0x00000400


def _winerror(stage: str) -> OSError:
    return OSError(f"{stage}: WinError {ctypes.get_last_error()}")


def _assign(job: int, process_handle: int) -> bool:
    return bool(kernel.AssignProcessToJobObject(HANDLE(job), HANDLE(process_handle)))


class ManagedProcess:
    def __init__(self, pid: int, process_handle: int, job_handle: int) -> None:
        self.pid = pid
        self._process = process_handle
        self._job = job_handle
        self._closed = False
        self.returncode: int | None = None

    @classmethod
    def start(
        cls,
        args: list[str],
        cwd: Path,
        env: Mapping[str, str],
        stdout: BinaryIO,
        stderr: BinaryIO,
    ) -> ManagedProcess:
        if sys.platform != "win32":
            raise OSError("WINDOWS_JOB_UNSUPPORTED")
        if not args or not Path(args[0]).is_absolute():
            raise ValueError("absolute executable path required")
        job = kernel.CreateJobObjectW(None, None)
        if not job:
            raise _winerror("CreateJobObjectW")
        job_value = int(job)
        process_handle: int | None = None
        thread_handle: int | None = None
        try:
            limit = ExtendedLimit()
            limit.BasicLimitInformation.LimitFlags = KILL_ON_CLOSE
            if not kernel.SetInformationJobObject(
                job, 9, ctypes.byref(limit), ctypes.sizeof(limit)
            ):
                raise _winerror("SetInformationJobObject")
            with open(os.devnull, "rb") as stdin:
                handles = [msvcrt.get_osfhandle(f.fileno()) for f in (stdin, stdout, stderr)]
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESTDHANDLES
                si.hStdInput, si.hStdOutput, si.hStdError = handles
                si.lpAttributeList = {"handle_list": handles}
                flags = (
                    CREATE_SUSPENDED
                    | CREATE_NO_WINDOW
                    | EXTENDED_STARTUPINFO_PRESENT
                    | CREATE_UNICODE_ENVIRONMENT
                )
                with _launch_lock:
                    previous = [os.get_handle_inheritable(h) for h in handles]
                    try:
                        for handle in handles:
                            os.set_handle_inheritable(handle, True)
                        hp, ht, pid, _ = _winapi.CreateProcess(
                            args[0],
                            subprocess.list2cmdline(args),
                            None,
                            None,
                            True,
                            flags,
                            dict(env),
                            str(cwd),
                            si,
                        )
                    finally:
                        for handle, state in zip(handles, previous):
                            os.set_handle_inheritable(handle, state)
                process_handle, thread_handle = int(hp), int(ht)
            if not _assign(job_value, process_handle):
                raise _winerror("AssignProcessToJobObject")
            assigned = wintypes.BOOL()
            if not kernel.IsProcessInJob(HANDLE(process_handle), job, ctypes.byref(assigned)):
                raise _winerror("IsProcessInJob")
            if not assigned.value:
                raise OSError("JOB_ASSIGNMENT_NOT_CONFIRMED")
            if kernel.ResumeThread(HANDLE(thread_handle)) == 0xFFFFFFFF:
                raise OSError("ResumeThread failed")
            kernel.CloseHandle(HANDLE(thread_handle))
            thread_handle = None
            return cls(pid, process_handle, job_value)
        except BaseException:
            if process_handle is not None:
                _winapi.TerminateProcess(process_handle, 1)
                kernel.WaitForSingleObject(HANDLE(process_handle), 5000)
                kernel.CloseHandle(HANDLE(process_handle))
            if thread_handle is not None:
                kernel.CloseHandle(HANDLE(thread_handle))
            kernel.CloseHandle(HANDLE(job_value))
            raise

    def poll(self) -> int | None:
        if self._closed:
            return self.returncode
        code = kernel.WaitForSingleObject(HANDLE(self._process), 0)
        if code == WAIT_TIMEOUT:
            return None
        if code != 0:
            raise _winerror("WaitForSingleObject")
        exit_code = DWORD()
        if not kernel.GetExitCodeProcess(HANDLE(self._process), ctypes.byref(exit_code)):
            raise _winerror("GetExitCodeProcess")
        self.returncode = int(exit_code.value)
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self._closed:
            raise RuntimeError("process handle closed")
        ms = 0xFFFFFFFF if timeout is None else max(0, min(int(timeout * 1000), 0xFFFFFFFE))
        code = kernel.WaitForSingleObject(HANDLE(self._process), ms)
        if code == WAIT_TIMEOUT:
            raise TimeoutError("managed process wait timeout")
        result = self.poll()
        if result is None:
            raise _winerror("WaitForSingleObject")
        return result

    def terminate(self) -> None:
        if not self._closed and self.poll() is None:
            if not kernel.TerminateJobObject(HANDLE(self._job), 1):
                raise _winerror("TerminateJobObject")

    def kill(self) -> None:
        self.terminate()

    def stop(self) -> int | None:
        if not self._closed:
            try:
                if self.poll() is None:
                    self.terminate()
                return self.wait(5)
            except TimeoutError:
                return None
            finally:
                self.close()
        return None

    def close(self) -> None:
        if not self._closed:
            kernel.CloseHandle(HANDLE(self._job))
            kernel.CloseHandle(HANDLE(self._process))
            self._closed = True

    def __enter__(self) -> ManagedProcess:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
