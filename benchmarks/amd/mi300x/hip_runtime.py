#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Guarded ROCm HIP runtime wrapper and device discovery for AMD08 MI300X qualification.

Uses only ABI-stable C entry points in `libamdhip64.so` (zero C struct/enum ABI assumptions)
paired with the host-compiled `hip_probe` helper (and `rocminfo` fallback) for device and
post-load kernel attribute inspection. Exposes a clean `HipBackend` interface so the entire
guarded execution, canary validation, lifecycle cleanup, and timing pipeline is unit-testable
offline without a physical GPU.
"""

from __future__ import annotations

import ctypes as c
import json
import platform
import re
import shutil
import struct
import subprocess
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

GUARD_BYTES = 256
GUARD_BYTE = 0xA5
POISON_BYTE = 0x5A
GUARD_PATTERN = bytes([GUARD_BYTE]) * GUARD_BYTES


class HipRuntimeError(RuntimeError):
    """Structured HIP error carrying the stable pipeline stage name."""

    def __init__(self, stage: str, message: str, hip_code: Optional[int] = None) -> None:
        super().__init__(f"[{stage}] {message}")
        self.stage = stage
        self.message = message
        self.hip_code = hip_code


@dataclass
class DeviceInfo:
    device_id: int
    device_count: int
    name: str
    gcn_arch_name: str
    pci_bus_id: str
    warp_size: int
    max_threads_per_block: int
    shared_mem_per_block: int
    multi_processor_count: int
    total_global_mem: int
    ecc_enabled: bool
    hip_runtime_version: int
    hip_driver_version: int
    rocm_version: str = "unknown"
    kernel_release: str = ""
    amdgpu_driver_version: str = "unknown"
    probe_source: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FuncAttributes:
    max_threads_per_block: int
    shared_size_bytes: int
    local_size_bytes: int
    num_regs: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TimingStats:
    batches: int
    launches_per_batch: int
    warmup_launches: int
    gpu_median_us: float
    gpu_p95_us: float
    gpu_min_us: float
    gpu_max_us: float
    host_wall_median_us: float
    effective_gb_s: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GuardedRunResult:
    ok: bool
    last_ok_stage: str
    failed_stage: Optional[str] = None
    error: Optional[str] = None
    guards_ok: bool = False
    input_preserved: bool = False
    first_mismatch: Optional[Dict[str, Any]] = None
    func_attrs: Optional[FuncAttributes] = None
    timing: Optional[TimingStats] = None
    cleanup_errors: List[str] = field(default_factory=list)
    load_time_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


class HipBackend(Protocol):
    """Minimal HIP driver abstraction implemented by both `CtypesHipBackend` and offline mocks."""

    def init(self) -> None: ...
    def set_device(self, device_id: int) -> None: ...
    def discover_device(self, device_id: int) -> DeviceInfo: ...
    def probe_func_attrs(self, device_id: int, hsaco_path: Path, entry: str) -> Optional[FuncAttributes]: ...
    def module_load(self, hsaco_path: Path) -> int: ...
    def module_load_data(self, image_bytes: bytes) -> int: ...
    def module_unload(self, module_handle: int) -> None: ...
    def module_get_function(self, module_handle: int, entry: str) -> int: ...
    def stream_create(self) -> int: ...
    def stream_synchronize(self, stream_handle: int) -> None: ...
    def stream_destroy(self, stream_handle: int) -> None: ...
    def malloc(self, nbytes: int) -> int: ...
    def free(self, ptr: int) -> None: ...
    def memcpy_htod(self, dst_ptr: int, data: bytes) -> None: ...
    def memcpy_dtoh(self, src_ptr: int, nbytes: int) -> bytes: ...
    def launch_kernel(
        self,
        func_handle: int,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        shared_bytes: int,
        stream_handle: int,
        arg_ptrs: Sequence[int],
    ) -> None: ...
    def device_synchronize(self) -> None: ...
    def check_last_error(self) -> None: ...
    def event_create(self) -> int: ...
    def event_destroy(self, event_handle: int) -> None: ...
    def event_record(self, event_handle: int, stream_handle: int) -> None: ...
    def event_synchronize(self, event_handle: int) -> None: ...
    def event_elapsed_ms(self, start_handle: int, stop_handle: int) -> float: ...


def read_host_rocm_metadata() -> Tuple[str, str, str]:
    """Reads ROCm version, Linux kernel release, and amdgpu driver version if available."""
    rocm_ver = "unknown"
    for p in (Path("/opt/rocm/.info/version"), Path("/opt/rocm/.info/version-dev")):
        if p.exists():
            rocm_ver = p.read_text(encoding="utf-8", errors="replace").strip()
            break
    kernel_rel = platform.release()
    amdgpu_ver = "unknown"
    mod_ver = Path("/sys/module/amdgpu/version")
    if mod_ver.exists():
        amdgpu_ver = mod_ver.read_text(encoding="utf-8", errors="replace").strip()
    return rocm_ver, kernel_rel, amdgpu_ver


def parse_rocminfo_gpu(text: str, device_id: int) -> Optional[Dict[str, Any]]:
    """Extracts GPU agent properties from `rocminfo` output as an independent check/fallback."""
    agents: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if re.match(r"^Agent\s+\d+$", line):
            if cur is not None and cur.get("device_type") == "GPU":
                agents.append(cur)
            cur = {}
            continue
        if cur is None:
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k == "Device Type":
                cur["device_type"] = v
            elif k == "Name" and "gcn_arch_name" not in cur:
                cur["gcn_arch_name"] = v
            elif k == "Marketing Name":
                cur["name"] = v
            elif k == "Wavefront Size":
                m = re.match(r"(\d+)", v)
                if m:
                    cur["warp_size"] = int(m.group(1))
            elif k == "Compute Unit":
                m = re.match(r"(\d+)", v)
                if m:
                    cur["multi_processor_count"] = int(m.group(1))
            elif k == "Workgroup Max Size":
                m = re.match(r"(\d+)", v)
                if m:
                    cur["max_threads_per_block"] = int(m.group(1))
    if cur is not None and cur.get("device_type") == "GPU":
        agents.append(cur)
    if 0 <= device_id < len(agents):
        return agents[device_id]
    return None


class CtypesHipBackend:
    """Live ROCm `libamdhip64.so` backend using only ABI-stable C entry points."""

    def __init__(self, lib_path: str = "libamdhip64.so", probe_bin: Optional[Path] = None) -> None:
        self._lib_path = lib_path
        self._probe_bin = probe_bin
        try:
            self._lib = c.CDLL(lib_path)
        except OSError as exc:
            raise HipRuntimeError("load", f"unable to load `{lib_path}`: {exc}") from exc

        ptr, size, uint, cint = c.c_void_p, c.c_size_t, c.c_uint, c.c_int
        out_ptr = c.POINTER(ptr)

        def bind_raw(name: str, argtypes: Sequence[Any], restype: Any = cint) -> Any:
            fn = getattr(self._lib, name)
            fn.argtypes = list(argtypes)
            fn.restype = restype
            return fn

        self._err_name = bind_raw("hipGetErrorName", [cint], c.c_char_p)
        self._err_str = bind_raw("hipGetErrorString", [cint], c.c_char_p)
        self._hipInit = bind_raw("hipInit", [uint])
        self._hipGetDeviceCount = bind_raw("hipGetDeviceCount", [c.POINTER(cint)])
        self._hipSetDevice = bind_raw("hipSetDevice", [cint])
        self._hipRuntimeGetVersion = bind_raw("hipRuntimeGetVersion", [c.POINTER(cint)])
        self._hipDriverGetVersion = bind_raw("hipDriverGetVersion", [c.POINTER(cint)])
        self._hipDeviceGetName = bind_raw("hipDeviceGetName", [c.c_char_p, cint, cint])
        self._hipDeviceGetPCIBusId = bind_raw("hipDeviceGetPCIBusId", [c.c_char_p, cint, cint])
        self._hipDeviceTotalMem = bind_raw("hipDeviceTotalMem", [c.POINTER(size), cint])
        self._hipGetLastError = bind_raw("hipGetLastError", [])
        self._hipDeviceSynchronize = bind_raw("hipDeviceSynchronize", [])
        self._hipStreamCreate = bind_raw("hipStreamCreate", [out_ptr])
        self._hipStreamSynchronize = bind_raw("hipStreamSynchronize", [ptr])
        self._hipStreamDestroy = bind_raw("hipStreamDestroy", [ptr])
        self._hipModuleLoad = bind_raw("hipModuleLoad", [out_ptr, c.c_char_p])
        self._hipModuleLoadData = bind_raw("hipModuleLoadData", [out_ptr, ptr])
        self._hipModuleUnload = bind_raw("hipModuleUnload", [ptr])
        self._hipModuleGetFunction = bind_raw("hipModuleGetFunction", [out_ptr, ptr, c.c_char_p])
        self._hipMalloc = bind_raw("hipMalloc", [out_ptr, size])
        self._hipFree = bind_raw("hipFree", [ptr])
        self._hipMemcpyHtoD = bind_raw("hipMemcpyHtoD", [ptr, ptr, size])
        self._hipMemcpyDtoH = bind_raw("hipMemcpyDtoH", [ptr, ptr, size])
        self._hipModuleLaunchKernel = bind_raw(
            "hipModuleLaunchKernel",
            [ptr, uint, uint, uint, uint, uint, uint, uint, ptr, out_ptr, out_ptr],
        )
        self._hipEventCreate = bind_raw("hipEventCreate", [out_ptr])
        self._hipEventDestroy = bind_raw("hipEventDestroy", [ptr])
        self._hipEventRecord = bind_raw("hipEventRecord", [ptr, ptr])
        self._hipEventSynchronize = bind_raw("hipEventSynchronize", [ptr])
        self._hipEventElapsedTime = bind_raw("hipEventElapsedTime", [c.POINTER(c.c_float), ptr, ptr])

    def _check(self, stage: str, fn_name: str, code: int) -> None:
        if code != 0:
            ename = self._err_name(code)
            estr = self._err_str(code)
            name_s = ename.decode("utf-8", errors="replace") if ename else f"code={code}"
            str_s = estr.decode("utf-8", errors="replace") if estr else ""
            raise HipRuntimeError(stage, f"{fn_name} failed: {name_s} ({code}): {str_s}", code)

    def init(self) -> None:
        self._check("load", "hipInit", self._hipInit(0))

    def set_device(self, device_id: int) -> None:
        self._check("load", "hipSetDevice", self._hipSetDevice(device_id))

    def discover_device(self, device_id: int) -> DeviceInfo:
        rocm_ver, kernel_rel, amdgpu_ver = read_host_rocm_metadata()
        # Preferred path: host-compiled hip_probe using exact host ROCm headers.
        if self._probe_bin is not None and self._probe_bin.exists():
            res = subprocess.run(
                [str(self._probe_bin), "device", str(device_id)],
                text=True,
                capture_output=True,
            )
            if res.returncode == 0:
                d = json.loads(res.stdout)
                return DeviceInfo(
                    device_id=int(d["device_id"]),
                    device_count=int(d["device_count"]),
                    name=str(d["name"]),
                    gcn_arch_name=str(d["gcn_arch_name"]),
                    pci_bus_id=str(d["pci_bus_id"]),
                    warp_size=int(d["warp_size"]),
                    max_threads_per_block=int(d["max_threads_per_block"]),
                    shared_mem_per_block=int(d["shared_mem_per_block"]),
                    multi_processor_count=int(d["multi_processor_count"]),
                    total_global_mem=int(d["total_global_mem"]),
                    ecc_enabled=bool(d["ecc_enabled"]),
                    hip_runtime_version=int(d["hip_runtime_version"]),
                    hip_driver_version=int(d["hip_driver_version"]),
                    rocm_version=rocm_ver,
                    kernel_release=kernel_rel,
                    amdgpu_driver_version=amdgpu_ver,
                    probe_source="hip_probe",
                )

        # Fallback: stable ctypes queries + rocminfo parsing.
        self.init()
        cnt = c.c_int(0)
        self._check("load", "hipGetDeviceCount", self._hipGetDeviceCount(c.byref(cnt)))
        if device_id < 0 or device_id >= cnt.value:
            raise HipRuntimeError(
                "requirements", f"device_id {device_id} out of range (count={cnt.value})"
            )
        self.set_device(device_id)
        rt_v, dr_v = c.c_int(0), c.c_int(0)
        self._hipRuntimeGetVersion(c.byref(rt_v))
        self._hipDriverGetVersion(c.byref(dr_v))
        name_buf = c.create_string_buffer(256)
        self._hipDeviceGetName(name_buf, 256, device_id)
        pci_buf = c.create_string_buffer(64)
        self._hipDeviceGetPCIBusId(pci_buf, 64, device_id)
        tot_mem = c.c_size_t(0)
        self._hipDeviceTotalMem(c.byref(tot_mem), device_id)

        rocminfo_data: Dict[str, Any] = {}
        rocminfo_exe = shutil.which("rocminfo")
        if rocminfo_exe:
            ri = subprocess.run([rocminfo_exe], text=True, capture_output=True)
            if ri.returncode == 0:
                rocminfo_data = parse_rocminfo_gpu(ri.stdout, device_id) or {}

        return DeviceInfo(
            device_id=device_id,
            device_count=cnt.value,
            name=name_buf.value.decode("utf-8", errors="replace") or rocminfo_data.get("name", "unknown"),
            gcn_arch_name=str(rocminfo_data.get("gcn_arch_name", "unknown")),
            pci_bus_id=pci_buf.value.decode("utf-8", errors="replace"),
            warp_size=int(rocminfo_data.get("warp_size", 0)),
            max_threads_per_block=int(rocminfo_data.get("max_threads_per_block", 0)),
            shared_mem_per_block=0,
            multi_processor_count=int(rocminfo_data.get("multi_processor_count", 0)),
            total_global_mem=int(tot_mem.value),
            ecc_enabled="sramecc+" in str(rocminfo_data.get("gcn_arch_name", "")),
            hip_runtime_version=int(rt_v.value),
            hip_driver_version=int(dr_v.value),
            rocm_version=rocm_ver,
            kernel_release=kernel_rel,
            amdgpu_driver_version=amdgpu_ver,
            probe_source="ctypes+rocminfo",
        )

    def probe_func_attrs(
        self, device_id: int, hsaco_path: Path, entry: str
    ) -> Optional[FuncAttributes]:
        if self._probe_bin is None or not self._probe_bin.exists():
            return None
        res = subprocess.run(
            [str(self._probe_bin), "func", str(device_id), str(hsaco_path), entry],
            text=True,
            capture_output=True,
        )
        if res.returncode != 0:
            return None
        d = json.loads(res.stdout)
        return FuncAttributes(
            max_threads_per_block=int(d["max_threads_per_block"]),
            shared_size_bytes=int(d["shared_size_bytes"]),
            local_size_bytes=int(d["local_size_bytes"]),
            num_regs=int(d["num_regs"]),
        )

    def module_load(self, hsaco_path: Path) -> int:
        mod = c.c_void_p()
        self._check("load", "hipModuleLoad", self._hipModuleLoad(c.byref(mod), str(hsaco_path).encode("utf-8")))
        return int(mod.value or 0)

    def module_load_data(self, image_bytes: bytes) -> int:
        mod = c.c_void_p()
        buf = c.create_string_buffer(image_bytes, len(image_bytes))
        self._check("load", "hipModuleLoadData", self._hipModuleLoadData(c.byref(mod), c.cast(buf, c.c_void_p)))
        return int(mod.value or 0)

    def module_unload(self, module_handle: int) -> None:
        self._check("cleanup", "hipModuleUnload", self._hipModuleUnload(c.c_void_p(module_handle)))

    def module_get_function(self, module_handle: int, entry: str) -> int:
        fn = c.c_void_p()
        self._check(
            "load",
            "hipModuleGetFunction",
            self._hipModuleGetFunction(c.byref(fn), c.c_void_p(module_handle), entry.encode("utf-8")),
        )
        return int(fn.value or 0)

    def stream_create(self) -> int:
        st = c.c_void_p()
        self._check("load", "hipStreamCreate", self._hipStreamCreate(c.byref(st)))
        return int(st.value or 0)

    def stream_synchronize(self, stream_handle: int) -> None:
        self._check("launch", "hipStreamSynchronize", self._hipStreamSynchronize(c.c_void_p(stream_handle)))

    def stream_destroy(self, stream_handle: int) -> None:
        self._check("cleanup", "hipStreamDestroy", self._hipStreamDestroy(c.c_void_p(stream_handle)))

    def malloc(self, nbytes: int) -> int:
        p = c.c_void_p()
        self._check("load", "hipMalloc", self._hipMalloc(c.byref(p), nbytes))
        return int(p.value or 0)

    def free(self, ptr: int) -> None:
        self._check("cleanup", "hipFree", self._hipFree(c.c_void_p(ptr)))

    def memcpy_htod(self, dst_ptr: int, data: bytes) -> None:
        buf = c.create_string_buffer(data, len(data))
        self._check("load", "hipMemcpyHtoD", self._hipMemcpyHtoD(c.c_void_p(dst_ptr), buf, len(data)))

    def memcpy_dtoh(self, src_ptr: int, nbytes: int) -> bytes:
        buf = c.create_string_buffer(nbytes)
        self._check("compare", "hipMemcpyDtoH", self._hipMemcpyDtoH(buf, c.c_void_p(src_ptr), nbytes))
        return buf.raw

    def launch_kernel(
        self,
        func_handle: int,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        shared_bytes: int,
        stream_handle: int,
        arg_ptrs: Sequence[int],
    ) -> None:
        n = len(arg_ptrs)
        if n > 0:
            vals = [c.c_void_p(a) for a in arg_ptrs]
            params = (c.c_void_p * n)(*[c.addressof(v) for v in vals])
            params_arg = c.cast(params, c.POINTER(c.c_void_p))
        else:
            params_arg = c.POINTER(c.c_void_p)()
        self._check(
            "launch",
            "hipModuleLaunchKernel",
            self._hipModuleLaunchKernel(
                c.c_void_p(func_handle),
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_bytes,
                c.c_void_p(stream_handle),
                params_arg,
                c.POINTER(c.c_void_p)(),
            ),
        )

    def device_synchronize(self) -> None:
        self._check("launch", "hipDeviceSynchronize", self._hipDeviceSynchronize())

    def check_last_error(self) -> None:
        self._check("launch", "hipGetLastError", self._hipGetLastError())

    def event_create(self) -> int:
        ev = c.c_void_p()
        self._check("time", "hipEventCreate", self._hipEventCreate(c.byref(ev)))
        return int(ev.value or 0)

    def event_destroy(self, event_handle: int) -> None:
        self._check("cleanup", "hipEventDestroy", self._hipEventDestroy(c.c_void_p(event_handle)))

    def event_record(self, event_handle: int, stream_handle: int) -> None:
        self._check("time", "hipEventRecord", self._hipEventRecord(c.c_void_p(event_handle), c.c_void_p(stream_handle)))

    def event_synchronize(self, event_handle: int) -> None:
        self._check("time", "hipEventSynchronize", self._hipEventSynchronize(c.c_void_p(event_handle)))

    def event_elapsed_ms(self, start_handle: int, stop_handle: int) -> float:
        ms = c.c_float(0.0)
        self._check(
            "time",
            "hipEventElapsedTime",
            self._hipEventElapsedTime(c.byref(ms), c.c_void_p(start_handle), c.c_void_p(stop_handle)),
        )
        return float(ms.value)


# ELF machine identifiers for the two wave64 targets admitted by the native backend.
CDNA_MACH = {"gfx942": 0x4C, "gfx950": 0x4F}
DEVICE_NAMES = {"gfx942": "MI300X", "gfx950": "MI350X"}


def target_id(arch: str) -> str:
    if arch not in CDNA_MACH:
        raise ValueError(f"unsupported AMD08 target {arch}")
    return f"amdgcn-amd-amdhsa-unknown-{arch}:sramecc+"


def hsaco_filename(kind: str, block_x: int = 128, arch: str = "gfx942") -> str:
    """Canonical HSACO filename matching `amd-codegen/examples/dump_hsaco.rs`."""
    if block_x == 128:
        return f"{kind}_{arch}.hsaco"
    return f"{kind}_b{block_x}_{arch}.hsaco"


def native_manifest_filename(block_x: int = 128) -> str:
    """Canonical native manifest filename matching `amd-codegen/examples/dump_hsaco.rs`."""
    if block_x == 128:
        return "native_manifest.json"
    return f"native_manifest_b{block_x}.json"


def _decode_msgpack(buf: bytes, pos: int = 0) -> Tuple[Any, int]:
    """Minimal pure-Python MessagePack decoder for AMDHSA V5 `NT_AMDGPU_METADATA` notes."""
    if pos >= len(buf):
        raise ValueError("truncated msgpack")
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if 0x80 <= b <= 0x8F:
        n = b & 0x0F
        out: Dict[Any, Any] = {}
        for _ in range(n):
            k, pos = _decode_msgpack(buf, pos)
            v, pos = _decode_msgpack(buf, pos)
            out[k] = v
        return out, pos
    if 0x90 <= b <= 0x9F:
        n = b & 0x0F
        arr = []
        for _ in range(n):
            v, pos = _decode_msgpack(buf, pos)
            arr.append(v)
        return arr, pos
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if b >= 0xE0:
        return b - 256, pos
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b in (0xC4, 0xC5, 0xC6):
        sz_fmt = {0xC4: ">B", 0xC5: ">H", 0xC6: ">I"}[b]
        sz_len = struct.calcsize(sz_fmt)
        (n,) = struct.unpack_from(sz_fmt, buf, pos)
        pos += sz_len
        return buf[pos : pos + n], pos + n
    if b in (0xCA, 0xCB):
        fmt = ">f" if b == 0xCA else ">d"
        sz = struct.calcsize(fmt)
        (val,) = struct.unpack_from(fmt, buf, pos)
        return val, pos + sz
    if b in (0xCC, 0xCD, 0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3):
        fmt = {
            0xCC: ">B",
            0xCD: ">H",
            0xCE: ">I",
            0xCF: ">Q",
            0xD0: ">b",
            0xD1: ">h",
            0xD2: ">i",
            0xD3: ">q",
        }[b]
        sz = struct.calcsize(fmt)
        (val,) = struct.unpack_from(fmt, buf, pos)
        return val, pos + sz
    if b in (0xD9, 0xDA, 0xDB):
        sz_fmt = {0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}[b]
        sz_len = struct.calcsize(sz_fmt)
        (n,) = struct.unpack_from(sz_fmt, buf, pos)
        pos += sz_len
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if b in (0xDC, 0xDD):
        sz_fmt = ">H" if b == 0xDC else ">I"
        sz_len = struct.calcsize(sz_fmt)
        (n,) = struct.unpack_from(sz_fmt, buf, pos)
        pos += sz_len
        arr = []
        for _ in range(n):
            v, pos = _decode_msgpack(buf, pos)
            arr.append(v)
        return arr, pos
    if b in (0xDE, 0xDF):
        sz_fmt = ">H" if b == 0xDE else ">I"
        sz_len = struct.calcsize(sz_fmt)
        (n,) = struct.unpack_from(sz_fmt, buf, pos)
        pos += sz_len
        out = {}
        for _ in range(n):
            k, pos = _decode_msgpack(buf, pos)
            v, pos = _decode_msgpack(buf, pos)
            out[k] = v
        return out, pos
    raise ValueError(f"unsupported msgpack tag 0x{b:02x}")


def extract_hsaco_kernel_metadata(
    hsaco_path: Path, entry: str = "kir_main", *, arch: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Extracts the AMDHSA V5 kernel metadata dict for `entry` from ELF `PT_NOTE`, if present."""
    data = hsaco_path.read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return None
    if arch is not None:
        # XNACK any, SRAM ECC enabled. Do not let a manifest relabel an ELF.
        if arch not in CDNA_MACH or struct.unpack_from("<I", data, 48)[0] != (0xD00 | CDNA_MACH[arch]):
            return None
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    if e_phoff == 0 or e_phentsize < 56 or e_phnum == 0:
        return None
    for idx in range(e_phnum):
        off = e_phoff + idx * e_phentsize
        if off + 56 > len(data):
            break
        p_type, _p_flags, p_offset, _v, _p, p_filesz = struct.unpack_from("<IIQQQQ", data, off)
        if p_type != 4:  # PT_NOTE
            continue
        end = min(len(data), p_offset + p_filesz)
        cur = p_offset
        while cur + 12 <= end:
            namesz, descsz, n_type = struct.unpack_from("<III", data, cur)
            cur += 12
            name = data[cur : cur + namesz]
            cur += (namesz + 3) & ~3
            desc = data[cur : cur + descsz]
            cur += (descsz + 3) & ~3
            if n_type == 32 and name.rstrip(b"\x00") == b"AMDGPU":
                try:
                    meta, _ = _decode_msgpack(desc, 0)
                except ValueError:
                    return None
                if not isinstance(meta, dict):
                    return None
                if arch is not None:
                    # LLVM 20 spells the empty environment as "--", LLVM 23 as "-unknown-".
                    expected = target_id(arch)
                    if meta.get("amdhsa.target") not in (expected, expected.replace("-unknown-", "--")):
                        return None
                for k in meta.get("amdhsa.kernels", []):
                    if isinstance(k, dict) and k.get(".name") == entry:
                        if arch is not None and k.get(".wavefront_size") != 64:
                            return None
                        return k
    return None


def validate_mi300x_compatibility(
    dev: DeviceInfo,
    required_arch: str = "gfx942",
    required_wave: int = 64,
    min_max_threads: int = 128,
    require_sramecc: bool = True,
) -> List[str]:
    """Returns a list of compatibility violations (empty list means fully compatible)."""
    issues: List[str] = []
    parts = [p for p in dev.gcn_arch_name.split(":") if p]
    base_arch = parts[0] if parts else ""
    features = set(parts[1:])
    if base_arch != required_arch:
        issues.append(
            f"device gcnArchName `{dev.gcn_arch_name}` does not match required `{required_arch}`"
        )
    if dev.warp_size != required_wave:
        issues.append(f"device warpSize {dev.warp_size} != required {required_wave}")
    if dev.max_threads_per_block < min_max_threads:
        issues.append(
            f"device maxThreadsPerBlock {dev.max_threads_per_block} < required {min_max_threads}"
        )
    if require_sramecc:
        if "sramecc-" in features:
            issues.append(
                f"device reports `sramecc-` (`{dev.gcn_arch_name}`), incompatible with `{required_arch}:sramecc+` HSACOs"
            )
        elif "sramecc+" not in features:
            issues.append(
                f"device gcnArchName `{dev.gcn_arch_name}` does not explicitly confirm `sramecc+`, "
                f"required for `{required_arch}:sramecc+` HSACOs"
            )
    return issues


def _find_first_u32_mismatch(expected: bytes, observed: bytes) -> Optional[Dict[str, Any]]:
    if len(expected) != len(observed):
        return {
            "index": 0,
            "detail": f"length mismatch: expected {len(expected)} B, got {len(observed)} B",
        }
    n = len(expected) // 4
    exp_words = struct.unpack(f"<{n}I", expected)
    obs_words = struct.unpack(f"<{n}I", observed)
    for idx, (e, o) in enumerate(zip(exp_words, obs_words)):
        if e != o:
            return {
                "index": idx,
                "byte_offset": idx * 4,
                "expected_u32": e,
                "observed_u32": o,
                "expected_hex": f"0x{e:08x}",
                "observed_hex": f"0x{o:08x}",
            }
    return None


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _safe_cleanup(cleanup_errors: List[str], label: str, fn: Any, *args: Any) -> None:
    try:
        fn(*args)
    except Exception as exc:  # noqa: BLE001 - cleanup must never mask primary failure
        cleanup_errors.append(f"{label}: {exc}")


def run_load_unload_lifecycle(
    backend: HipBackend,
    hsaco_path: Path,
    entry: str = "kir_main",
    cycles: int = 5,
) -> Dict[str, Any]:
    """Exercises repeated hipModuleLoad / hipModuleGetFunction / hipModuleUnload cycles."""
    load_times_ms: List[float] = []
    for cycle in range(cycles):
        t0 = time.perf_counter()
        mod = backend.module_load(hsaco_path)
        t_load = (time.perf_counter() - t0) * 1000.0
        load_times_ms.append(t_load)
        try:
            _ = backend.module_get_function(mod, entry)
        finally:
            backend.module_unload(mod)
    return {
        "ok": True,
        "cycles": cycles,
        "cold_load_ms": round(load_times_ms[0], 4),
        "warm_median_load_ms": round(median(load_times_ms[1:] or load_times_ms), 4),
    }


def run_guarded_kernel(
    backend: HipBackend,
    device_id: int,
    hsaco_path: Path,
    entry: str,
    grid_x: int,
    block_x: int,
    x_bytes: Optional[bytes],
    expected_y_bytes: Optional[bytes],
    *,
    do_timing: bool = False,
    warmup_launches: int = 10,
    timing_batches: int = 21,
    launches_per_batch: int = 100,
    use_load_data: bool = False,
) -> GuardedRunResult:
    """Loads, validates, executes with 256-byte guards, verifies bit-exactness, and optionally times.

    Strict invariants:
      - All output bytes are initialized to non-zero poison `0x5a` before launch.
      - Every allocation has 256-byte `0xa5` pre- and post-guards verified before and after timing.
      - Read-only input `x` is verified bit-for-bit untouched.
      - Any verification mismatch invalidates all timing (`timing = None`).
      - All GPU resources (events, stream, allocations, module) are freed on every path, and
        cleanup errors are recorded without masking the original error.
    """
    cleanup_errors: List[str] = []
    last_ok = "hsaco"

    if grid_x <= 0 or block_x <= 0:
        return GuardedRunResult(
            ok=False,
            last_ok_stage=last_ok,
            failed_stage="requirements",
            error=f"invalid launch geometry grid_x={grid_x}, block_x={block_x}",
        )
    if (x_bytes is None) != (expected_y_bytes is None):
        return GuardedRunResult(
            ok=False,
            last_ok_stage=last_ok,
            failed_stage="requirements",
            error="x_bytes and expected_y_bytes must both be provided or both be None (exit kernel)",
        )
    if x_bytes is not None and expected_y_bytes is not None:
        expected_nbytes = grid_x * block_x * 4
        if len(x_bytes) != expected_nbytes or len(expected_y_bytes) != expected_nbytes:
            return GuardedRunResult(
                ok=False,
                last_ok_stage=last_ok,
                failed_stage="requirements",
                error=f"buffer byte length mismatch: expected {expected_nbytes} B for grid_x={grid_x}, block_x={block_x}",
            )

    func_attrs = backend.probe_func_attrs(device_id, hsaco_path, entry)
    if func_attrs is not None and func_attrs.max_threads_per_block > 0 and block_x > func_attrs.max_threads_per_block:
        return GuardedRunResult(
            ok=False,
            last_ok_stage=last_ok,
            failed_stage="requirements",
            error=f"block_x {block_x} exceeds module function maxThreadsPerBlock {func_attrs.max_threads_per_block}",
            func_attrs=func_attrs,
        )

    mod: Optional[int] = None
    stream: Optional[int] = None
    dev_x: Optional[int] = None
    dev_y: Optional[int] = None
    ev_start: Optional[int] = None
    ev_stop: Optional[int] = None
    result: Optional[GuardedRunResult] = None

    try:
        t_load0 = time.perf_counter()
        if use_load_data:
            mod = backend.module_load_data(hsaco_path.read_bytes())
        else:
            mod = backend.module_load(hsaco_path)
        load_ms = (time.perf_counter() - t_load0) * 1000.0
        fn = backend.module_get_function(mod, entry)
        stream = backend.stream_create()
        last_ok = "load"

        arg_ptrs: List[int] = []
        if x_bytes is not None and expected_y_bytes is not None:
            nbytes = len(x_bytes)
            total_alloc = GUARD_BYTES + nbytes + GUARD_BYTES
            dev_x = backend.malloc(total_alloc)
            dev_y = backend.malloc(total_alloc)
            if dev_x == dev_y:
                raise HipRuntimeError("load", "device allocator returned aliased x and y buffers")

            poison_y = bytes([POISON_BYTE]) * nbytes
            backend.memcpy_htod(dev_x, GUARD_PATTERN + x_bytes + GUARD_PATTERN)
            backend.memcpy_htod(dev_y, GUARD_PATTERN + poison_y + GUARD_PATTERN)
            arg_ptrs = [dev_x + GUARD_BYTES, dev_y + GUARD_BYTES]

        def verify_buffers() -> Tuple[bool, bool, Optional[Dict[str, Any]], Optional[str]]:
            if x_bytes is None or expected_y_bytes is None:
                return True, True, None, None
            assert dev_x is not None and dev_y is not None
            nbytes_loc = len(x_bytes)
            total_loc = GUARD_BYTES + nbytes_loc + GUARD_BYTES

            raw_x = backend.memcpy_dtoh(dev_x, total_loc)
            x_pre = raw_x[:GUARD_BYTES]
            x_body = raw_x[GUARD_BYTES : GUARD_BYTES + nbytes_loc]
            x_post = raw_x[GUARD_BYTES + nbytes_loc :]
            if x_pre != GUARD_PATTERN:
                return False, False, None, "input buffer x pre-guard (256 B) corrupted"
            if x_post != GUARD_PATTERN:
                return False, False, None, "input buffer x post-guard (256 B) corrupted"
            if x_body != x_bytes:
                mm = _find_first_u32_mismatch(x_bytes, x_body)
                return True, False, mm, "read-only input buffer x was mutated by kernel"

            raw_y = backend.memcpy_dtoh(dev_y, total_loc)
            y_pre = raw_y[:GUARD_BYTES]
            y_body = raw_y[GUARD_BYTES : GUARD_BYTES + nbytes_loc]
            y_post = raw_y[GUARD_BYTES + nbytes_loc :]
            if y_pre != GUARD_PATTERN:
                return False, True, None, "output buffer y pre-guard (256 B) corrupted"
            if y_post != GUARD_PATTERN:
                return False, True, None, "output buffer y post-guard (256 B) corrupted"
            if y_body != expected_y_bytes:
                mm = _find_first_u32_mismatch(expected_y_bytes, y_body)
                return True, True, mm, "output buffer y mismatch against independent host oracle"
            return True, True, None, None

        # 1. Single guarded correctness launch BEFORE any timing.
        backend.launch_kernel(fn, (grid_x, 1, 1), (block_x, 1, 1), 0, stream, arg_ptrs)
        backend.check_last_error()
        backend.stream_synchronize(stream)
        backend.device_synchronize()
        last_ok = "launch"

        guards_ok, input_ok, mismatch, err_msg = verify_buffers()
        if err_msg is not None:
            result = GuardedRunResult(
                ok=False,
                last_ok_stage=last_ok,
                failed_stage="compare",
                error=err_msg,
                guards_ok=guards_ok,
                input_preserved=input_ok,
                first_mismatch=mismatch,
                func_attrs=func_attrs,
                timing=None,
                cleanup_errors=cleanup_errors,
                load_time_ms=round(load_ms, 4),
            )
        else:
            last_ok = "compare"
            timing_stats: Optional[TimingStats] = None
            if do_timing:
                ev_start = backend.event_create()
                ev_stop = backend.event_create()
                for _ in range(warmup_launches):
                    backend.launch_kernel(fn, (grid_x, 1, 1), (block_x, 1, 1), 0, stream, arg_ptrs)
                backend.check_last_error()
                backend.stream_synchronize(stream)

                gpu_us_samples: List[float] = []
                host_us_samples: List[float] = []
                for _ in range(timing_batches):
                    t_host0 = time.perf_counter()
                    backend.event_record(ev_start, stream)
                    for _ in range(launches_per_batch):
                        backend.launch_kernel(fn, (grid_x, 1, 1), (block_x, 1, 1), 0, stream, arg_ptrs)
                    backend.event_record(ev_stop, stream)
                    backend.event_synchronize(ev_stop)
                    backend.check_last_error()
                    t_host_us = (time.perf_counter() - t_host0) * 1e6 / launches_per_batch
                    gpu_ms = backend.event_elapsed_ms(ev_start, ev_stop)
                    gpu_us_samples.append((gpu_ms * 1000.0) / launches_per_batch)
                    host_us_samples.append(t_host_us)
                backend.device_synchronize()

                # 2a. Verify buffers & 256-byte guards directly from the timed launches BEFORE
                # writing anything to dev_y (prevents masking corruption during benchmarking).
                guards_ok2, input_ok2, mismatch2, err_msg2 = verify_buffers()
                if err_msg2 is not None:
                    result = GuardedRunResult(
                        ok=False,
                        last_ok_stage=last_ok,
                        failed_stage="compare",
                        error=f"post-timing verification failed: {err_msg2}",
                        guards_ok=guards_ok2,
                        input_preserved=input_ok2,
                        first_mismatch=mismatch2,
                        func_attrs=func_attrs,
                        timing=None,
                        cleanup_errors=cleanup_errors,
                        load_time_ms=round(load_ms, 4),
                    )
                else:
                    # 2b. Fresh-poison check on output body ONLY (leaving timed guards untouched).
                    if x_bytes is not None and dev_y is not None:
                        poison_y = bytes([POISON_BYTE]) * len(x_bytes)
                        backend.memcpy_htod(dev_y + GUARD_BYTES, poison_y)
                        backend.launch_kernel(fn, (grid_x, 1, 1), (block_x, 1, 1), 0, stream, arg_ptrs)
                        backend.check_last_error()
                        backend.stream_synchronize(stream)
                        backend.device_synchronize()
                    guards_ok3, input_ok3, mismatch3, err_msg3 = verify_buffers()
                    if err_msg3 is not None:
                        result = GuardedRunResult(
                            ok=False,
                            last_ok_stage=last_ok,
                            failed_stage="compare",
                            error=f"post-timing fresh-poison verification failed: {err_msg3}",
                            guards_ok=guards_ok3,
                            input_preserved=input_ok3,
                            first_mismatch=mismatch3,
                            func_attrs=func_attrs,
                            timing=None,
                            cleanup_errors=cleanup_errors,
                            load_time_ms=round(load_ms, 4),
                        )
                    else:
                        gpu_sorted = sorted(gpu_us_samples)
                        gpu_med = median(gpu_sorted)
                        eff_gb_s: Optional[float] = None
                        if x_bytes is not None and gpu_med > 0.0:
                            # Effective algorithmic bytes: 1 read of x + 1 write of y = 2 * len(x_bytes).
                            algo_bytes = 2.0 * float(len(x_bytes))
                            eff_gb_s = round(algo_bytes / (gpu_med * 1e-6) / 1e9, 3)
                        timing_stats = TimingStats(
                            batches=timing_batches,
                            launches_per_batch=launches_per_batch,
                            warmup_launches=warmup_launches,
                            gpu_median_us=round(gpu_med, 4),
                            gpu_p95_us=round(_percentile(gpu_sorted, 95.0), 4),
                            gpu_min_us=round(gpu_sorted[0], 4),
                            gpu_max_us=round(gpu_sorted[-1], 4),
                            host_wall_median_us=round(median(host_us_samples), 4),
                            effective_gb_s=eff_gb_s,
                        )
                        last_ok = "time"

            if result is None:
                result = GuardedRunResult(
                    ok=True,
                    last_ok_stage=last_ok,
                    failed_stage=None,
                    error=None,
                    guards_ok=True,
                    input_preserved=True,
                    first_mismatch=None,
                    func_attrs=func_attrs,
                    timing=timing_stats,
                    cleanup_errors=cleanup_errors,
                    load_time_ms=round(load_ms, 4),
                )

    except HipRuntimeError as exc:
        result = GuardedRunResult(
            ok=False,
            last_ok_stage=last_ok,
            failed_stage=exc.stage,
            error=exc.message,
            func_attrs=func_attrs,
            timing=None,
            cleanup_errors=cleanup_errors,
        )
    except Exception as exc:  # noqa: BLE001
        result = GuardedRunResult(
            ok=False,
            last_ok_stage=last_ok,
            failed_stage="launch",
            error=str(exc),
            func_attrs=func_attrs,
            timing=None,
            cleanup_errors=cleanup_errors,
        )
    finally:
        # Release all GPU handles on every path without masking the primary failure.
        if ev_stop is not None:
            _safe_cleanup(cleanup_errors, "hipEventDestroy(stop)", backend.event_destroy, ev_stop)
        if ev_start is not None:
            _safe_cleanup(cleanup_errors, "hipEventDestroy(start)", backend.event_destroy, ev_start)
        if dev_y is not None:
            _safe_cleanup(cleanup_errors, "hipFree(y)", backend.free, dev_y)
        if dev_x is not None:
            _safe_cleanup(cleanup_errors, "hipFree(x)", backend.free, dev_x)
        if stream is not None:
            _safe_cleanup(cleanup_errors, "hipStreamDestroy", backend.stream_destroy, stream)
        if mod is not None:
            _safe_cleanup(cleanup_errors, "hipModuleUnload", backend.module_unload, mod)

    assert result is not None
    # AMD-R19: Cleanup failures must invalidate an otherwise passing run and drop timing,
    # while preserving any earlier primary failure stage/error.
    if cleanup_errors:
        result.timing = None
        if result.ok:
            result.ok = False
            result.failed_stage = "cleanup"
            result.error = f"GPU resource cleanup failed: {'; '.join(cleanup_errors)}"
    return result
