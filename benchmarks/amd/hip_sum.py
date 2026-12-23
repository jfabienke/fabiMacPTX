"""Optional ROCm execution for freshly linked subgroup sum objects."""
from contextlib import ExitStack
import ctypes as c
from statistics import median


def verify_and_time(image, x, expected):
    if len(x) != 1024 or len(expected) != 1024:
        raise ValueError("the HIP fixture requires exactly 256 u32 values")
    lib = c.CDLL("libamdhip64.so")
    ptr, size, uint = c.c_void_p, c.c_size_t, c.c_uint
    out = c.POINTER(ptr)

    def bind(name, *args):
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = c.c_int

        def checked(*values):
            code = fn(*values)
            if code:
                raise RuntimeError(f"{name} returned HIP status {code} for {image}")
        return checked

    bind("hipInit", uint)(0)
    bind("hipSetDevice", c.c_int)(0)
    allocate = bind("hipMalloc", out, size)
    release = bind("hipFree", ptr)
    write = bind("hipMemcpyHtoD", ptr, ptr, size)
    read = bind("hipMemcpyDtoH", ptr, ptr, size)
    launch = bind("hipModuleLaunchKernel", ptr, *([uint] * 7), ptr, out, out)
    record = bind("hipEventRecord", ptr, ptr)
    wait = bind("hipEventSynchronize", ptr)
    elapsed = bind("hipEventElapsedTime", c.POINTER(c.c_float), ptr, ptr)
    guard = b"\xa5" * 256
    with ExitStack() as cleanup:
        module, function = ptr(), ptr()
        bind("hipModuleLoad", out, c.c_char_p)(c.byref(module), bytes(image))
        cleanup.callback(bind("hipModuleUnload", ptr), module)
        bind("hipModuleGetFunction", out, ptr, c.c_char_p)(c.byref(function), module, b"kir_main")
        buffers = [ptr(), ptr()]
        for device, data in zip(buffers, [x, bytes(1024)], strict=True):
            initial = guard + data + guard
            allocate(c.byref(device), len(initial))
            cleanup.callback(release, device)
            write(device, c.create_string_buffer(initial), len(initial))
        args = [ptr(b.value + len(guard)) for b in buffers]
        params = (ptr * 2)(*[c.addressof(v) for v in args])

        def dispatch():
            launch(function, 2, 1, 1, 128, 1, 1, 0, None, params, None)

        def verify():
            for device, payload in zip(buffers, [x, expected], strict=True):
                wanted = guard + payload + guard
                actual = c.create_string_buffer(len(wanted))
                read(actual, device, len(wanted))
                if actual.raw != wanted:
                    raise ValueError(f"{image} buffer or guard mismatch")

        dispatch()
        bind("hipDeviceSynchronize")()
        verify()
        start, stop = ptr(), ptr()
        for event in (start, stop):
            bind("hipEventCreate", out)(c.byref(event))
            cleanup.callback(bind("hipEventDestroy", ptr), event)
        samples = []
        for _ in range(21):
            record(start, None)
            for _ in range(100):
                dispatch()
            record(stop, None)
            wait(stop)
            ms = c.c_float()
            elapsed(c.byref(ms), start, stop)
            samples.append(ms.value * 1000 / 100)
        verify()
        return median(samples)
