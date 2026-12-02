"""Mechanical CUDA execution control; no model, research data or inference."""
import ctypes as C
import json
from pathlib import Path
import sys

PTX = b""".version 7.0
.target sm_52
.address_size 64
.visible .entry add_vectors(.param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u32 count) {
 .reg .pred %p;
 .reg .b32 %r<5>;
 .reg .b64 %rd<8>;
 .reg .f32 %f<4>;
 ld.param.u64 %rd1, [pa];
 ld.param.u64 %rd2, [pb];
 ld.param.u64 %rd3, [pc];
 ld.param.u32 %r4, [count];
 mov.u32 %r1, %tid.x;
 mov.u32 %r2, %ctaid.x;
 mov.u32 %r3, %ntid.x;
 mad.lo.s32 %r1, %r2, %r3, %r1;
 setp.ge.u32 %p, %r1, %r4;
 @%p bra DONE;
 mul.wide.u32 %rd4, %r1, 4;
 add.s64 %rd5, %rd1, %rd4;
 add.s64 %rd6, %rd2, %rd4;
 add.s64 %rd7, %rd3, %rd4;
 ld.global.f32 %f1, [%rd5];
 ld.global.f32 %f2, [%rd6];
 add.f32 %f3, %f1, %f2;
 st.global.f32 [%rd7], %f3;
 DONE: ret;
}
"""


def probe():
    cuda = C.CDLL("libcuda.so.1")
    signatures = {
        "cuInit": [C.c_uint],
        "cuDeviceGet": [C.POINTER(C.c_int), C.c_int],
        "cuDeviceGetName": [C.c_char_p, C.c_int, C.c_int],
        "cuCtxCreate_v2": [C.POINTER(C.c_void_p), C.c_uint, C.c_int],
        "cuModuleLoadData": [C.POINTER(C.c_void_p), C.c_void_p],
        "cuModuleGetFunction": [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p],
        "cuMemAlloc_v2": [C.POINTER(C.c_uint64), C.c_size_t],
        "cuMemcpyHtoD_v2": [C.c_uint64, C.c_void_p, C.c_size_t],
        "cuMemcpyDtoH_v2": [C.c_void_p, C.c_uint64, C.c_size_t],
        "cuLaunchKernel": [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)],
        "cuCtxSynchronize": [],
        "cuMemFree_v2": [C.c_uint64],
        "cuModuleUnload": [C.c_void_p],
        "cuCtxDestroy_v2": [C.c_void_p],
    }
    for name, args in signatures.items():
        fn = getattr(cuda, name)
        fn.argtypes = args
        fn.restype = C.c_int

    def call(name, *args):
        rc = getattr(cuda, name)(*args)
        if rc:
            raise RuntimeError(f"{name} returned CUDA error {rc}")

    call("cuInit", 0)
    device = C.c_int()
    call("cuDeviceGet", C.byref(device), 0)
    name = C.create_string_buffer(256)
    call("cuDeviceGetName", name, len(name), device)
    ctx = C.c_void_p()
    call("cuCtxCreate_v2", C.byref(ctx), 0, device)
    module = C.c_void_p()
    pointers = []
    try:
        ptx = C.create_string_buffer(PTX)
        call("cuModuleLoadData", C.byref(module), C.cast(ptx, C.c_void_p))
        kernel = C.c_void_p()
        call("cuModuleGetFunction", C.byref(kernel), module, b"add_vectors")
        n = 256
        array = C.c_float * n
        a = array(*(i * 0.25 for i in range(n)))
        b = array(*(-i * 0.125 for i in range(n)))
        output = array()
        for _ in range(3):
            pointer = C.c_uint64()
            call("cuMemAlloc_v2", C.byref(pointer), C.sizeof(a))
            pointers.append(pointer)
        da, db, dc = pointers
        call("cuMemcpyHtoD_v2", da, C.cast(a, C.c_void_p), C.sizeof(a))
        call("cuMemcpyHtoD_v2", db, C.cast(b, C.c_void_p), C.sizeof(b))
        size = C.c_uint(n)
        args = (C.c_void_p * 4)(*(C.cast(C.byref(v), C.c_void_p) for v in [da, db, dc, size]))
        call("cuLaunchKernel", kernel, 1, 1, 1, n, 1, 1, 0, None, args, None)
        call("cuCtxSynchronize")
        call("cuMemcpyDtoH_v2", C.cast(output, C.c_void_p), dc, C.sizeof(output))
        error = max(abs(output[i] - (a[i] + b[i])) for i in range(n))
        assert error == 0.0, error
        return {"status": "pass", "device": name.value.decode(), "operation": "CUDA PTX vector addition", "elements": n, "max_absolute_error": error, "research_inference": False}
    finally:
        for pointer in pointers:
            call("cuMemFree_v2", pointer)
        if module.value:
            call("cuModuleUnload", module)
        call("cuCtxDestroy_v2", ctx)


if __name__ == "__main__":
    result = probe()
    text = json.dumps(result, indent=2)
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open("x") as output:
            output.write(text + "\n")
    print(text)
