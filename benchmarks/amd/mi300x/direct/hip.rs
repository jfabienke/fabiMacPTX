// SPDX-License-Identifier: MIT OR Apache-2.0
//! Resolve HIP only in the HIP subprocess. KFD must never acquire a HIP context.
use crate::{Backend, Kernel, Result, BLOCK};
use std::ffi::{c_char, c_void};
use std::ptr::null_mut;

type Ptr = *mut c_void;
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> Ptr;
    fn dlsym(lib: Ptr, name: *const c_char) -> Ptr;
}

macro_rules! api {
    ($($name:ident($($ty:ty),*)),* $(,)?)=>{
        #[allow(non_snake_case)]
        struct Api { $($name:unsafe extern "C" fn($($ty),*)->i32,)* }
        impl Api {
            fn open()->Result<Self>{
                // SAFETY: NUL-terminated library name. The library stays loaded until process exit.
                let lib=unsafe{dlopen(c"libamdhip64.so".as_ptr(),2)};
                if lib.is_null(){return Err("libamdhip64 unavailable".into());}
                Ok(Self{ $($name:{
                    // SAFETY: lib is live and name is NUL terminated.
                    let sym=unsafe{dlsym(lib,concat!(stringify!($name),"\0").as_ptr().cast())};
                    if sym.is_null(){return Err(stringify!($name).into());}
                    // SAFETY: the declarations below match the HIP C ABI on Linux x86-64.
                    unsafe{std::mem::transmute::<Ptr,unsafe extern "C" fn($($ty),*)->i32>(sym)}
                },)* })
            }
        }
    };
}

api! {
    hipInit(u32),hipSetDevice(i32),hipStreamCreate(*mut Ptr),hipStreamDestroy(Ptr),
    hipStreamSynchronize(Ptr),hipModuleLoadData(*mut Ptr, *const c_void),
    hipModuleUnload(Ptr),hipModuleGetFunction(*mut Ptr,Ptr,*const c_char),
    hipMalloc(*mut Ptr,usize),hipFree(Ptr),hipMemcpyHtoD(Ptr,*const c_void,usize),
    hipMemcpyDtoH(Ptr,Ptr,usize),
    hipModuleLaunchKernel(Ptr,u32,u32,u32,u32,u32,u32,u32,Ptr,*mut Ptr,*mut Ptr),
    hipStreamBeginCapture(Ptr,i32), hipStreamEndCapture(Ptr,*mut Ptr),
    hipGraphInstantiate(*mut Ptr,Ptr,*mut Ptr,*mut c_char,usize),
    hipGraphLaunch(Ptr,Ptr),hipGraphDestroy(Ptr),hipGraphExecDestroy(Ptr),
    hipEventCreate(*mut Ptr),hipEventRecord(Ptr,Ptr),hipEventDestroy(Ptr),
    hipEventElapsedTime(*mut f32,Ptr,Ptr),
}

macro_rules! call {
    ($api:expr,$name:ident($($arg:expr),*)) => {{
        // SAFETY: callers own the active handles, pass live storage of the size declared
        // by the API, and synchronize before reusing or freeing any device allocation.
        let status=unsafe { ($api.$name)($($arg),*) };
        if status!=0 {return Err(format!("{} failed ({status})",stringify!($name)).into());}
    }};
}

pub struct Hip {
    api: Api,
    stream: Ptr,
    module: Ptr,
    function: Ptr,
    start: Ptr,
    end: Ptr,
    args: Option<[u64; 2]>,
    blocks: u32,
    count: usize,
    capture: bool,
    exec: Ptr,
}

impl Hip {
    fn release_graph(&mut self) -> Result<()> {
        if !self.exec.is_null() {
            call!(self.api, hipGraphExecDestroy(self.exec));
            self.exec = null_mut();
        }
        Ok(())
    }

    pub fn open(capture: bool) -> Result<Self> {
        let api = Api::open()?;
        call!(api, hipInit(0));
        call!(api, hipSetDevice(0));
        let (mut stream, mut start, mut end) = (null_mut(), null_mut(), null_mut());
        call!(api, hipStreamCreate(&mut stream));
        call!(api, hipEventCreate(&mut start));
        call!(api, hipEventCreate(&mut end));
        Ok(Self {
            api,
            stream,
            start,
            end,
            module: null_mut(),
            function: null_mut(),
            args: None,
            blocks: 0,
            count: 0,
            capture,
            exec: null_mut(),
        })
    }
}

impl Backend for Hip {
    fn load(&mut self, k: &Kernel) -> Result<()> {
        call!(
            self.api,
            hipModuleLoadData(&mut self.module, k.image.as_ptr().cast())
        );
        call!(
            self.api,
            hipModuleGetFunction(&mut self.function, self.module, c"kir_main".as_ptr())
        );
        Ok(())
    }
    fn unload(&mut self) -> Result<()> {
        self.release_graph()?;
        call!(self.api, hipModuleUnload(self.module));
        Ok(())
    }
    fn alloc(&self, len: usize) -> Result<u64> {
        let mut p = null_mut();
        call!(self.api, hipMalloc(&mut p, len));
        Ok(p as u64)
    }
    fn free(&self, p: u64) -> Result<()> {
        call!(self.api, hipFree(p as Ptr));
        Ok(())
    }
    fn write(&self, p: u64, b: &[u8]) -> Result<()> {
        call!(
            self.api,
            hipMemcpyHtoD(p as Ptr, b.as_ptr().cast(), b.len())
        );
        Ok(())
    }
    fn read(&self, p: u64, b: &mut [u8]) -> Result<()> {
        call!(
            self.api,
            hipMemcpyDtoH(b.as_mut_ptr().cast(), p as Ptr, b.len())
        );
        Ok(())
    }
    fn prepare(&mut self, n: u32, args: Option<[u64; 2]>, count: usize) -> Result<()> {
        self.release_graph()?;
        self.args = args;
        self.blocks = n / BLOCK;
        self.count = count;
        if self.capture {
            let mut graph = null_mut();
            call!(self.api, hipStreamBeginCapture(self.stream, 0));
            // No executable exists during capture. submit records exactly count nodes.
            self.submit()?;
            call!(self.api, hipStreamEndCapture(self.stream, &mut graph));
            call!(
                self.api,
                hipGraphInstantiate(&mut self.exec, graph, null_mut(), null_mut(), 0)
            );
            call!(self.api, hipGraphDestroy(graph));
        }
        Ok(())
    }
    fn submit(&mut self) -> Result<()> {
        if !self.exec.is_null() {
            call!(self.api, hipGraphLaunch(self.exec, self.stream));
            return Ok(());
        }
        let mut slots = [null_mut(); 2];
        let params = if let Some([x, y]) = &mut self.args {
            slots[0] = std::ptr::from_mut(x).cast();
            slots[1] = std::ptr::from_mut(y).cast();
            slots.as_mut_ptr()
        } else {
            null_mut()
        };
        for _ in 0..self.count {
            call!(
                self.api,
                hipModuleLaunchKernel(
                    self.function,
                    self.blocks,
                    1,
                    1,
                    BLOCK,
                    1,
                    1,
                    0,
                    self.stream,
                    params,
                    null_mut()
                )
            );
        }
        Ok(())
    }
    fn wait(&self) -> Result<()> {
        call!(self.api, hipStreamSynchronize(self.stream));
        Ok(())
    }
    fn profile_ns(&mut self) -> Result<Option<u64>> {
        call!(self.api, hipEventRecord(self.start, self.stream));
        self.submit()?;
        call!(self.api, hipEventRecord(self.end, self.stream));
        self.wait()?;
        let mut ms = 0f32;
        call!(self.api, hipEventElapsedTime(&mut ms, self.start, self.end));
        Ok((ms.is_finite() && ms > 0.).then_some((ms * 1e6) as u64))
    }
    fn close(self) -> Result<()> {
        call!(self.api, hipEventDestroy(self.end));
        call!(self.api, hipEventDestroy(self.start));
        call!(self.api, hipStreamDestroy(self.stream));
        Ok(())
    }
}
