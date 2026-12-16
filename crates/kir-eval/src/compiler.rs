// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded, process-local reuse of verified source and G13 compilations.
//! A single compiler can be shared by parallel search workers.
use super::{
    Binding, CaseSpec, CompileMetrics, EvalError, Evaluation, FloatMode, OptLevel, case_tg_threads,
    compile_metrics, finish_evaluation, interpret, parse_module_auto, select_kernel,
};
use kir::ir::{Kernel, Module};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

type BuildError = (&'static str, String);
type Slot<T> = Arc<OnceLock<Result<Arc<T>, BuildError>>>;

struct Lru<K, V> {
    entries: VecDeque<(K, Slot<V>)>,
    hits: usize,
    misses: usize,
}

impl<K, V> Lru<K, V> {
    fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }
}

/// Reserve the slot before starting work. Only workers requesting the same key
/// wait for each other. Failed builds are removed so the next request can retry.
fn get<K, V>(
    cache: &Mutex<Lru<K, V>>,
    capacity: usize,
    matches: impl Fn(&K) -> bool,
    key: impl FnOnce() -> K,
    build: impl FnOnce() -> Result<V, BuildError>,
) -> Result<(Arc<V>, bool), EvalError> {
    let lock = || cache.lock().unwrap_or_else(|e| e.into_inner());
    let slot = {
        let mut state = lock();
        if let Some(i) = state.entries.iter().position(|(k, _)| matches(k))
            && let Some(entry) = state.entries.remove(i)
        {
            state.hits += 1;
            let slot = entry.1.clone();
            state.entries.push_front(entry);
            slot
        } else {
            state.misses += 1;
            let slot = Arc::new(OnceLock::new());
            if capacity > 0 {
                if state.entries.len() >= capacity {
                    state.entries.pop_back();
                }
                state.entries.push_front((key(), slot.clone()));
            }
            slot
        }
    };
    // A worker can arrive after reservation but enter the initializer first.
    let mut hit = true;
    match slot.get_or_init(|| {
        hit = false;
        build().map(Arc::new)
    }) {
        Ok(value) => Ok((value.clone(), hit)),
        Err((stage, message)) => {
            lock()
                .entries
                .retain(|(_, existing)| !Arc::ptr_eq(existing, &slot));
            Err(EvalError::new(stage, message.clone()))
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub parse_hits: usize,
    pub parse_misses: usize,
    pub compile_hits: usize,
    pub compile_misses: usize,
}

struct CodeKey {
    opt: OptLevel,
    binding: Option<Binding>,
    kernel: StoredKernel,
}

enum StoredKernel {
    Parsed(Arc<Module>, usize),
    Bound(Kernel),
}

impl StoredKernel {
    fn matches(&self, kernel: &Kernel) -> bool {
        let stored = match self {
            Self::Parsed(module, index) => &module.kernels[*index],
            Self::Bound(k) => k,
        };
        // The Arc keeps this address live and immutable, even after source eviction.
        std::ptr::eq(stored, kernel) || stored == kernel
    }
}

/// An immutable artifact. On a hit, metrics.compile_us describes the original
/// build. Use cache_hit to distinguish that cost from the current lookup.
pub struct Compilation {
    pub metrics: Arc<CompileMetrics>,
    pub cache_hit: bool,
}

impl Compilation {
    pub fn into_metrics(self) -> CompileMetrics {
        let mut metrics = Arc::unwrap_or_clone(self.metrics);
        if self.cache_hit {
            metrics.compile_us = 0;
        }
        metrics
    }
}

/// A session keeps up to 64 source modules and 64 compiled entries by default.
/// Instances are independent. No disk state or runtime buffer contents are reused.
pub struct Compiler {
    capacity: usize,
    modules: Mutex<Lru<String, Module>>,
    code: Mutex<Lru<CodeKey, CompileMetrics>>,
}

impl Default for Compiler {
    fn default() -> Self {
        Self::new(64)
    }
}

impl Compiler {
    /// Set the maximum entry count per cache. Zero disables retention.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            modules: Mutex::new(Lru::new()),
            code: Mutex::new(Lru::new()),
        }
    }

    /// Drop both caches and reset counters. Outstanding handles remain valid.
    pub fn clear(&mut self) {
        *self = Self::new(self.capacity);
    }

    pub fn stats(&self) -> CacheStats {
        // Match the lock order used when retaining a parsed kernel on a code miss.
        let code = self.code.lock().unwrap_or_else(|e| e.into_inner());
        let modules = self.modules.lock().unwrap_or_else(|e| e.into_inner());
        CacheStats {
            parse_hits: modules.hits,
            parse_misses: modules.misses,
            compile_hits: code.hits,
            compile_misses: code.misses,
        }
    }

    /// Parse and verify KIR, PTX or disassembled AIR once per exact source string.
    pub fn parse(&self, source: &str) -> Result<Arc<Module>, EvalError> {
        get(
            &self.modules,
            self.capacity,
            |s| s == source,
            || source.to_owned(),
            || parse_module_auto(source).map(|(module, _)| module),
        )
        .map(|(module, _)| module)
    }

    /// Compile without execution. Cases whose specialization requires actual
    /// interpreter results must use evaluate, which resolves those bindings first.
    pub fn compile(
        &self,
        module: &Module,
        entry: Option<&str>,
        case: Option<&CaseSpec>,
        opt: OptLevel,
    ) -> Result<Compilation, EvalError> {
        let kernel = select_kernel(module, entry).map_err(|e| EvalError::new("kernel", e))?;
        if let Some(case) = case {
            if case.ordered_rendezvous() || case.collective_split() {
                return Err(EvalError::new(
                    "codegen",
                    "input-dependent binding requires evaluate",
                ));
            }
            let bound = case
                .bind_kernel(module, kernel)
                .map_err(|e| EvalError::new("codegen", e))?;
            self.compile_bound(module, &bound, opt, Some(case))
        } else {
            self.compile_bound(module, kernel, opt, None)
        }
    }

    fn retain_kernel(&self, module: &Module, kernel: &Kernel) -> StoredKernel {
        // Search mutations and case-dependent rewrites can own different IR.
        // Share only the actual immutable module returned by this session.
        if let Some(index) = module.kernels.iter().position(|k| std::ptr::eq(k, kernel)) {
            let modules = self.modules.lock().unwrap_or_else(|e| e.into_inner());
            for (_, slot) in &modules.entries {
                if let Some(Ok(parsed)) = slot.get()
                    && std::ptr::eq(parsed.as_ref(), module)
                {
                    return StoredKernel::Parsed(parsed.clone(), index);
                }
            }
        }
        StoredKernel::Bound(kernel.clone())
    }

    fn compile_bound(
        &self,
        module: &Module,
        kernel: &Kernel,
        opt: OptLevel,
        case: Option<&CaseSpec>,
    ) -> Result<Compilation, EvalError> {
        let start = std::time::Instant::now();
        let binding = case
            .map(|case| Binding::new(kernel, case))
            .transpose()
            .map_err(|e| EvalError::new("codegen", e))?;
        let (metrics, cache_hit) = get(
            &self.code,
            self.capacity,
            |key| key.opt == opt && key.binding == binding && key.kernel.matches(kernel),
            || CodeKey {
                opt,
                binding: binding.clone(),
                kernel: self.retain_kernel(module, kernel),
            },
            || {
                compile_metrics(kernel, opt, case_tg_threads(case), binding.as_ref(), start)
                    .map_err(|e| ("codegen", e))
            },
        )?;
        Ok(Compilation { metrics, cache_hit })
    }

    /// Interpret and simulate the same bytes, including aliased views and padding.
    /// Only the module and compiled code are cached, never caller data.
    pub fn evaluate_arena(
        &self,
        module: &Module,
        entry: &str,
        launch: super::Launch,
        memory: Vec<u8>,
        args: &[super::ArenaArg],
        opt: OptLevel,
    ) -> Result<Evaluation, EvalError> {
        let case =
            CaseSpec::arena(launch, memory, args).map_err(|e| EvalError::new("bindings", e))?;
        self.evaluate(module, Some(entry), &case, FloatMode::G13, opt, None)
    }

    /// Always run the CPU and simulator on this input. Only compilation is shared.
    pub fn evaluate(
        &self,
        module: &Module,
        entry: Option<&str>,
        case: &CaseSpec,
        mode: FloatMode,
        opt: OptLevel,
        baseline: Option<&[u8]>,
    ) -> Result<Evaluation, EvalError> {
        let kernel = select_kernel(module, entry).map_err(|e| EvalError::new("kernel", e))?;
        let (cpu, bound) = interpret(module, kernel, case, mode, baseline)?;
        let metrics = self
            .compile_bound(module, &bound, opt, Some(case))?
            .into_metrics();
        finish_evaluation(module, &bound, case, cpu, metrics, |_| {})
    }
}
