//! Single-stream prefill scheduler. Only ggml worker zero owns the RKNN cache.
use std::ffi::c_void;

type Ptr = *mut c_void;
type Eval = extern "C" fn(Ptr, i32, i32) -> bool;

#[no_mangle]
pub extern "C" fn edge_prefill(state: Ptr, total: i32, block: i32, eval: Eval) -> i32 {
    if total <= 0 || block <= 0 {
        return -1;
    }
    let mut pos = 0;
    while pos < total {
        let n = block.min(total - pos);
        if !eval(state, pos, n) {
            break;
        }
        pos += n;
    }
    pos
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Stats {
    used: u64,
    checked: u64,
    failed: u64,
    bytes: u64,
    prepare_us: u64,
    cpu_check_us: u64,
    npu_check_us: u64,
    warm_us: u64,
    worst_error: f64,
}

#[derive(Default, Clone, Copy, PartialEq)]
enum Route {
    #[default]
    New,
    Cpu,
    Npu,
}

fn choose(error: f64, cpu: u64, npu: u64, automatic: bool) -> Route {
    if !error.is_finite() || error > 0.03 || (automatic && npu as f64 >= cpu as f64 * 0.9) {
        Route::Cpu
    } else {
        Route::Npu
    }
}

#[cfg(not(test))]
mod dispatch {
    use super::*;
    use std::ffi::c_char;
    use std::time::Instant;

    extern "C" {
        fn edge_rk_open(name: *const c_char, m: i32, budget: u64, bytes: *mut u64) -> Ptr;
        fn edge_rk_close(job: Ptr);
    }
    struct Job(Ptr);
    impl Drop for Job {
        fn drop(&mut self) {
            unsafe { edge_rk_close(self.0) }
        }
    }

    #[derive(Default)]
    struct Slot {
        route: Route,
        job: Option<Job>,
    }

    pub struct Engine {
        slots: [Slot; 30], // gate and up for the first 15 layers, K=1536, N=6144
        budget: u64,
        m: i32,
        automatic: bool,
        stats: Stats,
    }

    #[no_mangle]
    pub extern "C" fn edge_new(m: i32, budget: u64, automatic: bool) -> *mut Engine {
        Box::into_raw(Box::new(Engine {
            slots: Default::default(),
            budget,
            m,
            automatic,
            stats: Stats::default(),
        }))
    }

    // All handles below are private to one CLI invocation. The C++ wrapper
    // serializes calls at threadpool barriers, then releases the handle once.
    #[no_mangle]
    pub unsafe extern "C" fn edge_release(p: *mut Engine) {
        drop(Box::from_raw(p));
    }

    #[no_mangle]
    pub unsafe extern "C" fn edge_stats(p: *const Engine) -> Stats {
        (*p).stats
    }

    #[no_mangle]
    pub unsafe extern "C" fn edge_plan(p: *mut Engine, index: usize, name: *const c_char) -> i32 {
        let engine = &mut *p;
        let slot = &mut engine.slots[index];
        if slot.route == Route::New {
            slot.route = Route::Cpu;
            let left = engine.budget - engine.stats.bytes;
            let required = 1536 * 6144 * 2 + engine.m as u64 * (3 * 1536 * 2 + 6144 * 2);
            if left < required {
                return 0;
            }
            let mut bytes = 0;
            let start = Instant::now();
            let job = edge_rk_open(name, engine.m, left, &mut bytes);
            engine.stats.prepare_us += start.elapsed().as_micros() as u64;
            if job.is_null() {
                engine.stats.failed += 1;
                engine.budget = engine.stats.bytes; // don't retry a failed device on every layer
                return 0;
            }
            engine.stats.bytes += bytes;
            slot.job = Some(Job(job));
            return 1; // request a CPU reference on first use
        }
        if slot.route == Route::Npu {
            2
        } else {
            0
        }
    }

    // The three ggml workers borrow disjoint shards until the next barrier.
    #[no_mangle]
    pub unsafe extern "C" fn edge_borrow(p: *mut Engine, index: usize) -> Ptr {
        (*p).slots[index]
            .job
            .as_ref()
            .map_or(std::ptr::null_mut(), |j| j.0)
    }

    // During validation y is the CPU reference. Later calls write y directly.
    #[no_mangle]
    pub unsafe extern "C" fn edge_execute(
        p: *mut Engine,
        index: usize,
        result: *const f32,
        y: *mut f32,
        check: bool,
        cpu_us: u64,
        run_us: u64,
    ) -> bool {
        let engine = &mut *p;
        let slot = &mut engine.slots[index];
        let stats = &mut engine.stats;
        let start = Instant::now();
        let len = engine.m as usize * 6144;
        slot.route = Route::Cpu;
        if result.is_null() {
            stats.failed += 1;
            return false;
        }
        let out = std::slice::from_raw_parts(result, len);
        if !out.chunks_exact(8).all(|chunk| {
            chunk
                .iter()
                .fold(0u32, |acc, v| acc | (!v.is_finite() as u32))
                == 0
        }) {
            stats.failed += 1;
            return false;
        }
        let npu_us = run_us + start.elapsed().as_micros() as u64;
        if check {
            let (mut delta, mut norm) = (0.0, 0.0);
            for (&a, &b) in out.iter().zip(std::slice::from_raw_parts(y, len)) {
                delta += (a as f64 - b as f64).powi(2);
                norm += (b as f64).powi(2);
            }
            let error = (delta / norm.max(1e-30)).sqrt();
            stats.checked += 1;
            stats.worst_error = stats.worst_error.max(error);
            stats.cpu_check_us += cpu_us;
            stats.npu_check_us += npu_us;
            let choice = choose(error, cpu_us, npu_us, engine.automatic);
            if !error.is_finite() || error > 0.03 {
                stats.failed += 1;
            }
            if choice == Route::Cpu {
                return false;
            }
        }
        if check {
            std::ptr::copy_nonoverlapping(result, y, len);
        } else {
            stats.warm_us += npu_us;
        }
        stats.used += 1;
        slot.route = Route::Npu;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn routing() {
        assert!(choose(0.01, 100, 40, true) == Route::Npu);
        assert!(choose(0.01, 100, 99, true) == Route::Cpu);
        assert!(choose(0.1, 100, 1, false) == Route::Cpu);
        assert!(choose(f64::NAN, 100, 1, false) == Route::Cpu);
    }
    #[test]
    fn no_truncation() {
        extern "C" fn verify(_: Ptr, pos: i32, count: i32) -> bool {
            pos % 128 == 0 && count == (131071 - pos).min(128)
        }
        assert_eq!(
            edge_prefill(std::ptr::null_mut(), 131071, 128, verify),
            131071
        );
        assert_eq!(edge_prefill(std::ptr::null_mut(), 0, 128, verify), -1);
    }
}
