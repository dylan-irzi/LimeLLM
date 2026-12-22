//! Decisiones del backend RKNN. No toca memoria del modelo ni del driver.
//!
//! El ejecutable experimental enlaza esta biblioteca en lugar de
//! `edgecore-runtime`. Por eso `edge_prefill` mantiene aquí el mismo contrato.
use std::ffi::c_void;

type Eval = extern "C" fn(*mut c_void, i32, i32) -> bool;

/// Prefill por bloques. Devuelve los tokens evaluados o -1 si los argumentos no valen.
#[no_mangle]
pub extern "C" fn edge_prefill(state: *mut c_void, total: i32, block: i32, eval: Eval) -> i32 {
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

/// Conjunto de matrices que comparten la entrada y se ejecutan en un solo envío.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Unit {
    pub k: u32,
    pub n: u32,
    pub bytes: u64,
    pub selected: u32,
    pub reserved: u32,
}

/// Costes medidos con `npu_bench` y con el perfilador del motor.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Costs {
    pub cpu_gmacs: f64,
    pub npu_gmacs: f64,
    /// ns por elemento al convertir A y C, ya repartido entre hilos.
    pub a_ns: f64,
    pub c_ns: f64,
    /// Coste fijo por envío, us.
    pub submit_us: f64,
}

/// Ahorro estimado en us para un bloque de `m` filas. Negativo si gana la CPU.
pub fn gain_us(u: &Unit, m: u32, c: &Costs) -> f64 {
    let (m, k, n) = (m as f64, u.k as f64, u.n as f64);
    let mac = m * k * n;
    let cpu = mac / c.cpu_gmacs / 1e3;
    let npu = mac / c.npu_gmacs / 1e3 + (m * k * c.a_ns + m * n * c.c_ns) / 1e3 + c.submit_us;
    cpu - npu
}

/// Elige unidades por ahorro por byte hasta agotar el presupuesto.
/// Devuelve los bytes seleccionados.
pub fn plan(units: &mut [Unit], m: u32, budget: u64, costs: &Costs) -> u64 {
    let mut order: Vec<(usize, f64)> = units
        .iter()
        .enumerate()
        .map(|(i, u)| (i, gain_us(u, m, costs)))
        .filter(|(i, g)| *g > 0.0 && units[*i].bytes > 0)
        .collect();
    let density = |(i, g): &(usize, f64)| g / units[*i].bytes as f64;
    order.sort_by(|a, b| density(b).total_cmp(&density(a)).then(a.0.cmp(&b.0)));
    let mut used = 0;
    for u in units.iter_mut() {
        u.selected = 0;
    }
    for (i, _) in order {
        if units[i].bytes <= budget - used {
            used += units[i].bytes;
            units[i].selected = 1;
        }
    }
    used
}

/// # Safety
/// `units` apunta a `count` elementos válidos y `costs` a una estructura válida.
#[no_mangle]
pub unsafe extern "C" fn edge_npu_plan(
    units: *mut Unit,
    count: usize,
    m: u32,
    budget: u64,
    costs: *const Costs,
) -> u64 {
    if units.is_null() || costs.is_null() || count == 0 {
        return 0;
    }
    plan(std::slice::from_raw_parts_mut(units, count), m, budget, &*costs)
}

/// Límites de `parts` tramos de `len` alineados. `out` recibe parts+1 valores.
pub fn split(len: u32, align: u32, out: &mut [u32]) -> bool {
    let parts = out.len() as u32 - 1;
    if parts == 0 || align == 0 || len % align != 0 || len / align < parts {
        return false;
    }
    let cells = len / align;
    for i in 0..=parts {
        out[i as usize] = (cells * i + parts / 2) / parts * align;
    }
    true
}

/// # Safety
/// `out` apunta a `parts`+1 enteros.
#[no_mangle]
pub unsafe extern "C" fn edge_npu_split(len: u32, align: u32, parts: u32, out: *mut u32) -> bool {
    if out.is_null() || parts == 0 {
        return false;
    }
    split(len, align, std::slice::from_raw_parts_mut(out, parts as usize + 1))
}

/// Filas del contexto RKNN para un bloque de `m` tokens. 0 indica CPU.
#[no_mangle]
pub extern "C" fn edge_npu_rows(m: i32, min: i32, block: i32) -> i32 {
    if m < min || m > block || m <= 0 {
        return 0;
    }
    [16, 32, 64, 128, 256]
        .into_iter()
        .find(|&r| r >= m && r < block)
        .unwrap_or(block)
}

/// Atención del prefill: NPU o CPU según el tamaño. Con 768 claves la NPU ya gana
/// en la placa. Por debajo de 512 la tesela va medio vacía.
#[no_mangle]
pub extern "C" fn edge_npu_attention(tokens: i32, keys: i64, dim: i32) -> bool {
    tokens >= 32 && keys >= ATTENTION_KEYS && dim > 0 && dim % 32 == 0 && dim <= 1024
}
const ATTENTION_KEYS: i64 = 512;

#[cfg(test)]
mod tests {
    use super::*;
    const C: Costs = Costs { cpu_gmacs: 145.0, npu_gmacs: 700.0, a_ns: 0.05, c_ns: 0.1, submit_us: 200.0 };

    fn unit(k: u32, n: u32) -> Unit {
        Unit { k, n, bytes: k as u64 * n as u64, selected: 9, reserved: 0 }
    }

    #[test]
    fn attention_moves_with_context() {
        assert!(!edge_npu_attention(1, 16384, 512)); // generación
        assert!(!edge_npu_attention(128, 256, 256));
        assert!(edge_npu_attention(128, 768, 256));
        assert!(edge_npu_attention(128, 16384, 512));
    }
    #[test]
    fn budget_is_respected() {
        let mut u = vec![unit(1536, 12288); 15];
        let used = plan(&mut u, 128, 100 << 20, &C);
        assert!(used <= 100 << 20);
        assert_eq!(u.iter().filter(|x| x.selected == 1).count(), 5);
    }
    #[test]
    fn cpu_wins_without_batch() {
        let mut u = vec![unit(1536, 2048)];
        assert_eq!(plan(&mut u, 1, u64::MAX, &C), 0);
        assert_eq!(u[0].selected, 0);
    }
    #[test]
    fn split_covers_everything() {
        let mut o = [0; 4];
        for n in [1536, 2560, 4096, 5120, 6144, 8960, 12288] {
            assert!(split(n, 32, &mut o));
            assert_eq!((o[0], o[3]), (0, n));
            assert!(o.windows(2).all(|w| w[1] > w[0] && (w[1] - w[0]) % 32 == 0));
        }
        assert!(!split(1000, 32, &mut o));
        assert!(!split(64, 32, &mut o));
    }
    #[test]
    fn rows() {
        assert_eq!(edge_npu_rows(128, 32, 128), 128);
        assert_eq!(edge_npu_rows(100, 32, 128), 128);
        assert_eq!(edge_npu_rows(33, 32, 512), 64);
        assert_eq!(edge_npu_rows(300, 32, 512), 512);
        assert_eq!(edge_npu_rows(1, 32, 128), 0);
    }
    #[test]
    fn full_context_is_evaluated() {
        extern "C" fn ok(_: *mut c_void, pos: i32, n: i32) -> bool {
            pos % 512 == 0 && n == (131071 - pos).min(512)
        }
        assert_eq!(edge_prefill(std::ptr::null_mut(), 131071, 512, ok), 131071);
        assert_eq!(edge_prefill(std::ptr::null_mut(), 0, 512, ok), -1);
    }
}
