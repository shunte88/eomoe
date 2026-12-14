//! eomoe - Expert One-Way Context MoE LLM
//!
//! A memory-safe, massively scalable implementation of Mixture of Experts
//! Large Language Model system with efficient GPU memory management.

/// Launch a kernel on `$s.stream` (the CUDA engines): grid, block, optional dynamic shared memory, args.
macro_rules! launch {
    ($s:expr, $f:expr, $grid:expr, $block:expr, [$($a:ident),*]) => {
        launch!($s, $f, $grid, $block, 0, [$($a),*])
    };
    ($s:expr, $f:expr, $grid:expr, $block:expr, $smem:expr, [$($a:ident),*]) => {{
        let cfg = LaunchConfig { grid_dim: $grid, block_dim: ($block, 1, 1), shared_mem_bytes: $smem as u32 };
        let mut b = $s.stream.launch_builder(&$f);
        $(b.arg(&$a);)*
        unsafe { b.launch(cfg) }.expect("kernel launch");
    }};
}

pub mod expert_cache;
pub mod cli;
pub mod config;
pub mod constrain;
pub mod cpu;
pub mod cpu_moe;
pub mod generate;
pub mod gguf;
pub mod gpu;
pub mod glm;
pub mod ling;
pub mod gptoss;
pub mod hadamard;
pub mod nemotron;
pub mod nemotron_gpu;
pub mod harmony;
pub mod quant;
pub mod qwen35;
pub mod qwen3moe;
pub mod server;
pub mod template;
pub mod tokenizer;
pub mod top;
pub mod toolcall;
pub mod update;
