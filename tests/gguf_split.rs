//! Split GGUFs (llama.cpp `gguf-split`: NAME-00001-of-0000N.gguf) open as one model.
mod common;
use common::{write_gguf as write, Kv};
use eomoe::gguf::Gguf;

#[test]
fn split_gguf_opens_as_one_model_from_any_shard() {
    let dir = std::env::temp_dir().join(format!("eomoe-split-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p1 = dir.join("m-00001-of-00002.gguf");
    let p2 = dir.join("m-00002-of-00002.gguf");
    write(&p1, &[("general.architecture", Kv::Str("qwen3moe")), ("split.no", Kv::U16(0)), ("split.count", Kv::U16(2))], &[("a", &[2], &[1.0, 2.0])]);
    write(&p2, &[("split.no", Kv::U16(1)), ("split.count", Kv::U16(2))], &[("b", &[3], &[3.0, 4.0, 5.0]), ("c", &[1], &[6.0])]);

    for p in [&p1, &p2] {
        let g = Gguf::open(p).unwrap();
        assert_eq!(g.str("general.architecture"), Some("qwen3moe"));
        assert_eq!(g.tensors.len(), 3);
        for (n, want) in [("a", &[1.0, 2.0][..]), ("b", &[3.0, 4.0, 5.0]), ("c", &[6.0])] {
            assert_eq!(g.f32s(g.tensor(n).unwrap()), want, "{n}");
        }
    }

    std::fs::remove_file(&p2).unwrap();
    let e = Gguf::open(&p1).err().unwrap();
    assert!(e.contains("m-00002-of-00002.gguf"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "needs a real split model"]
fn real_split_model_opens() {
    let p = std::env::var("EOMOE_SPLIT_MODEL").unwrap_or_else(|_| {
        format!("{}/.local/share/eomoe/models/Qwen3-Coder-Next-Q4_K_M/Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf", std::env::var("HOME").unwrap())
    });
    let g = Gguf::open(&p).unwrap();
    let files: std::collections::BTreeSet<_> = g.tensors.iter().map(|t| t.file).collect();
    let mut types = std::collections::BTreeMap::new();
    g.tensors.iter().for_each(|t| *types.entry(format!("{:?}", t.ty)).or_insert(0) += 1);
    println!("{:?} {} tensors, shards {files:?}, {types:?}", g.str("general.architecture"), g.tensors.len());
    assert_eq!(files.len() as u64, g.u64("split.count").unwrap());
    assert_eq!(g.tensors.len() as u64, g.u64("split.tensors.count").unwrap());
    let last = g.tensors.last().unwrap();
    assert_eq!(g.data(last).len(), last.size);
}
