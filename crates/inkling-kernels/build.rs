use std::{env, fs, path::PathBuf, process::Command};

fn run(command: &mut Command) {
    let status = command
        .status()
        .unwrap_or_else(|err| panic!("{command:?}: {err}"));
    assert!(status.success(), "{command:?}: {status}");
}

fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let nasm = env::var_os("INKLING_NASM")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            // The workspace-local toolchain first, then `nasm` from PATH.
            let local = root.join("../../.tmp-toolchain/nasm/bin/nasm");
            if local.exists() { local } else { PathBuf::from("nasm") }
        });
    println!("cargo:rerun-if-env-changed=INKLING_NASM");
    println!("cargo:rerun-if-changed={}", nasm.display());
    let asm = root.join("asm");
    println!("cargo:rerun-if-changed={}", asm.display());
    let mut sources: Vec<_> = fs::read_dir(asm)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "asm"))
        .collect();
    sources.sort();

    let archive = out.join("libinkling_asm.a");
    if archive.exists() {
        fs::remove_file(&archive).unwrap();
    }
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&archive);
    for source in sources {
        let object = out.join(source.file_stem().unwrap()).with_extension("o");
        run(Command::new(&nasm)
            .args(["-f", "elf64"])
            .arg(&source)
            .arg("-o")
            .arg(&object));
        ar.arg(object);
    }
    run(&mut ar);
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=inkling_asm");
}
