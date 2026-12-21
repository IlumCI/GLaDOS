use std::process::Command;

#[test]
fn rejects_non_loopback_and_invalid_pool_arguments() {
    for args in [
        &["--pool", "192.0.2.1:3334"][..],
        &["--pool", "[2001:db8::1]:3334"],
        &["--pool", "localhost:3334"],
        &["--pool", "0.0.0.0:3334"],
        &["--pool", "127.0.0.1"],
        &["--pool"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_glados-miner"))
            .args(args)
            .output()
            .expect("run miner");
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("loopback IP"),
            "{args:?}: {:?}",
            output.stderr
        );
    }
}
