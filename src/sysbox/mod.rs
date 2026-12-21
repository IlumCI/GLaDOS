//! sysbox -- the system's action surface.
//!
//! Shaped like busybox: one table of small applets, each with a name, an
//! argument spec, a line of help, and a flag saying whether it can change
//! anything. The shape is borrowed because it is the right shape for something
//! that is not only typed at.
//!
//! GLaDOS is meant to be run by the model in `crate::ai`, and a model needs its
//! available actions described to it and its dangerous ones fenced off. A flat
//! enumerable table gives both: `APPLETS` renders directly into a prompt, and
//! `mutates` is the leash -- read-only applets can be handed over long before
//! the rest are. That is also why results are computed before they are
//! printed rather than being formatted on the fly; the printer is one consumer
//! of an applet's result and the model will be another.
//!
//! The namespace underneath is not a filesystem in any sense a POSIX program
//! would recognise -- see `tree`. The consequences show up in the applet list:
//! `cp` is constant time on any size, `same` compares whole subtrees in one
//! step, `rm` cannot destroy content, and a snapshot costs nothing. Those are
//! not features bolted on, they are what content addressing already implies.

pub mod stored;
pub mod tree;

use crate::gfx::console::{self, LTCYAN, LTGREEN, LTGRAY, LTRED, WHITE, YELLOW};
use crate::kprintln;
use crate::aiksi;
use crate::store::{self, cas};
use crate::sync::Racy;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use tree::{Node, Written};

pub struct Applet {
    pub name: &'static str,
    pub args: &'static str,
    pub help: &'static str,
    /// Whether this applet can change persistent content. The division is by
    /// effect, not by danger: `cd` moves the cursor around the namespace and
    /// counts as read-only, `rm` only detaches a name and still counts as
    /// mutating.
    pub mutates: bool,
}

pub const APPLETS: &[Applet] = &[
    Applet { name: "sysbox", args: "",             help: "this list", mutates: false },
    Applet { name: "ls",     args: "[path]",       help: "list a directory", mutates: false },
    Applet { name: "cd",     args: "[path|-]",     help: "change directory", mutates: false },
    Applet { name: "pwd",    args: "",             help: "print working directory", mutates: false },
    Applet { name: "tree",   args: "[path]",       help: "list recursively", mutates: false },
    Applet { name: "cat",    args: "<path>",       help: "print a file", mutates: false },
    Applet { name: "stat",   args: "<path>",       help: "address, kind, size", mutates: false },
    Applet { name: "hash",   args: "<path>",       help: "content address", mutates: false },
    Applet { name: "same",   args: "<a> <b>",      help: "compare two subtrees in one step", mutates: false },
    Applet { name: "du",     args: "[path]",       help: "apparent bytes vs bytes that exist", mutates: false },
    Applet { name: "find",   args: "<text>",       help: "search names and content", mutates: false },
    Applet { name: "diff",   args: "<seq> [seq]",  help: "compare snapshots, skipping equal subtrees", mutates: false },
    Applet { name: "snaps",  args: "",             help: "list snapshots", mutates: false },
    Applet { name: "fsck",   args: "",             help: "verify every stored object against its address", mutates: false },
    Applet { name: "mkdir",  args: "<path>",       help: "create a directory and its parents", mutates: true },
    Applet { name: "write",  args: "<path> <text>", help: "write a file", mutates: true },
    Applet { name: "rm",     args: "<path>",       help: "detach a name; content survives", mutates: true },
    Applet { name: "mv",     args: "<a> <b>",      help: "rename", mutates: true },
    Applet { name: "cp",     args: "<a> <b>",      help: "copy; constant time at any size", mutates: true },
    Applet { name: "snap",   args: "",             help: "commit the working tree as a snapshot", mutates: true },
    Applet { name: "back",   args: "<seq>",        help: "load a past snapshot into the working tree", mutates: true },
    // Always mutating, by construction rather than by inspection: a program
    // can reach `write`, and `write` mutates, so no static analysis of the
    // source may claim otherwise. The read-only grammar therefore never
    // carries it, whatever the tool's text says.
    Applet { name: "run",    args: "<path>",       help: "execute a lang program from the namespace", mutates: true },
    // The model's own way to keep something. It is in this table rather than
    // being a parse of the model's prose, because everything else it does goes
    // through this table: the decoding grammar is built from it, so `remember`
    // is reachable by the same route as `ls`, and an answer that merely *says*
    // it will remember cannot be mistaken for one that did.
    Applet { name: "remember", args: "<text>",     help: "keep a fact about the operator", mutates: true },
    // A program this kernel did not compile, at ring 3, named out of a closed
    // table rather than by path -- `linux::program` says why the set has to be
    // enumerable and why its directory sits outside what a guest may write.
    //
    // Mutating by construction, exactly as `run` is: a guest may write inside
    // `/tmp`, so no inspection of the binary may claim otherwise and the
    // read-only grammar never carries it. That it is *more* contained than
    // `run` -- ring 3, its own page-table root, every pointer it hands back
    // bounds-checked, no socket surface, a deadline, and since the fault work
    // a crash that ends only itself -- is a reason to be comfortable offering
    // it at all, and not a reason to call it read-only.
    Applet { name: "linux",  args: "<program> [args...]", help: "run an installed Linux program at ring 3", mutates: true },
    // A declared site by name, or a link of the page last read by number --
    // `net::reader` says why the first move is a closed table and every move
    // after it is an index.
    //
    // Mutating, and this is the one row where that word is doing a different
    // job. Nothing persistent changes; what happens is that a packet leaves
    // the machine and bytes a stranger chose come back into the model's own
    // prompt. `mutates` is what `harness::Trust::ReadOnly` filters on, so it
    // is this table's only word for "not safe to hand a read-only agent", and
    // that is exactly what a fetch is not. `eval.rs` draws the same line for
    // `Touch::Net` and draws it in the same place: `net_ifaces` is Read and
    // `tcp_connect` is not.
    Applet { name: "web",    args: "[site|link]",  help: "read a declared site, or follow a link by number", mutates: true },
];

/// Resolve a path the way every applet does, against the working directory.
///
/// Public because a capability check has to run on the *resolved* path. A jail
/// tested against what was typed is defeated by `../..`, and the resolution is
/// already here -- duplicating it in the caller is how the two drift apart and
/// the check starts passing things the write then puts somewhere else.
pub fn resolve_path(path: &str) -> String {
    if let Some(r) = with(|s| show(&parse(&s.cwd, path))) {
        return r;
    }
    // No namespace yet -- the boot selftests run before `init`. An absolute
    // path does not need a working directory to resolve, and answering "/" for
    // one would make a capability check refuse something it should allow.
    show(&path_of(path))
}

// Keep the persistent credentials and the maker's shared guest handoff
// private, including the guest overlay's version of the cloud key.
const PRIVATE_PATHS: &[&str] = &[
    crate::linux::netctl::KNOWN,
    crate::ai::maker::CLOUD_KEY,
    "/linux/root/etc/maker/cloud.key",
    crate::ai::maker::CLOUD_HANDOFF_KEY,
];

/// Compare canonical path components. Content summaries also need to
/// exclude ancestors: their hashes and stats may depend on a private child.
fn protects(path: &[String], summary: bool) -> bool {
    PRIVATE_PATHS.iter().any(|private| {
        let parts = private[1..].split('/');
        let len = parts.clone().count();
        (summary || path.len() >= len)
            && path.iter().zip(parts).all(|(part, secret)| part == secret)
    })
}

/// Whether an applet can change persistent content, or `None` if there is no
/// such applet.
///
/// The same flag `harness::Trust::ReadOnly` filters the model's grammar with,
/// so "safe to call" has one definition in this tree rather than two that
/// drift.
pub fn applet_mutates(name: &str) -> Option<bool> {
    APPLETS.iter().find(|a| a.name == name).map(|a| a.mutates)
}

/// An applet's argument spec and help line, for a caller building a prompt.
///
/// Answers the table's own two strings rather than a sentence composed here:
/// the usage an operator reads from `sysbox` and the usage the model is told
/// have to be the same, or a decode is being guided by a description of an
/// applet that does not exist.
pub fn applet_usage(name: &str) -> Option<(&'static str, &'static str)> {
    APPLETS.iter().find(|a| a.name == name).map(|a| (a.args, a.help))
}

pub fn is_applet(name: &str) -> bool {
    APPLETS.iter().any(|a| a.name == name)
}

// --- state --------------------------------------------------------------

pub struct Sysbox {
    root: Node,
    cwd: Vec<String>,
    prev: Vec<String>,
    /// What is already on disk, keyed by content address. Persists across
    /// snapshots so an unchanged subtree is never written twice.
    written: Written,
}

static BOX: Racy<Option<Sysbox>> = Racy::new(None);

/// The interpreter tools run on.
///
/// Deliberately not the shell's REPL session: a skill must not reach the
/// variables the operator was playing with, and the operator's session must
/// not inherit a tool's leftovers. State persists across invocations within
/// a boot, so a tool can keep a workspace the way a REPL does -- and the
/// interpreter's own step budget is what stops a model-written `while (1)`
/// from wedging the agent task, since the loop's abort check only fires
/// between steps.
static TOOLS: Racy<Option<aiksi::Interp>> = Racy::new(None);

fn with_tools<R>(f: impl FnOnce(&mut aiksi::Interp) -> R) -> Option<R> {
    unsafe { TOOLS.get().as_mut().map(f) }
}

/// Build the initial namespace.
///
/// It exists in RAM whether or not there is a disk. A store does not create the
/// namespace, it only lets it outlive a reboot -- which is the right way round
/// for a system that intends to treat memory and storage as one thing.
pub fn init() {
    let mut sb = Sysbox {
        root: Node::empty_dir(),
        cwd: Vec::new(),
        prev: Vec::new(),
        written: Written::default(),
    };
    let _ = tree::put(&mut sb.root, &path_of("/sys/readme"), Node::Blob(
        b"sysbox: every object is its own address.\n\
          cp is free, rm keeps the bytes, snapshots cost nothing.\n\
          type 'sysbox' for the applet list.\n".to_vec()));
    let _ = tree::put(&mut sb.root, &path_of("/tmp/.keep"), Node::Blob(Vec::new()));
    let _ = tree::put(&mut sb.root, &path_of("/ai/.keep"), Node::Blob(Vec::new()));
    seed_lib(&mut sb);
    seed_tools(&mut sb);
    seed_apps(&mut sb);
    unsafe {
        *BOX.get() = Some(sb);
        *TOOLS.get() = Some(aiksi::Interp::new());
    }
    // After the namespace exists and before anything looks for a program.
    // A restored snapshot can be older than the rename, so this is not a
    // one-time upgrade step that can be deleted next week -- it runs whenever
    // a store is mounted, and costs a directory listing when there is nothing
    // to do.
    let moved = crate::app::migrate_extension();
    if moved > 0 {
        kprintln!("  [app] carried {} program(s) to code.ai&xi", moved);
    }
}

/// The starter skills. Shipped rather than documented, so the convention is
/// demonstrated by working examples the first time anything lists /ai/tools.
/// Re-seeded after a snapshot restore, because a snapshot taken before these
/// existed would otherwise come back without them -- the same reasoning the
/// corpus seeding in ai::init follows.
/// The one application that ships with the system.
///
/// Hand-written, and that is the point of it: the format has to be shown to
/// work with a program a person wrote before anything is asked to generate
/// one. It is also the worked example -- a panel document with a live `rows`
/// line, a program that keeps its state in the namespace, and actions that go
/// back through `app` rather than through the shell's vocabulary.
fn seed_apps(sb: &mut Sysbox) {
    let _ = tree::put(&mut sb.root, &path_of("/app/todo/panel.ui"), Node::Blob(
        b"panel\t1\n\
title\tToDo\n\
field\tnew\tapply app todo add\t\n\
sep\n\
heading\tTasks\n\
rows\trows\n\
sep\n\
button\trun app todo clear\tClear all\n\
button\tclose\tClose\n".to_vec()));
    let _ = tree::put(&mut sb.root, &path_of("/app/todo/code.ai&xi"), Node::Blob(
        b"// a list you can add to and tick off\n\
fn file() { return \"/app/todo/items\" }\n\
fn all() {\n\
  if (exists(file())) { return read(file()) }\n\
  return \"\"\n\
}\n\
fn add(what) {\n\
  if (len(what) > 0) { write(file(), all() + what + \"\\n\") }\n\
  return \"\"\n\
}\n\
fn clear() {\n\
  write(file(), \"\")\n\
  return \"\"\n\
}\n\
// remove the first line equal to `what`\n\
fn drop(what) {\n\
  text = all()\n\
  out = \"\"\n\
  line = \"\"\n\
  gone = 0\n\
  i = 0\n\
  while (i < len(text)) {\n\
    c = get(text, i)\n\
    if (c == \"\\n\") {\n\
      if (line == what) {\n\
        if (gone == 1) { out = out + line + \"\\n\" }\n\
        gone = 1\n\
      } else { out = out + line + \"\\n\" }\n\
      line = \"\"\n\
    } else { line = line + c }\n\
    i = i + 1\n\
  }\n\
  write(file(), out)\n\
  return \"\"\n\
}\n\
// one panel line per item; pressing one drops it\n\
fn rows() {\n\
  text = all()\n\
  out = \"\"\n\
  line = \"\"\n\
  i = 0\n\
  while (i < len(text)) {\n\
    c = get(text, i)\n\
    if (c == \"\\n\") {\n\
      out = out + \"item\\trun app todo drop \" + line + \"\\t\" + line + \"\\n\"\n\
      line = \"\"\n\
    } else { line = line + c }\n\
    i = i + 1\n\
  }\n\
  return out\n\
}\n".to_vec()));
}

/// The shared library at `/lib`, which `Interp::import` will admit to a
/// sandboxed program where it admits nothing else outside that program's own
/// subtree. Seeded rather than left empty: an import path with nothing in it
/// is a jail around an empty room.
fn seed_lib(sb: &mut Sysbox) {
    // Every row of `aiksi::LIBS`, rather than a call per library. One list
    // means adding a library and forgetting to seed it is not a thing that can
    // happen, and the boot check that walks `/lib` walks the same list.
    for (path, src) in crate::aiksi::LIBS {
        let _ = tree::put(&mut sb.root, &path_of(path), Node::Blob(src.as_bytes().to_vec()));
    }
}

fn seed_tools(sb: &mut Sysbox) {
    let _ = tree::put(&mut sb.root, &path_of("/ai/tools/hello.ai&xi"), Node::Blob(
        b"// says hello; the smallest working skill\n\
          println(\"hello from a tool\")\n".to_vec()));
    let _ = tree::put(&mut sb.root, &path_of("/ai/tools/status.ai&xi"), Node::Blob(
        b"// one-line status card: ticks and task count\n\
          println(\"ticks\", ticks(), \"tasks\", tasks())\n".to_vec()));
    // A tool with a function in it, deliberately.
    //
    // Every seeded tool was one line, and that is how `run` shipped unable to
    // execute any file containing a function without anyone noticing: the
    // examples could not exercise the defect. One multi-line example makes the
    // whole path load-bearing at boot.
    let _ = tree::put(&mut sb.root, &path_of("/ai/tools/count.ai&xi"), Node::Blob(
        b"// what is in a directory, by kind: run /ai/tools/count.ai&xi\n\
          fn tally(path: str): str {\n\
            dirs = 0\n\
            files = 0\n\
            names = ls(path)\n\
            n = 0\n\
            while (n < len(names)) {\n\
              s = stat(path + \"/\" + get(names, n))\n\
              if (s.is_dir) { dirs = dirs + 1 } else { files = files + 1 }\n\
              n = n + 1\n\
            }\n\
            return files + \" file(s), \" + dirs + \" director(ies)\"\n\
          }\n\
          println(tally(\"/ai/tools\"))\n".to_vec()));
}

/// Adopt the newest snapshot as the working tree, if there is one.
///
/// This is the small end of the wedge the whole store design is pointed at: a
/// reboot should not be an event the namespace can perceive. Today it restores
/// what was explicitly snapshotted; the intent is that it eventually restores
/// live memory and `snap` stops being something anyone types.
pub fn restore_latest() {
    let seq = match store::with(|st| st.sb.seq) {
        None => return,
        Some(s) => s,
    };
    let loaded = store::with(|st| root_of(st, seq)).flatten();
    match loaded {
        None => {}
        Some(node) => {
            let files = tree::stats(&node).files;
            with(|s| {
                s.root = node;
                // Everything already on disk is already written. Without
                // seeding this, the first snap after a boot would rewrite the
                // entire tree it just finished reading.
                let _ = store::with(|st| index_written(st, s));
                // A snapshot older than the starter skills restores without
                // them; put them back so the convention survives reboots.
                if children("/ai/tools").is_empty() {
                    seed_tools(s);
                    seed_apps(s);
                }
                // **Unconditionally, and the guard that used to be here was a
                // real bug.** It asked whether `/lib` was *empty*, when the
                // question is whether it holds every library this image
                // carries -- so the moment the set grew from six to seven,
                // every machine that had ever taken a snapshot restored the
                // six it already had and the seventh never appeared. Nothing
                // said so; `use "/lib/chem"` simply answered that there was
                // no such file, on a kernel that had it compiled in.
                //
                // So `/lib` belongs to the image rather than to the machine:
                // it is seeded from `LIBS` at every boot and an edit made
                // there does not survive one. That is the same rule the
                // routing corpus follows and the reason it can be relied on at
                // all -- a program that needs its own version of something
                // keeps it in its own subtree, which is where the jail admits
                // it anyway. `/ai/tools` is deliberately not like this: it is
                // where `agent learn` writes, so it is the machine's and is
                // only re-seeded when it has been emptied.
                seed_lib(s);
            });
            console::set_color(LTGREEN);
            kprintln!("  restored snapshot {} ({} files)", seq, files);
            console::set_color(LTGRAY);
        }
    }
}

/// Rebuild the written-set by re-walking what is on disk, so a restored tree
/// knows its own contents are already stored.
fn index_written(st: &cas::Store, s: &mut Sysbox) -> Option<()> {
    let m = st.read_manifest(&st.sb.root).ok()?;
    let e = m.entries.first()?;
    index_walk(st, &e.chunk, tree::KIND_DIR, 0, &mut s.written);
    Some(())
}

fn index_walk(st: &cas::Store, r: &cas::ChunkRef, kind: u8, depth: usize, w: &mut Written) {
    if depth > tree::MAX_DEPTH {
        return;
    }
    // A blob's chunk address IS its content address, so the ChunkRef is
    // memoised directly -- **and the read that used to happen first was pure
    // waste**, since the bytes it fetched were never looked at. Every blob on
    // the disk was read and hashed here, and then read and hashed again by
    // `read_node` one call earlier, to produce a memo entry available from the
    // reference alone.
    if kind == tree::KIND_BLOB {
        w.insert(r.hash, *r);
        return;
    }
    let raw = match st.get(r) {
        Ok(v) => v,
        Err(_) => return,
    };
    let entries = match tree::decode_dir(&raw) {
        Some(v) => v,
        None => return,
    };
    let mut rebuilt = Vec::new();
    for (name, k, cr, _) in &entries {
        index_walk(st, cr, tree::base_kind(*k), depth + 1, w);
        rebuilt.push((name.clone(), *k, *cr));
    }
    // A directory's chunk address covers block locations, so it is not the
    // content address `content_hash` computes. Recover the content address the
    // only way available here: rebuild the node and hash it.
    if let Ok(node) = read_node(st, r, tree::KIND_DIR, depth) {
        w.insert(tree::content_hash(&node), *r);
    }
}

/// **Under the guest lock, with interrupts off**, because the namespace is
/// reached from two kinds of task: a guest's syscalls -- `/tmp` writes, a
/// library opened -- and every kernel task. A guest syscall runs with
/// interrupts off and holds the guest lock, so it is atomic against other
/// guests; a kernel task walking the tree was not atomic against anything. The
/// timer preempted the shell halfway down a path, a guest's `close` committed
/// a file into the same directory, and the shell resumed walking freed
/// memory -- found as a game hanging or faulting in LLVM, one run in one, as
/// soon as the shell's idle loop started reading `/etc/net/known` every tick.
/// Taking both here closes it for every caller at once, on one core or many.
fn with<R>(f: impl FnOnce(&mut Sysbox) -> R) -> Option<R> {
    let took = crate::linux::syscall::big_take();
    let flags: u64;
    unsafe { core::arch::asm!("pushfq; pop {}", out(reg) flags, options(nomem, preserves_flags)) };
    crate::cpu::disable_interrupts();
    let r = unsafe { BOX.get().as_mut().map(f) };
    if flags & (1 << 9) != 0 {
        crate::cpu::enable_interrupts();
    }
    if took {
        crate::linux::syscall::big_unlock();
    }
    r
}

fn path_of(s: &str) -> Vec<String> {
    parse(&[], s)
}

/// Resolve a path against a working directory. Absolute if it starts with `/`.
fn parse(cwd: &[String], s: &str) -> Vec<String> {
    let mut out: Vec<String> = if s.starts_with('/') { Vec::new() } else { cwd.to_vec() };
    for part in s.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            p => out.push(p.to_string()),
        }
    }
    out
}

fn show(path: &[String]) -> String {
    if path.is_empty() {
        return "/".to_string();
    }
    let mut s = String::new();
    for p in path {
        s.push('/');
        s.push_str(p);
    }
    s
}

static ERRORS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static LAST_ERROR: crate::sync::Spin<String> = crate::sync::Spin::new(String::new());

/// How many applet errors have been printed, so a caller can tell whether
/// the command it just dispatched said no.
pub fn errors() -> usize {
    ERRORS.load(core::sync::atomic::Ordering::Acquire)
}

/// The words of the last one.
pub fn last_error() -> String {
    LAST_ERROR.lock_irq().clone()
}

fn err(msg: &str) {
    ERRORS.fetch_add(1, core::sync::atomic::Ordering::AcqRel);
    *LAST_ERROR.lock_irq() = String::from(msg);
    console::set_color(LTRED);
    kprintln!("  {}", msg);
    console::set_color(LTGRAY);
}

// --- dispatch -----------------------------------------------------------

/// Returns false if `cmd` is not an applet, so the shell can fall through to
/// the language interpreter.
pub fn dispatch(cmd: &str, rest: &str) -> bool {
    dispatch_in_view(cmd, rest, false)
}

/// A read-only applet is not necessarily safe to run on the sandbox view.
pub fn sandbox_applet(cmd: &str) -> bool {
    matches!(cmd, "sysbox" | "pwd" | "ls" | "cd" | "tree" | "cat" | "stat"
        | "hash" | "same" | "du" | "find")
}

pub fn dispatch_in_view(cmd: &str, rest: &str, sandbox: bool) -> bool {
    if !is_applet(cmd) || (sandbox && !sandbox_applet(cmd)) {
        return false;
    }
    if !is_ready() {
        err("sysbox is not initialised");
        return true;
    }
    let a1 = rest.split_whitespace().next().unwrap_or("");
    let a2 = rest.split_whitespace().nth(1).unwrap_or("");

    match cmd {
        "sysbox" => list_applets(),
        "pwd" => {
            with(|s| kprintln!("  {}", show(&s.cwd)));
        }
        "ls" => cmd_ls(a1, sandbox),
        "cd" => cmd_cd(a1, sandbox),
        "tree" => cmd_tree(a1, sandbox),
        "cat" => cmd_cat(a1, sandbox),
        "stat" => cmd_stat(a1, sandbox),
        "hash" => cmd_hash(a1, sandbox),
        "same" => cmd_same(a1, a2, sandbox),
        "du" => cmd_du(a1, sandbox),
        "find" => cmd_find(rest.trim(), sandbox),
        "mkdir" => cmd_mkdir(a1),
        "write" => cmd_write(a1, rest),
        "rm" => cmd_rm(a1),
        "mv" => cmd_move(a1, a2, true),
        "cp" => cmd_move(a1, a2, false),
        "snap" => cmd_snap(),
        "snaps" => cmd_snaps(),
        "back" => cmd_back(a1),
        "diff" => cmd_diff(a1, a2),
        "fsck" => cmd_fsck(),
        "run" => cmd_run(a1),
        "remember" => cmd_remember(rest),
        "linux" => cmd_linux(rest.trim()),
        "web" => cmd_web(rest.trim()),
        _ => {}
    }
    true
}

/// Execute a lang program from the namespace, line by line, on the tool
/// interpreter.
///
/// Lines, not the whole file at once: the REPL is line-oriented and skills
/// are written to the same shape, so a tool reads like the code it is. The
/// first failing line stops the tool and names itself -- an error an agent
/// can read and react to beats a half-explained silence. The value of each
/// expression line is printed, because a tool's intermediate results are
/// exactly what an episode's observation wants to contain.
/// True while `cmd_run` is executing a program.
///
/// A program can reach `applet("run other")` through the interpreter's own
/// `applet` builtin, and that path comes back here. `with_tools` would then
/// take a second `&mut` to the one interpreter through `Racy`, which is the
/// single-core interior mutability `src/sync.rs` grants on the understanding
/// that nothing re-enters. Refused rather than nested: a second borrow is
/// undefined behaviour, and the only honest fix at this depth is to say no.
static RUNNING: AtomicBool = AtomicBool::new(false);

/// Where the operator records the skills allowed to keep operator powers.
///
/// One hex hash per line, and the hash is of the file's *bytes*, so editing a
/// skill revokes its trust by construction. That is the same property
/// `app::manifest` gets by putting the `raw` bit inside the hash, and it is
/// the reason trust cannot be inherited by a later version of a program.
const TRUSTED: &str = "/ai/tools/.trusted";

/// Steps a sandboxed skill may take.
///
/// Generous -- a skill that walks a directory tree does real work -- and
/// bounded, because the loop's abort check only fires between steps and a
/// machine-written `while (1)` would otherwise wedge whichever task ran it.
/// `with_step_budget` clamps to `STEP_BUDGET`, so this can only ever narrow.
const SKILL_BUDGET: u64 = 5_000_000;

fn hex32_of(h: &[u8; 32]) -> String {
    let mut s = String::new();
    for b in h {
        s.push(char::from_digit((b >> 4) as u32, 16).unwrap_or('0'));
        s.push(char::from_digit((b & 0xF) as u32, 16).unwrap_or('0'));
    }
    s
}

/// Whether these exact bytes have been trusted by the operator.
fn skill_trusted(h: &[u8; 32]) -> bool {
    let want = hex32_of(h);
    let Some(b) = read_blob(TRUSTED) else { return false };
    let Ok(text) = core::str::from_utf8(&b) else { return false };
    text.lines().any(|l| l.trim() == want)
}

pub fn skill_trust(prefix: &str) -> Option<String> {
    // Resolve a prefix against what is actually in /ai/tools, so the operator
    // types eight characters like everywhere else -- and so trusting a hash
    // that names no file on disk is impossible.
    let mut found: Option<String> = None;
    for name in children("/ai/tools") {
        let mut path = String::from("/ai/tools/");
        path.push_str(&name);
        let Some(b) = read_blob(&path) else { continue };
        let h = hex32_of(&crate::store::sha256::hash(&b));
        if h.starts_with(prefix) {
            if found.is_some() {
                return None; // ambiguous: refuse rather than trust the first
            }
            found = Some(h);
        }
    }
    let h = found?;
    let mut buf = read_blob(TRUSTED).unwrap_or_default();
    if let Ok(t) = core::str::from_utf8(&buf) {
        if t.lines().any(|l| l.trim() == h) {
            return Some(h);
        }
    }
    if !buf.is_empty() && !buf.ends_with(b"\n") {
        buf.push(b'\n');
    }
    buf.extend_from_slice(h.as_bytes());
    buf.push(b'\n');
    if write_blob(TRUSTED, buf) { Some(h) } else { None }
}

pub fn skill_untrust_all() -> bool {
    write_blob(TRUSTED, Vec::new())
}

/// Every skill, with its hash and whether it is trusted.
pub fn skill_list() -> Vec<(String, String, bool)> {
    let mut out = Vec::new();
    for name in children("/ai/tools") {
        if name.starts_with('.') {
            continue;
        }
        let mut path = String::from("/ai/tools/");
        path.push_str(&name);
        let Some(b) = read_blob(&path) else { continue };
        let h = crate::store::sha256::hash(&b);
        out.push((name, hex32_of(&h), skill_trusted(&h)));
    }
    out
}

fn cmd_run(path: &str) {
    if path.is_empty() {
        kprintln!("  usage: run <path>");
        return;
    }
    let Some(bytes) = read_blob(path) else {
        kprintln!("  run: no such file '{}'", path);
        return;
    };
    if RUNNING.swap(true, Ordering::Acquire) {
        kprintln!("  run: already running a program -- a program cannot run another");
        return;
    }
    let text = String::from_utf8_lossy(&bytes).into_owned();
    // The whole file at once, not a line at a time.
    //
    // It was a line at a time, and that made a multi-line program impossible:
    // `fn add(a, b) {` is not a statement, so any file containing a function
    // failed on its first line. `lex` already treats a newline as whitespace
    // and `parse` already consumes statements until end of input, so a file
    // has always been a legal program -- the loop was the only thing insisting
    // otherwise. Nothing noticed because every seeded tool is one line and
    // every case in `aiksi::selftest` was a single-line string.
    //
    // The cost is the per-line `= value` echo, and the line number in a parse
    // error. Programs that want output call `println`, which the replay
    // programs `agent learn` writes already do.
    // **A skill is not automatically the operator.**
    //
    // Every program under /ai/tools used to run on `TOOLS`, which is
    // `Interp::new()` -- operator capabilities: raw memory, I/O ports, the
    // network, the model, the framebuffer. An *app* has been jailed since
    // `app::call` was written; a *tool* was not, and `agent learn` writes
    // tools, and a shared skill from a stranger is a tool. That was the widest
    // hole in the system and it was open by omission rather than by argument.
    //
    // The split follows `app::call` exactly: operator powers only for bytes
    // the operator has named, everything else fresh and sandboxed. Identity is
    // the hash of the file, so editing a trusted skill revokes its trust
    // without anyone having to remember to.
    let h = crate::store::sha256::hash(&bytes);
    let out = if skill_trusted(&h) {
        // The persistent session, deliberately: a trusted tool keeps a
        // workspace across invocations, which is the whole reason `TOOLS` is
        // not the shell's REPL.
        with_tools(|tools| aiksi::eval_line(tools, &text))
    } else {
        // Its own subtree, so two skills cannot reach each other's scratch,
        // and a fresh interpreter so nothing survives a run.
        //
        // The jail mirrors the program's own resolved path under
        // `/ai/tools/scratch`, so `/ai/tools/mk.ai&xi` writes under
        // `/ai/tools/scratch/ai/tools/mk.ai&xi`. A mirror rather than a
        // prettier name because the property being bought is that two
        // different programs can never share a jail, and a bijection is the
        // only way to have that for free.
        //
        // The name it replaces was the file's leaf with its extension
        // stripped, taken off the raw argument, and it failed both ways.
        // `run /ai/tools/evil.ai&xi/` still runs -- `parse` drops the trailing
        // slash -- but `rsplit('/')` then saw an empty component, so the jail
        // collapsed to `/ai/tools/scratch` itself, the parent of every other
        // skill's scratch, and an untrusted program could read and overwrite
        // the persisted state of every skill on the machine. Less
        // dramatically, `mk.ai&xi`, `mk.bak` and `mk.old` all stemmed to `mk`,
        // and `run` takes any namespace path, so `/app/report.ai&xi` and
        // `/ai/tools/report.ai&xi` shared one too. Resolving first fixes the
        // first; mirroring the whole path fixes the rest.
        let parts = with(|s| parse(&s.cwd, path)).unwrap_or_default();
        // A path that resolves to nothing is the root of the namespace, and
        // the root is not a jail. `read_blob` succeeded above so this should
        // be unreachable; refusing rather than trusting that is the difference
        // between a bug and a hole.
        if parts.is_empty() {
            RUNNING.store(false, Ordering::Release);
            kprintln!("  run: '{}' does not name a program", path);
            return;
        }
        let mut jail = String::from("/ai/tools/scratch");
        for part in &parts {
            jail.push('/');
            jail.push_str(part);
        }
        let mut sandbox = aiksi::Interp::sandboxed(&jail).with_step_budget(SKILL_BUDGET);
        Some(aiksi::eval_line(&mut sandbox, &text))
    };
    RUNNING.store(false, Ordering::Release);
    match out {
        None => kprintln!("  run: no interpreter"),
        Some(Ok(v)) => {
            if !matches!(v, aiksi::Value::Nil) {
                kprintln!("  = {}", v.render());
            }
        }
        Some(Err(e)) => kprintln!("  run: {}", e),
    }
}

/// Run an installed Linux program at ring 3, named out of `linux::program`.
///
/// **What this prints is an observation and not a report, and that is the one
/// design decision in here.** `agent::run` wraps an applet in
/// `console::begin_capture`, so everything written between the dispatch and
/// its end *is* what the model reads back as the result of its own action. The
/// shell's `linux run` prints the whole syscall trace, which is exactly right
/// for somebody debugging a loader and would hand the model sixty lines of
/// register dumps as the answer to "list that directory". So the trace stays
/// with the shell verb, and what the model gets is the program's own output --
/// which arrives here on its own, through `sys_write` -- plus one line saying
/// how it ended.
///
/// A refusal names what *is* installed, for the same reason: an observation
/// saying only "no such program" tells the model nothing it can act on, and
/// the set is small and already enumerated.
fn cmd_linux(rest: &str) {
    let mut words = rest.split_whitespace();
    let name = words.next().unwrap_or("");
    if name.is_empty() {
        err("usage: linux <program> [args...]");
        offer_programs();
        return;
    }

    // The table is the leash and is asked here as well as in the grammar. A
    // decode cannot reach a name outside the set, but the shell and a skill's
    // `applet` builtin both arrive at this same dispatch without one -- so a
    // check that lived only in the grammar would be a check on one caller of
    // three.
    let Some(path) = crate::linux::program::path_of(name) else {
        err(&format!("'{}' is not an installed Linux program", name));
        offer_programs();
        return;
    };
    let Some(bytes) = read_blob(&path) else {
        err(&format!("{} is installed but unreadable", name));
        return;
    };
    if let Some(why) = crate::linux::busy() {
        err(why);
        return;
    }

    // The resolved path as argv[0], which is what the shell verb passes and
    // what a multi-call binary dispatches on, with the model's own words
    // behind it.
    let mut argv: Vec<&str> = Vec::new();
    argv.push(path.as_str());
    argv.extend(words);

    let mut g = match crate::linux::load::load(&bytes, &argv) {
        Ok(g) => g,
        Err(why) => {
            err(&format!("will not run {}: {}", name, why));
            // The refusal's type is a `&'static str` and cannot carry the
            // path, which is the whole of what a reader needs here.
            if let Some(want) = crate::linux::load::wants(&bytes) {
                let here = blob_len(&want).is_some();
                kprintln!(
                    "  it asks for {}, which is {}",
                    want,
                    if here { "here" } else { "not in the namespace" }
                );
            }
            return;
        }
    };

    // Safety: the same call the shell verb makes. The guest's pages are armed,
    // a fault at ring 3 ends the guest and not the machine, and the session
    // deadline bounds a program that will not stop.
    let r = unsafe { crate::linux::load::run(&mut g, crate::linux::syscall::limit()) };
    let calls = crate::linux::syscall::trace().len();

    if r & crate::linux::syscall::OVERRAN != 0 {
        kprintln!("  {} ran too long and was killed after {} syscall(s)", name, calls);
    } else if r & crate::linux::syscall::FAULTED != 0 {
        kprintln!(
            "  {} died of fault {:#04x} after {} syscall(s)",
            name,
            r & 0xFFFF_FFFF,
            calls
        );
    } else if r & crate::linux::syscall::SIGNALED != 0 {
        kprintln!("  {} was ended by signal {} after {} syscall(s)", name, r & 0x7F, calls);
    } else if r & crate::linux::syscall::EXITED != 0 {
        // The exit code is the one number a caller branches on, so it is said
        // plainly and first.
        kprintln!("  {} exited {} after {} syscall(s)", name, r & 0xFFFF_FFFF, calls);
    } else {
        kprintln!("  {} returned without exiting -- {} syscall(s)", name, calls);
    }
}

/// Read a declared site, or follow a link of the page last read.
///
/// One applet and not two, because at any moment the legal next moves are one
/// set: the sites the operator declared plus the links of the page in front of
/// you. Splitting it would put two rows in the grammar whose union is that set
/// anyway, and would make "go somewhere" and "go deeper" different verbs to a
/// reader for whom they are the same move.
///
/// A digit decides which, and `is_site_name` refuses an all-digit site name so
/// the two can never collide.
fn cmd_web(rest: &str) {
    let arg = rest.split_whitespace().next().unwrap_or("");
    if arg.is_empty() {
        offer_sites();
        return;
    }

    let r = if arg.chars().all(|c| c.is_ascii_digit()) {
        match arg.parse::<usize>() {
            Ok(n) => crate::net::reader::follow(n),
            // A number too long for a `usize` is not a link on any page.
            Err(_) => Err(format!("'{}' is not a link number", arg)),
        }
    } else {
        match crate::net::reader::url_of(arg) {
            Some(u) => crate::net::reader::open(&u),
            None => {
                err(&format!("'{}' is not a declared site", arg));
                offer_sites();
                return;
            }
        }
    };

    match r {
        // The page is printed whole rather than returned, because the caller
        // that matters is `begin_capture`: this *is* the observation.
        Ok(text) => kprintln!("{}", text.trim_end()),
        Err(why) => err(&why),
    }
}

/// What `web` will accept right now, which is a different set after a page has
/// been read than before one has.
fn offer_sites() {
    let sites = crate::net::reader::sites();
    if sites.is_empty() {
        kprintln!(
            "  nothing is declared in {} -- a line there is 'name url'",
            crate::net::reader::SITES
        );
    } else {
        let names: Vec<&str> = sites.iter().map(|s| s.name.as_str()).collect();
        kprintln!("  sites: {}", names.join(" "));
    }
    let n = crate::net::reader::links().len();
    if n > 0 {
        kprintln!("  and the page last read offers links 1..{}", n);
    }
}

/// What `linux` will accept, said in one line.
fn offer_programs() {
    let names = crate::linux::program::installed();
    if names.is_empty() {
        kprintln!(
            "  nothing is installed in {} -- that directory is the whole set",
            crate::linux::program::DIR
        );
        return;
    }
    kprintln!("  installed: {}", names.join(" "));
}

/// The content address of a namespace path, for callers that want to compare
/// rather than print. `print_hash` is the operator's view; this is the
/// programmatic one, and it is what makes a fitted probe verifiable against
/// the corpus it was fitted on.
pub fn hash_of(path: &str) -> Option<[u8; 32]> {
    with(|s| {
        let p = parse(&s.cwd, path);
        tree::resolve(&s.root, &p).map(tree::content_hash)
    })
    .flatten()
}

/// The skills the namespace holds, with their first comment line as a
/// description. This is what episode prompts and `agent skills` render, so the
/// model can know what it (or the operator) has written.
///
/// Both extensions are accepted. A store mounted from before the rename holds
/// `.l` files until `migrate_extension` runs, and a filter that knew only the
/// new spelling would answer "no skills" for a namespace full of them --
/// silently, because an empty list is what a fresh system legitimately has.
pub fn skills() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for name in children("/ai/tools") {
        if !name.ends_with(".ai&xi") && !name.ends_with(".l") {
            continue;
        }
        let desc = read_blob(&format!("/ai/tools/{}", name))
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .and_then(|t| t.lines().next().map(String::from))
            .unwrap_or_default();
        // Strip the comment marker: `// says hello` becomes `says hello`.
        let desc = desc.trim_start_matches('/').trim().to_string();
        out.push((name, desc));
    }
    out
}

pub fn is_ready() -> bool {
    unsafe { BOX.get().is_some() }
}

/// Shape-check arguments against the applet's declared usage, before dispatch.
///
/// This is the boundary the agent loop hands free generated text across. The
/// grammar guarantees the *name*; nothing yet has guaranteed the arguments,
/// and an applet that never runs is a poor answer compared to one that is
/// told its arguments were wrong before anything executed. What is checked
/// is shape only -- arity and the declared types. Whether a path exists is
/// deliberately left to the applet itself, because "no such path" is a
/// useful observation for a model to reason over, while "wrong number of
/// words" is merely noise to dispatch.
pub fn check_args(name: &str, rest: &str) -> Result<(), String> {
    let Some(a) = APPLETS.iter().find(|a| a.name == name) else {
        return Err(format!("'{}' is not an applet", name));
    };
    let spec: Vec<&str> = a.args.split_whitespace().collect();
    let words: Vec<&str> = rest.split_whitespace().collect();

    // A trailing <text> absorbs everything after it: `write <path> <text>`
    // takes two words minimum but any number beyond that.
    let text_tail = spec.last() == Some(&"<text>");
    // And a trailing [args...] absorbs everything *optionally*, which `<text>`
    // cannot express: `linux <program>` alone is legal and `linux busybox ls -l`
    // is the same applet with argv behind it. Spelling it `<text>` would have
    // demanded at least one argument and refused a program that takes none;
    // leaving it off the tail list would have capped argv at the spec's own
    // word count, which is two.
    let args_tail = spec.last() == Some(&"[args...]");
    let required = spec.iter().filter(|s| s.starts_with('<')).count();

    if text_tail || args_tail {
        if words.len() < required {
            return Err(format!(
                "'{}' wants at least {} argument(s), got {}: usage {}",
                name,
                required,
                words.len(),
                a.args
            ));
        }
    } else if words.len() < required || words.len() > spec.len() {
        return Err(format!(
            "'{}' wants {} argument(s), got {}: usage {}",
            name,
            required,
            words.len(),
            a.args
        ));
    }

    // Typed checks where the usage names a type. Only exact-arity forms are
    // checked positionally; the optional-bearing specs (`[seq]`) are left to
    // the applet, which reports its own errors legibly enough.
    if !spec.contains(&"[seq]") && !spec.contains(&"[path]") && !spec.contains(&"[path|-]") {
        for (w, sp) in words.iter().zip(spec.iter()) {
            if *sp == "<seq>" && w.parse::<u64>().is_err() {
                return Err(format!("<seq> must be a number, got '{}'", w));
            }
        }
    }
    Ok(())
}

// --- programmatic access ------------------------------------------------
//
// The applets above exist to be typed at. These exist so the rest of the
// system can use the namespace as storage -- the training corpus lives in it,
// which is what makes a training set a snapshottable object rather than a file
// somebody has to remember to keep.

pub fn write_text(path: &str, text: &str) -> bool {
    write_blob(path, text.as_bytes().to_vec())
}

/// Append a line to what the model knows about the operator.
///
/// Appends rather than sets: facts accumulate, and a setter would make every
/// new one cost the old ones. Duplicates are refused because the file is read
/// into the system turn of every conversation, so a fact repeated forty times
/// is forty times the context for no more information.
fn cmd_remember(text: &str) {
    let text = text.trim();
    if text.is_empty() {
        crate::kprintln!("  usage: remember <text>");
        return;
    }
    let path = crate::ai::companion::ABOUT;
    let mut buf = read_blob(path).unwrap_or_default();
    if let Ok(existing) = core::str::from_utf8(&buf) {
        if existing.lines().any(|l| l.trim() == text) {
            crate::kprintln!("  already known");
            return;
        }
    }
    if !buf.is_empty() && !buf.ends_with(b"\n") {
        buf.push(b'\n');
    }
    buf.extend_from_slice(text.as_bytes());
    buf.push(b'\n');
    if write_blob(path, buf) {
        crate::kprintln!("  kept: {}", text);
        // Say which of the three it is. "'snap' to carry it past this boot"
        // was true before autosnap defaulted on and is now advice for a
        // problem the machine has already solved -- and it was silent about
        // the case that actually loses the fact, which is a store that is
        // mounted but not writable.
        if !crate::store::mounted() {
            crate::kprintln!("  but there is no store -- it ends with this boot ('store init')");
        } else if !crate::dev::nvme::holds(crate::dev::nvme::Holder::Store) {
            crate::kprintln!("  but writes are locked -- 'store unlock' to keep it past the reboot");
        } else if !autosnap_enabled() {
            crate::kprintln!("  autosnap is off -- 'snap' to carry it past this boot");
        } else {
            crate::kprintln!("  it will be written within {} s", autosnap_interval());
        }
    } else {
        crate::kprintln!("  could not write {}", path);
    }
}

/// One task's namespace writes, while a `shadow` is watching that task.
///
/// The identity is the task, not the tree, because the tree cannot tell who
/// wrote to it. Five tasks share this namespace and three of them write to it
/// unprompted; without a name on each write there is no way to undo a
/// sandboxed program's changes without also undoing the agent's.
struct Watch {
    task: usize,
    /// Each path the run touched, and what was there the *first* time it did.
    /// `None` means the path did not exist, so undoing it is a removal.
    seen: Vec<(Vec<String>, Option<Node>)>,
}

static WATCH: Racy<Option<Watch>> = Racy::new(None);

/// Record a mutation against the run that made it, if anyone is watching.
///
/// Called from every function that changes the live tree. A mutation that
/// reaches the tree without passing through here is one `shadow` cannot undo,
/// which is why the call sits beside the mutation rather than at the callers.
/// The pre-image is taken here, which is what removed the whole-tree copy.
///
/// `shadow` used to open by deep-copying the entire namespace so it had
/// something to restore from -- every `sandbox` run paid for a full clone of
/// every object in the tree, to undo a program that usually touches one file.
/// But this function already runs immediately *before* each mutation with the
/// path in hand, so the only bytes worth saving can be saved exactly here, and
/// the cost becomes proportional to what the run actually changed.
///
/// The full read-through overlay would go further and make the run *invisible*
/// to other tasks rather than merely undoable. It is not here, and the reason
/// is that it would have to be paid for in the type: `Node` owns its children,
/// so a persistent tree that shares unmodified subtrees needs reference
/// counting through every accessor in the kernel. What it would buy is
/// isolation the jail already provides -- a sandboxed skill can only write
/// under its own scratch subtree, so there is nothing for another task to see.
fn note(root: &Node, p: &[String]) {
    unsafe {
        let Some(w) = (*WATCH.get()).as_mut() else { return };
        if w.task != crate::task::current() {
            return;
        }
        // The shallowest path that does not exist yet, not the one asked for.
        //
        // `tree::put` creates intermediate directories, so writing `/a/b/c`
        // into an empty tree creates `/a` and `/a/b` as well. Recording only
        // `/a/b/c` and removing it on undo leaves those behind -- the run is
        // reported as undone and the namespace has two directories it did not
        // have before. Recording `/a` instead takes the whole thing back out.
        let mut at = p;
        if tree::resolve(root, p).is_none() {
            for n in 1..=p.len() {
                if tree::resolve(root, &p[..n]).is_none() {
                    at = &p[..n];
                    break;
                }
            }
        }
        if w.seen.iter().any(|(q, _)| q.as_slice() == at) {
            return;
        }
        let pre = tree::resolve(root, at).map(tree::clone_node);
        w.seen.push((at.to_vec(), pre));
    }
}

pub fn write_blob(path: &str, data: Vec<u8>) -> bool {
    let len = data.len();
    let ok = with(|s| {
        let p = parse(&s.cwd, path);
        note(&s.root, &p);
        tree::put(&mut s.root, &p, Node::Blob(data)).is_ok()
    })
    .unwrap_or(false);
    // **Memory pressure commits.** Autosnap runs from the shell's idle loop,
    // and while a guest runs the shell is not idle: `orange upgrade` writing a
    // desktop's ~1.8 GB of files would hold every one of them in the heap
    // until it exited. Past this much written and uncommitted, the write that
    // crosses it commits, which also moves what it wrote out of memory.
    if ok && len >= 4096 {
        let pending = UNCOMMITTED.fetch_add(len, core::sync::atomic::Ordering::Relaxed) + len;
        if pending >= COMMIT_AT {
            UNCOMMITTED.store(0, core::sync::atomic::Ordering::Relaxed);
            let _ = commit_now();
        }
    }
    ok
}

/// Bytes written by `write_blob` since the last pressure commit.
static UNCOMMITTED: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
/// How much may wait in memory before a write commits it.
pub const COMMIT_AT: usize = 256 << 20;

/// An away blob, read back and checked against its own address.
///
/// **Verified, where a bare ranged read cannot be.** `stored::read_at` says in
/// its own doc that it cannot check what it returns, because the hash covers
/// the whole blob and a range is not the whole blob. Here the whole blob *is*
/// what is read, and `ChunkRef::hash` is its content address, so one SHA-256
/// settles whether these are the bytes the tree names or whatever those blocks
/// happen to hold now.
///
/// **Nothing caches the result, deliberately.** A cache with no eviction is
/// exactly how a corpus moved out of memory ends up back in it, one read at a
/// time, with nothing saying so. A repeated read costs a repeated disk read,
/// and a caller wanting a body twice should keep it.
pub fn fetch(r: &cas::ChunkRef) -> Option<Vec<u8>> {
    // **Both failures are said out loud**, and they have to be. Every caller
    // above this sees `Option<Vec<u8>>` and reads `None` as "no such file" --
    // so a store that went away under a restored tree, and a body that no
    // longer matches its own address, would both present as a file that was
    // never there. On a machine that printed "restored snapshot 2 (9,649
    // files)" a minute earlier, that is the worst shape a failure can take.
    let bytes = match stored::read_at(r, 0, r.len as usize) {
        Some(v) => v,
        None => {
            console::set_color(LTRED);
            kprintln!(
                "  a body on disk would not read back (lba {}, {} B) -- store gone, or a read in flight",
                r.lba,
                r.len
            );
            console::set_color(LTGRAY);
            return None;
        }
    };
    if crate::store::sha256::hash(&bytes) != r.hash {
        console::set_color(LTRED);
        kprintln!(
            "  a body on disk failed its own address (lba {}, {} B) -- the store is corrupt here",
            r.lba,
            r.len
        );
        console::set_color(LTGRAY);
        return None;
    }
    Some(bytes)
}

pub fn read_blob(path: &str) -> Option<Vec<u8>> {
    read_blob_in_view(path, false)
}

pub fn read_blob_in_view(path: &str, sandbox: bool) -> Option<Vec<u8>> {
    // Resolved under the namespace borrow and fetched outside it. Nothing in
    // `stored` touches `BOX`, so nesting would be safe today -- and a read
    // path holding the namespace across a disk command is a shape this file
    // has no lock to make safe tomorrow.
    let found = with(|s| {
        let p = parse(&s.cwd, path);
        if sandbox && protects(&p, false) {
            return None;
        }
        match tree::resolve(&s.root, &p) {
            Some(Node::Blob(b)) => Some(Ok(b.clone())),
            Some(Node::Away(r)) => Some(Err(*r)),
            _ => None,
        }
    })
    .flatten();
    match found {
        Some(Ok(bytes)) => Some(bytes),
        Some(Err(r)) => fetch(&r),
        None => None,
    }
}

pub fn sandbox_exists(path: &str) -> bool {
    with(|s| {
        let p = parse(&s.cwd, path);
        !protects(&p, false) && tree::resolve(&s.root, &p).is_some()
    })
    .unwrap_or(false)
}

/// Detach a name. The content stays addressable, as everywhere else.
pub fn detach(path: &str) -> bool {
    with(|s| {
        let p = parse(&s.cwd, path);
        note(&s.root, &p);
        tree::remove(&mut s.root, &p).is_some()
    })
    .unwrap_or(false)
}

/// Move a name, replacing whatever the destination named.
///
/// The node moves whole, so the content keeps its address and a directory
/// takes its subtree with it; nothing is copied. The caller has already
/// decided the move is allowed -- this only refuses a destination inside the
/// source, which the tree could not represent.
pub fn rename(from: &str, to: &str) -> bool {
    with(|s| {
        let a = parse(&s.cwd, from);
        let b = parse(&s.cwd, to);
        if b.len() > a.len() && b[..a.len()] == a[..] {
            return false;
        }
        if a == b {
            return tree::resolve(&s.root, &a).is_some();
        }
        note(&s.root, &a);
        note(&s.root, &b);
        let Some(n) = tree::remove(&mut s.root, &a) else { return false };
        let _ = tree::remove(&mut s.root, &b);
        tree::put(&mut s.root, &b, n).is_ok()
    })
    .unwrap_or(false)
}

/// Print the content address of a path, if it exists.
pub fn print_hash(path: &str) {
    let h = with(|s| {
        let p = parse(&s.cwd, path);
        tree::resolve(&s.root, &p).map(tree::content_hash)
    })
    .flatten();
    match h {
        Some(h) => {
            let hx = tree::short(&h);
            kprintln!("  address {}", core::str::from_utf8(&hx).unwrap_or("?"));
        }
        None => kprintln!("  (not present)"),
    }
}

/// Entries under `path` with what a browser needs to draw them: the name,
/// whether it is a directory, and how many children or bytes it holds.
///
/// Separate from `children` rather than replacing it because the callers that
/// only want names are the majority, and a browser is the only thing that has
/// to tell a directory from a file without opening it.
pub fn listing(path: &str) -> Vec<(String, bool, usize)> {
    with(|s| {
        let p = parse(&s.cwd, path);
        match tree::resolve(&s.root, &p) {
            Some(Node::Dir(es)) => es
                .iter()
                .map(|e| match &e.node {
                    Node::Dir(inner) => (e.name.clone(), true, inner.len()),
                    other => (e.name.clone(), false, other.blob_len().unwrap_or(0) as usize),
                })
                .collect(),
            _ => Vec::new(),
        }
    })
    .unwrap_or_default()
}

/// How many bytes a blob holds, without copying it out.
///
/// `read_blob` clones, which is right for a caller that wants the contents and
/// ruinous for one that only wants the length: `stat` on a file asks exactly
/// that question, and answering it through `read_blob` allocates the whole
/// file to look at a `usize`. A 600 MB checkpoint is a legal thing to `stat`
/// and not a legal thing to copy on a machine with one address space.
///
/// `None` for a directory as well as for a missing path, since a directory has
/// no byte count and answering zero would be indistinguishable from an empty
/// file.
pub fn blob_len(path: &str) -> Option<usize> {
    with(|s| {
        let p = parse(&s.cwd, path);
        match tree::resolve(&s.root, &p) {
            // An away blob answers here without a read, which is the whole
            // reason the length is in the chunk reference. `_ => None` was the
            // arm before and would have reported every restored file as
            // missing -- silently, because a match on two variants of three
            // compiles perfectly.
            Some(n) => n.blob_len().map(|v| v as usize),
            None => None,
        }
    })
    .flatten()
}

/// Where `path`'s bytes are on disk, if it is a blob that is not in memory.
pub fn away_ref(path: &str) -> Option<cas::ChunkRef> {
    with(|s| {
        let p = parse(&s.cwd, path);
        tree::resolve(&s.root, &p).and_then(|n| n.away())
    })
    .flatten()
}

/// Create an empty directory, failing if the name is taken.
///
/// `write_blob` already creates intermediate directories, so this exists for
/// the one case that has no blob at the end of it: `mkdir`. Refusing an
/// existing name rather than replacing it is what `EEXIST` is, and replacing a
/// directory that has things in it would be a silent recursive delete.
pub fn make_dir(path: &str) -> bool {
    with(|s| {
        let p = parse(&s.cwd, path);
        if tree::resolve(&s.root, &p).is_some() {
            return false;
        }
        note(&s.root, &p);
        tree::put(&mut s.root, &p, Node::Dir(Vec::new())).is_ok()
    })
    .unwrap_or(false)
}

/// Whether a path names a directory.
pub fn is_dir(path: &str) -> bool {
    with(|s| {
        let p = parse(&s.cwd, path);
        matches!(tree::resolve(&s.root, &p), Some(Node::Dir(_)))
    })
    .unwrap_or(false)
}

/// The attributes on the entry at `path`, if it has any.
pub fn attr(path: &str) -> Option<tree::Attr> {
    with(|s| {
        let p = parse(&s.cwd, path);
        tree::entry(&s.root, &p).and_then(|e| e.attr.as_deref().cloned())
    })
    .flatten()
}

/// Change the attributes on the entry at `path`, creating them if it had
/// none. False when nothing is at `path`.
pub fn edit_attr(path: &str, f: impl FnOnce(&mut tree::Attr, bool)) -> bool {
    with(|s| {
        let p = parse(&s.cwd, path);
        match tree::entry_mut(&mut s.root, &p) {
            Some(e) => {
                let dir = e.node.is_dir();
                f(e.attr.get_or_insert_with(Default::default), dir);
                true
            }
            None => false,
        }
    })
    .unwrap_or(false)
}

/// Entry names directly under `path`, in sorted order. Empty if it is missing
/// or is a file.
pub fn children(path: &str) -> Vec<String> {
    children_in_view(path, false).unwrap_or_default()
}

pub fn children_in_view(path: &str, sandbox: bool) -> Option<Vec<String>> {
    with(|s| {
        let mut p = parse(&s.cwd, path);
        if sandbox && protects(&p, false) {
            return None;
        }
        let Some(Node::Dir(es)) = tree::resolve(&s.root, &p) else { return None };
        if !sandbox {
            return Some(es.iter().map(|e| e.name.clone()).collect());
        }
        Some(es.iter().filter_map(|e| {
            p.push(e.name.clone());
            let hidden = protects(&p, false);
            p.pop();
            (!hidden).then(|| e.name.clone())
        }).collect())
    })
    .flatten()
}

// --- selftest -----------------------------------------------------------

fn check(what: &str, pass: bool) -> bool {
    if pass {
        console::set_color(LTGREEN);
        kprintln!("  ok   {}", what);
    } else {
        console::set_color(LTRED);
        kprintln!("  FAIL {}", what);
    }
    console::set_color(LTGRAY);
    pass
}

/// Assert the properties every applet above is quietly relying on.
///
/// These are cheap to check and expensive to get wrong: if addresses stop
/// being a faithful summary of content, `cp` starts aliasing unrelated files,
/// `diff` starts skipping real changes, and dedup starts discarding data. None
/// of those announce themselves.
pub fn selftest() -> bool {
    fn tree_with(path: &str, body: &[u8]) -> Node {
        let mut n = Node::empty_dir();
        let _ = tree::put(&mut n, &path_of(path), Node::Blob(body.to_vec()));
        n
    }

    let mut ok = true;

    // Synthetic contents only: the live namespace may hold real credentials.
    {
        let cwd = path_of("/etc/net");
        ok &= check(
            "sandbox read paths are normalized and only whole components match",
            protects(&parse(&cwd, "../net//./known"), false)
                && !protects(&parse(&cwd, "known-public"), false)
                && !protects(&cwd, false)
                && protects(&cwd, true),
        );
        let mut n = tree_with(crate::linux::netctl::KNOWN, b"fixture");
        let _ = tree::put(&mut n, &path_of("/public"), Node::Blob(b"fixture".to_vec()));
        let (mut operator, mut sandbox, mut skipped) = (0, 0, 0);
        find_walk(&n, &mut Vec::new(), "fixture", &mut operator, &mut skipped, false);
        find_walk(&n, &mut Vec::new(), "fixture", &mut sandbox, &mut skipped, true);
        ok &= check("sandbox find searches public bodies and skips private bodies", operator == 2 && sandbox == 1);
    }

    // Attributes, and the promise that they cost no existing tree its address.
    // The golden value was computed from the hashing rule in Python before
    // attributes existed, so it is a statement about the rule, not about
    // whatever this code happens to compute today.
    {
        let mut g = Node::empty_dir();
        let _ = tree::put(&mut g, &path_of("/a"), Node::Blob(b"hello".to_vec()));
        let _ = tree::put(&mut g, &path_of("/d/b"), Node::Blob(Vec::new()));
        let golden = "c802439c8d82b118f76291716afdfeb62ed988b21f929c85f6799c48ff330a17";
        let h = tree::content_hash(&g);
        let hx: String = h.iter().map(|b| alloc::format!("{:02x}", b)).collect();
        ok &= check("a tree with no attributes keeps the address it had before they existed", hx == golden);
        let before = h;
        if let Some(e) = tree::entry_mut(&mut g, &path_of("/a")) {
            e.attr = Some(alloc::boxed::Box::new(tree::Attr { mode: 0o100644, ..Default::default() }));
        }
        let with_mode = tree::content_hash(&g);
        ok &= check("setting attributes on a file changes the root", with_mode != before);
        if let Some(e) = tree::entry_mut(&mut g, &path_of("/a")) {
            e.attr.as_mut().unwrap().mode = 0o100755;
        }
        ok &= check("and changing one bit of the mode changes it again", tree::content_hash(&g) != with_mode);
        let a = tree::Attr {
            mode: 0o100755,
            uid: 1000,
            gid: 100,
            mtime_ns: 1_767_225_600_000_000_000,
            xattrs: alloc::vec![(String::from("security.capability"), alloc::vec![1, 2, 3])],
        };
        ok &= check("attributes survive their own encoding", tree::Attr::decode(&a.encode()).as_ref() == Some(&a));
        let cr = cas::ChunkRef { hash: [7; 32], lba: 9, len: 5 };
        let enc = tree::encode_dir(&[
            (String::from("plain"), tree::KIND_BLOB, cr, None),
            (String::from("owned"), tree::KIND_BLOB_A, cr, Some(a.clone())),
        ]);
        let dec = tree::decode_dir(&enc);
        ok &= check(
            "a stored directory mixes plain and attributed entries and reads both back",
            dec.as_ref().is_some_and(|d| d.len() == 2 && d[0].3.is_none() && d[1].3.as_ref() == Some(&a)),
        );
        let mut bad = enc.clone();
        let k = 12 + 2 + 5; // first entry's kind byte
        bad[k] = 9;
        ok &= check("a kind this kernel does not know is refused, not half-read", tree::decode_dir(&bad).is_none());
        // A move carries the attributes; a write in place keeps them.
        let ent = tree::remove_ent(&mut g, &path_of("/a"));
        let _ = ent.map(|e| tree::put_ent(&mut g, &path_of("/moved"), e));
        let _ = tree::put(&mut g, &path_of("/moved"), Node::Blob(b"new body".to_vec()));
        ok &= check(
            "a moved file keeps its attributes, and so does one written in place",
            tree::entry(&g, &path_of("/moved")).and_then(|e| e.attr.as_ref()).map(|a| a.mode) == Some(0o100755),
        );
    }

    // Collection, the arithmetic. What is in use may overlap and arrive in
    // any order; the free runs are exactly the gaps, and never touch a block
    // in use -- the one property a collector must not get wrong.
    {
        let mut used = alloc::vec![(30u64, 5u64), (10, 10), (12, 2), (40, 1), (19, 3)];
        let free = cas::sweep(2, 50, &mut used);
        ok &= check("free runs are exactly the gaps between what is in use",
            free == alloc::vec![(2, 8), (22, 8), (35, 5), (41, 9)]);
        let touches = |f: &[(u64, u64)], u: &[(u64, u64)]| {
            f.iter().any(|&(fs, fn_)| u.iter().any(|&(us, un)| fs < us + un && us < fs + fn_))
        };
        ok &= check("and no free run overlaps a block in use", !touches(&free, &used));
        let mut none: Vec<(u64, u64)> = Vec::new();
        ok &= check("nothing in use frees the whole range", cas::sweep(2, 9, &mut none) == alloc::vec![(2, 7)]);
        let mut all = alloc::vec![(0u64, 100u64)];
        ok &= check("everything in use frees nothing", cas::sweep(2, 50, &mut all).is_empty());
        let mut f = alloc::vec![(5u64, 2u64), (20, 10)];
        ok &= check("first fit skips a run too small rather than splitting a blob",
            cas::take(&mut f, 4) == Some(20) && f == alloc::vec![(5, 2), (24, 6)]);
        ok &= check("an exact fit removes the run", cas::take(&mut f, 2) == Some(5) && f == alloc::vec![(24, 6)]);
        ok &= check("and a need nothing satisfies is refused", cas::take(&mut f, 7).is_none());
    }

    let a = tree_with("/x/y/z", b"hello");
    let b = tree_with("/x/y/z", b"hello");
    let c = tree_with("/x/y/z", b"hellp");
    ok &= check(
        "trees built separately from equal content share an address",
        tree::content_hash(&a) == tree::content_hash(&b),
    );
    // Merkle propagation: a single byte three levels down has to reach the top,
    // or a snapshot can miss a change.
    ok &= check(
        "one changed byte three levels down changes the root",
        tree::content_hash(&a) != tree::content_hash(&c),
    );

    // Without length-prefixing the name before hashing it, names and the fields
    // that follow them can be re-cut into a different tree with the same bytes.
    let mut n1 = Node::empty_dir();
    let _ = tree::put(&mut n1, &path_of("/ab"), Node::Blob(Vec::new()));
    let mut n2 = Node::empty_dir();
    let _ = tree::put(&mut n2, &path_of("/a"), Node::Blob(Vec::new()));
    ok &= check(
        "distinct names cannot share an address",
        tree::content_hash(&n1) != tree::content_hash(&n2),
    );

    // The claim behind `cp` being constant time.
    let mut d = tree_with("/x/y/z", b"hello");
    let mut copy_ok = false;
    if let Some(sub) = tree::resolve(&d, &path_of("/x")) {
        let want = tree::content_hash(sub);
        let dup = tree::clone_node(sub);
        if tree::put(&mut d, &path_of("/copy"), dup).is_ok() {
            if let Some(made) = tree::resolve(&d, &path_of("/copy")) {
                copy_ok = tree::content_hash(made) == want;
            }
        }
    }
    ok &= check("a copied subtree has the original's address", copy_ok);

    // Detaching a name must leave no trace in the address, otherwise history
    // would record edits that did not happen.
    let mut e = tree_with("/x/y/z", b"hello");
    let before = tree::content_hash(&e);
    let _ = tree::put(&mut e, &path_of("/scratch"), Node::Blob(b"temp".to_vec()));
    let moved = tree::content_hash(&e) != before;
    tree::remove(&mut e, &path_of("/scratch"));
    ok &= check(
        "add then remove returns to the original address",
        moved && tree::content_hash(&e) == before,
    );

    // What `sandbox` promises: undo this run, and only this run.
    //
    // The foreign write below is not a contrivance. Three tasks write to this
    // namespace unprompted, a sandboxed skill has five million steps and no
    // yield point, so a run spans seconds during which the agent task is
    // writing episode transcripts and the initiative task its journal. The
    // first version of `shadow` restored the whole root and threw all of that
    // away silently, reporting "discarded" as though only the program had
    // been undone. A snapshot diff cannot tell the two apart -- both are
    // changes -- so the test has to be that a write made under another task's
    // name survives, which is exactly what is checked here.
    //
    // At boot the selftests run before a namespace is mounted, so there is
    // nothing to shadow. Said out loud rather than skipped quietly -- an
    // unrunnable claim that prints nothing is indistinguishable from one that
    // passed, and `diag sysbox` runs this same suite once there is a tree.
    if with(|_| ()).is_none() {
        kprintln!("  --   a shadow undoes its own run only (no namespace yet: `diag sysbox`)");
    } else if let Some(sh) = shadow(|| {
        write_text("/tmp/.selftest-mine", "mine\n");
        // A write by somebody else, which is precisely a write recorded
        // against a different task id.
        unsafe {
            if let Some(w) = (*WATCH.get()).as_mut() {
                w.task = w.task.wrapping_add(1);
            }
        }
        write_text("/tmp/.selftest-theirs", "theirs\n");
        unsafe {
            if let Some(w) = (*WATCH.get()).as_mut() {
                w.task = w.task.wrapping_sub(1);
            }
        }
    }) {
        ok &= check(
            "a shadow reports only the paths the run itself wrote",
            sh.changes == 1 && sh.touched.iter().any(|t| t.ends_with("/tmp/.selftest-mine")),
        );
        sh.discard();
        ok &= check(
            "discarding undoes the run's own write",
            read_blob("/tmp/.selftest-mine").is_none(),
        );
        ok &= check(
            "and leaves another task's write alone",
            read_blob("/tmp/.selftest-theirs").is_some(),
        );
        detach("/tmp/.selftest-theirs");
    }

    // Undoing a write takes back the directories the write created.
    //
    // `tree::put` makes intermediate directories, so a program writing one
    // file into a fresh path creates several objects and only names one of
    // them. Undoing just the named one reports the run as reverted and leaves
    // the tree with directories it did not have -- which is the same
    // "discarded, and something is different" failure the whole mechanism
    // exists to prevent, one level up. `note` records the shallowest path that
    // did not exist rather than the one asked for.
    if with(|_| ()).is_some() {
        detach("/tmp/.deep");
        match shadow(|| {
            write_text("/tmp/.deep/a/b/c", "nested\n");
        }) {
            Some(sh) => {
                let made = read_blob("/tmp/.deep/a/b/c").is_some();
                sh.discard();
                ok &= check(
                    "undoing a nested write removes the directories it created",
                    made && !is_dir("/tmp/.deep"),
                );
            }
            None => ok &= check("a shadow can be taken", false),
        }
    }

    // --- a blob that is not here --------------------------------------------
    //
    // The whole variant rests on one equality: an away node's address must be
    // the address of the blob it stands for. If it is not, every directory
    // above it changes, and `same`, `diff`, every snapshot and every stored
    // lineage stop meaning what they meant -- all at once and with nothing
    // announcing it.
    //
    // It holds because `content_hash` of a blob is exactly `sha256(bytes)` and
    // `Store::put` computes exactly that. That is a property of how the store
    // was designed rather than a coincidence, and it is asserted here rather
    // than assumed, with no store and no disk involved.
    {
        let body: &[u8] = b"a body that lives somewhere else";
        let here = tree_with("/deep/er/leaf", body);
        let at = cas::ChunkRef {
            hash: crate::store::sha256::hash(body),
            lba: 4096,
            len: body.len() as u64,
        };
        let mut there = Node::empty_dir();
        let _ = tree::put(&mut there, &path_of("/deep/er/leaf"), Node::Away(at));
        ok &= check(
            "an away node addresses the same as the blob it stands for, root included",
            tree::content_hash(&here) == tree::content_hash(&there),
        );

        // And the address must not depend on *where* the bytes are, or moving
        // a block would rename an object -- which is the property `tree.rs`
        // opens by stating and the reason the hash covers content only.
        let mut moved = Node::empty_dir();
        let _ = tree::put(
            &mut moved,
            &path_of("/deep/er/leaf"),
            Node::Away(cas::ChunkRef { lba: 999_999, ..at }),
        );
        ok &= check(
            "and not on which block it happens to sit on",
            tree::content_hash(&there) == tree::content_hash(&moved),
        );

        let leaf = tree::resolve(&there, &path_of("/deep/er/leaf"));
        ok &= check(
            "an away blob is a blob: same kind, same length, and no read to say so",
            leaf.map(|n| n.kind()) == Some(tree::KIND_BLOB)
                && leaf.and_then(|n| n.blob_len()) == Some(body.len() as u64),
        );

        // `stats` has to count it. Without this `du` would report a restored
        // tree as empty, and the figure that says whether moving a corpus out
        // of memory worked would say that nothing is there at all.
        let st = tree::stats(&there);
        ok &= check(
            "stats counts it, with its length, and separately as away",
            st.files == 1
                && st.apparent == body.len() as u64
                && st.away == 1
                && st.away_bytes == body.len() as u64,
        );

        // Cloning must not materialise it. `cp` of an away subtree is 48 bytes
        // a node; a clone that faulted every body in would turn the cheapest
        // operation in this file into the most expensive one.
        let copy = tree::clone_node(&there);
        ok &= check(
            "cloning leaves it away rather than fetching it",
            tree::resolve(&copy, &path_of("/deep/er/leaf")).and_then(|n| n.away()).is_some()
                && tree::content_hash(&copy) == tree::content_hash(&there),
        );

        let mut under = tree::clone_node(&there);
        ok &= check(
            "and nothing goes underneath it, exactly as for a blob that is here",
            tree::put(&mut under, &path_of("/deep/er/leaf/child"), Node::Blob(Vec::new()))
                .is_err(),
        );
    }

    // `linux` takes a program and then any amount of argv, which is a shape no
    // applet had before it. `[args...]` is the spec that says so, and the two
    // ends of it are what a wrong `check_args` would get wrong: a program with
    // no arguments at all, and more arguments than the spec has words. The
    // middle case passes under every arity rule and would hide both.
    ok &= check(
        "a Linux program may be named with no arguments",
        check_args("linux", "busybox").is_ok(),
    );
    ok &= check(
        "and with more argv than the usage has words",
        check_args("linux", "busybox ls -l -a /tmp").is_ok(),
    );
    ok &= check(
        "but not with no program at all",
        check_args("linux", "").is_err(),
    );
    // The leash, read off the one definition of it rather than restated. A
    // guest may write inside `/tmp`, so this applet is mutating by
    // construction; `harness::admitted` filters the read-only grammar on
    // exactly this flag, so asserting it here is asserting that the read-only
    // model cannot reach ring 3.
    ok &= check(
        "running a Linux program counts as mutating, so a read-only grammar cannot carry it",
        applet_mutates("linux") == Some(true),
    );

    ok
}

fn list_applets() {
    console::set_color(YELLOW);
    kprintln!("sysbox applets");
    console::set_color(WHITE);
    for a in APPLETS {
        let mark = if a.mutates { "*" } else { " " };
        let mut label = String::from(a.name);
        if !a.args.is_empty() {
            label.push(' ');
            label.push_str(a.args);
        }
        kprintln!("  {}{:22} {}", mark, label, a.help);
    }
    console::set_color(YELLOW);
    kprintln!("\n  * mutates content. read-only applets are safe to hand to the model first.");
    console::set_color(LTGRAY);
}

// --- read-only applets --------------------------------------------------

fn cmd_ls(arg: &str, sandbox: bool) {
    with(|s| {
        let p = parse(&s.cwd, arg);
        if sandbox && protects(&p, false) {
            return err("path is outside the sandbox's read view");
        }
        match tree::resolve(&s.root, &p) {
            None => err("no such path"),
            Some(Node::Blob(b)) => {
                kprintln!("  {:>10}  {}", b.len(), show(&p));
            }
            Some(Node::Away(r)) => {
                kprintln!("  {:>10}  {}  (on disk)", r.len, show(&p));
            }
            Some(Node::Dir(es)) => {
                if es.is_empty() {
                    console::set_color(LTGRAY);
                    kprintln!("  (empty)");
                    return;
                }
                let mut at = p;
                for e in es {
                    at.push(e.name.clone());
                    let hidden = sandbox && protects(&at, false);
                    let hide_hash = sandbox && protects(&at, true);
                    at.pop();
                    if hidden {
                        continue;
                    }
                    let (name, child) = (&e.name, &e.node);
                    let hx = if hide_hash { [b'-'; 12] } else { tree::short(&tree::content_hash(child)) };
                    let hx = core::str::from_utf8(&hx).unwrap_or("?");
                    match child {
                        Node::Dir(inner) => {
                            console::set_color(LTCYAN);
                            if hide_hash {
                                kprintln!("  {}  {:>8}  {}/", hx, "-", name);
                            } else {
                                kprintln!("  {}  {:>8}  {}/", hx, inner.len(), name);
                            }
                        }
                        Node::Blob(b) => {
                            console::set_color(WHITE);
                            kprintln!("  {}  {:>8}  {}", hx, b.len(), name);
                        }
                        // Dimmed rather than labelled: a suffix on every row is
                        // noise over a directory of any size, and `du` carries
                        // the count. The address printed is identical either
                        // way, which is exactly the point of the variant.
                        Node::Away(r) => {
                            console::set_color(LTGRAY);
                            kprintln!("  {}  {:>8}  {}", hx, r.len, name);
                        }
                    }
                }
                console::set_color(LTGRAY);
            }
        }
    });
}

fn cmd_cd(arg: &str, sandbox: bool) {
    with(|s| {
        let target = if arg == "-" {
            s.prev.clone()
        } else if arg.is_empty() {
            Vec::new()
        } else {
            parse(&s.cwd, arg)
        };
        if sandbox && protects(&target, false) {
            return err("no such path");
        }
        match tree::resolve(&s.root, &target) {
            Some(Node::Dir(_)) => {
                s.prev = core::mem::replace(&mut s.cwd, target);
                kprintln!("  {}", show(&s.cwd));
            }
            Some(Node::Blob(_)) | Some(Node::Away(_)) => err("not a directory"),
            None => err("no such path"),
        }
    });
}

fn cmd_tree(arg: &str, sandbox: bool) {
    with(|s| {
        let mut p = parse(&s.cwd, arg);
        if sandbox && protects(&p, false) {
            return err("path is outside the sandbox's read view");
        }
        match tree::resolve(&s.root, &p) {
            None => err("no such path"),
            Some(n) => {
                kprintln!("  {}", show(&p));
                walk_tree(n, &mut p, 1, sandbox);
                console::set_color(LTGRAY);
            }
        }
    });
}

fn walk_tree(n: &Node, at: &mut Vec<String>, depth: usize, sandbox: bool) {
    if depth > tree::MAX_DEPTH {
        return;
    }
    if let Node::Dir(es) = n {
        for e in es {
            let (name, child) = (&e.name, &e.node);
            at.push(e.name.clone());
            if sandbox && protects(at, false) {
                at.pop();
                continue;
            }
            let mut pad = String::new();
            for _ in 0..depth {
                pad.push_str("  ");
            }
            match child {
                Node::Dir(_) => {
                    console::set_color(LTCYAN);
                    kprintln!("  {}{}/", pad, name);
                    walk_tree(child, at, depth + 1, sandbox);
                }
                other => {
                    console::set_color(if matches!(other, Node::Away(_)) { LTGRAY } else { WHITE });
                    kprintln!("  {}{}  ({} B)", pad, name, other.blob_len().unwrap_or(0));
                }
            }
            at.pop();
        }
    }
}

fn cmd_cat(arg: &str, sandbox: bool) {
    // The kind under the borrow, the body outside it. `read_blob` would do
    // both in one call and cannot say *why* it answered nothing, which is a
    // distinction `cat` owes the operator -- a directory, a missing path and a
    // body that would not read back are three different problems.
    let kind = with(|s| {
        let p = parse(&s.cwd, arg);
        if sandbox && protects(&p, false) {
            return None;
        }
        tree::resolve(&s.root, &p).map(|n| (n.is_dir(), show(&p)))
    })
    .flatten();
    let path = match kind {
        None => return err("no such path"),
        Some((true, _)) => return err("that is a directory"),
        Some((false, path)) => path,
    };
    match read_blob_in_view(&path, sandbox) {
        None => err("that body is on disk and would not read back"),
        Some(b) => {
            for line in b.split(|&c| c == b'\n') {
                kprintln!("  {}", core::str::from_utf8(line).unwrap_or("<binary>"));
            }
        }
    }
}

fn cmd_stat(arg: &str, sandbox: bool) {
    with(|s| {
        let p = parse(&s.cwd, arg);
        if sandbox && protects(&p, true) {
            return err("path is outside the sandbox's read view");
        }
        match tree::resolve(&s.root, &p) {
            None => err("no such path"),
            Some(n) => {
                let h = tree::content_hash(n);
                let hx = tree::short(&h);
                let st = tree::stats(n);
                kprintln!("  path     {}", show(&p));
                kprintln!("  kind     {}", if n.is_dir() { "directory" } else { "file" });
                kprintln!("  address  {}", core::str::from_utf8(&hx).unwrap_or("?"));
                if n.is_dir() {
                    kprintln!("  contains {} files, {} dirs", st.files, st.dirs - 1);
                }
                kprintln!("  apparent {} B", st.apparent);
                kprintln!("  unique   {} B", st.unique);
                if st.away > 0 {
                    kprintln!("  resident {} of {} file(s)", st.files - st.away, st.files);
                }
                if !sandbox {
                    // The store index covers private files and snapshot history too.
                    let stored = with_store_lookup(&h);
                    kprintln!("  on disk  {}", if stored { "yes" } else { "not since last snap" });
                }
            }
        }
    });
}

fn with_store_lookup(h: &tree::Hash) -> bool {
    unsafe { BOX.get().as_ref().map(|s| s.written.get(h).is_some()).unwrap_or(false) }
}

fn cmd_hash(arg: &str, sandbox: bool) {
    with(|s| {
        let p = parse(&s.cwd, arg);
        if sandbox && protects(&p, true) {
            return err("path is outside the sandbox's read view");
        }
        match tree::resolve(&s.root, &p) {
            None => err("no such path"),
            Some(n) => {
                let h = tree::content_hash(n);
                let mut line = String::new();
                for b in h.iter() {
                    line.push(char::from_digit((b >> 4) as u32, 16).unwrap_or('?'));
                    line.push(char::from_digit((b & 0xF) as u32, 16).unwrap_or('?'));
                }
                kprintln!("  {}", line);
            }
        }
    });
}

fn cmd_same(a: &str, b: &str, sandbox: bool) {
    if a.is_empty() || b.is_empty() {
        err("usage: same <a> <b>");
        return;
    }
    with(|s| {
        let pa = parse(&s.cwd, a);
        let pb = parse(&s.cwd, b);
        if sandbox && (protects(&pa, true) || protects(&pb, true)) {
            return err("path is outside the sandbox's read view");
        }
        match (tree::resolve(&s.root, &pa), tree::resolve(&s.root, &pb)) {
            (Some(na), Some(nb)) => {
                // One comparison, whatever is underneath. A thousand files
                // deep or a single byte, this costs the same.
                if tree::content_hash(na) == tree::content_hash(nb) {
                    console::set_color(LTGREEN);
                    kprintln!("  identical");
                } else {
                    console::set_color(YELLOW);
                    kprintln!("  different");
                }
                console::set_color(LTGRAY);
            }
            _ => err("no such path"),
        }
    });
}

fn cmd_du(arg: &str, sandbox: bool) {
    with(|s| {
        let p = parse(&s.cwd, arg);
        if sandbox && protects(&p, true) {
            return err("path is outside the sandbox's read view");
        }
        match tree::resolve(&s.root, &p) {
            None => err("no such path"),
            Some(n) => {
                let st = tree::stats(n);
                kprintln!("  {} files in {} directories", st.files, st.dirs);
                kprintln!("  apparent  {} B", st.apparent);
                kprintln!("  unique    {} B", st.unique);
                let saved = st.apparent.saturating_sub(st.unique);
                if saved > 0 {
                    console::set_color(LTGREEN);
                    kprintln!("  shared    {} B never had to be stored twice", saved);
                    console::set_color(LTGRAY);
                }
                // The figure that says whether moving a corpus out of memory
                // worked. A restored tree starts entirely away and fills in
                // only where something has actually read.
                if st.away > 0 {
                    console::set_color(LTGREEN);
                    kprintln!(
                        "  on disk   {} of {} file(s), {} B that never came into memory",
                        st.away,
                        st.files,
                        st.away_bytes
                    );
                    console::set_color(LTGRAY);
                }
            }
        }
    });
}

fn cmd_find(needle: &str, sandbox: bool) {
    if needle.is_empty() {
        err("usage: find <text>");
        return;
    }
    with(|s| {
        let mut hits = 0u32;
        let mut skipped = 0u32;
        find_walk(&s.root, &mut Vec::new(), needle, &mut hits, &mut skipped, sandbox);
        console::set_color(LTGRAY);
        kprintln!("  {} match(es)", hits);
        if skipped > 0 {
            // Said rather than left out. A search that stopped searching most
            // of the tree and reported nothing would read exactly like a
            // search that found nothing.
            kprintln!("  {} body(s) are on disk and were not read -- names only for those", skipped);
        }
    });
}

/// Names always, bodies only where they are resident -- and the count of what
/// was skipped is reported rather than left out.
///
/// Fetching every away body would make `find` over a corpus a disk read per
/// node, which is the `ls`-hashes-the-whole-forest trap in another command.
/// Skipping them silently would be worse: a search that quietly stops
/// searching most of the tree reads exactly like a search that found nothing.
/// So it skips and says how many, which is a fact the operator can act on.
fn find_walk(n: &Node, at: &mut Vec<String>, needle: &str, hits: &mut u32, skipped: &mut u32, sandbox: bool) {
    if sandbox && protects(at, false) {
        return;
    }
    match n {
        Node::Blob(_) | Node::Away(_) => {
            let name_hit = at.last().map(|s| s.contains(needle)).unwrap_or(false);
            let body_hit = match n {
                Node::Blob(b) => {
                    core::str::from_utf8(b).map(|t| t.contains(needle)).unwrap_or(false)
                }
                _ => {
                    *skipped += 1;
                    false
                }
            };
            if name_hit || body_hit {
                *hits += 1;
                console::set_color(WHITE);
                kprintln!("  {}  {}", show(at), if body_hit { "(content)" } else { "(name)" });
            }
        }
        Node::Dir(es) => {
            for e in es {
                let (name, child) = (&e.name, &e.node);
                at.push(name.clone());
                find_walk(child, at, needle, hits, skipped, sandbox);
                at.pop();
            }
        }
    }
}

// --- mutating applets ---------------------------------------------------

fn cmd_mkdir(arg: &str) {
    if arg.is_empty() {
        err("usage: mkdir <path>");
        return;
    }
    with(|s| {
        let p = parse(&s.cwd, arg);
        if tree::resolve(&s.root, &p).is_some() {
            err("already exists");
            return;
        }
        note(&s.root, &p);
        match tree::put(&mut s.root, &p, Node::empty_dir()) {
            Ok(()) => kprintln!("  {}", show(&p)),
            Err(tree::PutError::TooDeep) => err("too deep"),
            Err(tree::PutError::NotADirectory) => err("a component of that path is a file"),
            Err(tree::PutError::Empty) => err("cannot create the root"),
        }
    });
}

fn cmd_write(arg: &str, rest: &str) {
    if arg.is_empty() {
        err("usage: write <path> <text>");
        return;
    }
    let text = rest[arg.len().min(rest.len())..].trim_start();
    with(|s| {
        let p = parse(&s.cwd, arg);
        let mut data = text.as_bytes().to_vec();
        data.push(b'\n');
        let n = data.len();
        note(&s.root, &p);
        match tree::put(&mut s.root, &p, Node::Blob(data)) {
            Ok(()) => kprintln!("  {}  {} B", show(&p), n),
            Err(tree::PutError::TooDeep) => err("too deep"),
            Err(tree::PutError::NotADirectory) => err("a component of that path is a file"),
            Err(tree::PutError::Empty) => err("cannot write the root"),
        }
    });
}

fn cmd_rm(arg: &str) {
    if arg.is_empty() {
        err("usage: rm <path>");
        return;
    }
    with(|s| {
        let p = parse(&s.cwd, arg);
        note(&s.root, &p);
        match tree::remove(&mut s.root, &p) {
            Some(n) => {
                let h = tree::content_hash(&n);
                let hx = tree::short(&h);
                console::set_color(LTGRAY);
                // Worth saying every time. This is the difference between this
                // and a filesystem, and it is easy to forget mid-session.
                kprintln!(
                    "  detached {}. content {} is unharmed.",
                    show(&p),
                    core::str::from_utf8(&hx).unwrap_or("?")
                );
            }
            None => err("no such path"),
        }
    });
}

/// `mv` and `cp` differ by one line. Both are address moves -- neither reads or
/// copies content, whatever the size of what is being moved.
fn cmd_move(a: &str, b: &str, detach: bool) {
    if a.is_empty() || b.is_empty() {
        err("usage: <a> <b>");
        return;
    }
    with(|s| {
        let pa = parse(&s.cwd, a);
        let pb = parse(&s.cwd, b);
        let node = match tree::resolve(&s.root, &pa) {
            None => {
                err("no such path");
                return;
            }
            // The in-RAM tree owns its nodes, so this is a real copy in memory.
            // On disk it is not: both names will resolve to one address, and
            // `snap` writes nothing for the second.
            Some(n) => tree::clone_node(n),
        };
        if detach {
            note(&s.root, &pa);
            tree::remove(&mut s.root, &pa);
        }
        note(&s.root, &pb);
        match tree::put(&mut s.root, &pb, node) {
            Ok(()) => kprintln!("  {} -> {}", show(&pa), show(&pb)),
            Err(_) => err("could not place that path"),
        }
    });
}

// --- persistence --------------------------------------------------------

/// Cut the namespace loose from the store it was restored from, so that store
/// can be erased under it.
///
/// Two things tie a running namespace to its store, and both go wrong in
/// silence if the store is reformatted: **away blobs**, whose bytes are still
/// on the old disk, and **`written`**, the memo of what is already stored and
/// where. Left alone, the first snapshot into a new store would skip every
/// object the memo names and commit a tree pointing at blocks that now hold
/// something else. So every away blob is read back into memory first (that is
/// also what carries a machine's memories into its new install), and the memo
/// is emptied.
///
/// Answers how many blobs were fetched and their bytes, or the first path
/// that could not be read -- in which case nothing has been changed.
pub fn detach_from_store() -> Result<(usize, u64), String> {
    // Collected under the lock, fetched outside it: a fetch is disk I/O and
    // `with` holds interrupts off.
    let mut away: Vec<(Vec<String>, cas::ChunkRef)> = Vec::new();
    fn walk(n: &Node, at: &mut Vec<String>, out: &mut Vec<(Vec<String>, cas::ChunkRef)>) {
        match n {
            Node::Away(r) => out.push((at.clone(), *r)),
            Node::Dir(es) => {
                for e in es {
                    at.push(e.name.clone());
                    walk(&e.node, at, out);
                    at.pop();
                }
            }
            Node::Blob(_) => {}
        }
    }
    with(|s| walk(&s.root, &mut Vec::new(), &mut away));
    let mut fetched: Vec<(Vec<String>, Vec<u8>)> = Vec::new();
    let mut bytes = 0u64;
    for (path, r) in away {
        match fetch(&r) {
            Some(b) => {
                bytes += b.len() as u64;
                fetched.push((path, b));
            }
            None => return Err(format!("/{}", path.join("/"))),
        }
    }
    let n = fetched.len();
    with(|s| {
        for (path, b) in fetched {
            if let Some(slot) = tree::resolve_mut(&mut s.root, &path) {
                *slot = Node::Blob(b);
            }
        }
        s.written = Written::default();
    });
    unsafe { *LAST_ROOT.get() = None };
    Ok((n, bytes))
}

/// Commit the working tree now, as `snap` does.
pub fn snap_now() {
    cmd_snap();
}

fn cmd_snap() {
    let ok = with(|s| {
        let res = store::with(|st| {
            let before = st.written_blocks;
            let m = commit_tree(s, st)?;
            Ok::<_, cas::Error>((st.sb.seq, m, st.written_blocks - before))
        });
        match res {
            None => {
                err("no store mounted -- 'store init' first");
                false
            }
            Some(Err(e)) => {
                report_store_error(e);
                false
            }
            Some(Ok((seq, m, blocks))) => {
                // So the next automatic snapshot does not rewrite a tree that
                // was just committed by hand.
                note_committed();
                let hx = crate::store::sha256::short_hex(&m.hash);
                console::set_color(LTGREEN);
                kprintln!(
                    "  snapshot {}  root {}  {} block(s) written",
                    seq,
                    core::str::from_utf8(&hx).unwrap_or("?"),
                    blocks
                );
                console::set_color(LTGRAY);
                // The interesting number. A second snapshot of an unchanged
                // tree writes one block: the manifest. Everything else is
                // already stored under the same address.
                true
            }
        }
    });
    let _ = ok;
}

fn report_store_error(e: cas::Error) {
    match e {
        cas::Error::Unsafe => err("writes are locked -- 'store unlock' first"),
        cas::Error::Full => err("the store region is full"),
        cas::Error::NoDevice => err("no block device"),
        cas::Error::HashMismatch => err("an object failed to verify against its address"),
        // The other two sentinels the block layer answers with. Named here
        // rather than printed as numbers, for the reason the locked one is:
        // a number sends somebody to look at the hardware.
        cas::Error::Io(crate::store::block::Error::Io(crate::dev::nvme::ERR_OUTSIDE)) => {
            err("that write falls outside the region 'store unlock' claimed")
        }
        other => {
            console::set_color(LTRED);
            kprintln!("  store error: {:?}", other);
            console::set_color(LTGRAY);
        }
    }
}

/// How many checkpoints a collection keeps: the newest and the ones before
/// it. **At least two, and that is the safety argument.** Mount takes the
/// newer of two superblocks and falls back to the older when the newer is
/// torn, so the older one's tree must survive any collection -- and the
/// free runs are only in memory, so nothing freed here is reused until this
/// boot writes over it, after which a commit names only live objects.
pub const GC_KEEP: usize = 8;

/// Write the tree and commit it. A store that is full collects once and
/// tries again, so a machine that has used its space up by changing things
/// keeps working rather than refusing every snapshot.
fn commit_tree(s: &mut Sysbox, st: &mut cas::Store) -> Result<cas::ChunkRef, cas::Error> {
    let attempt = |s: &mut Sysbox, st: &mut cas::Store| {
        let root = write_node(st, &mut s.root, &mut s.written)?;
        let mut name = [0u8; cas::NAME_LEN];
        name[..4].copy_from_slice(b"root");
        st.commit(core::slice::from_ref(&cas::Entry { name, chunk: root }))
    };
    match attempt(s, st) {
        Err(cas::Error::Full) => {
            let (freed, _) = collect(s, st, GC_KEEP)?;
            kprintln!("  [store] full -- collected {} block(s), trying again", freed);
            attempt(s, st)
        }
        r => r,
    }
}

/// Find every block the last `keep` checkpoints and the live tree still
/// reach, and make the rest allocatable. Answers blocks freed and
/// checkpoints kept. Reads directory chunks only: a blob's chunk reference is
/// its extent, so blobs are marked without being read.
///
/// **Any directory that will not read stops the whole collection** with
/// nothing freed. A collection that skipped it would free everything under
/// it, which is everything that directory's tree still names.
fn collect(s: &mut Sysbox, st: &mut cas::Store, keep: usize) -> Result<(u64, usize), cas::Error> {
    use alloc::collections::BTreeSet;
    let bsz = crate::store::block::block_size() as u64;
    let ext = |r: &cas::ChunkRef| (r.lba, r.len.div_ceil(bsz).max(1));
    let mut used: Vec<(u64, u64)> = Vec::new();
    let mut dirs: BTreeSet<u64> = BTreeSet::new();
    fn mark(
        st: &cas::Store,
        r: &cas::ChunkRef,
        dir: bool,
        used: &mut Vec<(u64, u64)>,
        dirs: &mut BTreeSet<u64>,
        bsz: u64,
        depth: usize,
    ) -> Result<(), cas::Error> {
        if r.is_none() {
            return Ok(());
        }
        used.push((r.lba, r.len.div_ceil(bsz).max(1)));
        if !dir || !dirs.insert(r.lba) {
            return Ok(());
        }
        if depth > tree::MAX_DEPTH + 2 {
            return Err(cas::Error::Corrupt);
        }
        let raw = st.get(r)?;
        let entries = tree::decode_dir(&raw).ok_or(cas::Error::Corrupt)?;
        for (_, k, cr, _) in entries {
            mark(st, &cr, tree::base_kind(k) == tree::KIND_DIR, used, dirs, bsz, depth + 1)?;
        }
        Ok(())
    }
    let mut m = st.sb.root;
    let mut kept = 0;
    while !m.is_none() && kept < keep {
        // An older checkpoint that will not read is past where history is
        // intact; the newest must read, or there is nothing to keep.
        let man = match st.read_manifest(&m) {
            Ok(x) => x,
            Err(e) if kept == 0 => return Err(e),
            Err(_) => break,
        };
        used.push(ext(&m));
        for e in &man.entries {
            // A snapshot's entry is its tree; anything else committed beside
            // one is told apart by whether it decodes as a directory.
            let dir = st.get(&e.chunk).ok().is_some_and(|b| tree::decode_dir(&b).is_some());
            mark(st, &e.chunk, dir, &mut used, &mut dirs, bsz, 0)?;
        }
        m = man.prev;
        kept += 1;
    }
    // What the running tree names on disk, committed or not.
    fn live(n: &Node, used: &mut Vec<(u64, u64)>, bsz: u64) {
        match n {
            Node::Away(r) => used.push((r.lba, r.len.div_ceil(bsz).max(1))),
            Node::Dir(es) => es.iter().for_each(|e| live(&e.node, used, bsz)),
            Node::Blob(_) => {}
        }
    }
    live(&s.root, &mut used, bsz);
    let free = cas::sweep(st.sb.region_start + 2, st.sb.alloc_next, &mut used);

    // **A second walk, written separately, must agree before anything is
    // freed.** A marker that misses part of a tree frees live blocks, and
    // nothing notices until a later write lands on them -- which first fit
    // may not do for a long time, so a test can pass with the bug in. So the
    // newest checkpoint is walked again by `reach`, which follows the kinds
    // its directories record rather than guessing, and the live tree's
    // stored blobs are added; if any free run touches what it found, the
    // collection is refused whole.
    let mut must: Vec<(u64, u64)> = Vec::new();
    let newest = st.read_manifest(&st.sb.root)?;
    must.push(ext(&st.sb.root));
    for e in &newest.entries {
        let is_root = &e.name[..4] == b"root";
        reach(st, &e.chunk, if is_root { tree::KIND_DIR } else { tree::KIND_BLOB }, 0, &mut must)?;
    }
    live(&s.root, &mut must, bsz);
    let overlaps = free.iter().any(|&(fs, fl)| must.iter().any(|&(ms, ml)| fs < ms + ml && ms < fs + fl));
    if overlaps {
        return Err(cas::Error::Disagree);
    }
    st.free = free;
    // The memo names chunks by where they were; some of those are free now.
    s.written = Written::default();
    unsafe { *LAST_ROOT.get() = None };
    Ok((st.free.iter().map(|&(_, n)| n).sum(), kept))
}

/// Commit the tree now if it changed since the last commit and the store is
/// writable. `Ok(false)` when there was nothing to do or nowhere to write --
/// not an error: a machine with no store has always answered `fsync` as done.
pub fn commit_now() -> Result<bool, cas::Error> {
    if !store::mounted() || !crate::dev::nvme::holds(crate::dev::nvme::Holder::Store) {
        return Ok(false);
    }
    let current = with(|s| tree::content_hash(&s.root));
    let Some(current) = current else { return Ok(false) };
    if unsafe { LAST_ROOT.get().map(|h| h == current).unwrap_or(false) } {
        return Ok(false);
    }
    let r = with(|s| store::with(|st| commit_tree(s, st)).unwrap_or(Err(cas::Error::NotFormatted)))
        .unwrap_or(Err(cas::Error::NotFormatted));
    r.map(|_| {
        unsafe { *LAST_ROOT.get() = Some(current) };
        true
    })
}

/// `store gc`.
pub fn gc_now() -> Result<(u64, usize, u64), cas::Error> {
    with(|s| {
        store::with(|st| {
            let r = collect(s, st, GC_KEEP)?;
            Ok((r.0, r.1, st.free_blocks()))
        })
        .unwrap_or(Err(cas::Error::NotFormatted))
    })
    .unwrap_or(Err(cas::Error::NotFormatted))
}

/// Blobs at least this large leave memory once they are on disk.
///
/// **A snapshot used to double what it saved**: the bytes went to disk and
/// stayed resident, so a desktop's packages (~1.8 GB) sat in the heap for the
/// rest of the boot after being written. Past this size a committed blob
/// becomes `Node::Away` -- its address and length, which is all the tree
/// needs -- and is read back from disk when something opens it. Below it a
/// file stays: the kernel's own configuration is read often and is a few
/// hundred bytes, and an NVMe round trip per read of `/etc/desk` buys nothing.
pub const EVICT_AT: usize = 64 * 1024;

/// The same, for the Linux layer (`/linux/root`), and smaller on purpose.
/// **A desktop is mostly small files**: of the 1,689 MiB `orange upgrade`
/// adds, 284 MiB is in files under 64 KiB -- icons, translations, Python
/// modules -- and only 40 MiB in files under 4 KiB. Measured on the built
/// root, not guessed. At 64 KiB every one of those stayed resident after
/// being stored, and an install took the heap from 87 MB to 578.
pub const LAYER_EVICT_AT: usize = 4 * 1024;

/// Where in the tree a node is, for which threshold applies to it.
#[derive(Clone, Copy, PartialEq)]
enum Region {
    Top,
    Linux,
    Layer,
}

impl Region {
    fn child(self, name: &str) -> Region {
        match (self, name) {
            (Region::Top, "linux") => Region::Linux,
            (Region::Linux, "root") | (Region::Layer, _) => Region::Layer,
            _ => Region::Top,
        }
    }
    fn evict_at(self) -> usize {
        if self == Region::Layer { LAYER_EVICT_AT } else { EVICT_AT }
    }
}

fn write_node(
    st: &mut cas::Store,
    n: &mut Node,
    w: &mut Written,
) -> Result<cas::ChunkRef, cas::Error> {
    write_in(st, n, w, Region::Top)
}

fn write_in(
    st: &mut cas::Store,
    n: &mut Node,
    w: &mut Written,
    at: Region,
) -> Result<cas::ChunkRef, cas::Error> {
    let h = tree::content_hash(n);
    let r = match w.get(&h) {
        Some(r) => {
            // Already stored, and so is everything under it -- but what is
            // under it may still be resident: a file rewritten with the bytes
            // it already had makes the whole tree hash as before, and this
            // early exit at the root used to leave a 100 MB blob in the heap.
            evict_written(n, w, at);
            r
        }
        None => {
            let r = match n {
                Node::Blob(b) => st.put(b)?,
                // Already stored, at this exact address, which is what the
                // reference says. Re-writing it would allocate a second copy.
                Node::Away(r) => *r,
                Node::Dir(es) => {
                    let mut encoded = Vec::new();
                    for e in es.iter_mut() {
                        let cr = write_in(st, &mut e.node, w, at.child(&e.name))?;
                        encoded.push((e.name.clone(), e.kind(), cr, e.attr.as_deref().cloned()));
                    }
                    st.put(&tree::encode_dir(&encoded))?
                }
            };
            w.insert(h, r);
            r
        }
    };
    // On disk now, whether this call put it there or an earlier one did; and
    // its chunk reference *is* its content address and length, so swapping it
    // in changes no address anywhere above it.
    if let Node::Blob(b) = n {
        if b.len() >= at.evict_at() {
            *n = Node::Away(r);
        }
    }
    Ok(r)
}

/// Swap every large resident blob under `n` for the reference `w` already
/// holds for it. Called where `n` is known to be stored whole, so every blob
/// under it is in `w`; one that somehow is not is left resident, never guessed.
fn evict_written(n: &mut Node, w: &Written, at: Region) {
    match n {
        Node::Blob(b) if b.len() >= at.evict_at() => {
            if let Some(r) = w.get(&tree::content_hash(n)) {
                *n = Node::Away(r);
            }
        }
        Node::Dir(es) => {
            for e in es.iter_mut() {
                evict_written(&mut e.node, w, at.child(&e.name));
            }
        }
        _ => {}
    }
}

fn read_node(
    st: &cas::Store,
    r: &cas::ChunkRef,
    kind: u8,
    depth: usize,
) -> Result<Node, cas::Error> {
    if depth > tree::MAX_DEPTH {
        return Err(cas::Error::Corrupt);
    }
    // **A blob is not read at all.** Its chunk reference is its content
    // address and its length, which is everything the tree needs to hash,
    // compare, count and re-store it -- so restore costs one read per
    // *directory* instead of one per node, plus a SHA-256 over every byte on
    // the disk. A machine whose snapshot held an 8,913-node forest did not
    // reach a prompt inside fifteen minutes because of the line this replaces.
    if tree::base_kind(kind) == tree::KIND_BLOB {
        return Ok(Node::Away(*r));
    }
    let raw = st.get(r)?;
    let entries = tree::decode_dir(&raw).ok_or(cas::Error::Corrupt)?;
    let mut out = Vec::new();
    for (name, k, cr, attr) in entries {
        let node = read_node(st, &cr, k, depth + 1)?;
        out.push(tree::Ent { name, attr: attr.map(alloc::boxed::Box::new), node });
    }
    Ok(Node::Dir(out))
}

fn cmd_snaps() {
    let res = store::with(|st| {
        let mut out = Vec::new();
        let mut cur = st.sb.root;
        let mut guard = 0;
        while !cur.is_none() && guard < 256 {
            match st.read_manifest(&cur) {
                Ok(m) => {
                    out.push((m.seq, cur.hash, m.entries.len(), m.time));
                    cur = m.prev;
                }
                Err(_) => break,
            }
            guard += 1;
        }
        out
    });
    match res {
        None => err("no store mounted"),
        Some(list) if list.is_empty() => {
            console::set_color(LTGRAY);
            kprintln!("  no snapshots yet -- 'snap' to take one");
        }
        Some(list) => {
            console::set_color(YELLOW);
            kprintln!("  {:>5}  {:16}  {:19}  entries", "seq", "root", "taken");
            console::set_color(WHITE);
            for (seq, hash, n, time) in list {
                let hx = crate::store::sha256::short_hex(&hash);
                // A snapshot written before the clock existed, or on a machine
                // with no working RTC, records zero. Saying so beats printing
                // 1970 as though it were a fact.
                if time == 0 {
                    kprintln!(
                        "  {:>5}  {}  {:19}  {}",
                        seq,
                        core::str::from_utf8(&hx).unwrap_or("?"),
                        "(no clock)",
                        n
                    );
                } else {
                    let d = crate::dev::rtc::from_unix(time);
                    kprintln!(
                        "  {:>5}  {}  {:04}-{:02}-{:02} {:02}:{:02}:{:02}  {}",
                        seq,
                        core::str::from_utf8(&hx).unwrap_or("?"),
                        d.year, d.month, d.day, d.hour, d.minute, d.second,
                        n
                    );
                }
            }
            console::set_color(LTGRAY);
        }
    }
}

/// Find the manifest with a given sequence number by walking back from the
/// current root.
fn manifest_at(st: &cas::Store, seq: u64) -> Option<cas::ChunkRef> {
    let mut cur = st.sb.root;
    let mut guard = 0;
    while !cur.is_none() && guard < 256 {
        let m = st.read_manifest(&cur).ok()?;
        if m.seq == seq {
            return Some(cur);
        }
        cur = m.prev;
        guard += 1;
    }
    None
}

fn root_of(st: &cas::Store, seq: u64) -> Option<Node> {
    let mref = manifest_at(st, seq)?;
    let m = st.read_manifest(&mref).ok()?;
    let e = m.entries.first()?;
    read_node(st, &e.chunk, tree::KIND_DIR, 0).ok()
}

fn cmd_back(arg: &str) {
    let seq: u64 = match arg.parse() {
        Ok(v) => v,
        Err(_) => {
            err("usage: back <seq>  (see 'snaps')");
            return;
        }
    };
    let loaded = store::with(|st| root_of(st, seq));
    match loaded {
        None => err("no store mounted"),
        Some(None) => err("no such snapshot, or it did not verify"),
        Some(Some(node)) => {
            with(|s| {
                s.root = node;
                s.cwd.clear();
                s.prev.clear();
            });
            console::set_color(LTGREEN);
            kprintln!("  working tree is now snapshot {}", seq);
            console::set_color(LTGRAY);
            // Deliberately does not move the store's root. Nothing has been
            // rewritten and nothing has been lost: the newer snapshots are
            // still there, and 'snap' from here appends rather than
            // overwrites, so history branches instead of being edited.
            kprintln!("  the store still points at its newest snapshot; 'snap' to branch from here");
        }
    }
}

fn cmd_diff(a: &str, b: &str) {
    let sa: u64 = match a.parse() {
        Ok(v) => v,
        Err(_) => {
            err("usage: diff <seq> [seq]   (omit the second to compare against the working tree)");
            return;
        }
    };
    let left = match store::with(|st| root_of(st, sa)) {
        None => {
            err("no store mounted");
            return;
        }
        Some(None) => {
            err("no such snapshot");
            return;
        }
        Some(Some(n)) => n,
    };

    let right = if b.is_empty() {
        with(|s| tree::clone_node(&s.root))
    } else {
        match b.parse::<u64>() {
            Err(_) => {
                err("second argument must be a sequence number");
                return;
            }
            Ok(sb) => match store::with(|st| root_of(st, sb)) {
                Some(Some(n)) => Some(n),
                _ => {
                    err("no such snapshot");
                    return;
                }
            },
        }
    };
    let right = match right {
        Some(n) => n,
        None => return,
    };

    let mut changes = 0u32;
    diff_walk(&left, &right, &mut Vec::new(), &mut changes, &mut |sign, at| mark(sign, at));
    console::set_color(LTGRAY);
    if changes == 0 {
        kprintln!("  identical");
    } else {
        kprintln!("  {} change(s)", changes);
    }
}

/// The whole point of hashing the tree: if two directories have the same
/// address, everything below them is equal and there is nothing to walk. A
/// diff therefore costs time proportional to what changed rather than to how
/// much exists.
/// Walk two trees and report every difference to `sink`.
///
/// The sink exists so there is one walk rather than two. `diff` prints; the
/// shadow sandbox collects. A second copy of this traversal would be a second
/// place for the sorted-entry merge to be got wrong, and the two would drift.
fn diff_walk(
    a: &Node,
    b: &Node,
    at: &mut Vec<String>,
    changes: &mut u32,
    sink: &mut dyn FnMut(&str, &[String]),
) {
    if tree::content_hash(a) == tree::content_hash(b) {
        return;
    }
    match (a, b) {
        (Node::Dir(ea), Node::Dir(eb)) => {
            let mut i = 0;
            let mut j = 0;
            while i < ea.len() || j < eb.len() {
                let ord = match (ea.get(i), eb.get(j)) {
                    (Some(ea_), Some(eb_)) => ea_.name.cmp(&eb_.name),
                    (Some(_), None) => core::cmp::Ordering::Less,
                    (None, Some(_)) => core::cmp::Ordering::Greater,
                    (None, None) => break,
                };
                match ord {
                    core::cmp::Ordering::Equal => {
                        at.push(ea[i].name.clone());
                        // Same contents with different attributes is a change
                        // too -- a chmod -- and the content walk cannot see it.
                        if ea[i].attr != eb[j].attr && tree::content_hash(&ea[i].node) == tree::content_hash(&eb[j].node) {
                            *changes += 1;
                            sink("~", at);
                        }
                        diff_walk(&ea[i].node, &eb[j].node, at, changes, sink);
                        at.pop();
                        i += 1;
                        j += 1;
                    }
                    core::cmp::Ordering::Less => {
                        at.push(ea[i].name.clone());
                        *changes += 1;
                        sink("-", at);
                        at.pop();
                        i += 1;
                    }
                    core::cmp::Ordering::Greater => {
                        at.push(eb[j].name.clone());
                        *changes += 1;
                        sink("+", at);
                        at.pop();
                        j += 1;
                    }
                }
            }
        }
        _ => {
            *changes += 1;
            sink("~", at);
        }
    }
}

/// The printing sink, for `diff`.
fn mark(sign: &str, at: &[String]) {
    match sign {
        "-" => console::set_color(LTRED),
        "+" => console::set_color(LTGREEN),
        _ => console::set_color(YELLOW),
    }
    kprintln!("  {} {}", sign, show(at));
    console::set_color(LTGRAY);
}

/// The namespace as it was, so a change can be put back.
pub struct Shadow {
    /// The sign, the path, and what was there before the run touched it.
    /// Sorted by path, which is what makes an ancestor undo before its
    /// descendants.
    undo: Vec<(char, Vec<String>, Option<Node>)>,
    /// Every path the change touched, signed: `+` added, `-` removed,
    /// `~` altered.
    pub touched: Vec<String>,
    pub changes: u32,
}

/// Run something and find out exactly what it did to the namespace.
///
/// This is the shape the self-improvement loop needs before it adopts anything
/// a model wrote: run it, see precisely which objects moved, then decide. The
/// pieces were all here and unassembled -- the tree is a Merkle tree, so
/// `content_hash` makes "did this subtree change" a single comparison, and
/// `diff_walk` already skips every subtree that did not.
///
/// **Reversible, not isolated, and the difference matters.** The change runs
/// against the live tree and is undone afterwards; it is not confined to a
/// copy. So a program that faults halfway leaves the tree as it was only
/// because `discard` puts it back, and anything reading the namespace *during*
/// the run sees the change.
///
/// **Concurrent writers do exist**, which was the flaw in the first version of
/// this. A sandboxed skill gets five million steps and Aiksi has no yield
/// point, so a run spans many seconds of wall clock, and the agent and
/// initiative tasks go on writing episode transcripts, outcome lines, journal
/// entries and freshly authored skills throughout it. `discard` restored the
/// whole root, so every one of those writes was silently thrown away while the
/// shell printed "discarded" as though only the sandboxed program had been
/// undone -- and `touched` blamed the sandboxed program for them into the
/// bargain, so the command answered its one question wrongly in both
/// directions.
///
/// **So the writes are attributed, not diffed.** Comparing two snapshots
/// cannot answer this: a change is a change whoever made it, so every
/// background write lands in the diff and gets reverted and reported exactly
/// like the run's own. What distinguishes them is *who*, and the tree does not
/// record that -- so `note` does, against `task::current()`, at each mutation.
/// A path this task did not write is a path this function neither reports nor
/// undoes.
///
/// The snapshot is still taken, because knowing which paths changed is not
/// knowing what they held before.
///
/// **Nothing is copied up front.** The first version opened by deep-copying the
/// whole namespace so it had something to restore from, which meant every
/// `sandbox` run paid for a clone of every object in the tree in order to undo
/// a program that usually touches one file. `note` already runs immediately
/// before each mutation with the path in hand, so each path's pre-image is
/// saved exactly there and the cost is proportional to the change. It also
/// closed the window this used to hold `&mut Sysbox` open for: a full
/// recursive walk with interrupts disabled, taken twice per run.
///
/// The read-through overlay -- a namespace handle threaded through `with`, so
/// the run is *invisible* to other tasks rather than merely undoable -- is
/// still not here, and the reason is worth stating rather than deferring
/// again. It has to be paid for in the type: `Node` owns its children, so a
/// persistent tree that shares unmodified subtrees needs reference counting
/// through every accessor in the kernel. What it would buy is isolation the
/// jail already provides, since a sandboxed skill can only write under its own
/// scratch subtree and there is nothing there for another task to see.
pub fn shadow<F: FnOnce()>(f: F) -> Option<Shadow> {
    // No snapshot. `note` captures each path's pre-image the first time the
    // run touches it, so there is nothing to copy up front and the cost is
    // proportional to the change rather than to the tree.
    let mine = crate::task::current();
    let prev = unsafe {
        core::mem::replace(&mut *WATCH.get(), Some(Watch { task: mine, seen: Vec::new() }))
    };
    f();
    let seen = unsafe { core::mem::replace(&mut *WATCH.get(), prev) };
    let mut seen = seen.map(|w| w.seen).unwrap_or_default();
    // Ancestors first, so restoring a directory happens before the entries
    // inside it are put back or taken away.
    seen.sort_by(|a, b| a.0.cmp(&b.0));

    let mut touched = Vec::new();
    let mut undo: Vec<(char, Vec<String>, Option<Node>)> = Vec::new();
    let mut changes = 0u32;
    with(|s| {
        for (at, pre) in seen {
            let was = pre.as_ref().map(tree::content_hash);
            let now = tree::resolve(&s.root, &at).map(tree::content_hash);
            // Written back exactly as it was. A write is not a change.
            if was == now {
                continue;
            }
            let sign = match (&was, &now) {
                (None, Some(_)) => '+',
                (Some(_), None) => '-',
                _ => '~',
            };
            changes += 1;
            let mut line = String::from(sign);
            line.push(' ');
            line.push_str(&show(&at));
            touched.push(line);
            undo.push((sign, at, pre));
        }
    })?;
    Some(Shadow { undo, touched, changes })
}

impl Shadow {
    /// Put back exactly what the run changed, and nothing else.
    ///
    /// Path by path rather than by restoring the root, because the root
    /// belongs to every task and this list belongs to one run. A file the
    /// agent task wrote while the program was thinking was never recorded
    /// against this run, so it is not in `undo`, so it survives.
    ///
    /// Sorted order matters in one case and is free: `/a` is undone before
    /// `/a/b`, so removing a directory the run created cannot be followed by
    /// re-creating a file inside it.
    pub fn discard(self) -> bool {
        crate::cpu::without_interrupts(|| {
            with(|s| {
                for (_, at, pre) in self.undo {
                    match pre {
                        // Whatever was there goes back, entry and all.
                        Some(node) => {
                            let _ = tree::put(&mut s.root, &at, node);
                        }
                        // It was not there before, so it should not be there
                        // now -- and `at` is the shallowest path the run
                        // created, so this takes any directories it made on
                        // the way with it.
                        None => {
                            tree::remove(&mut s.root, &at);
                        }
                    }
                }
            })
        })
        .is_some()
    }

    /// Leave the change in place.
    ///
    /// Named rather than implied by dropping, because "the default is to keep
    /// it" and "the default is to undo it" are opposite safety properties and
    /// a reader should not have to infer which one this is.
    pub fn keep(self) {}
}

fn cmd_fsck() {
    let res = store::with(|st| {
        if st.sb.root.is_none() {
            return Ok((0u64, 0u64));
        }
        let m = st.read_manifest(&st.sb.root)?;
        let e = match m.entries.first() {
            Some(e) => e,
            None => return Ok((0, 0)),
        };
        let mut objects = 0u64;
        let mut bytes = 0u64;
        verify(st, &e.chunk, tree::KIND_DIR, 0, &mut objects, &mut bytes)?;
        Ok::<_, cas::Error>((objects, bytes))
    });
    match res {
        None => err("no store mounted"),
        Some(Err(e)) => report_store_error(e),
        Some(Ok((objects, bytes))) => {
            console::set_color(LTGREEN);
            // `get` already rejects anything whose bytes do not hash to the
            // address it was fetched by, so reaching here IS the verification.
            kprintln!("  {} object(s), {} B -- every address verified", objects, bytes);
            console::set_color(LTGRAY);
        }
    }
}

/// Every block reachable from `r`, for `collect`'s cross-check. Reads
/// directories and not blobs, by the kinds the directories record.
fn reach(st: &cas::Store, r: &cas::ChunkRef, kind: u8, depth: usize, out: &mut Vec<(u64, u64)>) -> Result<(), cas::Error> {
    if r.is_none() {
        return Ok(());
    }
    if depth > tree::MAX_DEPTH + 2 {
        return Err(cas::Error::Corrupt);
    }
    let bsz = crate::store::block::block_size() as u64;
    out.push((r.lba, r.len.div_ceil(bsz).max(1)));
    if tree::base_kind(kind) == tree::KIND_DIR {
        let raw = st.get(r)?;
        for (_, k, cr, _) in tree::decode_dir(&raw).ok_or(cas::Error::Corrupt)? {
            reach(st, &cr, k, depth + 1, out)?;
        }
    }
    Ok(())
}

fn verify(
    st: &cas::Store,
    r: &cas::ChunkRef,
    kind: u8,
    depth: usize,
    objects: &mut u64,
    bytes: &mut u64,
) -> Result<(), cas::Error> {
    if depth > tree::MAX_DEPTH {
        return Err(cas::Error::Corrupt);
    }
    let raw = st.get(r)?;
    *objects += 1;
    *bytes += raw.len() as u64;
    if tree::base_kind(kind) == tree::KIND_DIR {
        let entries = tree::decode_dir(&raw).ok_or(cas::Error::Corrupt)?;
        for (_, k, cr, _) in entries {
            verify(st, &cr, k, depth + 1, objects, bytes)?;
        }
    }
    Ok(())
}

// --- keeping itself ------------------------------------------------------
//
// The namespace has been persistent only when asked. `snap` writes it; forget
// to and a reboot loses everything since the last one. Orthogonal persistence
// was on the list from the beginning and this is the usable half of it: the
// system notices its own state has changed and commits it, without being told.
//
// The snapshot does *not* happen on the clock task, which is where a timer
// naturally belongs. Sysbox lives behind `Racy`, and a background writer would
// race the shell mid-command -- a `mkdir` half-applied while the tree is being
// serialised is a corrupt snapshot, and the single-core argument does not save
// it because preemption is real. So the timer only sets a flag and the shell
// acts on it between commands, where nothing else is touching the tree. Same
// discipline as the engine: one place, not a list of call sites.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// On by default.
///
/// Safe to default on only because the *write* gate is separate and stays
/// manual: `autosnap_poll` refuses unless `writes_unlocked()`, and mounting a
/// store deliberately does not unlock it. So this changes nothing at all until
/// the operator has asked for writes, and a machine that has not been asked
/// behaves exactly as it did before.
///
/// What it buys is that a fact the model was told -- `remember`, `about` -- is
/// kept without anybody remembering to type `snap` afterwards. A companion
/// whose memory depends on the operator running a command has not got one.
static AUTOSNAP_ON: AtomicBool = AtomicBool::new(true);
static AUTOSNAP_DUE: AtomicBool = AtomicBool::new(false);
static AUTOSNAP_EVERY: AtomicU64 = AtomicU64::new(60);
static LAST_SNAP_TICK: AtomicU64 = AtomicU64::new(0);
/// Content address of the tree as last committed, so an unchanged namespace
/// costs nothing.
static LAST_ROOT: Racy<Option<tree::Hash>> = Racy::new(None);

pub fn autosnap_configure(on: bool, seconds: u64) {
    AUTOSNAP_ON.store(on, Ordering::Relaxed);
    if seconds > 0 {
        AUTOSNAP_EVERY.store(seconds, Ordering::Relaxed);
    }
    LAST_SNAP_TICK.store(crate::dev::lapic::ticks(), Ordering::Relaxed);
}

pub fn autosnap_enabled() -> bool {
    AUTOSNAP_ON.load(Ordering::Relaxed)
}

pub fn autosnap_interval() -> u64 {
    AUTOSNAP_EVERY.load(Ordering::Relaxed)
}

/// Called from the clock task. Sets a flag and nothing more.
pub fn autosnap_tick() {
    if !AUTOSNAP_ON.load(Ordering::Relaxed) {
        return;
    }
    let hz = crate::TIMER_HZ as u64;
    let now = crate::dev::lapic::ticks();
    let last = LAST_SNAP_TICK.load(Ordering::Relaxed);
    if now.saturating_sub(last) >= AUTOSNAP_EVERY.load(Ordering::Relaxed) * hz {
        LAST_SNAP_TICK.store(now, Ordering::Relaxed);
        AUTOSNAP_DUE.store(true, Ordering::Relaxed);
    }
}

/// Called by the shell between commands. Does the work, if any is due.
pub fn autosnap_poll() {
    if !AUTOSNAP_DUE.swap(false, Ordering::Relaxed) {
        return;
    }
    if !crate::store::mounted() || !crate::dev::nvme::holds(crate::dev::nvme::Holder::Store) {
        return;
    }

    // Hash first. An unchanged tree hashes the same, so a system sitting idle
    // writes nothing at all -- which is what makes a one-minute interval
    // reasonable rather than a way to fill the store with duplicates.
    let current = with(|s| tree::content_hash(&s.root));
    let Some(current) = current else { return };
    let unchanged = unsafe { LAST_ROOT.get().map(|h| h == current).unwrap_or(false) };
    if unchanged {
        return;
    }

    let saved = with(|s| {
        crate::store::with(|st| {
            let before = st.written_blocks;
            commit_tree(s, st).ok().map(|_| (st.sb.seq, st.written_blocks - before, st.free_blocks()))
        })
    })
    .flatten()
    .flatten();

    if let Some((seq, blocks, free)) = saved {
        unsafe { *LAST_ROOT.get() = Some(current) };
        console::set_color(LTGRAY);
        // The block count is not decoration: anything large that changes
        // often costs this every time, and printing it is how to find out
        // which thing that is.
        kprintln!("\n[autosnap] snapshot {}, {} block(s), {} free", seq, blocks, free);
    }
}

/// Remember what was just committed, so a manual `snap` does not cause the
/// next automatic one to rewrite the same tree.
pub fn note_committed() {
    let current = with(|s| tree::content_hash(&s.root));
    if let Some(h) = current {
        unsafe { *LAST_ROOT.get() = Some(h) };
    }
}

pub fn autosnap_report() {
    console::set_color(YELLOW);
    kprintln!("[autosnap]");
    console::set_color(LTGRAY);
    if !autosnap_enabled() {
        kprintln!("  off -- 'autosnap on [seconds]' to have the system keep itself");
        return;
    }
    kprintln!("  every {} s, when the namespace has actually changed", autosnap_interval());
    if !crate::store::mounted() {
        console::set_color(YELLOW);
        kprintln!("  but no store is mounted, so nothing will be written");
        console::set_color(LTGRAY);
    } else if !crate::dev::nvme::holds(crate::dev::nvme::Holder::Store) {
        console::set_color(YELLOW);
        kprintln!("  but writes are locked -- 'store unlock'");
        console::set_color(LTGRAY);
    }
}
