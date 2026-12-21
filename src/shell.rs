//! A command shell reading from the keyboard ring buffer.
//!
//! In TempleOS the shell and the compiler were the same thing: what you typed
//! was compiled and run. This is not that yet -- it dispatches on fixed command
//! names. M5 replaces `execute` with a tokeniser, a parser and a JIT, at which
//! point this file mostly disappears.

use crate::acpi::Acpi;
use crate::cpu::idt;
use crate::dev::{kbd, lapic};
use crate::gfx::console::{self, LTCYAN, LTGRAY, LTGREEN, LTRED, WHITE, YELLOW};
use crate::aiksi;
use crate::mem;
use crate::BootInfo;
use crate::{kprint, kprintln, serial_println};
use alloc::string::String;
use alloc::vec::Vec;

/// Public because the terminal window marks the rows that begin with it --
/// see `desk::prompt_gutter`. One spelling, so a changed prompt cannot leave
/// the gutter looking for a marker nothing prints.
pub const PROMPT: &str = "glados> ";
/// Derived, not written out. Hardcoding this was fine until the prompt changed
/// length during the rename, at which point every cursor position in the line
/// editor was off by one.
const PROMPT_LEN: usize = PROMPT.len();
const HISTORY_MAX: usize = 64;

fn prompt() {
    for n in crate::job::take_notices() {
        console::set_color(YELLOW);
        kprint!("\n{}", n);
    }
    console::set_color(LTGREEN);
    kprint!("\n{}", PROMPT);
    console::set_color(WHITE);
}

/// Redraw the prompt after something else has printed over it.
///
/// A background task writing to the console leaves the cursor wherever its
/// output ended, and the line the operator was typing scrolled away with it.
/// This at least restores the prompt so the shell does not look dead.
pub fn reprompt() {
    prompt();
}

/// Say why a command did nothing, when the mind holds the engine.
///
/// The refusal itself is enforced inside `with_engine`, not here. This existed
/// as a guarded match arm sitting *after* the arms it guarded, so it was
/// unreachable and protected nothing; the compiler had been reporting it as an
/// unreachable pattern the whole time.
fn note_if_mind_busy() {
    if crate::ai::engine_held_by_mind() {
        console::set_color(YELLOW);
        kprintln!("  the mind is using the model -- try again when it finishes");
        console::set_color(WHITE);
    }
}

/// Repaint the edited line and place the cursor.
///
/// Deliberately console-only rather than `kprint!`: echoing every keystroke and
/// every redraw to the serial port would bury the log in partial lines. The
/// finished line is written to serial once, when Enter is pressed.
///
/// Scrolls horizontally rather than wrapping.
///
/// It used to assume the line fit on one row, which was true at 80 columns and
/// stopped being true when the terminal became a window 47 wide: the line
/// wrapped, `set_col` kept addressing the row the prompt started on, and the
/// echo went to pieces.
///
/// Scrolling rather than wrapping because the console can only address a
/// column, not a row -- there is no `set_row`. Following a wrapped line would
/// mean teaching the console to place a cursor in two dimensions for the
/// benefit of one caller. A window onto the line needs neither, and a shell
/// that scrolls its input is a shell every user has already met.
fn redraw(line: &str, cursor: usize) {
    // A miner image asking for its payout address shows the line in its own
    // field; the console underneath is dark while it does.
    crate::mine::screen::typed(line);
    console::with(|c| {
        let avail = c.cols().saturating_sub(PROMPT_LEN + 1);
        if avail == 0 {
            return;
        }
        // Keep the cursor on screen. Everything else follows from that.
        let off = cursor.saturating_sub(avail.saturating_sub(1));
        let end = (off + avail).min(line.len());
        let shown = &line[off..end];

        c.set_col(PROMPT_LEN);
        c.write_bytes(shown.as_bytes());
        // Blank the rest of the row unconditionally rather than tracking how
        // long the line used to be: it is 47 stores, and a stale tail is the
        // one artefact that makes an editor look broken.
        for _ in shown.len()..avail {
            c.put_char(b' ');
        }
        c.set_col(PROMPT_LEN + (cursor - off));
    });
}



static INTERACTIVE: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Whether the shell has reached its prompt at least once.
///
/// The resident mind waits on this rather than on a stopwatch. `uptime` at
/// the first prompt reads 21 s under the hypervisor accelerator against about
/// 150 s under TCG, so any fixed grace period is a guess that is wrong on one
/// of them by a factor of seven; what the mind actually needs to know is that
/// a person could have typed by now.
pub fn interactive() -> bool {
    INTERACTIVE.load(core::sync::atomic::Ordering::Acquire)
}

/// Shell commands `find` will run without being told they are commands.
///
/// Not every arm of `execute` -- only the ones somebody would plausibly type
/// into a search box expecting something to happen. Anything not here and not
/// an applet is treated as a request for an application that does not exist
/// yet, which is the case worth being generous about.
/// Resolve a core by hash or by an unambiguous prefix of one.
///
/// Eight characters is what every other address in this system is printed as,
/// so it has to be what one can be typed as. An ambiguous prefix resolves to
/// nothing rather than to the first match -- installing the wrong core because
/// two shared four bytes would be a very quiet mistake.
fn find_core(want: &str) -> Option<[u8; 32]> {
    if let Some(h) = crate::ai::voter::unhex(want) {
        return Some(h);
    }
    let mut hit = None;
    for name in crate::sysbox::children(crate::ai::voter::ROOT) {
        if name.len() == 64 && name.starts_with(want) {
            if hit.is_some() {
                return None;
            }
            hit = crate::ai::voter::unhex(&name);
        }
    }
    hit
}

const KNOWN_COMMANDS: &[&str] = &[
    "term", "perf", "desk", "todo", "paint", "write", "mines", "oracle", "enternet", "net", "dhcp", "mem",
    "mine", "uptime", "tasks", "status", "help", "app", "author", "maker", "video", "serial", "log", "snap",
    "update", "repair", "gpu", "abstract", "study", "work", "redqueen", "grammar",
    "forest", "install", "boot",
];

/// How many steps an authoring run gets.
///
/// Each step is a prefill plus a few short decodes, and the engine is taken
/// and released once per decode -- so the shell waits seconds at a time rather
/// than for the whole run. Small, because a run that cannot finish in this many
/// steps is one whose contract no skeleton serves, and saying so quickly is
/// more use than grinding.
const AUTHOR_STEPS: usize = 8;

/// The `splash hold` demo's grip on the screen, kept across commands until
/// `splash release`.
static SPLASH_LEASE: crate::sync::Spin<Option<crate::gfx::lease::Lease>> = crate::sync::Spin::new(None);

pub fn run(boot: &BootInfo, acpi: &Option<Acpi>) -> ! {
    console::set_color(LTCYAN);
    INTERACTIVE.store(true, core::sync::atomic::Ordering::Release);
    crate::gfx::desk::dismiss_menus();
    kprintln!("\ninteractive. type 'help', or just type code.");
    console::set_color(WHITE);

    let mut interp = aiksi::Interp::new();
    let mut history: Vec<String> = Vec::new();
    let mut line = String::new();
    let mut cursor = 0usize;
    // Equal to history.len() means "editing a fresh line", not browsing.
    let mut hist = 0usize;
    let mut stash = String::new();

    prompt();

    loop {
        // Builtin windows may queue shell commands. Stored panels queue
        // application calls, which never enter the shell parser.
        if let Some(pending) = crate::gfx::desk::take_pending() {
            // `kprintln!` already mirrors to serial, so the explicit
            // `serial_println!` the typed path uses would echo this twice --
            // the typed path needs it precisely because the line editor draws
            // to the console only.
            console::with(|c| c.set_col(PROMPT_LEN + line.len()));
            match pending {
                crate::gfx::desk::Pending::Command(cmd) => {
                    kprintln!("{}", cmd);
                    console::resume_pacing();
                    if !run_pipeline(&cmd, boot, acpi, &mut interp) {
                        execute(&cmd, boot, acpi, &mut interp);
                    }
                }
                crate::gfx::desk::Pending::Call(call) => {
                    kprintln!("app {} {} {}", call.name, call.func, call.arg);
                    console::resume_pacing();
                    let _running = start_command(true);
                    print_app_call(&call.name, &call.func, &call.arg);
                }
            }
            crate::sysbox::autosnap_poll();
            note_if_mind_busy();
            line.clear();
            cursor = 0;
            prompt();
            // The cheap tier is a second stale by design, which is right
            // for a repaint and wrong immediately after a command that
            // changed exactly what it caches. `invalidate` was written for
            // this and its doc says "called after a command"; it had no
            // caller but its own selftest.
            crate::ai::glance::invalidate();
            crate::gfx::desk::refresh_routed();
            crate::gfx::desk::refresh_status();
            crate::gfx::desk::redraw_over_terminal();
            continue;
        }

        let raw = if let Some(k) = kbd::pop_any() {
            k
        } else {
            // Nothing queued: give the network a slice, then idle until the
            // next interrupt rather than spinning. The timer alone wakes us
            // 100 times a second, so this is also the stack's clock -- an
            // open connection only advances between keystrokes.
            crate::net::tcp::service();
            // Beside TCP because it is the same bargain: no receive
            // interrupts, so a state machine advances when the shell is idle.
            crate::net::wifi_service();
            // A miner image has no compositor, so the pointer is read here --
            // the Wi-Fi panel is the one thing on that screen to click.
            crate::mine::wifiui::pointer_poll();
            // USB is polled and not interrupt-driven in this kernel, so a
            // keyboard on it is only heard from when somebody asks. The
            // compositor asks now, whatever the shell is doing -- a USB mouse
            // polled only from here froze for the length of every command,
            // exactly as the pointer did before it moved. This is the fallback
            // for an image with no compositor, which is the miner.
            if !crate::gfx::render::enabled() {
                crate::dev::usbhid::poll();
            }
            // The pointer is **not** read here any more. It was, and that is
            // precisely why it froze: a click is only noticed while the shell
            // is idle, so any command that took a second took the pointer with
            // it. The compositor owns it now and runs whatever the shell is
            // doing. What stays true is the original reason it is not done in
            // the interrupt -- a click raises a window and repaints, and doing
            // that from an ISR would redraw the screen underneath whatever was
            // drawing when the mouse moved.
            unsafe { core::arch::asm!("hlt", options(nomem, nostack)) };
            continue;
        };

        // The desktop gets first refusal. It takes Alt-Tab always, and every
        // key when a window other than the terminal has focus -- which is what
        // makes the terminal a window on the desktop rather than the desktop a
        // thing the terminal occasionally draws.
        // The desktop gets first refusal only for keys a person actually
        // pressed. A byte off the serial line is by definition addressed to
        // the shell, and letting the desktop swallow it means a driven session
        // that ends up in a menu can never leave one: the bytes that would
        // dismiss it are eaten by it. `win keys` remains the way to drive the
        // desktop headlessly, and it comes through here as a command.
        // And a key the compositor already offered the desktop (`kbd::route`)
        // is the shell's by that desktop's own answer; offering it again
        // would ask the question twice against a focus that may have moved.
        let key = if crate::dev::kbd::last_was_serial() || crate::dev::kbd::last_was_routed() {
            raw
        } else {
            match crate::gfx::desk::key(raw) {
                crate::gfx::desk::Route::Handled => continue,
                crate::gfx::desk::Route::Shell(k) => k,
            }
        };

        match key {
            b'\n' => {
                // A Wi-Fi passphrase typed into the miner's panel is not a
                // command: taken here, before the serial log and the history
                // below -- the two places every other line is kept -- and
                // never echoed. See `mine::wifiui`.
                if crate::mine::wifiui::wants_passphrase() {
                    let pass = core::mem::take(&mut line);
                    cursor = 0;
                    crate::mine::wifiui::take_passphrase(pass);
                    serial_println!("{}(a Wi-Fi passphrase, not logged)", PROMPT);
                    prompt();
                    continue;
                }
                console::with(|c| {
                    let avail = c.cols().saturating_sub(PROMPT_LEN + 1);
                    c.set_col(PROMPT_LEN + line.len().min(avail));
                });
                kprintln!();
                // The one place the typed line reaches the serial log.
                serial_println!("{}{}", PROMPT, line);

                let trimmed = line.trim();
                if !trimmed.is_empty() && history.last().map(|h| h.as_str()) != Some(trimmed) {
                    history.push(String::from(trimmed));
                    if history.len() > HISTORY_MAX {
                        history.remove(0);
                    }
                }
                // Re-arm pacing per command, so a skip requested during one
                // command's output does not silently disable it forever.
                console::resume_pacing();
                // A pipeline runs `execute` itself, with the console captured.
                if !run_pipeline(trimmed, boot, acpi, &mut interp) {
                    execute(trimmed, boot, acpi, &mut interp);
                }
                // Between commands is the only place the namespace is
                // guaranteed to be whole, so this is where an automatic
                // snapshot is allowed to run.
                crate::sysbox::autosnap_poll();
                // Anything needing the model will have quietly done nothing if
                // the mind had it; say so once, here, rather than at each of a
                // dozen call sites that would drift out of step.
                note_if_mind_busy();

                line.clear();
                cursor = 0;
                hist = history.len();
                stash.clear();
                prompt();
                // A command is the only thing that changes what a routed
                // window would show, so this is where they are rebuilt. Both
                // paths need it: the typed one and the one a panel's own
                // button takes.
                crate::gfx::desk::refresh_routed();
                crate::gfx::desk::refresh_status();
                // *After* the prompt, not before. Everything the console prints
                // -- including the prompt itself -- lands in the terminal's
                // rectangle without regard for what is drawn on top of it, so
                // the repair has to be the last thing that touches the screen.
                crate::gfx::desk::redraw_over_terminal();
            }

            8 => {
                if cursor > 0 {
                    cursor -= 1;
                    line.remove(cursor);
                    redraw(&line, cursor);
                }
            }
            kbd::KEY_DELETE => {
                if cursor < line.len() {
                    line.remove(cursor);
                    redraw(&line, cursor);
                }
            }

            kbd::KEY_LEFT => {
                if cursor > 0 {
                    cursor -= 1;
                    console::set_col(PROMPT_LEN + cursor);
                }
            }
            kbd::KEY_RIGHT => {
                if cursor < line.len() {
                    cursor += 1;
                    console::set_col(PROMPT_LEN + cursor);
                }
            }
            // Ctrl-A / Ctrl-E, for the same reason every other shell has them.
            kbd::KEY_HOME | 0x01 => {
                cursor = 0;
                console::set_col(PROMPT_LEN);
            }
            kbd::KEY_END | 0x05 => {
                cursor = line.len();
                console::set_col(PROMPT_LEN + cursor);
            }
            // Ctrl-U: scrap the line.
            0x15 => {
                line.clear();
                cursor = 0;
                redraw(&line, cursor);
            }

            kbd::KEY_UP => {
                if hist > 0 {
                    if hist == history.len() {
                        stash = line.clone();
                    }
                    hist -= 1;
                    line = history[hist].clone();
                    cursor = line.len();
                    redraw(&line, cursor);
                }
            }
            kbd::KEY_DOWN => {
                if hist < history.len() {
                    hist += 1;
                    line = if hist == history.len() {
                        stash.clone()
                    } else {
                        history[hist].clone()
                    };
                    cursor = line.len();
                    redraw(&line, cursor);
                }
            }

            ch if (0x20..0x7F).contains(&ch) => {
                line.insert(cursor, ch as char);
                cursor += 1;
                redraw(&line, cursor);
            }
            _ => {}
        }
    }
}

/// The in-OS updater's operator surface.
///
/// Several verbs rather than one `update now`. Claiming a write range on the
/// boot partition is the most dangerous thing this system does, and `fat
/// unlock` is already a separate deliberate act for exactly that reason.
/// Checking, downloading and staging are three different decisions, and an
/// operator gets to make them one at a time -- with the last one naming what
/// it is about to overwrite and waiting to be told the digest back.
/// What this machine has decided about itself, and the operator's undo.
///
/// A machine that quietly accumulates repairs is a machine whose boot log
/// nobody reads any more, which is the failure this project's own notes about
/// selftest output warn about. So the repairs are a surface: what is applied,
/// what is written down, and two ways to take one back.
fn repair_cmd(rest: &str) {
    use crate::update::repairs;

    let (verb, arg) = match rest.trim().split_once(' ') {
        Some((v, a)) => (v, a.trim()),
        None => (rest.trim(), ""),
    };

    match verb {
        "" | "status" => {
            console::set_color(YELLOW);
            kprintln!("repairs");
            console::set_color(WHITE);

            let mut any = false;
            for (sub, act) in crate::repair::in_force() {
                any = true;
                kprintln!("  applied   {:<14} {}", sub, act);
            }
            if !any {
                kprintln!("  nothing is applied");
            }

            // Read back through our own FAT reader rather than remembered,
            // because what the next boot does is decided by the file and not
            // by anything this process is holding.
            match repairs::stored() {
                Ok(list) if list.is_empty() => {
                    kprintln!("  the boot volume records none, so the next boot starts clean")
                }
                Ok(list) => {
                    kprintln!("  on the boot volume, applied from the next boot:");
                    for (i, e) in list.iter().enumerate() {
                        kprintln!("    {}  {:<14} {}", i, e.subsystem, e.action);
                    }
                }
                Err(e) => kprintln!("  the boot volume cannot be read: {}", e),
            }

            console::set_color(LTGRAY);
            kprintln!(
                "  chooser: {}",
                if crate::repair::model_in_use() {
                    "the model picks which to try; the re-run decides whether it worked"
                } else {
                    "the fault's own signature decides the order (no model asked)"
                }
            );
            kprintln!("  offered actions:");
            for a in crate::repair::ACTIONS {
                let who = if a.offered_for.is_empty() {
                    alloc::string::String::from("any subsystem")
                } else {
                    a.offered_for.join(", ")
                };
                kprintln!("    {:<12} {}  [{}]", a.name, a.about, who);
            }
            console::set_color(WHITE);
        }

        "record" => {
            let Some((sub, act)) = arg.split_once(' ') else {
                kprintln!("  repair record <subsystem> <action>");
                return;
            };
            match repairs::record(sub.trim(), act.trim()) {
                Ok(line) => kprintln!("  {}", line),
                Err(e) => kprintln!("  {}", e),
            }
        }

        "clear" => {
            let which = if arg.is_empty() { None } else { arg.parse::<usize>().ok() };
            if !arg.is_empty() && which.is_none() {
                kprintln!("  repair clear [n], where n is a number from `repair`");
                return;
            }
            match repairs::clear(which) {
                Ok(line) => kprintln!("  {}", line),
                Err(e) => kprintln!("  {}", e),
            }
        }

        // Reverting rather than merely refusing to record more: a repair
        // already applied is holding a subsystem down, and an operator turning
        // this off almost always means "give me the machine without it".
        "off" => {
            let n = crate::repair::revert_all();
            kprintln!("  {} repair(s) reverted; nothing further is recorded this boot", n);
            kprintln!("  the boot volume is untouched -- `repair clear` is what forgets them");
        }

        // What was tried and what happened, which is the half of a repair an
        // operator cannot reconstruct from what is applied. A repair that
        // worked and one that worked on the third attempt look identical from
        // `repair` alone, and only one of them says the table is ordered
        // wrongly.
        "log" => match crate::sysbox::read_blob("/ai/repair/log")
            .and_then(|b| alloc::string::String::from_utf8(b).ok())
        {
            Some(text) if !text.trim().is_empty() => {
                console::set_color(YELLOW);
                kprintln!("repair attempts");
                console::set_color(WHITE);
                kprintln!(
                    "  {:<12} {:<18} {:<12} {:<10} {}",
                    "subsystem",
                    "fault",
                    "action",
                    "chosen by",
                    "outcome"
                );
                for line in text.lines() {
                    let mut it = line.split('\t');
                    let (Some(sub), Some(why), Some(site), Some(act), Some(by), Some(out)) =
                        (it.next(), it.next(), it.next(), it.next(), it.next(), it.next())
                    else {
                        continue;
                    };
                    kprintln!("  {:<12} {:<18} {:<12} {:<10} {}", sub, why, act, by, out);
                    if site != "-" {
                        console::set_color(LTGRAY);
                        kprintln!("               {}", site);
                        console::set_color(WHITE);
                    }
                }
            }
            _ => kprintln!("  nothing has been attempted on this machine"),
        },

        // On and off rather than a temperature, because the only question an
        // operator has here is whether a decode happens at boot at all.
        "model" => match arg {
            "on" => {
                crate::repair::use_model(true);
                kprintln!("  the model will be asked which repair to try first");
            }
            "off" => {
                crate::repair::use_model(false);
                kprintln!("  repairs will be tried in table order");
            }
            _ => kprintln!("  repair model on|off"),
        },

        other => kprintln!(
            "  no such verb '{}'; try status, log, record, clear, off, model",
            other
        ),
    }
}

/// `update system`: whole system images, into the slot this boot is not
/// running. The image is never held in memory -- a guest copies it to
/// `/dev/glados/slot`, which hashes, writes, reads back and names it.
fn update_system(rest: &str, manifest_now: fn() -> Option<crate::update::manifest::Manifest>) {
    use crate::install::{feed, slot};
    let mut w = rest.split_whitespace();
    let verb = w.next().unwrap_or("");
    let unhex = |s: &str| -> Option<[u8; 32]> {
        if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let mut o = [0u8; 32];
        for i in 0..32 {
            o[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
        }
        Some(o)
    };
    match verb {
        "" | "status" => {
            console::set_color(YELLOW);
            kprintln!("[update system]");
            console::set_color(LTGRAY);
            match (slot::chosen(), slot::current()) {
                (None, _) => kprintln!("  running from install or live media -- system updates need an installed disk"),
                (Some(c), None) => kprintln!("  slot {} running, no slot record yet", feed::slot_name(c)),
                (Some(c), Some(r)) => {
                    kprintln!("  slot {} running{}", feed::slot_name(c), if r.trial.is_some() && r.active == c { " on trial" } else { "" });
                    kprintln!(
                        "  record    seq {}, slot {} is {} -- system {}{}",
                        r.seq,
                        feed::slot_name(r.active),
                        if r.trial.is_some() { "on trial" } else { "kept" },
                        r.version(),
                        if r.snapshot().is_empty() { alloc::string::String::new() } else { alloc::format!(", packages from {}", r.snapshot()) }
                    );
                }
            }
            if let Some(s) = feed::status() {
                kprintln!("  {}", s);
            }
            kprintln!("  check | fetch | arm <bytes> <sha256> [version] [snapshot] | cancel");
        }
        "check" | "fetch" => {
            let Some(m) = manifest_now() else { return };
            let Some(s) = m.system.clone() else {
                kprintln!("  {} {} names no system image -- a kernel-only release", m.channel, m.version);
                return;
            };
            kprintln!("  system {} ({} MiB, packages from {})", s.version, s.size >> 20, if s.snapshot.is_empty() { "?" } else { &s.snapshot });
            if slot::current().is_some_and(|r| r.digest == s.sha256) {
                kprintln!("  that is the system already running -- nothing to fetch");
                return;
            }
            if let Some(k) = &m.min_kernel {
                if crate::version_newer(k, crate::VERSION) {
                    console::set_color(LTRED);
                    kprintln!("  it needs kernel {} and this is {} -- 'update fetch' and 'update stage' first", k, crate::VERSION);
                    console::set_color(LTGRAY);
                    return;
                }
            }
            if m.store_format.is_some_and(|f| f > slot::STORE_FORMAT) {
                console::set_color(LTRED);
                kprintln!("  it writes store format {}, newer than this kernel reads ({})", m.store_format.unwrap_or(0), slot::STORE_FORMAT);
                console::set_color(LTGRAY);
                return;
            }
            if verb == "check" {
                kprintln!("  'update system fetch' writes it into the spare slot");
                return;
            }
            // A download that died half way leaves the feed armed; a fetch
            // starts it over rather than refusing until somebody cancels.
            feed::cancel();
            match feed::arm(s.size, s.sha256, &s.version, &s.snapshot, false) {
                Ok(line) => kprintln!("  {}", line),
                Err(e) => {
                    console::set_color(LTRED);
                    kprintln!("  {}", e);
                    console::set_color(LTGRAY);
                    return;
                }
            }
            let u = alloc::format!("https://{}{}", s.url.host, s.url.path);
            match crate::linux::start_job("/usr/bin/curl", &["curl", "-fsSL", "-o", "/dev/glados/slot", &u]) {
                Ok(j) => kprintln!("  downloading in job {} -- 'update system' shows how far it is", j),
                Err(e) => {
                    feed::cancel();
                    kprintln!("  could not start the download: {}", e);
                }
            }
        }
        "arm" => {
            let (Some(n), Some(d)) = (w.next().and_then(|s| s.parse::<u64>().ok()), w.next().and_then(unhex)) else {
                kprintln!("  update system arm <bytes> <sha256> [version] [snapshot]");
                return;
            };
            let v = w.next().unwrap_or("local");
            let snap = w.next().unwrap_or("");
            match feed::arm(n, d, v, snap, false) {
                Ok(line) => kprintln!("  {}", line),
                Err(e) => kprintln!("  {}", e),
            }
        }
        "cancel" => {
            kprintln!("  {}", if feed::cancel() { "called off; the slot record is unchanged" } else { "nothing was armed" });
        }
        _ => kprintln!("  update system [status|check|fetch|arm|cancel]"),
    }
}

fn update_cmd(rest: &str) {
    use crate::store::sha256;
    use crate::update::{channel, fetch, stage};

    let (verb, arg) = match rest.trim().split_once(' ') {
        Some((v, a)) => (v, a.trim()),
        None => (rest.trim(), ""),
    };

    // Eight hex characters of a digest: enough that typing it back is an act
    // rather than a reflex, and short enough that somebody will.
    fn digest8(data: &[u8]) -> alloc::string::String {
        let h = sha256::short_hex(&sha256::hash(data));
        let s = core::str::from_utf8(&h).unwrap_or("????????");
        alloc::string::String::from(&s[..8])
    }

    /// Fetch and verify the manifest for the channel in force.
    fn manifest_now() -> Option<crate::update::manifest::Manifest> {
        if let Err(e) = fetch::online() {
            kprintln!("  {}", e);
            return None;
        }
        let url = match channel::endpoint() {
            Ok(u) => u,
            Err(e) => {
                kprintln!("  {}", e);
                return None;
            }
        };
        kprintln!("  asking {}{}", url.host, url.path);
        let code = channel::code();
        match fetch::manifest_at(&url, code.as_deref()) {
            Ok(m) => Some(m),
            Err(e) => {
                console::set_color(LTRED);
                kprintln!("  {}", e);
                console::set_color(LTGRAY);
                None
            }
        }
    }

    match verb {
        "system" => {
            update_system(arg, manifest_now);
            return;
        }
        "" | "status" => {
            console::set_color(YELLOW);
            kprintln!("[update]");
            console::set_color(LTGRAY);
            kprintln!("  running   {}", crate::VERSION);
            kprintln!("  channel   {}", channel::channel());
            match channel::source() {
                Some(s) => kprintln!("  source    {}", s),
                None => kprintln!("  source    none -- 'update source <url>' to set one"),
            }
            kprintln!(
                "  linked    {}",
                if channel::code().is_some() { "yes" } else { "no" }
            );
            if let Some(s) = channel::seen() {
                kprintln!("  last seen {}", s);
            }
            if let Some(img) = crate::sysbox::read_blob(channel::IMAGE) {
                kprintln!(
                    "  fetched   {} B waiting -- 'update stage {}'",
                    img.len(),
                    digest8(&img)
                );
            }
            match stage::find_esp() {
                Ok(e) => kprintln!("  boot vol  partition {}, lba {}", e.index, e.start_lba),
                Err(e) => kprintln!("  boot vol  {}", e),
            }
            if !crate::update::have_key() {
                console::set_color(LTRED);
                kprintln!("  no update key is compiled in, so every image would be refused");
                console::set_color(LTGRAY);
            }
            kprintln!("  check | fetch | stage | unstage | source | channel | link | verify");
        }

        "check" => {
            let Some(m) = manifest_now() else { return };
            channel::remember(&m.version, &m.notes);
            kprintln!("  {} offers {}", m.channel, m.version);
            if !m.notes.is_empty() {
                kprintln!("  {}", m.notes);
            }
            let h = sha256::short_hex(&m.sha256);
            kprintln!(
                "  {} B, sha256 {}..",
                m.size,
                core::str::from_utf8(&h).unwrap_or("?")
            );
            if m.is_upgrade() {
                console::set_color(LTGREEN);
                kprintln!("  newer than {} -- 'update fetch' to download it", crate::VERSION);
            } else {
                kprintln!("  not newer than {}, so there is nothing to do", crate::VERSION);
            }
            console::set_color(LTGRAY);
        }

        "fetch" => {
            let Some(m) = manifest_now() else { return };
            channel::remember(&m.version, &m.notes);
            // An older image is signed just as well as a newer one and always
            // will be, so this is the only place a rollback gets refused.
            if !m.is_upgrade() && arg != "--force" {
                kprintln!(
                    "  {} is not newer than {} -- 'update fetch --force' to take it anyway",
                    m.version,
                    crate::VERSION
                );
                return;
            }
            kprintln!("  downloading {} B, which is slow through a 32 KB window", m.size);
            match fetch::image_for(&m) {
                Err(e) => {
                    console::set_color(LTRED);
                    kprintln!("  {}", e);
                    console::set_color(LTGRAY);
                }
                Ok((image, sig)) => {
                    let confirm = digest8(&image);
                    let n = image.len();
                    if !crate::sysbox::write_blob(channel::IMAGE, image)
                        || !crate::sysbox::write_blob(channel::SIGNATURE, sig)
                    {
                        kprintln!("  could not hold the image in the namespace");
                        return;
                    }
                    console::set_color(LTGREEN);
                    kprintln!("  {} B verified against the manifest and the update key", n);
                    console::set_color(LTGRAY);
                    kprintln!("  'update stage {}' to arm the next boot", confirm);
                }
            }
        }

        "stage" => {
            let (Some(image), Some(sig)) = (
                crate::sysbox::read_blob(channel::IMAGE),
                crate::sysbox::read_blob(channel::SIGNATURE),
            ) else {
                kprintln!("  nothing has been fetched -- 'update fetch' first");
                return;
            };

            // Checked again here rather than trusted from `fetch`. These blobs
            // live in a writable namespace between the two commands, and the
            // whole point of the key is that it is asked every time.
            let v = crate::update::verify(&image, &sig);
            if !v.ok() {
                console::set_color(LTRED);
                kprintln!("  {}", v.why());
                console::set_color(LTGRAY);
                return;
            }

            // **Anti-rollback, on the path the machine itself takes.**
            //
            // `fetch` refuses an image that is not newer and `--force` is the
            // operator's override, and for a long time that was the only check
            // anywhere: `stage` took whatever was held, so `fetch --force`
            // followed by `stage` installed an older signed image with nothing
            // asking a second time. An old image is signed exactly as well as
            // a new one and always will be, which is the whole reason this is
            // a separate question from the signature.
            //
            // The version comes from what the channel last saw, because the
            // manifest is not carried between the two commands. Absent means
            // the blob arrived some way other than `fetch`, and that is
            // refused rather than waved through -- an unknown provenance is
            // the case this exists for.
            //
            // **Not in `update::decide`, and that is a judgement rather than
            // an omission.** `decide` runs against files on the ESP, and
            // anything that can write `STAGED.EFI` can write `BOOTX64.EFI`
            // directly, where no signature is checked at all. A version test
            // there would guard a door beside an open one. What it can guard
            // is the path this machine walks by itself, which is this one.
            // `--force` is a word of its own, not the whole argument. It
            // overrides the *version* and never the digest: typing eight hex
            // characters back is the `app trust` idiom and the one thing here
            // that cannot be a reflex, so a forced stage still has to be
            // confirmed as `update stage <hex> --force`.
            let forced = arg.split_whitespace().any(|w| w == "--force");
            let typed = arg.split_whitespace().find(|w| !w.starts_with("--")).unwrap_or("");

            let older = match channel::seen() {
                None => Some(String::from("nothing was fetched through this machine")),
                Some(seen) => {
                    let v = seen.split_whitespace().next().unwrap_or("");
                    if crate::version_newer(v, crate::VERSION) {
                        None
                    } else {
                        Some(alloc::format!("{} is not newer than {}", v, crate::VERSION))
                    }
                }
            };
            if let Some(why) = older {
                if !forced {
                    console::set_color(LTRED);
                    kprintln!("  {}", why);
                    console::set_color(LTGRAY);
                    kprintln!("  'update stage <hex> --force' to take it anyway");
                    return;
                }
                kprintln!("  forced: {}", why);
            }

            let confirm = digest8(&image);
            if typed != confirm {
                console::set_color(WHITE);
                kprintln!("  about to stage {} B, sha256 {}..", image.len(), confirm);
                console::set_color(LTGRAY);
                kprintln!("  this replaces the boot image at the next boot, keeping the");
                kprintln!("  current one as BOOTX64.OLD to fall back to.");
                kprintln!(
                    "  'update stage {}{}' to confirm",
                    confirm,
                    if forced { " --force" } else { "" }
                );
                return;
            }

            match stage::stage(&image, &sig) {
                Err(e) => {
                    console::set_color(LTRED);
                    kprintln!("  {}", e);
                    console::set_color(LTGRAY);
                }
                Ok(msg) => {
                    console::set_color(LTGREEN);
                    kprintln!("  {}", msg);
                    console::set_color(LTGRAY);
                    // The held copy is a few megabytes and autosnap would park
                    // it in an append-only store on the next tick.
                    crate::sysbox::detach(channel::IMAGE);
                    crate::sysbox::detach(channel::SIGNATURE);
                    kprintln!("  'reboot' when ready; 'update unstage' to call it off");
                }
            }
        }

        "unstage" => match stage::unstage() {
            Ok(msg) => kprintln!("  {}", msg),
            Err(e) => kprintln!("  {}", e),
        },

        "source" => {
            if arg.is_empty() {
                match channel::source() {
                    Some(s) => kprintln!("  {}", s),
                    None => kprintln!("  none -- 'update source <url>' to set one"),
                }
                kprintln!("  the manifest is signed, so this is where to ask, not who to trust");
                return;
            }
            match channel::set_source(arg) {
                Ok(()) => kprintln!("  source is {}", arg),
                Err(e) => kprintln!("  {}", e),
            }
        }

        "channel" => {
            if arg.is_empty() {
                kprintln!("  {}", channel::channel());
                kprintln!("  stable is free; experimental needs a linked device code");
                return;
            }
            match channel::set_channel(arg) {
                Ok(()) => kprintln!("  channel is {}", arg),
                Err(e) => kprintln!("  {}", e),
            }
        }

        "link" => {
            if arg.is_empty() {
                kprintln!("  usage: update link <code>");
                kprintln!("  get one at aperture.institute; it gates the experimental channel");
                return;
            }
            if channel::set_code(arg) {
                kprintln!("  linked; 'update channel experimental' to use it");
            } else {
                kprintln!("  could not store the code");
            }
        }

        "unlink" => {
            if channel::unlink() {
                kprintln!("  unlinked");
            } else {
                kprintln!("  nothing was linked");
            }
        }

        // The offline path, and the only one that worked before there was a
        // server: verify a pair somebody brought in by hand with `fat get`.
        "verify" => {
            let mut w = Words::new(arg);
            let img = match w.next() {
                Some(a) if !a.is_empty() => alloc::string::String::from(a),
                _ => alloc::string::String::from(channel::IMAGE),
            };
            let sig = match w.next() {
                Some(a) if !a.is_empty() => alloc::string::String::from(a),
                _ => alloc::format!("{}.sig", img),
            };
            let (Some(image), Some(signature)) =
                (crate::sysbox::read_blob(&img), crate::sysbox::read_blob(&sig))
            else {
                kprintln!("  usage: update verify <image> [signature]");
                kprintln!("  reads both from the namespace ('fat get' brings them in)");
                kprintln!("  looked for {} and {}", img, sig);
                return;
            };
            let v = crate::update::verify(&image, &signature);
            console::set_color(if v.ok() { LTGREEN } else { LTRED });
            kprintln!("  {}", v.why());
            console::set_color(LTGRAY);
            kprintln!("  {} B image, {} B signature", image.len(), signature.len());
            if v.ok() {
                kprintln!("  'update stage {}' to arm the next boot", digest8(&image));
            }
        }

        _ => {
            kprintln!("  no 'update {}'", verb);
            kprintln!("  update              what is running and what was last seen");
            kprintln!("  update check        ask the channel what it offers");
            kprintln!("  update fetch        download it, verify it, hold it");
            kprintln!("  update stage <hex>  write it to the boot volume");
            kprintln!("  update unstage      call off a staged update");
            kprintln!("  update source <url> | channel <name> | link <code> | unlink");
            kprintln!("  update verify <image> [sig]   check a pair brought in by hand");
        }
    }
}

/// The workflow graph: what runs exist, and what one of them did.
///
/// Read-only. Nothing here starts a run, because there is nothing to start
/// yet: this is the graph half, built and tested before any worker exists.
fn work_cmd(rest: &str) {
    use crate::ai::work::{self, Status};

    let rest = rest.trim();
    if rest.is_empty() {
        let runs = work::runs();
        if runs.is_empty() {
            kprintln!("  no runs");
            kprintln!("  a run is a plan, its steps, and what it built, under /ai/work");
            return;
        }
        console::set_color(YELLOW);
        kprintln!("[work] {} run(s)", runs.len());
        console::set_color(WHITE);
        for r in runs {
            let n = work::steps(&r).len();
            // The address, because it is the whole point: two runs that did
            // the same thing show the same eight characters here.
            let root = work::root(&r)
                .map(|h| alloc::string::String::from(&crate::ai::voter::hex(&h)[..16]))
                .unwrap_or_else(|| String::from("--------"));
            let goal = work::plan(&r).map(|p| p.goal).unwrap_or_default();
            kprintln!("  {:20} {:>3} step(s)  {}  {}", r, n, root, goal);
        }
        return;
    }

    // `work new <run> <goal>` -- a run with one step, which is what there is
    // to make until a manager exists to decompose anything.
    if let Some(arg) = rest.strip_prefix("new ") {
        let (name, goal) = match arg.trim().split_once(' ') {
            Some((n, g)) => (n.trim(), g.trim()),
            None => {
                kprintln!("  usage: work new <run> <goal>");
                return;
            }
        };
        let plan = work::Plan {
            goal: alloc::string::String::from(goal),
            // Attended. Autonomy is declared afterwards, deliberately, so
            // that granting it is a second decision about a plan somebody has
            // read rather than a flag on the command that created it.
            autonomy: work::Autonomy::Attended,
            steps: alloc::vec![work::PlanStep {
                id: 1,
                parent: None,
                status: work::Status::Todo,
                role: alloc::string::String::from("worker"),
                // No pre-decided action: `work new` makes a step the worker
                // decides, which is the Stage 1 shape. `work plan` is the
                // manager, and fills this in.
                action: alloc::string::String::new(),
                goal: alloc::string::String::from(goal),
            }],
        };
        if work::set_plan(name, &plan) {
            kprintln!("  {}  one step, todo", name);
        } else {
            kprintln!("  could not write the plan");
        }
        return;
    }

    // `work plan <run> <goal>` -- the manager. One prefill, N decodes, and
    // every action written down so the workers that follow need no model.
    if let Some(arg) = rest.strip_prefix("plan ") {
        let Some((name, goal)) = arg.trim().split_once(' ') else {
            kprintln!("  usage: work plan <run> <goal>");
            return;
        };
        let (name, goal) = (name.trim(), goal.trim());
        if crate::ai::mind_busy() {
            kprintln!("  the mind is busy -- wait for it to finish first");
            return;
        }
        let trust = crate::ai::harness::Trust::ReadOnly;
        console::set_color(YELLOW);
        kprintln!("[work plan] {}  trust read-only", name);
        console::set_color(WHITE);
        match work::decompose(name, goal, trust, 4) {
            None => {
                console::set_color(LTRED);
                kprintln!("  the manager decided nothing");
                console::set_color(WHITE);
            }
            Some((n, calls)) => {
                kprintln!("  {} step(s) planned, {} decode call(s)", n, calls);
                kprintln!("  the workers that run them cost no model calls at all");
            }
        }
        return;
    }

    // `work autonomy <run> attended|unattended` -- the declaration half.
    if let Some(arg) = rest.strip_prefix("autonomy ") {
        let Some((name, word)) = arg.trim().split_once(' ') else {
            kprintln!("  usage: work autonomy <run> attended|unattended");
            return;
        };
        let (name, word) = (name.trim(), word.trim());
        let want = match word {
            "unattended" => work::Autonomy::Unattended,
            "attended" => work::Autonomy::Attended,
            _ => {
                kprintln!("  usage: work autonomy <run> attended|unattended");
                return;
            }
        };
        let Some(mut p) = work::plan(name) else {
            console::set_color(LTRED);
            kprintln!("  no such run: {}", name);
            console::set_color(WHITE);
            return;
        };
        p.autonomy = want;
        if !work::set_plan(name, &p) {
            kprintln!("  could not write the plan");
            return;
        }
        kprintln!("  {} is now {}", name, word);
        // Declaring is half of it, and the half a plan can do to itself. Say
        // the other half out loud rather than leaving an operator to find out
        // that nothing happened overnight.
        if want == work::Autonomy::Unattended {
            match work::intent_hash(name) {
                Some(h) => kprintln!(
                    "  it advances unattended once granted: work trust {} {}",
                    name,
                    &crate::ai::voter::hex(&h)[..8]
                ),
                None => kprintln!("  it advances unattended once granted"),
            }
        }
        return;
    }

    // `work check <run>` -- what a grant would be approving.
    if let Some(arg) = rest.strip_prefix("check ") {
        let name = arg.trim();
        let Some(f) = work::check(name) else {
            console::set_color(LTRED);
            kprintln!("  no such run: {}", name);
            console::set_color(WHITE);
            return;
        };
        console::set_color(YELLOW);
        kprintln!("[work check] {}", name);
        console::set_color(WHITE);
        let mark = |b: bool| if b { "pass" } else { "FAIL" };
        kprintln!("  declared    {}  (the plan says so)", mark(f.declared));
        match &f.refused {
            None => kprintln!("  admissible  pass  (every action a read-only worker can reach)"),
            Some(a) => kprintln!("  admissible  FAIL  ({})", a),
        }
        kprintln!("  acyclic     {}  (ids unique, every parent present)", mark(f.acyclic));
        kprintln!("  bounded     {}  ({} step(s), one per quiet tick)", mark(f.bounded), f.steps);
        if let Some(h) = work::intent_hash(name) {
            // The address a grant names, which is the plan without its
            // statuses. Printed so what was approved can be checked later.
            kprintln!("  intent      {}", crate::ai::voter::hex(&h));
        }
        if f.fit {
            console::set_color(LTGREEN);
            kprintln!("  fit to advance unattended");
        } else {
            console::set_color(LTRED);
            kprintln!("  not fit; a grant would be refused");
        }
        console::set_color(WHITE);
        return;
    }

    // `work trust <run> <hex8>` -- the operator's half.
    //
    // Eight characters of the intent typed back, the `update stage` idiom.
    // Shell-only and never an applet: `work` is absent from `sysbox::APPLETS`,
    // so no grammar can spell it and the model cannot reach this at all.
    if let Some(arg) = rest.strip_prefix("trust ") {
        let Some((name, typed)) = arg.trim().split_once(' ') else {
            kprintln!("  usage: work trust <run> <first 8 of the intent>");
            kprintln!("  `work check <run>` prints it");
            return;
        };
        let (name, typed) = (name.trim(), typed.trim());
        let Some(f) = work::check(name) else {
            console::set_color(LTRED);
            kprintln!("  no such run: {}", name);
            console::set_color(WHITE);
            return;
        };
        if !f.fit {
            console::set_color(LTRED);
            kprintln!("  refused: this plan is not fit to advance unattended");
            console::set_color(WHITE);
            kprintln!("  `work check {}` says which check failed", name);
            return;
        }
        let Some(h) = work::intent_hash(name) else {
            kprintln!("  the plan has no address");
            return;
        };
        let hex = crate::ai::voter::hex(&h);
        if typed.len() < 8 || !hex.starts_with(typed) {
            console::set_color(LTRED);
            kprintln!("  that is not this plan's intent");
            console::set_color(WHITE);
            kprintln!("  wanted the first 8 of {}", hex);
            return;
        }
        if work::grant(&h) {
            console::set_color(LTGREEN);
            kprintln!("  granted {}", hex);
            console::set_color(WHITE);
            // The property that makes the grant worth anything, said where
            // somebody will read it.
            kprintln!("  editing the plan revokes this, because the grant names its contents");
        } else {
            kprintln!("  could not write the grant");
        }
        return;
    }

    if let Some(arg) = rest.strip_prefix("untrust ") {
        let want = arg.trim();
        let all = work::grants();
        let hits: Vec<&String> = all.iter().filter(|g| g.starts_with(want)).collect();
        // Refused rather than resolved to the first match, the rule
        // `skill untrust` already follows.
        if hits.len() != 1 {
            console::set_color(LTRED);
            kprintln!("  {}", if hits.is_empty() { "no grant matches" } else { "ambiguous" });
            console::set_color(WHITE);
            return;
        }
        let mut h = [0u8; 32];
        let bytes = hits[0].as_bytes();
        for (i, b) in h.iter_mut().enumerate() {
            let hi = (bytes[i * 2] as char).to_digit(16).unwrap_or(0) as u8;
            let lo = (bytes[i * 2 + 1] as char).to_digit(16).unwrap_or(0) as u8;
            *b = (hi << 4) | lo;
        }
        if work::revoke(&h) {
            kprintln!("  revoked {}", hits[0]);
        } else {
            kprintln!("  could not write the grants");
        }
        return;
    }

    if rest == "trusted" {
        let all = work::grants();
        if all.is_empty() {
            kprintln!("  nothing is granted; no workflow advances unattended");
            return;
        }
        console::set_color(YELLOW);
        kprintln!("[work trusted] {}", all.len());
        console::set_color(WHITE);
        for g in all {
            // Which run still hashes to it, if any. A grant outliving its plan
            // is the ordinary case after an edit and is worth seeing.
            let owner = work::runs()
                .into_iter()
                .find(|r| work::intent_hash(r).map(|h| crate::ai::voter::hex(&h)) == Some(g.clone()));
            match owner {
                Some(r) => kprintln!("  {}  {}", &g[..16], r),
                None => kprintln!("  {}  (no run has this intent any more)", &g[..16]),
            }
        }
        return;
    }

    // `work night` -- take the step the quiet tick would take, now.
    //
    // The same call `initiative`'s sleep branch makes, so what an operator
    // sees here is what the night does. `godel next` exists for the same
    // reason and has to decline to act, because finding out would cost the
    // night; here a granted step is a dispatch and costs nothing, so this one
    // takes it.
    if rest == "night" {
        if crate::ai::mind_busy() {
            kprintln!("  the mind is busy -- wait for it to finish first");
            return;
        }
        console::set_color(YELLOW);
        kprintln!("[work night]");
        console::set_color(WHITE);
        match work::tick_unattended(true) {
            None => {
                kprintln!("  nothing advanced");
                kprintln!("  a run needs `work autonomy <run> unattended` and then `work trust`");
            }
            Some((name, decoded)) => {
                console::set_color(LTGREEN);
                kprintln!("  {} advanced one step, {}", name,
                          if decoded { "a decode" } else { "no model call" });
                console::set_color(WHITE);
            }
        }
        return;
    }

    // `work harvest` -- transcripts into role example sets.
    if rest == "harvest" {
        let runs = work::runs().len();
        let h = work::harvest();
        console::set_color(YELLOW);
        kprintln!("[work harvest] {} step(s) across {} run(s)", h.seen, runs);
        console::set_color(WHITE);
        // Every count, including what was thrown away. A harvest printing only
        // what it kept reads the same whether it found a rich set or dropped
        // four fifths of one.
        kprintln!("  {:>4} dropped, the manager decided it and not a worker", h.dispatched);
        kprintln!("  {:>4} dropped, the step failed", h.failed);
        kprintln!("  {:>4} dropped, a duplicate of one already kept", h.duplicate);
        if h.roles.is_empty() {
            console::set_color(LTRED);
            kprintln!("  nothing to train on");
            console::set_color(WHITE);
            kprintln!("  worker-decided steps come from `work new`; `work plan` pre-decides them");
            return;
        }
        for (name, n) in &h.roles {
            kprintln!("  {:16} {:>4} example(s)", name, n);
        }
        return;
    }

    // `work roles` -- what has been harvested, and what has been trained.
    if rest == "roles" {
        let names = work::role_names();
        if names.is_empty() {
            kprintln!("  no roles harvested; run `work harvest`");
            return;
        }
        console::set_color(YELLOW);
        kprintln!("[work roles] {}", names.len());
        console::set_color(WHITE);
        for name in names {
            let ex = work::role_examples(&name);
            let cut = work::role_split(&ex);
            let held = ex.len().saturating_sub(cut);
            let adapter = match work::role_adapter(&name) {
                Some(b) => alloc::format!("{} B", b.len()),
                None => String::from("none"),
            };
            kprintln!(
                "  {:16} {:>4} example(s)  {} run(s)  {} held  adapter {}",
                name, ex.len(), work::role_runs(&ex), held, adapter
            );
        }
        return;
    }

    // `work train <role>` -- the Stage 3 measurement, and the only one that
    // decides whether a role is a specialist or a word in a plan file.
    if let Some(arg) = rest.strip_prefix("train ") {
        let mut words = arg.split_whitespace();
        let Some(role) = words.next() else {
            kprintln!("  usage: work train <role> [-e epochs] [-r rank] [-lr rate]");
            return;
        };
        let mut b = crate::ai::train::Budget::default();
        let mut bad: Option<&str> = None;
        while let Some(flag) = words.next() {
            let value = words.next().unwrap_or("");
            match (flag, value.parse::<u64>()) {
                ("-e", Ok(v)) => b.epochs = v as usize,
                ("-ms", Ok(v)) => b.millis = v,
                ("-r", Ok(v)) => b.rank = v as usize,
                ("-lr", _) => match value.parse::<f32>() {
                    Ok(v) => b.lr = v,
                    Err(_) => bad = Some(value),
                },
                _ => bad = Some(flag),
            }
        }
        // No `-n`. It subsamples the corpus, and a role set is already the
        // small thing -- striding through forty examples to save time would
        // trade away the only evidence there is.
        if let Some(w) = bad {
            kprintln!("  unrecognised: {}", w);
            kprintln!("  usage: work train <role> [-e epochs] [-ms budget] [-r rank] [-lr rate]");
            return;
        }
        if crate::ai::mind_busy() {
            kprintln!("  the mind is busy -- wait for it to finish first");
            return;
        }
        console::set_color(YELLOW);
        kprintln!("[work train] {}", role);
        console::set_color(WHITE);
        match work::train_role(role, &b) {
            Err(work::RoleError::Unknown) => {
                console::set_color(LTRED);
                kprintln!("  no such role, or its set is empty");
                console::set_color(WHITE);
            }
            Err(work::RoleError::TooFew(n)) => {
                console::set_color(LTRED);
                kprintln!("  {} example(s): too few for a judge to work with", n);
                console::set_color(WHITE);
                // The arithmetic, said out loud, because the alternative is
                // printing a figure over a slice too small to carry one.
                kprintln!("  J1 wants a net repair of 4 on a quarter held out, so 16 is the floor");
            }
            Err(work::RoleError::OneRun) => {
                console::set_color(LTRED);
                kprintln!("  every example came from one run, so nothing can be held out");
                console::set_color(WHITE);
                kprintln!("  steps inside a run share a goal; splitting them measures memorisation");
            }
            Err(work::RoleError::OneClass) => {
                console::set_color(LTRED);
                kprintln!("  every example carries the same label");
                console::set_color(WHITE);
                kprintln!("  an adapter over one class learns a prior and scores 100% doing it");
            }
            Err(work::RoleError::NoEngine) => kprintln!("  {}", crate::ai::engine_refusal()),
            Err(work::RoleError::Train(e)) => {
                use crate::ai::train::RunError;
                console::set_color(LTRED);
                // Worded for a role set rather than for the corpus. "there is
                // no corpus" would be a true sentence about the wrong object.
                kprintln!("  {}", match e {
                    RunError::Hardware => "no AVX2/FMA, so this would measure the emulator",
                    RunError::Hybrid => "adapters are refused on a hybrid checkpoint",
                    RunError::NoCorpus => "the role set is empty",
                    RunError::NoDecisions => "the grammar cannot spell any applet in this set",
                });
                console::set_color(WHITE);
            }
            Ok(f) => {
                kprintln!(
                    "  {} example(s) from {} run(s), {} trained and {} held",
                    f.examples, f.runs, f.train_end, f.examples - f.train_end
                );
                kprintln!("  {} decision(s), {} of them held out, over {} applet(s)",
                          f.decisions, f.validation, f.classes);
                // Against what would otherwise run, not against a bare model.
                kprintln!("  trained    base {:.1}%", f.base_train * 100.0);
                kprintln!("  held-out   base {:.1}%  role {:.1}%", f.base * 100.0, f.adapted * 100.0);
                kprintln!("  paired     fixed {}  broke {}  chi {:.2}", f.fixed, f.broke, f.mcnemar);
                // The line that says whether the experiment was possible at
                // all. A harvested label is what the base already answered,
                // so a paired test with nothing in either cell is not a small
                // sample: there was no disagreement to find, and more
                // transcripts produce more examples the base already answers.
                if f.fixed == 0 && f.broke == 0 {
                    kprintln!("  the two agreed on every held-out decision, which is what a");
                    kprintln!("  harvested label is: the base's own argmax. More runs add more.");
                }
                let mark = |b: bool| if b { "pass" } else { "FAIL" };
                kprintln!("  J1 better  {}  ({})", mark(f.j1), f.j1_why);
                kprintln!("  J2 unasked {}  ({} of {} goals hold)", mark(f.j2), f.goals_held, f.goals_total);
                kprintln!("  J3 sane    {}  ({})", mark(f.j3), f.j3_why);
                kprintln!("  J4 cost    {}  ({} KiB resident)", mark(f.j4), f.resident_kib);
                if f.kept {
                    console::set_color(LTGREEN);
                    kprintln!("  kept -- workers of this role decode wearing it");
                } else {
                    console::set_color(LTRED);
                    kprintln!("  not kept -- on this evidence the role is a naming convention");
                }
                console::set_color(WHITE);
            }
        }
        return;
    }

    // `work cmp <a> <b>` -- the Stage 1 check, and it reports two answers
    // because they mean different things.
    if let Some(arg) = rest.strip_prefix("cmp ") {
        let Some((a, b)) = arg.trim().split_once(' ') else {
            kprintln!("  usage: work cmp <a> <b>");
            return;
        };
        let (a, b) = (a.trim(), b.trim());
        let c = work::compare(a, b);
        console::set_color(YELLOW);
        kprintln!("[work cmp] {} against {}", a, b);
        console::set_color(WHITE);
        kprintln!("  steps        {} and {}", c.steps_a, c.steps_b);
        if c.decisions_agree {
            console::set_color(LTGREEN);
            kprintln!("  decisions    agree -- the workflow is re-derivable over these inputs");
        } else {
            console::set_color(LTRED);
            match c.first_difference {
                Some(i) => kprintln!("  decisions    DIFFER, first at step {}", i),
                None => kprintln!("  decisions    DIFFER in count"),
            }
        }
        console::set_color(WHITE);
        if c.observations_agree {
            kprintln!("  observations agree");
        } else {
            // Not a failure. A run writes its own steps under /ai/work, which
            // is inside the /ai a worker lists, so the second run sees a
            // directory hash the first one changed.
            kprintln!("  observations differ, which is the world moving between runs");
        }
        return;
    }

    // `work run <run> [budget]`
    if let Some(arg) = rest.strip_prefix("run ") {
        let mut it = arg.split_whitespace();
        let Some(name) = it.next() else {
            kprintln!("  usage: work run <run> [budget]");
            return;
        };
        let budget = it.next().and_then(|w| w.parse::<usize>().ok()).unwrap_or(4);
        if work::plan(name).is_none() {
            console::set_color(LTRED);
            kprintln!("  no such run: {}", name);
            console::set_color(WHITE);
            return;
        }
        if crate::ai::mind_busy() {
            kprintln!("  the mind is busy -- wait for it to finish first");
            return;
        }
        // Read-only, and the operator types the word to widen it. Same shape
        // as `act` and for the same reason: the grammar is what enforces it,
        // so a worker at this level has no token sequence for a mutating
        // applet rather than being refused after choosing one.
        let trust = crate::ai::harness::Trust::ReadOnly;
        console::set_color(YELLOW);
        kprintln!("[work run] {}  budget {}  trust read-only", name, budget);
        console::set_color(WHITE);
        let (n, calls) = work::run(name, trust, budget);
        // The number Stage 2 is judged on. A manager that leaves nothing
        // decided costs one call per step and has bought structure only.
        kprintln!("  {} step(s) ran, {} model call(s)", n, calls);
        if let Some(h) = work::root(name) {
            // The number the whole design turns on. Two runs of one plan that
            // did the same thing print the same line here.
            kprintln!("  root {}", crate::ai::voter::hex(&h));
        }
        return;
    }

    let Some(plan) = work::plan(rest) else {
        console::set_color(LTRED);
        kprintln!("  no such run: {}", rest);
        console::set_color(WHITE);
        return;
    };

    console::set_color(YELLOW);
    kprintln!("[work] {}", rest);
    console::set_color(WHITE);
    kprintln!("  goal  {}", plan.goal);
    if let Some(h) = work::root(rest) {
        kprintln!("  root  {}", crate::ai::voter::hex(&h));
    }

    console::set_color(LTGRAY);
    kprintln!("  plan");
    console::set_color(WHITE);
    for st in &plan.steps {
        let mark = match st.status {
            Status::Done => "x",
            Status::Failed => "!",
            Status::Todo => " ",
        };
        // Indented by whether it has a parent. One level, because the render
        // is for reading and a deep tree printed as deep text is worse than a
        // flat list with parents named.
        let lead = if st.parent.is_some() { "    " } else { "  " };
        kprintln!("  [{}]{}{} {} {}", mark, lead, st.id,
                  if st.role.is_empty() { "-" } else { &st.role }, st.goal);
    }
    match plan.next() {
        Some(n) => kprintln!("  next  step {} ({})", n.id,
                             if n.role.is_empty() { "unassigned" } else { &n.role }),
        None if plan.done() => kprintln!("  next  nothing; every step is settled"),
        None => kprintln!("  next  nothing ready; every remaining step waits on a parent"),
    }

    let steps = work::steps(rest);
    if !steps.is_empty() {
        console::set_color(LTGRAY);
        kprintln!("  what happened");
        console::set_color(WHITE);
        for (i, st) in steps.iter().enumerate() {
            // The decision on its own line, because it is the half two runs
            // must agree on and the half a reader is checking.
            kprintln!("  {:>4} {} {} -- {}", i,
                      if st.ok { "ok  " } else { "FAIL" },
                      if st.role.is_empty() { "-" } else { &st.role },
                      st.goal);
            kprintln!("       > {}", st.action);
            for line in st.observation.lines().take(3) {
                kprintln!("       | {}", line);
            }
        }
    }
}

/// Learn one field, then another, and print what the second cost the first.
///
/// `study [stride]`. The stride subsamples the corpus, because the expensive
/// part is one forward pass per example and a full run is minutes; every stage
/// after that is a ridge fit over cached features and is nearly free.
fn study_cmd(rest: &str) {
    use crate::ai::study::{self, DOMAINS};

    let rest = rest.trim();
    if let Some(arg) = rest.strip_prefix("seq") {
        study_seq_cmd(arg.trim());
        return;
    }
    if let Some(arg) = rest.strip_prefix("check") {
        let n = arg.trim().parse::<usize>().unwrap_or(40).max(8);
        let b = crate::ai::train::Budget {
            epochs: 12, millis: 90_000, examples: n, lr: 0.02, rank: 8, alpha: 16.0, mix: 0.0,
        };
        if !crate::ai::train::hardware_ok() {
            console::set_color(LTRED);
            kprintln!("  the trainer needs AVX2 and FMA; add -cpu max under QEMU");
            console::set_color(WHITE);
            return;
        }
        match crate::ai::study::control(&b) {
            None => kprintln!("  could not prepare a trial"),
            Some((before, after, l0, l1, held)) => {
                kprintln!("[study check] train_masked with nothing masked, no adapter carried in");
                kprintln!("  loss      {} -> {}", l0 as i32, l1 as i32);
                kprintln!("  held out  {}% -> {}%  over {} decisions",
                          (before * 100.0) as i32, (after * 100.0) as i32, held);
                kprintln!("  compare against 'train adapter -n {} -e 12': they should agree", n);
            }
        }
        return;
    }

    let stride = rest.parse::<usize>().unwrap_or(1).max(1);
    let held = study::held_out_counts();

    console::set_color(YELLOW);
    kprintln!("[study] {} domains, stride {}", DOMAINS.len(), stride);
    console::set_color(WHITE);

    let Some(rows) = study::curriculum(1.0, stride) else {
        console::set_color(LTRED);
        kprintln!("  no corpus, or no model loaded");
        console::set_color(WHITE);
        return;
    };

    console::set_color(LTGRAY);
    let mut hdr = String::from("  trained on          fit ");
    for d in DOMAINS {
        hdr.push_str(&alloc::format!("{:>10}", d.name));
    }
    kprintln!("{}", hdr);
    console::set_color(WHITE);

    for r in &rows {
        let mut line = alloc::format!("  {:<18} {:>4} ", DOMAINS[r.trained - 1].name, r.fitted_on);
        for (i, (right, total)) in r.scores.iter().enumerate() {
            if i >= r.trained {
                // Not a zero, and printing one would be a lie worth catching.
                // The fit is given every applet as a class but only this
                // stage's labels, so a class with no positive example can
                // never be predicted -- the cell is zero by construction and
                // says nothing about transfer. Measuring zero-shot routing
                // needs the description-derived row that `zero_shot_rank`
                // builds, which is a different experiment.
                line.push_str("       n/a");
            } else if *total == 0 {
                line.push_str("         -");
            } else {
                // Marked when the slice is too small to mean anything. A
                // percentage over three examples is a number, not a
                // measurement, and it should not read like one.
                let pct = right * 100 / total;
                let thin = if *total < 8 { "?" } else { " " };
                line.push_str(&alloc::format!("{:>8}%{}", pct, thin));
            }
        }
        kprintln!("{}", line);
    }

    console::set_color(LTGRAY);
    let mut counts = String::from("  held out per domain:");
    for (i, n) in held.iter().enumerate() {
        counts.push_str(&alloc::format!(" {}={}", DOMAINS[i].name, n));
    }
    kprintln!("{}", counts);
    kprintln!("  ? marks a slice under 8 examples -- a number, not a measurement");
    kprintln!("  n/a is a field this stage never trained on: the label is not a class it");
    kprintln!("  can predict, so the cell would read 0% by construction and mean nothing");
    console::set_color(WHITE);

    // The reading, stated rather than left to the eye, because the interesting
    // cell is the one that went down and nobody looks for it.
    if rows.len() >= 2 {
        let first = &rows[0];
        let last = &rows[rows.len() - 1];
        let (a0, t0) = first.scores[0];
        let (a1, t1) = last.scores[0];
        if t0 > 0 && t1 > 0 {
            let before = a0 * 100 / t0;
            let after = a1 * 100 / t1;
            if after + 2 < before {
                console::set_color(LTRED);
                kprintln!(
                    "  {} fell {}% -> {}% as later fields were added: interference",
                    DOMAINS[0].name, before, after
                );
            } else {
                console::set_color(LTGREEN);
                kprintln!(
                    "  {} held at {}% -> {}% across every later field",
                    DOMAINS[0].name, before, after
                );
            }
            console::set_color(WHITE);
        }
    }
    kprintln!("  the probe is refit, not updated, so this is interference and not forgetting");
}

/// The adapter version: one adapter carried through every field in turn, so a
/// falling column is forgetting rather than interference.
///
/// `study seq [examples]`. Expensive -- the preparation is a forward pass per
/// example and every stage after it is a full training run, so the default
/// subsample is small and the wall-clock ceiling is real.
fn study_seq_cmd(arg: &str) {
    use crate::ai::study::{self, DOMAINS};
    use crate::ai::train::Budget;

    if !crate::ai::train::hardware_ok() {
        console::set_color(LTRED);
        kprintln!("  the trainer needs AVX2 and FMA, and this CPU reports neither");
        kprintln!("  under QEMU that is the default cpu model; add -cpu max");
        console::set_color(WHITE);
        return;
    }

    let examples = arg.parse::<usize>().unwrap_or(48).max(8);
    let b = Budget { epochs: 12, millis: 90_000, examples, lr: 0.02, rank: 8, alpha: 16.0, mix: 0.0 };

    console::set_color(YELLOW);
    kprintln!("[study seq] {} domains, ~{} examples, {} epochs a stage",
              DOMAINS.len(), examples, b.epochs);
    console::set_color(LTGRAY);
    kprintln!("  preparing: one forward pass per example, then {} training runs", DOMAINS.len());
    console::set_color(WHITE);

    let Some(rows) = study::sequential(&b) else {
        console::set_color(LTRED);
        kprintln!("  could not prepare a trial -- no corpus, no model, or nothing spellable");
        console::set_color(WHITE);
        return;
    };

    console::set_color(LTGRAY);
    let mut hdr = String::from("  after studying     loss       ");
    for d in DOMAINS {
        hdr.push_str(&alloc::format!("{:>10}", d.name));
    }
    kprintln!("{}", hdr);
    console::set_color(WHITE);

    let mut first: Vec<Option<usize>> = alloc::vec![None; DOMAINS.len()];
    for r in &rows {
        let label = match r.studied {
            None => "(frozen base)",
            Some(i) => DOMAINS[i].name,
        };
        // First and last, not just last. A single number cannot say whether
        // the run moved anything, and "the adapter changed nothing" is the
        // one outcome this table has to be able to show.
        let loss = if r.studied.is_none() {
            String::from("      -   ")
        } else {
            alloc::format!("{:>4}->{:<4}", r.first_loss as i32, r.last_loss as i32)
        };
        let mut line = alloc::format!("  {:<18} {} ", label, loss);
        for (i, (right, total)) in r.scores.iter().enumerate() {
            if *total == 0 {
                line.push_str("         -");
                continue;
            }
            let pct = right * 100 / total;
            // Mark the drop from this field's own best, which is the number
            // forgetting actually shows up in.
            if let Some(i2) = r.studied {
                if i2 == i && first[i].is_none() {
                    first[i] = Some(pct);
                }
            }
            let fell = match first[i] {
                Some(best) if pct + 5 < best => "v",
                _ => " ",
            };
            let thin = if *total < 8 { "?" } else { fell };
            line.push_str(&alloc::format!("{:>8}%{}", pct, thin));
        }
        kprintln!("{}", line);
    }

    console::set_color(LTGRAY);
    kprintln!("  v marks a field at least 5 points below its own best, after later study");
    kprintln!("  ? marks a slice under 8 held-out decisions");
    console::set_color(WHITE);

    // The reading. One adapter carried through, so this is the real thing.
    let mut forgot = String::new();
    if let Some(last) = rows.last() {
        for (i, (right, total)) in last.scores.iter().enumerate() {
            if *total < 8 {
                continue;
            }
            let pct = right * 100 / total;
            if let Some(best) = first[i] {
                if pct + 5 < best {
                    forgot.push_str(&alloc::format!(" {} {}%->{}%", DOMAINS[i].name, best, pct));
                }
            }
        }
    }
    if forgot.is_empty() {
        console::set_color(LTGREEN);
        kprintln!("  no field ended more than 5 points below its own best: no forgetting here");
    } else {
        console::set_color(LTRED);
        kprintln!("  forgotten by the end:{}", forgot);
    }
    console::set_color(WHITE);
    kprintln!("  one adapter carried through every stage, so this is forgetting and not interference");
}

/// What repeats across the skills this machine has written.
///
/// Reports and changes nothing. Rewriting a stored program would change its
/// content hash, which revokes the operator's trust in it -- correct
/// behaviour, and a thing that needs deciding before it happens rather than
/// discovered afterwards by a skill that stopped running.
fn abstract_cmd(rest: &str) {
    let progs = crate::ai::abstraction::stored();
    if progs.is_empty() {
        kprintln!("  no stored programs under /ai/tools");
        return;
    }

    console::set_color(YELLOW);
    kprintln!("[abstract] {} program(s)", progs.len());
    console::set_color(WHITE);

    let found = crate::ai::abstraction::analyse(&progs);
    if found.is_empty() {
        kprintln!("  nothing repeats that would pay to name");
        kprintln!("  (the objective refuses anything whose call is as big as its body)");
        return;
    }

    let show = if rest.trim() == "all" { found.len() } else { found.len().min(5) };
    console::set_color(LTGRAY);
    kprintln!("  saved  seen  in  arity  structure");
    console::set_color(WHITE);
    for c in found.iter().take(show) {
        kprintln!(
            "  {:>5}  {:>4}  {:>2}  {:>5}  {}",
            c.saved,
            c.count,
            c.programs.len(),
            c.arity,
            c.skeleton
        );
    }
    if show < found.len() {
        kprintln!("  ... {} more; 'abstract all' for every one", found.len() - show);
    }

    // The best candidate as something that could actually be written to /lib.
    if let Some(top) = found.first() {
        kprintln!("");
        console::set_color(LTGREEN);
        kprintln!("  {}", top.proposal(0));
        console::set_color(WHITE);
        kprintln!("  would save {} nodes across {} occurrence(s) in:", top.saved, top.count);
        for p in &top.programs {
            kprintln!("    {}", p);
        }
    }
}

/// What graphics hardware this machine has, and whether it will answer.
///
/// Read-only apart from setting the memory-space enable bit, which the
/// register read needs and which firmware has normally set already. Nothing
/// here powers a device on, resets one, or grants it DMA. Those are all
/// separate acts and they should stay separate ones.
/// Wake the discrete GPU, or say what waking it would involve.
///
/// **Two verbs, because one of them runs the vendor's code with writes on.**
/// `gpu wake` reads `_PR0` and lists what it would call; `gpu wake now` calls
/// it. The split is the `update stage` idiom: the dangerous form is a separate
/// thing to type, and the safe one shows exactly what the dangerous one will
/// do rather than describing it.
/// `00:01.0`, the way everybody writes a PCI address.
fn parse_bdf(t: &str) -> Option<(u8, u8, u8)> {
    let (bus, rest) = t.split_once(':')?;
    let (dev, func) = rest.split_once('.')?;
    Some((
        u8::from_str_radix(bus.trim(), 16).ok()?,
        u8::from_str_radix(dev.trim(), 16).ok()?,
        u8::from_str_radix(func.trim(), 16).ok()?,
    ))
}

fn gpu_wake(acpi: &Option<Acpi>, act: bool, named: Option<(u8, u8, u8)>) {
    let Some(a) = acpi else {
        console::set_color(LTRED);
        kprintln!("  ACPI was not parsed, so there is no namespace to ask");
        console::set_color(WHITE);
        return;
    };
    let Some(ecam) = a.mcfg else {
        console::set_color(LTRED);
        kprintln!("  no MCFG table, so no ECAM and no PCI addresses to match against");
        console::set_color(WHITE);
        return;
    };

    console::set_color(YELLOW);
    kprintln!("[gpu wake]");
    console::set_color(WHITE);

    // Named beats found. A machine with two discrete parts has two answers
    // and only the operator knows which one is meant -- and naming one is
    // also how this gets exercised on a machine whose own bus has neither.
    let at = match named.or_else(|| crate::gpu::target(ecam)) {
        Some(v) => v,
        None => {
            kprintln!("  no discrete GPU on the bus, and no bridge forwarding an empty one");
            kprintln!("  -- so there is nothing here that is merely asleep");
            kprintln!("  'gpu wake <bus>:<dev>.<func>' names one anyway");
            return;
        }
    };
    kprintln!("  looking at {:02x}:{:02x}.{}", at.0, at.1, at.2);

    let Some(plan) = crate::gpu::plan(a, at) else {
        console::set_color(YELLOW);
        kprintln!("  no ACPI device describes that address");
        console::set_color(LTGRAY);
        kprintln!("  the firmware's own tables are where the power control is, and on");
        kprintln!("  this laptop most of them are SSDTs -- 'acpi load <t> +' stacks one");
        kprintln!("  onto the namespace, and tools/acpidump.ps1 dumps the set.");
        console::set_color(WHITE);
        return;
    };

    kprintln!("  device     {}", plan.device);
    if plan.resources.is_empty() {
        console::set_color(YELLOW);
        kprintln!("  no _PR0, so this device declares no power resources");
        console::set_color(LTGRAY);
        kprintln!("  that is a fact about the tables loaded, not about the machine:");
        kprintln!("  a table that is not in the namespace cannot contribute one.");
        console::set_color(WHITE);
        return;
    }
    kprintln!(
        "  _PR0       {} resource(s), {} with an _ON",
        plan.resources.len(),
        plan.with_on
    );
    for r in plan.resources.iter() {
        kprintln!("             {}", r);
    }
    if plan.has_ps0 {
        kprintln!("  and then   {}._PS0", plan.device);
    }

    if !act {
        console::set_color(LTGRAY);
        kprintln!("  nothing was called. 'gpu wake now' runs it.");
        console::set_color(WHITE);
        return;
    }

    // A dumped table computes addresses for the machine it came from. Under
    // QEMU this laptop's `PEG1.PXCS` resolves to physical 0x8000, which here
    // is the SMP trampoline -- so executing its `_ON` would write over the
    // code that starts the other cores. Reading a foreign table is the point
    // of `acpi load`; acting on one is never.
    if crate::acpi::namespace_is_foreign() {
        console::set_color(LTRED);
        kprintln!("  this namespace is a dump, so nothing ran");
        console::set_color(LTGRAY);
        kprintln!("  its addresses belong to the machine the tables came from. Reboot");
        kprintln!("  to get this machine's own tables back, then ask again.");
        console::set_color(WHITE);
        return;
    }

    // The gate that already exists, and this is exactly what it is for: `_ON`
    // writes to operation regions, and on this machine those reach the
    // embedded controller as well as the PCI fabric.
    if !crate::acpi::eval::writes_allowed() {
        console::set_color(LTRED);
        kprintln!("  region writes are locked, so nothing ran");
        console::set_color(LTGRAY);
        kprintln!("  'acpi unlock' first. _ON is the firmware's own code and it writes");
        kprintln!("  hardware; the lock is there so that is a decision and not a side");
        kprintln!("  effect of asking a question.");
        console::set_color(WHITE);
        return;
    }

    kprintln!("  running:");
    let steps = crate::gpu::wake(a, at);
    for st in steps.iter() {
        console::set_color(if st.ok { LTGREEN } else { LTRED });
        kprintln!("    {}  {:<34} {}", if st.ok { "ok  " } else { "FAIL" }, st.what, st.why);
        console::set_color(WHITE);
    }
    if steps.is_empty() {
        kprintln!("    nothing to call");
        return;
    }

    // The only answer that settles it. Everything above can succeed and the
    // device still not be there.
    match crate::gpu::answers(ecam, at) {
        Some(v) => {
            console::set_color(LTGREEN);
            kprintln!(
                "  {:02x}:{:02x}.{} answers {:04x}:{:04x}",
                at.0, at.1, at.2, v & 0xffff, v >> 16
            );
            console::set_color(LTGRAY);
            kprintln!("  'gpu' now reads its registers; 'pci' lists it.");
            console::set_color(WHITE);
        }
        None => {
            console::set_color(YELLOW);
            kprintln!("  {:02x}:{:02x}.{} still does not answer config space", at.0, at.1, at.2);
            console::set_color(LTGRAY);
            kprintln!("  the methods ran; the device did not come back. A link that has");
            kprintln!("  to be retrained is the next thing to look at -- PEG1 carries");
            kprintln!("  L23E and L23R for exactly that.");
            console::set_color(WHITE);
        }
    }
}

/// Every background job, whichever runtime it belongs to.
fn jobs_cmd() {
    let rows = crate::job::list();
    if rows.is_empty() {
        kprintln!("  no jobs -- 'linux bg <path> [args]' starts one beside the shell");
        return;
    }
    for r in rows {
        let task = r.task.map(|t| alloc::format!("task {}", t)).unwrap_or_default();
        kprintln!(
            "  [{}] {:<8} {:<6} {:>5}s  {:<8} {}",
            r.id, r.state, r.runtime, r.seconds, task, r.title
        );
        if !r.summary.is_empty() {
            kprintln!("        {}", r.summary);
        }
    }
}

fn gpu_cmd(acpi: &Option<Acpi>, rest: &str) {
    match rest {
        "wake" => return gpu_wake(acpi, false, None),
        "wake now" => return gpu_wake(acpi, true, None),
        "drm" => return crate::gpu::virtgpu::report(),
        // Read host-visible GPU memory from the kernel: `gpu drm peek <phys> [words]`.
        // For looking at a Venus ring's head, tail and status words when a
        // guest and the host disagree about whose turn it is.
        t if t.starts_with("drm peek ") => {
            let mut w = t[9..].split_whitespace();
            let at = w.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
            let n = w.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(16).min(256);
            let Some(at) = at else { return kprintln!("  usage: gpu drm peek <hex phys> [words]") };
            let page = at & !0xfff;
            if !crate::mem::paging::map_range(page, (at + n * 4 + 0xfff - page) & !0xfff, true) {
                return kprintln!("  cannot map {:#x}", at);
            }
            for i in 0..n {
                let v = unsafe { core::ptr::read_volatile((at + i * 4) as *const u32) };
                kprintln!("  {:#x}: {:#010x} ({})", at + i * 4, v, v);
            }
            return;
        }
        t if t.starts_with("drm idle ") => {
            let us = t[9..].trim().parse::<u64>().unwrap_or(0);
            crate::linux::drm::RING_IDLE_US.store(us, core::sync::atomic::Ordering::Relaxed);
            return kprintln!("  Venus ring idle timeout {}", if us == 0 { alloc::string::String::from("as the guest asks") } else { alloc::format!("rewritten to {} us", us) });
        }
        "drm trace on" | "drm trace off" => {
            crate::linux::drm::TRACE.store(rest.ends_with("on"), core::sync::atomic::Ordering::Relaxed);
            return;
        }
        "virtio" => {
            if crate::gpu::virtgpu::held() {
                // The probe resets the device, which would pull the queue and
                // every context out from under the guests using it.
                return kprintln!("  virtio-gpu is held for /dev/dri -- 'gpu drm' reports on it");
            }
            return match acpi.as_ref().and_then(|a| a.mcfg) {
                Some(ecam) => crate::gpu::virtio::probe(ecam),
                None => kprintln!("  no MCFG table, so no ECAM base and no PCIe enumeration at all"),
            }
        }
        t if t.starts_with("wake now ") => {
            return match parse_bdf(t[9..].trim()) {
                Some(at) => gpu_wake(acpi, true, Some(at)),
                None => kprintln!("  not a PCI address: {}", t[9..].trim()),
            }
        }
        t if t.starts_with("wake ") => {
            return match parse_bdf(t[5..].trim()) {
                Some(at) => gpu_wake(acpi, false, Some(at)),
                None => kprintln!("  not a PCI address: {}", t[5..].trim()),
            }
        }
        "" => {}
        other => {
            kprintln!("  usage: gpu | gpu wake | gpu wake now | gpu virtio   (got '{}')", other);
            return;
        }
    }
    let Some(ecam) = acpi.as_ref().and_then(|a| a.mcfg) else {
        console::set_color(LTRED);
        kprintln!("  no MCFG table, so no ECAM base and no PCIe enumeration at all");
        console::set_color(WHITE);
        return;
    };

    console::set_color(YELLOW);
    kprintln!("[gpu]");
    console::set_color(WHITE);

    let displays = crate::gpu::all(ecam);
    if displays.is_empty() {
        kprintln!("  no display controller answers on this bus");
    }
    for d in &displays {
        kprintln!(
            "  {:02x}:{:02x}.{}  {:04x}:{:04x}  {} {}",
            d.bus,
            d.dev,
            d.func,
            d.vendor,
            d.device,
            crate::dev::pci::class_name(d.class, d.subclass),
            crate::dev::pci::vendor_name(d.vendor)
        );
    }

    let Some(gpu) = crate::gpu::find(ecam) else {
        crate::gpu::record(None, None);
        report_absent(ecam);
        return;
    };

    kprintln!("  revision  {:#04x}", gpu.revision);
    kprintln!(
        "  subsys    {:04x}:{:04x}",
        gpu.subsystem & 0xffff,
        gpu.subsystem >> 16
    );
    for (n, bar) in [(0, gpu.bar0), (1, gpu.bar1), (3, gpu.bar3)] {
        match bar {
            Some(a) if a != 0 => kprintln!("  bar{}      {:#x}", n, a),
            Some(_) => kprintln!("  bar{}      unassigned", n),
            None => kprintln!("  bar{}      none", n),
        }
    }

    // NV_PMC_BOOT_0 is NVIDIA's register, and offset 0 of BAR0 on anyone
    // else's device is whatever they put there. Under QEMU it is the VGA
    // framebuffer, which reads back as 0x001c222c and is harmless; on a
    // device with a read-sensitive register at offset 0 it would not be.
    // Reading a vendor's register on another vendor's part is not a probe,
    // it is a poke.
    if !gpu.is_nvidia() {
        kprintln!("  boot0     not read: that register belongs to NVIDIA, and this part does not");
        report_absent(ecam);
        crate::gpu::record(Some(&gpu), None);
        return;
    }

    match gpu.boot0(ecam) {
        None => {
            console::set_color(LTRED);
            kprintln!("  boot0     not read: no usable BAR0, or the mapping failed");
            console::set_color(WHITE);
            crate::gpu::record(Some(&gpu), None);
        }
        Some(raw) => match crate::gpu::decode_boot0(raw) {
            Some((chipset, rev)) => {
                let name = crate::gpu::chip_name(chipset);
                let fam = crate::gpu::family(chipset);
                console::set_color(LTGREEN);
                if name.is_empty() {
                    kprintln!(
                        "  boot0     {:#010x}  chipset {:#05x} rev {:#04x}, {} family",
                        raw,
                        chipset,
                        rev,
                        if fam.is_empty() { "an unrecognised" } else { fam }
                    );
                } else {
                    kprintln!(
                        "  boot0     {:#010x}  {} rev {:#04x} ({})",
                        raw,
                        name,
                        rev,
                        fam
                    );
                }
                kprintln!("  the device is alive and addressable from ring 0");
                console::set_color(WHITE);
                crate::gpu::record(Some(&gpu), Some(if name.is_empty() { fam } else { name }));
            }
            None => {
                console::set_color(LTRED);
                kprintln!("  boot0     {:#010x}  not a chip id", raw);
                console::set_color(WHITE);
                if raw == 0xFFFF_FFFF {
                    kprintln!("  all ones: the aperture decodes, but nothing answers behind it");
                }
                crate::gpu::record(Some(&gpu), None);
            }
        },
    }
}

/// Say whether an absent GPU is missing or merely asleep.
///
/// Worth the extra scan. On a muxless Optimus laptop the discrete part is
/// parked in D3cold, where config space reads back as all ones and the device
/// is indistinguishable from one that was never fitted. Its root port does not
/// disappear, though, so a bridge forwarding a bus that nobody answers on is
/// the tell -- and it is the difference between giving up and reaching for the
/// ACPI interpreter this kernel already has.
fn report_absent(ecam: u64) {
    let empty = crate::gpu::empty_bridges(ecam);
    if empty.is_empty() {
        kprintln!("  every bridge forwards a bus that answers, so nothing is hiding");
        return;
    }
    console::set_color(YELLOW);
    for (b, secondary) in &empty {
        kprintln!(
            "  bridge {:02x}:{:02x}.{} forwards bus {:02x}, and nothing answers there",
            b.bus,
            b.dev,
            b.func,
            secondary
        );
    }
    kprintln!("  that is what a device parked in D3cold looks like");
    console::set_color(WHITE);
}

fn store_cmd(rest: &str) {
    use crate::store::{self, cas, sha256};

    match rest {
        "" | "status" => {
            console::set_color(YELLOW);
            kprintln!("[store]");
            console::set_color(WHITE);
            let sha_ok = sha256::selftest();
            console::set_color(if sha_ok { LTGREEN } else { LTRED });
            kprintln!("  sha-256 vectors: {}", if sha_ok { "pass" } else { "FAIL" });
            console::set_color(WHITE);
            // The round trip writes, so it runs only when the store's window
            // is open; a mounted, locked store is the ordinary state.
            if store::mounted() && crate::dev::nvme::holds(crate::dev::nvme::Holder::Store) {
                let st = store::cas::stream_selftest();
                console::set_color(if st { LTGREEN } else { LTRED });
                kprintln!(
                    "  {}  300 KiB and 4 MiB blobs round-trip, read by range, and leak nothing",
                    if st { "ok " } else { "FAIL" }
                );
                console::set_color(WHITE);
            }
            if !store::mounted() {
                kprintln!("  not mounted. 'store init' to format free space.");
                return;
            }
            store::with(|s| {
                kprintln!(
                    "  region lba {}..{}  seq {}  checkpoints {}",
                    s.sb.region_start,
                    s.sb.region_start + s.sb.region_blocks,
                    s.sb.seq,
                    s.sb.checkpoints
                );
                kprintln!(
                    "  next free lba {}  ({} blocks left)",
                    s.sb.alloc_next,
                    s.free_blocks()
                );
                if s.sb.root.is_none() {
                    kprintln!("  no checkpoints yet");
                } else {
                    let h = sha256::short_hex(&s.sb.root.hash);
                    kprintln!(
                        "  root {}  at lba {} ({} B)",
                        core::str::from_utf8(&h).unwrap_or("?"),
                        s.sb.root.lba,
                        s.sb.root.len
                    );
                }
            });
        }

        "bench" => {
            // Five repeats, best of, for the reason `video bench` and `core
            // bench` both give: a single sample measures whatever else the
            // machine was doing.
            cas::read_bench(5);
        }

        "gc" => match crate::sysbox::gc_now() {
            Ok((freed, kept, free)) => {
                console::set_color(LTGREEN);
                kprintln!("  {} block(s) reclaimed, keeping the last {} snapshot(s)", freed, kept);
                console::set_color(WHITE);
                kprintln!("  {} block(s) free in all", free);
            }
            Err(e) => {
                console::set_color(LTRED);
                match e {
                    crate::store::cas::Error::Disagree => kprintln!(
                        "  collection stopped, nothing freed: its two walks of the store disagree -- a bug, not a bad disk"
                    ),
                    other => kprintln!("  collection stopped, nothing freed: {:?}", other),
                }
                console::set_color(WHITE);
            }
        },

        r if r == "wbench" || r.starts_with("wbench ") => {
            let mib = r[6..].trim().parse::<u64>().unwrap_or(256).clamp(4, 8192);
            cas::write_bench(mib);
        }

        "init" => match store::init() {
            Ok((start, blocks)) => {
                console::set_color(LTGREEN);
                kprintln!("  formatted lba {}..{} ({} blocks)", start, start + blocks, blocks);
                console::set_color(LTRED);
                kprintln!("  NVMe writes are now UNLOCKED for this session");
                console::set_color(WHITE);
            }
            Err(e) => {
                console::set_color(LTRED);
                match e {
                    store::InitError::NoRoom => {
                        kprintln!("  no unclaimed space on this disk -- refusing to write");
                        kprintln!("  (expected on a disk fully allocated to Windows)");
                    }
                    other => kprintln!("  init failed: {:?}", other),
                }
                console::set_color(WHITE);
            }
        },

        "unlock" => match store::unlock() {
            Ok((start, blocks)) => {
                console::set_color(LTRED);
                kprintln!("  writes UNLOCKED for lba {}..{}", start, start + blocks);
                console::set_color(WHITE);
                kprintln!("  region re-checked against the partition table first");
            }
            Err(e) => {
                console::set_color(LTRED);
                match e {
                    cas::Error::Unsafe => kprintln!("  region overlaps a partition that is not ours -- refusing"),
                    cas::Error::NotFormatted => kprintln!("  no store mounted"),
                    other => kprintln!("  {:?}", other),
                }
                console::set_color(WHITE);
            }
        },

        "test" => {
            if !store::mounted() {
                console::set_color(LTRED);
                kprintln!("  not mounted -- run 'store init' first");
                console::set_color(WHITE);
                return;
            }
            if !crate::dev::nvme::holds(crate::dev::nvme::Holder::Store) {
                console::set_color(LTRED);
                kprintln!("  writes are locked -- run 'store unlock' first");
                console::set_color(WHITE);
                return;
            }
            let ok = store::with(|s| {
                let mut entries: alloc::vec::Vec<cas::Entry> = alloc::vec::Vec::new();
                let payloads: [&[u8]; 3] = [
                    b"the first blob",
                    b"a second, longer blob that spans more of a block",
                    b"third",
                ];
                for (i, p) in payloads.iter().enumerate() {
                    match s.put(p) {
                        Ok(c) => {
                            let mut name = [0u8; cas::NAME_LEN];
                            name[0] = b'b';
                            name[1] = b'0' + i as u8;
                            entries.push(cas::Entry { name, chunk: c });
                        }
                        Err(e) => {
                            kprintln!("  put failed: {:?}", e);
                            return false;
                        }
                    }
                }
                // Read back and verify content addressing before committing.
                for (i, e) in entries.iter().enumerate() {
                    match s.get(&e.chunk) {
                        Ok(d) => {
                            if d.as_slice() != payloads[i] {
                                kprintln!("  blob {} round-trip MISMATCH", i);
                                return false;
                            }
                        }
                        Err(err) => {
                            kprintln!("  get failed: {:?}", err);
                            return false;
                        }
                    }
                }
                match s.commit(&entries) {
                    Ok(r) => {
                        let h = sha256::short_hex(&r.hash);
                        kprintln!(
                            "  committed {} entries, root {}",
                            entries.len(),
                            core::str::from_utf8(&h).unwrap_or("?")
                        );
                        true
                    }
                    Err(e) => {
                        kprintln!("  commit failed: {:?}", e);
                        false
                    }
                }
            })
            .unwrap_or(false);

            console::set_color(if ok { LTGREEN } else { LTRED });
            kprintln!("  {}", if ok { "put / get / commit verified" } else { "STORE TEST FAILED" });
            console::set_color(WHITE);
        }

        "log" => {
            if !store::mounted() {
                kprintln!("  not mounted");
                return;
            }
            store::with(|s| {
                let mut r = s.sb.root;
                let mut n = 0;
                console::set_color(YELLOW);
                kprintln!("  seq   root              entries");
                console::set_color(WHITE);
                while !r.is_none() && n < 32 {
                    match s.read_manifest(&r) {
                        Ok(m) => {
                            let h = sha256::short_hex(&r.hash);
                            kprintln!(
                                "  {:<5} {}  {}",
                                m.seq,
                                core::str::from_utf8(&h).unwrap_or("?"),
                                m.entries.len()
                            );
                            r = m.prev;
                        }
                        Err(e) => {
                            console::set_color(LTRED);
                            kprintln!("  chain broken: {:?}", e);
                            console::set_color(WHITE);
                            break;
                        }
                    }
                    n += 1;
                }
                if n == 0 {
                    kprintln!("  (no checkpoints)");
                }
            });
        }

        "rollback" => {
            if !store::mounted() {
                kprintln!("  not mounted");
                return;
            }
            store::with(|s| match s.read_manifest(&s.sb.root) {
                Ok(m) => {
                    if m.prev.is_none() {
                        kprintln!("  already at the first checkpoint");
                        return;
                    }
                    match s.rollback_to(m.prev) {
                        Ok(()) => {
                            console::set_color(LTGREEN);
                            kprintln!("  rolled back to seq {}", s.sb.seq);
                            console::set_color(WHITE);
                            kprintln!("  nothing was erased; roll forward is still possible");
                        }
                        Err(e) => kprintln!("  rollback failed: {:?}", e),
                    }
                }
                Err(e) => kprintln!("  cannot read current manifest: {:?}", e),
            });
        }

        other => {
            console::set_color(LTRED);
            kprintln!("  unknown: store {}", other);
            console::set_color(WHITE);
            kprintln!("  store [status|init|unlock|test|log|rollback]");
        }
    }
}

/// Uptime in seconds when the operator last entered a line, for the mind to
/// tell an operator who is busy from one who has gone quiet.
static LAST_LINE_AT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Seconds since the operator last entered a line at the prompt.
pub fn seconds_since_line() -> u64 {
    let now = lapic::ticks() / crate::TIMER_HZ as u64;
    now.saturating_sub(LAST_LINE_AT.load(core::sync::atomic::Ordering::Relaxed))
}

/// Commands in flight on the shell. A counter because `execute` calls itself.
static IN_COMMAND: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Whether the shell is in the middle of a command -- a chat answer that
/// takes a minute is the operator waiting, not the operator gone quiet.
pub fn in_command() -> bool {
    IN_COMMAND.load(core::sync::atomic::Ordering::Relaxed) > 0
}

struct Running;
impl Drop for Running {
    fn drop(&mut self) {
        IN_COMMAND.fetch_sub(1, core::sync::atomic::Ordering::Relaxed);
        // Quiet is measured from when the answer ended, not from when the
        // question was typed.
        LAST_LINE_AT.store(lapic::ticks() / crate::TIMER_HZ as u64, core::sync::atomic::Ordering::Relaxed);
    }
}

fn start_command(nonempty: bool) -> Running {
    if nonempty {
        LAST_LINE_AT.store(lapic::ticks() / crate::TIMER_HZ as u64, core::sync::atomic::Ordering::Relaxed);
    }
    IN_COMMAND.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    Running
}

fn print_app_call(name: &str, func: &str, arg: &str) {
    match crate::app::call_fn(name, func, arg) {
        Ok(v) if !v.is_empty() => kprintln!("  {}", v),
        Ok(_) => {}
        Err(e) => kprintln!("  app: {}", e),
    }
}

fn execute(line: &str, boot: &BootInfo, acpi: &Option<Acpi>, interp: &mut aiksi::Interp) {
    let _running = start_command(!line.trim().is_empty());
    // A miner image asking for its payout address takes a typed `0x...` line
    // before anything else can. See `mine::boot::answer`.
    if let Some(msg) = crate::mine::boot::answer(line) {
        kprintln!("[miner] {}", msg);
        return;
    }
    let mut parts = line.splitn(2, ' ');
    let cmd = parts.next().unwrap_or("");
    let rest = parts.next().unwrap_or("").trim();

    // **The operator's own hands are the one label the model did not produce.**
    // If they asked for something, watched the agent choose, and are now
    // running a different applet themselves, that disagreement is a routing
    // label -- and the only kind worth having, since a harvested success is the
    // model's own argmax and `work.rs` measured what training on those is
    // worth. `ai::learn::judge` owns every refusal; this is only the place the
    // typing happens.
    //
    // Before the dispatch rather than after, because the verdict is about which
    // verb was typed and not about whether it worked: an operator correcting
    // the machine with a command that then fails has still said which applet
    // they meant.
    // Only what the operator typed. A command the router composed out of a
    // sentence is the machine's own choice wearing a command's shape, and
    // learning from it is learning from the model's argmax -- measured: the
    // line "what files are in /lib", routed to `stat`, was filed as the
    // operator correcting "how much memory is free" with `stat`.
    let typed = !FROM_INTENT.load(core::sync::atomic::Ordering::Relaxed);
    match if typed { crate::ai::learn::operator_ran(cmd) } else { crate::ai::learn::Verdict::NoGoal } {
        crate::ai::learn::Verdict::Learn(applet, task) => {
            // Being corrected stings, a little: a short noxious drive.
            crate::brain::stimulate(crate::brain::Sense::Noxious, 200);
            console::set_color(LTGREEN);
            kprintln!("  [learn] '{}' for: {}", applet, task);
            console::set_color(LTGRAY);
            kprintln!("          routing will be refitted from this. 'learn' to see, 'learn forget' to drop");
        }
        crate::ai::learn::Verdict::Spent => {
            console::set_color(YELLOW);
            kprintln!("  [learn] not recorded: this boot has already learned {} correction(s)",
                crate::ai::learn::PER_BOOT);
            console::set_color(LTGRAY);
        }
        _ => {}
    }

    // One name, two meanings, told apart by shape: `write <path> <text>` is
    // the sysbox applet and has always been; `write [path]` with no text is
    // the editor window, because an editor is what "write" with nothing to
    // write means. Decided here, before sysbox, or the applet's usage error
    // would claim the bare form.
    // "write a haiku about kernels" is a request for a haiku, and was the
    // `write` applet making `/a` with "haiku about kernels" in it. A first
    // argument that is not shaped like a path, followed by prose, is language.
    if typed && cmd == "write" && crate::ai::intent::write_is_prose(rest) {
        run_decision(crate::ai::intent::decide(line), boot, acpi, interp);
        return;
    }
    // "find files that mention godel" searched for that whole phrase and found
    // nothing. The word being looked for is what follows the sentence around it.
    if typed && cmd == "find" {
        if let Some(k) = crate::ai::intent::find_keyword(rest) {
            console::set_color(LTGRAY);
            kprintln!("  (searching for '{}')", k);
            console::set_color(WHITE);
            execute(&alloc::format!("find {}", k), boot, acpi, interp);
            return;
        }
    }
    if cmd == "write" && rest.splitn(2, char::is_whitespace).nth(1).is_none() {
        crate::gfx::desk::open_write(rest);
        return;
    }

    // `linux` is two things told apart by shape, the way `write` is, and the
    // shape is "does the first word name an installed program".
    //
    // The applet and the shell verb share a name, and sysbox is consulted
    // first, so the applet claimed the whole verb the moment it existed --
    // `linux trace` answered "'trace' is not an installed Linux program",
    // taking `run`, `libc`, `env`, `space`, `deadline` and `feed` with it.
    // Every diagnostic this subsystem has, shadowed by its own applet.
    //
    // Decided against `program::path_of` rather than against a list of the
    // verb's subcommands, because that list already exists as the match arms
    // below and a second copy is two things that have to agree: the next
    // subcommand somebody adds would be silently eaten instead. The cost is
    // that `linux <misspelled>` reaches the verb's usage rather than the
    // applet's "not installed", and the usage names both forms, so the
    // operator is not left guessing.
    //
    // The model's route is `sysbox::dispatch` directly and is untouched by any
    // of this.
    let shell_owns = cmd == "linux"
        && crate::linux::program::path_of(rest.split_whitespace().next().unwrap_or("")).is_none();

    // sysbox first otherwise: it owns a whole vocabulary of short names, and
    // claiming them here keeps that list in one place instead of spreading
    // twenty more arms across this match.
    // A sentence that happens to start with a command's name is still a
    // sentence: "help me find the big files" is not the `help` command.
    // Not for a subcommand of `linux` the shell owns: `linux feat all off`
    // carries "all", a function word, and was handed to the chat model as a
    // sentence.
    if !shell_owns && crate::ai::intent::verb_first_language(cmd, rest) {
        run_decision(crate::ai::intent::decide(line), boot, acpi, interp);
        return;
    }

    let errors_before = crate::sysbox::errors();
    if !shell_owns && crate::sysbox::dispatch(cmd, rest) {
        // It ran and said no. The operator meant something, and the machine
        // can usually find another way to it.
        if crate::sysbox::errors() != errors_before && crate::ai::intent::rescue_on() {
            let why = crate::sysbox::last_error();
            run_decision(crate::ai::intent::rescue(line, &why), boot, acpi, interp);
        }
        return;
    }

    match cmd {
        "" => {}
        "typewriter" => {
            match rest.parse::<u64>() {
                Ok(us) => {
                    console::set_pace(us);
                    if us == 0 {
                        kprintln!("  pacing off");
                    } else {
                        kprintln!("  {} us per character", us);
                    }
                }
                Err(_) => {
                    kprintln!("  {} us per character", console::pace_us());
                    kprintln!("  'typewriter <us>' to change, 'typewriter 0' for instant");
                    kprintln!("  any keypress skips pacing for the rest of a command");
                }
            }
        }
        // The whole screen, not just the character grid. `redraw` alone would
        // restore the text and leave whatever scribbled on the frame around it
        // still there -- which is exactly the state `refresh` exists to fix.
        "refresh" => crate::gfx::render::invalidate(),
        "fat" => fat_cmd(rest),
        // `if` and `net` are the same command. `if` because that is what it
        // operates on; `net` because that is what it used to be called and
        // muscle memory is a real cost.
        "if" | "net" | "ifconfig" => {
            let mut it = rest.split_whitespace();
            match it.next() {
                None => crate::net::report(),
                Some(name) => {
                    let Some(n) = crate::net::index_of(name) else {
                        kprintln!("  no such interface: {}  ('if' to list)", name);
                        return;
                    };
                    match it.next() {
                        None => crate::net::report(),
                        Some("up") => {
                            crate::net::ifaces()[n].up = true;
                            crate::net::report();
                        }
                        Some("down") => {
                            crate::net::ifaces()[n].up = false;
                            crate::net::report();
                        }
                        Some("dhcp") => crate::net::dhcp::report_on(n),
                        Some("ip") => {
                            // `if eth0 ip 10.0.2.15/24 10.0.2.2 10.0.2.3`
                            let mut c = crate::net::config_of(n);
                            if let Some(spec) = it.next() {
                                let (addr, prefix) = match spec.split_once('/') {
                                    Some((a, p)) => (a, p.parse().ok()),
                                    None => (spec, None),
                                };
                                match crate::net::parse_ip(addr) {
                                    None => {
                                        kprintln!("  not an address: {}", addr);
                                        return;
                                    }
                                    Some(ip) => c.ip = ip,
                                }
                                if let Some(bits) = prefix {
                                    c.netmask = crate::net::mask_from_prefix(bits);
                                }
                            }
                            if let Some(gw) = it.next().and_then(crate::net::parse_ip) {
                                c.gateway = gw;
                            }
                            if let Some(d) = it.next().and_then(crate::net::parse_ip) {
                                c.dns = d;
                            }
                            crate::net::set_config_of(n, c);
                            crate::net::report();
                        }
                        Some(other) => {
                            kprintln!("  unknown: if {} {}", name, other);
                            kprintln!("  try: up | down | dhcp | ip <a.b.c.d>[/bits] [gw] [dns]");
                        }
                    }
                }
            }
        }
        "mine" => mine_cmd(rest),
        "wlan" | "wifi" => wifi_cmd(rest),
        "services" => match rest.trim() {
            "log" => crate::linux::services::print_log(),
            "reload" => {
                crate::linux::services::load();
                crate::linux::services::report();
            }
            "stop" => {
                crate::linux::services::stop();
                kprintln!("  every service ended, and none restarts until 'services reload'");
            }
            _ => crate::linux::services::report(),
        },
        "trust" => match rest.trim() {
            "verify" => crate::net::trust::verify_roots(),
            _ => crate::net::trust::report(),
        },
        "wpa2" => crate::net::wpa2::report(),
        "https" => {
            let mut it = rest.split_whitespace();
            match it.next() {
                None => kprintln!("  usage: https <host>[:port] [/path]"),
                Some(host) => {
                    let (h, port) = match host.split_once(':') {
                        Some((h, p)) => (h, p.parse().unwrap_or(443)),
                        None => (host, 443),
                    };
                    if let Some(ip) = host_to_ip(h) {
                        crate::net::tls::report(ip, h, port, it.next().unwrap_or("/"));
                    }
                }
            }
        }
        "crypto" => {
            let t0 = crate::time::rdtsc();
            let ok = crate::crypto::selftest();
            let mhz = crate::time::tsc_mhz().max(1);
            kprintln!(
                "  {} in {} ms",
                if ok { "all vectors pass" } else { "SOMETHING IS WRONG" },
                (crate::time::rdtsc() - t0) / mhz / 1000
            );
        }
        "ping" => {
            let mut it = rest.split_whitespace();
            match it.next() {
                None => kprintln!("  usage: ping <host> [count]"),
                Some(host) => match host_to_ip(host) {
                    None => {}
                    Some(ip) => {
                        let n = it.next().and_then(|s| s.parse().ok()).unwrap_or(4);
                        crate::net::ping(ip, n);
                    }
                },
            }
        }
        "dhcp" => crate::net::dhcp::report(),
        "dns" => {
            if rest.is_empty() {
                kprintln!("  usage: dns <name>");
            } else {
                let t0 = crate::time::rdtsc();
                match crate::net::dns::resolve(rest.trim()) {
                    Ok(ip) => {
                        let mhz = crate::time::tsc_mhz().max(1);
                        kprintln!(
                            "  {} is {}.{}.{}.{}   ({} ms)",
                            rest.trim(), ip[0], ip[1], ip[2], ip[3],
                            (crate::time::rdtsc() - t0) / mhz / 1000
                        );
                    }
                    Err(e) => kprintln!("  {}", e.name()),
                }
            }
        }
        "tcp" => {
            use crate::net::tcp;
            let mut it = rest.splitn(2, ' ');
            match (it.next().unwrap_or(""), it.next().unwrap_or("").trim()) {
                ("connect", args) => {
                    let mut a = args.split_whitespace();
                    match (a.next(), a.next().and_then(|s| s.parse::<u16>().ok())) {
                        (Some(host), Some(port)) => {
                            if let Some(ip) = host_to_ip(host) {
                                match tcp::connect(ip, port, 5000) {
                                    Ok(()) => kprintln!("  connected to {}.{}.{}.{}:{}",
                                        ip[0], ip[1], ip[2], ip[3], port),
                                    Err(e) => kprintln!("  {}", e.name()),
                                }
                            }
                        }
                        _ => kprintln!("  usage: tcp connect <host> <port>"),
                    }
                }
                ("send", text) if !text.is_empty() => {
                    // A trailing CRLF is what a line-oriented peer is waiting
                    // for; typing one at this prompt is not possible.
                    let mut line = alloc::string::String::from(text);
                    line.push_str("\r\n");
                    match tcp::send(line.as_bytes(), 5000) {
                        Ok(()) => kprintln!("  sent {} B, acknowledged", line.len()),
                        Err(e) => kprintln!("  {}", e.name()),
                    }
                }
                ("recv", arg) => {
                    let ms = arg.parse().unwrap_or(2000);
                    let data = tcp::recv(ms);
                    if data.is_empty() {
                        kprintln!("  nothing");
                    } else {
                        kprintln!("  {} B", data.len());
                        let s = alloc::string::String::from_utf8_lossy(&data);
                        for line in s.lines().take(20) {
                            kprintln!("  | {}", line);
                        }
                    }
                }
                ("close", _) => {
                    tcp::close(2000);
                    kprintln!("  closed");
                }
                ("stats", _) => tcp::report_stats(),
                _ => tcp::report(),
            }
        }
        "http" => {
            let mut it = rest.split_whitespace();
            match it.next() {
                None => kprintln!("  usage: http <host>[:port] [/path]"),
                Some(host) => {
                    let (h, port) = match host.split_once(':') {
                        Some((h, p)) => (h, p.parse().unwrap_or(80)),
                        None => (host, 80),
                    };
                    if let Some(ip) = host_to_ip(h) {
                        // The Host header carries the name when there is one:
                        // a virtual host answers on a shared address and would
                        // otherwise hand back the wrong site.
                        crate::net::tcp::http_report(ip, h, port, it.next().unwrap_or("/"));
                    }
                }
            }
        }
        "pkg" => {
            let mut it = rest.splitn(2, ' ');
            let verb = it.next().unwrap_or("");
            let arg = it.next().unwrap_or("").trim();
            match verb {
                "" | "list" => crate::pkg::list(),
                "info" => crate::pkg::info(arg),
                "remove" => crate::pkg::remove(arg),
                "add" => match crate::sysbox::read_blob(arg) {
                    Some(bytes) => {
                        crate::pkg::install(&bytes);
                    }
                    None => kprintln!("  no such file: {}", arg),
                },
                other => kprintln!("  not a pkg subcommand: {}", other),
            }
        }
        "edit" | "vi" => {
            if rest.is_empty() {
                kprintln!("  usage: edit <path>");
            } else {
                crate::edit::run(rest);
            }
        }
        "date" => match crate::dev::rtc::now() {
            Some(d) => {
                kprintln!(
                    "  {:04}-{:02}-{:02} {:02}:{:02}:{:02}",
                    d.year, d.month, d.day, d.hour, d.minute, d.second
                );
                kprintln!("  {} seconds since 1970", crate::dev::rtc::unix_seconds(&d));
            }
            None => kprintln!("  no usable RTC on this machine"),
        },
        "autosnap" => {
            let mut it = rest.split_whitespace();
            match it.next() {
                Some("on") => {
                    let secs = it.next().and_then(|s| s.parse().ok()).unwrap_or(60);
                    crate::sysbox::autosnap_configure(true, secs);
                }
                Some("off") => crate::sysbox::autosnap_configure(false, 0),
                _ => {}
            }
            crate::sysbox::autosnap_report();
        }
        "act" => {
            // Read-only unless explicitly told otherwise, and "trusted" has to
            // be typed in full. The distinction is enforced in the grammar, not
            // after the fact: with ReadOnly the mutating applets are not
            // reachable outputs at all.
            let (trust, task) = match rest.strip_prefix("trusted ") {
                Some(t) => (crate::ai::harness::Trust::Full, t.trim()),
                None => (crate::ai::harness::Trust::ReadOnly, rest),
            };
            let task = if task.is_empty() { "look at the files" } else { task };
            crate::ai::harness::report(task, trust, 1.0);
        }
        // `teach file <path>` reads "applet task" one per line, so a batch of
        // examples can be written in the editor instead of one shell line at a
        // time. Whitespace-separated rather than tab-separated: a tab is
        // awkward to type in a modal editor, and the applet name never
        // contains a space.
        // `teach bundle <path>` replaces the whole corpus from one blob --
        // the transfer `fat get` leaves in the namespace. Replacing rather
        // than appending, because the bundle carries split *positions* and a
        // merge would leave them describing a corpus that no longer exists.
        "learn" => {
            use crate::ai::learn;
            match rest {
                "off" => {
                    learn::set_enabled(false);
                    kprintln!("  learning from corrections is off");
                }
                "on" => {
                    learn::set_enabled(true);
                    kprintln!("  learning from corrections is on");
                }
                "forget" => {
                    learn::clear();
                    kprintln!("  the live request is forgotten, so the next command is not a correction");
                    kprintln!("  rows already written stay in /ai/train -- 'ls /ai/train' to see them");
                }
                _ => {
                    kprintln!("  learning from corrections: {}",
                        if learn::enabled() { "on" } else { "off" });
                    let (goal, chose) = learn::pending();
                    match (goal, chose) {
                        (Some(g), Some(c)) =>
                            kprintln!("  live request: {}\n  the agent chose: {}", g, c),
                        (Some(g), None) =>
                            kprintln!("  live request: {}\n  the agent has not acted on it", g),
                        _ => kprintln!("  nothing asked, so nothing to correct"),
                    }
                    let rows = learn::rows();
                    if rows.is_empty() {
                        kprintln!("  nothing learned this boot (cap is {})", learn::PER_BOOT);
                    } else {
                        kprintln!("  learned this boot, {} of {}:", rows.len(), learn::PER_BOOT);
                        for (applet, task) in &rows {
                            kprintln!("    {:<10} {}", applet, task);
                        }
                        // Said because a row in the working tree is not a row
                        // that survives: `write_blob` lands in memory and only
                        // `snap` commits it. Autosnap is on by default, so this
                        // is usually already done -- usually is not always.
                        kprintln!("  durable only once a snapshot has been taken ('snaps' to check)");
                    }
                }
            }
        }
        "teach" if rest.starts_with("bundle ") => {
            let path = rest[7..].trim();
            match crate::sysbox::read_blob(path) {
                None => kprintln!("  no such file: {}", path),
                Some(bytes) => {
                    let n = bytes.len();
                    match crate::ai::vocab::import_bundle(crate::ai::vocab::CORPUS, &bytes) {
                        Err(e) => kprintln!("  {}: {:?} -- corpus untouched", path, e),
                        Ok(count) => {
                            let (train, val_end, len) = crate::ai::vocab::splits();
                            kprintln!(
                                "  {} examples from {} bytes -> {}",
                                count,
                                n,
                                crate::ai::vocab::CORPUS
                            );
                            kprintln!(
                                "  train [0,{})  validation [{},{})  test [{},{})",
                                train, train, val_end, val_end, len
                            );
                            kprintln!("  'fit' to rebuild the router from them");
                        }
                    }
                }
            }
        }
        "teach" if rest.starts_with("file ") => {
            let path = rest[5..].trim();
            match crate::sysbox::read_blob(path) {
                None => kprintln!("  no such file: {}", path),
                Some(bytes) => {
                    let text = core::str::from_utf8(&bytes).unwrap_or("");
                    let (mut ok, mut bad) = (0usize, 0usize);
                    for line in text.lines() {
                        let line = line.trim();
                        if line.is_empty() || line.starts_with('#') {
                            continue;
                        }
                        let mut p = line.splitn(2, char::is_whitespace);
                        match (p.next(), p.next()) {
                            (Some(applet), Some(task)) if !task.trim().is_empty() => {
                                if crate::sysbox::APPLETS.iter().any(|a| a.name == applet)
                                    && crate::ai::vocab::record(applet, task.trim())
                                {
                                    ok += 1;
                                } else {
                                    bad += 1;
                                    kprintln!("  skipped: {}", line);
                                }
                            }
                            _ => {
                                bad += 1;
                                kprintln!("  skipped: {}", line);
                            }
                        }
                    }
                    kprintln!("  {} example(s) recorded, {} skipped", ok, bad);
                    if ok > 0 {
                        kprintln!("  'fit' to rebuild the router from them");
                    }
                }
            }
        }
        "teach" => {
            let mut it = rest.splitn(2, ' ');
            match (it.next(), it.next()) {
                (Some(applet), Some(task)) if !task.trim().is_empty() => {
                    if crate::sysbox::APPLETS.iter().any(|a| a.name == applet) {
                        if crate::ai::vocab::record(applet, task.trim()) {
                            kprintln!("  recorded: {} <- \"{}\"", applet, task.trim());
                        } else {
                            kprintln!("  could not write to {}", crate::ai::vocab::CORPUS);
                        }
                    } else {
                        kprintln!("  '{}' is not an applet", applet);
                    }
                }
                _ => kprintln!("  usage: teach <applet> <task description>"),
            }
        }
        "ctx" => {
            let mut it = rest.splitn(2, ' ');
            match (it.next().unwrap_or(""), it.next().unwrap_or("").trim()) {
                ("save", name) if !name.is_empty() => match crate::ai::ctx_save(name) {
                    Some(n) => kprintln!("  saved {} B to {}/{}", n, crate::ai::CTX_DIR, name),
                    None => kprintln!("  could not save"),
                },
                ("load", name) if !name.is_empty() => match crate::ai::ctx_load(name) {
                    Some(p) => kprintln!("  restored to position {}", p),
                    None => kprintln!("  no such context, or it does not fit this model"),
                },
                _ => crate::ai::ctx_report(),
            }
        }
        "cont" => {
            let mut opts = crate::ai::GenOpts { resume: true, ..Default::default() };
            opts.steps = 60;
            crate::ai::generate(rest, &opts);
        }
        // The rail that says whether any of this helps. Its own verb and
        // not a flag on `recall`, because it must be runnable while recall
        // is OFF -- the bench takes the block itself and would otherwise
        // read its own conclusion out of the switch it is judging.
        // How far apart two applets are, by what they printed. Its own verb
        // and not a column on `sysbox`, because taking the reading dispatches
        // fourteen applets -- a list of names must not run anything.
        //
        // Nearest neighbours rather than the matrix: 23 by 23 is wider than a
        // terminal, and the question an operator actually has is "what is a
        // cheap confusion for this applet", which a row of distances answers
        // only after somebody sorts it.
        // What reached the screen, and the longest anybody waited for it.
        //
        // The freeze during a long command has been fixed three times and is
        // still happening, so this measures it before anything is rearranged.
        // The headline is `worst gap`: an average frame rate over a session
        // that stopped for twenty seconds and ran for forty reads as a healthy
        // twenty, and what a person experiences is the worst interval.
        "render" => {
            use crate::gfx::render;
            if rest.trim() == "off" || rest.trim() == "on" {
                let on = rest.trim() == "on";
                render::set_enabled(on);
                kprintln!(
                    "  the compositor is {} -- {}",
                    if on { "on" } else { "off" },
                    if on { "frames land on their own" } else { "back to what froze" }
                );
                return;
            }
            // Where frames spent their time, by painter, since `render reset`.
            if rest.trim() == "top" {
                let st = render::stats();
                kprintln!("  over {} frame(s), time spent painting, per frame:", st.draws);
                for (name, us, n) in render::costs() {
                    if n == 0 {
                        continue;
                    }
                    kprintln!("    {:<14} {:>6} us   ({} pass(es))", name, us / st.draws.max(1), n);
                }
                return;
            }
            // Compare every damage-limited frame against a full repaint.
            if let Some(v) = rest.trim().strip_prefix("verify") {
                match v.trim() {
                    "on" => crate::gfx::desk::set_verify(true),
                    "off" => crate::gfx::desk::set_verify(false),
                    _ => {}
                }
                let (runs, bad, console_only, first) = crate::gfx::desk::verify_report();
                kprintln!("  verified {} frame(s) against a full repaint, {} differed", runs, bad);
                if console_only > 0 {
                    kprintln!("  and {} differed only inside a terminal's grid, which the console paints itself", console_only);
                }
                if let Some(r) = first {
                    console::set_color(LTRED);
                    kprintln!("  the first difference was inside {}x{} at ({}, {})", r.w, r.h, r.x, r.y);
                    if let Some((x, y, got, want)) = crate::gfx::desk::verify_pixel() {
                        kprintln!("  first pixel ({}, {}): frame {:08x}, reference {:08x}", x, y, got, want);
                    }
                    console::set_color(LTGRAY);
                }
                return;
            }
            // Outline what each frame repaints, for as long as it is on.
            if let Some(v) = rest.trim().strip_prefix("flash") {
                match v.trim() {
                    "on" => crate::gfx::desk::set_flash(true),
                    "off" => crate::gfx::desk::set_flash(false),
                    _ => {}
                }
                kprintln!(
                    "  damage outlines {}",
                    if crate::gfx::desk::flashing() { "on -- each repainted rectangle is framed in magenta" } else { "off" }
                );
                return;
            }
            if rest.trim() == "reset" {
                render::reset();
                kprintln!("  counting from here");
                return;
            }
            // Stop the compositor on purpose, so the alarm can be watched
            // going off. Shell-only and absent from `sysbox::APPLETS`, so no
            // grammar can spell it.
            if let Some(n) = rest.trim().strip_prefix("stall") {
                let ms: u64 = n.trim().parse().unwrap_or(3000);
                render::stall_for(ms);
                kprintln!("  the compositor will stop turning for {} ms", ms);
                kprintln!("  the clock task should report it about a second in");
                return;
            }
            // Reproduce the shape that froze, so the fix has something to be
            // measured against.
            //
            // `diag all` turned out to be the wrong probe: it changes nothing
            // about the desktop, so a compositor that painted no frames during
            // it was *correct*, and the sixty-second gap it reported was an
            // idle screen rather than a stuck one. What the complaint is
            // actually about is a long foreground command that keeps changing
            // the screen while never returning to the idle loop -- an agent
            // episode, a mining sweep, an authoring run. This is that shape and
            // nothing else: touch the desktop, spin, repeat, never yield.
            if let Some(n) = rest.trim().strip_prefix("probe") {
                let secs: u64 = n.trim().parse().unwrap_or(5);
                let mhz = crate::time::tsc_mhz().max(1) as u64;
                let end = crate::time::rdtsc() + secs * mhz * 1_000_000;
                render::reset();
                let mut touched = 0u64;
                while crate::time::rdtsc() < end {
                    // A top-level claim, so this marks the screen dirty the
                    // same way a real change would.
                    crate::gfx::desk::with(|_| {});
                    touched += 1;
                    // Busy, not idle: the point is that this task does not give
                    // the shell's idle loop a chance to paint on its behalf.
                    for _ in 0..20_000 {
                        core::hint::spin_loop();
                    }
                }
                let st = render::stats();
                kprintln!(
                    "  {}s of a busy foreground command, {} desktop touch(es)",
                    secs, touched
                );
                kprintln!(
                    "    frames composed {:>5}   presents {:>5}   worst gap {} ms",
                    st.draws, st.presents, st.max_gap_ms
                );
                if st.draws == 0 {
                    console::set_color(LTRED);
                    kprintln!("    nothing painted -- the screen was frozen for the whole of it");
                } else {
                    kprintln!(
                        "    about {} frame(s) a second reached the screen",
                        st.draws / secs.max(1)
                    );
                }
                console::set_color(LTGRAY);
                return;
            }
            let st = render::stats();
            kprintln!("  over the last {} ms:", st.window_ms);
            kprintln!(
                "    desk::draw      {:>6}   compose a whole frame",
                st.draws
            );
            kprintln!(
                "    present         {:>6}   of which {} wrote anything, {} row(s)",
                st.presents, st.wrote, st.rows
            );
            // The contrast is the diagnosis: these two run on the clock task,
            // which wakes on its own quantum whatever the shell is doing.
            // The number the whole single-writer design rests on. One means
            // exactly one task has ever composed a frame this boot.
            kprintln!(
                "    composers       {:>6}   task(s) have ever composed a frame",
                crate::gfx::render::composer_changes()
            );
            kprintln!("    desktop ops     {:>6}   posted and not yet applied",
                crate::gfx::desk::ops_len());
            // Both say "compositor" now. They were the clock task's, and a
            // rising count beside a frozen frame was the diagnosis; there is
            // no second painter left to contrast against, so what they report
            // is small direct writes the compositor made instead of composing
            // a whole frame for a few thousand pixels.
            kprintln!("    tray paints     {:>6}   (compositor, ~10 Hz)", st.clocks);
            kprintln!("    cursor paints   {:>6}   (compositor)", st.cursors);
            if st.refused > 0 {
                kprintln!(
                    "    refused         {:>6}   a full-screen program owned the screen",
                    st.refused
                );
            }
            console::set_color(if st.max_gap_ms > 1000 { LTRED } else { WHITE });
            kprintln!("    worst gap    {:>6} ms   the longest the screen stood still", st.max_gap_ms);
            console::set_color(LTGRAY);
            // The distribution, not a rate: what a person notices is the slow
            // frame and the late response, so those are what is printed.
            let t = render::timing();
            if t.frame.3 > 0 {
                kprintln!(
                    "    frame time   p50 {} us  p95 {} us  max {} us   ({} frames, present p50 {} us)",
                    t.frame.0, t.frame.1, t.frame.2, t.frame.3, t.present.0
                );
                console::set_color(if t.over_budget > 0 { LTRED } else { LTGRAY });
                kprintln!(
                    "    over budget  {:>6}   frame(s) slower than {} us (60 fps)",
                    t.over_budget, render::BUDGET_US
                );
                console::set_color(LTGRAY);
            }
            let (drects, dpix) = render::damage_totals();
            if st.draws > 0 {
                // Tenths, because the average is usually between one and two
                // rectangles and integer division printed "0 rect(s)" beside a
                // nonzero pixel count, which read as a broken counter.
                let tenths = drects * 10 / st.draws;
                kprintln!(
                    "    repainted    {}.{} rect(s), {} px per frame on average (a whole screen is {})",
                    tenths / 10,
                    tenths % 10,
                    dpix / st.draws,
                    boot.fb.width() as u64 * boot.fb.height() as u64
                );
            }
            let ask = render::askers();
            if !ask.is_empty() {
                kprint!("    asked by    ");
                for (f, l, n) in ask.iter().take(4) {
                    kprint!(" {}:{} x{}", f.rsplit('/').next().unwrap_or(f), l, n);
                }
                kprintln!();
            }
            let (qf, qc) = crate::gfx::quality::range();
            kprintln!(
                "    quality       {} (level {} of 4, may range {}..{})",
                crate::gfx::quality::name(crate::gfx::quality::level()),
                crate::gfx::quality::level(),
                qf,
                qc
            );
            let (whole, part, held) = crate::gfx::desk::image_stats();
            kprintln!("    window images {} whole, {} in part since boot, {} KiB held", whole, part, held / 1024);
            let reads = render::mmio_reads();
            console::set_color(if reads > 0 { YELLOW } else { LTGRAY });
            kprintln!("    aperture reads {:>5}   pixel(s) read back from write-combining memory since boot", reads);
            let intr = render::intruders();
            if !intr.is_empty() {
                console::set_color(LTRED);
                kprint!("    wrote a leased screen");
                for (f, l, n) in intr.iter().take(4) {
                    kprint!(" {}:{} x{}", f.rsplit('/').next().unwrap_or(f), l, n);
                }
                kprintln!();
                console::set_color(LTGRAY);
            }
            if reads > 0 {
                kprint!("      read by  ");
                for (f, l, n) in render::mmio_readers().iter().take(4) {
                    kprint!(" {}:{} x{}", f.rsplit('/').next().unwrap_or(f), l, n);
                }
                kprintln!();
            }
            console::set_color(LTGRAY);
            if t.latency.3 > 0 {
                kprintln!(
                    "    input->screen p50 {} us  p95 {} us  max {} us   ({} events)",
                    t.latency.0, t.latency.1, t.latency.2, t.latency.3
                );
            }
            // The compositor's own pulse, which is a different question from
            // whether frames landed. An idle desktop composes nothing and is
            // perfectly healthy; a compositor that stopped turning is the
            // machine having lost its only painter, and the two used to look
            // identical from here.
            let h = render::health();
            console::set_color(if h.stalled { LTRED } else { LTGRAY });
            kprintln!(
                "  the compositor has turned {} time(s), last {} ms ago, {}",
                h.beats, h.quiet_ms, h.phase.name()
            );
            if let (Some(st), Some(sw)) = (render::comp_state(), render::comp_switches()) {
                kprintln!(
                    "    the scheduler has its task as '{}', resumed {} time(s)",
                    st, sw
                );
                // Who holds the screen, when anybody does. A compositor that
                // is resumed and never turns is blocked, and `Claim::wait` is
                // the only loop here that can do that -- so the holder is the
                // answer, and it is reentrant for itself, which is why the
                // task that leaks it never notices.
                if let Some(h) = crate::gfx::desk::claim_holder() {
                    kprintln!("    the paint claim is held by task {}", h);
                }
            }
            // The screen itself, when a full-screen program has it: a desktop
            // that composes nothing because the editor owns the screen and one
            // that composes nothing because it is broken look the same.
            if let Some(o) = crate::gfx::lease::holder() {
                match crate::gfx::lease::holder_task() {
                    Some(t) => kprintln!("    the screen is leased to {}, taken by task {}", o.name(), t),
                    None => kprintln!("    the screen is leased to {}", o.name()),
                }
            }
            // **The worst quiet prints whether or not it crossed the bar.**
            //
            // It was inside the stall count, so a run with no alarm said
            // nothing at all about how close it came -- and the interesting
            // case turned out to be exactly that. `diag all` painted the tray
            // 543 times in 87.8 s where a clean 10 Hz is about 878, so the
            // compositor lost some thirty seconds in gaps each too short to
            // trip a two-second threshold. A count of zero stalls is true and
            // reads as nothing wrong; the worst gap is the number that says
            // otherwise, which is the argument `presented` already makes one
            // screen up about rates against intervals.
            kprintln!(
                "    worst quiet  {:>6} ms   the longest it has gone without a turn",
                h.worst_ms
            );
            if h.stalls > 0 {
                kprintln!("    and it crossed the alarm threshold {} time(s)", h.stalls);
            }
            console::set_color(LTGRAY);
            // **A long gap is two completely different facts and this line
            // used to report only the worse one.**
            //
            // It read "the machine was running and nothing owned the frame",
            // which was the correct diagnosis in the days when nothing did.
            // Something owns it now, so the same gap is usually the opposite:
            // a desktop nobody changed composes no frames, which is the
            // compositor being right rather than absent. Measured -- `diag
            // all` reports an 84-second gap while the loop turns sixteen
            // thousand times, because `diag` touches no window.
            //
            // The watchdog is what tells them apart, so it is asked rather
            // than guessed at from the clock's paint count.
            if st.max_gap_ms > 1000 {
                if h.stalls > 0 || h.stalled {
                    console::set_color(LTRED);
                    kprintln!("  the compositor stopped turning inside that gap -- a real freeze");
                } else {
                    kprintln!(
                        "  the compositor kept turning throughout, so the screen was idle"
                    );
                    kprintln!("  rather than stuck -- nothing asked for a frame");
                }
                console::set_color(LTGRAY);
            }
        }
        "outcome" => {
            match crate::ai::outcome::probe() {
                Some(m) => {
                    kprintln!(
                        "  {} of {} applet(s) ran -- the rest mutate and were never dispatched",
                        m.ran,
                        m.len()
                    );
                    let applets = crate::sysbox::APPLETS;
                    for (a, ap) in applets.iter().enumerate() {
                        if crate::sysbox::applet_mutates(ap.name) != Some(false) {
                            continue;
                        }
                        let mut near: alloc::vec::Vec<(usize, f32)> = (0..m.len())
                            .filter(|&b| b != a && m.get(a, b) < 1.0)
                            .map(|b| (b, m.get(a, b)))
                            .collect();
                        near.sort_by(|x, y| {
                            x.1.partial_cmp(&y.1).unwrap_or(core::cmp::Ordering::Equal)
                        });
                        near.truncate(3);
                        if near.is_empty() {
                            // Two different facts, and printing one message
                            // for both would lose the more interesting one.
                            // `hash` prints a line of hexadecimal and leaves
                            // nothing a comparison can see; `same` prints
                            // "identical" and simply shares that word with
                            // nobody, which is a measurement rather than an
                            // absence of one.
                            kprintln!(
                                "  {:8} {}",
                                ap.name,
                                if m.spoke(a) {
                                    "printed nothing any other applet also says"
                                } else {
                                    "printed nothing a comparison can see"
                                }
                            );
                            continue;
                        }
                        let mut line = alloc::string::String::new();
                        for (b, d) in near.iter() {
                            line.push_str(&alloc::format!(
                                "{} {:.2}  ",
                                applets[*b].name,
                                d
                            ));
                        }
                        kprintln!("  {:8} {}", ap.name, line);
                    }
                }
                None => kprintln!("  no namespace, so there is nothing to run an applet against"),
            }
            // The other half of the same question, and the one `set_ce_compact`
            // exists for: how often the label has more than one correct
            // spelling, which `chain_for` discards by taking the longest and
            // `Trial::correct` then scores as wrong. Printed beside the
            // distances because both are facts about what a routing mistake
            // costs, and neither had a number before.
            match crate::ai::with_engine(crate::ai::train::Trial::spellings) {
                Some(rows) => {
                    let (mut multi, mut steps) = (0usize, 0usize);
                    let mut worst = (0usize, "");
                    for (n, counts) in rows.iter() {
                        for c in counts.iter() {
                            steps += 1;
                            if *c > 1 {
                                multi += 1;
                            }
                            if *c > worst.0 {
                                worst = (*c, n);
                            }
                        }
                    }
                    kprintln!(
                        "  {} of {} step(s) admit more than one correct spelling; worst is {} with {}",
                        multi,
                        steps,
                        worst.1,
                        worst.0
                    );
                }
                None => kprintln!("  no engine, so spellings were not counted"),
            }
        }
        "answer" => {
            match crate::ai::with_engine(crate::ai::answer::bench) {
                Some(Some(v)) => {
                    kprintln!(
                        "  {} question(s) scored, {} dropped for not fitting, \
                         {} with nothing retrieved",
                        v.n,
                        v.dropped,
                        v.empty
                    );
                    kprintln!("  bits per byte of the reference answer:");
                    kprintln!("    unaided    {:.4}", v.off);
                    kprintln!("    retrieved  {:.4}", v.on);
                    kprintln!("    oracle     {:.4}", v.oracle);
                    // **The canary first, because it decides whether the
                    // line under it means anything.** A rail that has never
                    // reported an improvement is indistinguishable from one
                    // that compares nothing, so if showing the model a
                    // sentence carrying the answer does not reduce the bits
                    // spent on that answer, this instrument is broken and
                    // says so rather than printing a verdict.
                    if v.t_oracle <= 2.0 {
                        kprintln!(
                            "  THE INSTRUMENT IS NOT MEASURING: the oracle arm reads t={:.2}, \
                             so a block containing the answer did not make the answer cheaper. \
                             Nothing below this line is evidence.",
                            v.t_oracle
                        );
                    } else {
                        kprintln!(
                            "  canary ok: the oracle arm is t={:.2} better than unaided",
                            v.t_oracle
                        );
                    }
                    kprintln!(
                        "  retrieval: helped {} , hurt {} , paired t={:.2}",
                        v.helped,
                        v.hurt,
                        v.t_on
                    );
                    kprintln!(
                        "  {}",
                        if v.t_oracle <= 2.0 {
                            "no verdict -- fix the instrument first"
                        } else if v.t_on > 2.0 {
                            "retrieval helps on this corpus"
                        } else if v.t_on < -2.0 {
                            "retrieval HURTS on this corpus"
                        } else {
                            "retrieval changes nothing this can resolve"
                        }
                    );
                }
                Some(None) => kprintln!("  nothing scored -- no checkpoint, or no question fits"),
                None => kprintln!("  {}", crate::ai::engine_refusal()),
            }
        }
        // Its own verb rather than a flag on `ask`, for the reason `fat
        // unlock` is separate: it changes every answer the machine gives
        // afterwards, and a thing that does that is a thing an operator
        // turns on deliberately and can see the state of.
        "recall" => {
            let a = rest.trim();
            match a {
                "on" | "off" => {
                    crate::ai::recall::set_enabled(a == "on");
                    kprintln!("  ask consults the forest: {}", a);
                    if a == "on" {
                        // Said at the moment somebody turns it on, because
                        // it is the number that decides whether they want
                        // it: measured on the shipped corpus, the top node
                        // is the wrong one more often than the right one.
                        kprintln!(
                            "  (r@1 is 44.4% on the corpus this ships against, so the                              first entry is wrong more often than right; the answer                              fields are redacted and the question itself is refused)"
                        );
                    }
                }
                "" => {
                    let on = crate::ai::recall::enabled();
                    kprintln!("  ask consults the forest: {}", if on { "on" } else { "off" });
                    let seq = crate::ai::with_engine(|e| e.model.cfg.seq_len).unwrap_or(0);
                    kprintln!(
                        "  budget {} token(s) of a {}-token window, {} candidate(s) considered",
                        crate::ai::recall::budget_for(seq),
                        seq,
                        crate::ai::recall::ASK_K
                    );
                    match crate::ai::recall::load_lex() {
                        Some(_) => kprintln!("  postings at {}", crate::ai::recall::LEX),
                        None => kprintln!(
                            "  no postings at {} -- 'forest embed' writes them",
                            crate::ai::recall::LEX
                        ),
                    }
                }
                _ => kprintln!("  usage: recall [on|off]"),
            }
        }
        "repeat" => {
            let mut it = rest.split_whitespace();
            let (p, w) = crate::ai::repeat_settings();
            let p = it.next().and_then(|s| s.parse().ok()).unwrap_or(p);
            let w = it.next().and_then(|s| s.parse().ok()).unwrap_or(w);
            crate::ai::set_repeat(p, w);
            let (p, w) = crate::ai::repeat_settings();
            kprintln!("  repetition penalty {} over the last {} tokens", p, w);
            if p <= 1.0 {
                kprintln!("  (1.0 is off -- a loop can reinforce itself unchecked)");
            }
        }
        "logits" if rest.starts_with("check") => {
            let mut w = rest.split_whitespace().skip(1);
            let n = w.next().and_then(|x| x.parse().ok()).unwrap_or(1500);
            let seed = w.next().and_then(|x| x.parse().ok()).unwrap_or(7);
            crate::ai::prefill_check(n, seed);
        }
        "logits" => {
            let ids: Vec<usize> = rest.split_whitespace().filter_map(|s| s.parse().ok()).collect();
            crate::ai::logits_for(&ids);
        }
        "fit" => {
            // Defaults to whatever `search` adopted, not to 1.0. Refitting
            // with the old default would silently undo the search's choice,
            // which is a thing an operator does by typing `fit` to see the
            // numbers.
            let lambda: f32 = rest.split_whitespace().next()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(crate::ai::harness::default_lambda);
            crate::ai::harness::fit_probe(lambda);
        }
        "route" => {
            let (trust, task) = match rest.strip_prefix("trusted ") {
                Some(t) => (crate::ai::harness::Trust::Full, t.trim()),
                None => (crate::ai::harness::Trust::ReadOnly, rest),
            };
            if task.is_empty() {
                kprintln!("  usage: route [trusted] <task>");
            } else {
                crate::ai::harness::route_report(task, trust);
            }
        }
        "window" => {
            let n: Vec<usize> = rest.split_whitespace().filter_map(|s| s.parse().ok()).collect();
            if n.len() == 2 {
                crate::ai::set_window(n[0], n[1]);
            }
            crate::ai::window_report();
        }
        "gate" => crate::ai::harness::gate_report(),
        "grammar" => crate::ai::harness::grammar_report(),
        "forest" => crate::ai::forest::command(rest),
        "search" => crate::ai::harness::search_report(),
        "probe" => crate::ai::harness::probe_features(),
        "feature" => {
            use crate::ai::harness::{set_feature_mode, Feature};
            match rest {
                "hidden" => { set_feature_mode(Feature::Hidden); kprintln!("  feature = hidden state"); }
                "pooled" => { set_feature_mode(Feature::Pooled); kprintln!("  feature = pooled embedding"); }
                _ => kprintln!("  usage: feature hidden|pooled"),
            }
        }
        "zeroshot" => crate::ai::harness::zero_shot_report(if rest.is_empty() { "diff" } else { rest }),
        // `adapter` -- what is attached, and moving it in and out of the
        // namespace. The blob is the adapter alone; the frozen checkpoint is
        // never written, which is what makes saving one cheap enough to do
        // before every change rather than after the interesting ones.
        // `godel` -- the self-modification loop, its ledger, and the way back.
        // `log` -- everything the machine has printed since power-on.
        //
        // The console keeps one screen, so this is the only place a line that
        // has scrolled past still exists. `log save` puts it in the namespace,
        // where `snap` can commit it to a store if one is provisioned.
        "log" => {
            use crate::gfx::console::{self, LTGRAY, YELLOW};
            let mut words = rest.split_whitespace();
            let (held, total, lost) = crate::log::stats();
            match words.next().unwrap_or("") {
                "save" => {
                    let path = words.next().unwrap_or(crate::log::PATH);
                    match crate::log::save(path) {
                        Some(n) => {
                            kprintln!("  {} bytes -> {}", n, path);
                            if lost > 0 {
                                console::set_color(YELLOW);
                                kprintln!("  {} earlier bytes had already wrapped out", lost);
                                console::set_color(LTGRAY);
                            }
                            if crate::store::mounted() {
                                kprintln!("  'snap' commits it to the store");
                            } else {
                                console::set_color(YELLOW);
                                kprintln!("  no store mounted: this survives until power-off and no longer");
                                console::set_color(LTGRAY);
                            }
                        }
                        None => kprintln!("  could not write {}", path),
                    }
                }
                "" | "status" => {
                    console::set_color(YELLOW);
                    kprintln!("[log]");
                    console::set_color(LTGRAY);
                    kprintln!("  {} bytes held of {} printed, {} wrapped out", held, total, lost);
                    kprintln!("  'log all' to print it, 'log save [path]' to keep it");
                }
                "all" => {
                    // Straight to the console without going back through
                    // kprintln, which would record the log into itself.
                    let bytes = crate::log::contents();
                    console::with(|c| c.write_bytes(&bytes));
                }
                // Off the machine, over the network. The GF63 has no serial line
                // and boots from a USB disk no driver here can write, so a
                // bare-metal trip's transcript otherwise leaves only as a
                // photograph of the screen. Its wired port is driven: on the
                // host, `nc -l 4444 > trip.log`, then `log send <host> 4444`.
                "send" => {
                    let host = words.next().and_then(crate::net::parse_ip);
                    // A port that does not parse is refused rather than quietly
                    // becoming 4444, which would send a transcript to whatever
                    // listens there.
                    let port = match words.next() {
                        None => Some(4444),
                        Some(p) => p.parse::<u16>().ok().filter(|&p| p != 0),
                    };
                    let (Some(host), Some(port)) = (host, port) else {
                        kprintln!("  usage: log send <ipv4> [port]  -- on the host: nc -l <port> > trip.log");
                        return;
                    };
                    let bytes = crate::log::contents();
                    match crate::net::tcp::open(host, port, 5000) {
                        Err(e) => kprintln!("  could not connect: {:?}", e),
                        Ok(h) => {
                            let sent = bytes.chunks(1024).try_for_each(|c| crate::net::tcp::send_at(h, c, 5000));
                            crate::net::tcp::close_at(h, 2000);
                            match sent {
                                Ok(()) => kprintln!("  {} bytes sent", bytes.len()),
                                Err(e) => kprintln!("  the send stopped partway: {:?}", e),
                            }
                        }
                    }
                }
                _ => kprintln!("  usage: log [status|all|save [path]|send <ipv4> [port]]"),
            }
        }
        // A council core the machine wrote, and the judges that let one in.
        // Train more than the routing head.
        //
        // `train adapter` moves the classifier against cached features. This
        // moves every q/k/v site too, which means no cached features and a
        // forward pass per example per epoch -- a different cost, so a
        // different command rather than a flag that hides which one is being
        // paid.
        "deeptrain" => {
            let mut w = Words::new(rest);
            let mut n = 8usize;
            let mut ep = 4usize;
            let mut rank = 4usize;
            while let Some(a) = w.next() {
                let v: usize = w.next().and_then(|x| x.parse().ok()).unwrap_or(0);
                match a {
                    "-n" => n = v.max(1),
                    "-e" => ep = v.max(1),
                    "-r" => rank = v.max(1),
                    _ => {}
                }
            }
            if !crate::ai::engine_ready() {
                kprintln!("  {}", crate::ai::engine_refusal());
                return;
            }
            console::set_color(YELLOW);
            kprintln!("[deeptrain]");
            console::set_color(LTGRAY);
            // Through the judges, like every other change the machine makes
            // to itself.
            //
            // This used to call `train_full` straight and keep whatever came
            // out: the live model mutated, no certificate, no ledger line, no
            // node, and nothing to roll back with -- the one self-modifying
            // path outside the discipline every other one obeys. It now goes
            // through `godel::run` as a `Deep` proposal, which means it is
            // reverted unless J1 through J4 all agree, and recorded either way.
            let p = crate::ai::godel::Proposal::deep(0.02, rank, 2.0 * rank as f32, ep);
            let b = p.budget(n, 0);
            let verdict = crate::ai::with_engine(|e| crate::ai::godel::run(e, &b, &p));
            match verdict {
                None => {
                    kprintln!("  {}", crate::ai::engine_refusal());
                    return;
                }
                Some(Ok(c)) => {
                    console::set_color(if c.adopted { LTGREEN } else { YELLOW });
                    kprintln!(
                        "  {} -- fixed {} broke {} chi {}",
                        if c.adopted { "adopted" } else { "rejected, and reverted" },
                        c.fixed,
                        c.broke,
                        c.mcnemar
                    );
                    console::set_color(LTGRAY);
                    kprintln!(
                        "  J1 {} | J2 goals {}/{} | J3 {} | J4 {} KiB rank {}",
                        if c.j1 { "pass" } else { c.j1_why },
                        c.goals_held,
                        c.goals_total,
                        if c.j3 { "pass" } else { c.j3_why },
                        c.resident_kib,
                        c.rank
                    );
                    kprintln!("  'godel ledger' for the line, 'godel rollback' to undo");
                    return;
                }
                Some(Err(why)) => {
                    console::set_color(LTRED);
                    kprintln!("  refused: {}", why.why());
                    console::set_color(LTGRAY);
                }
            }
            // Why it refused, not a list of candidates. The machine knows
            // perfectly well: a checkpoint's architecture and the CPU's
            // feature bits are both sitting right there.
            let f = crate::cpu::detected();
            let why = crate::ai::with_engine(|e| {
                if e.model.cfg.hybrid() {
                    "the checkpoint is a hybrid -- q/k/v adapters need a dense one"
                } else if e.model.cfg.streams() {
                    "the cache is windowed, so a live index is not a position"
                } else {
                    "no corpus, or nothing in the training slice"
                }
            })
            .unwrap_or("no model is loaded");
            console::set_color(LTRED);
            if !(f.avx_enabled && f.avx2 && f.fma) {
                kprintln!(
                    "  refused -- avx enabled={} avx2={} fma={}",
                    f.avx_enabled, f.avx2, f.fma
                );
            } else {
                kprintln!("  refused -- {}", why);
            }
            console::set_color(LTGRAY);
        }
        "core" => {
            use crate::ai::{harness, voter};
            let mut w = Words::new(rest);
            match w.next().unwrap_or("") {
                "" | "status" => {
                    match voter::installed() {
                        Some(c) => kprintln!("  installed: {}", &voter::hex(&c.hash)[..8]),
                        None => kprintln!("  none installed -- the council is the three it shipped with"),
                    }
                    let names = crate::sysbox::children(voter::ROOT);
                    let n = names.iter().filter(|n| n.len() == 64).count();
                    kprintln!("  {} candidate(s) in {}", n, voter::ROOT);
                    kprintln!("  core prize | core list | core author | core write <path>");
                    kprintln!("  core judge <hash> | core trial <hash> | core off");
                }
                "list" => {
                    let names = crate::sysbox::children(voter::ROOT);
                    let mut any = false;
                    for name in names {
                        if name.len() != 64 {
                            continue;
                        }
                        any = true;
                        kprintln!("  {}", &name[..8]);
                    }
                    if !any {
                        kprintln!("  none");
                    }
                }
                // Take an Aiksi program from the namespace and store it as a
                // candidate. The operator's way in; `core author` is the
                // machine's, and they meet at the same content address and the
                // same judges.
                "write" => match w.next() {
                    None => kprintln!("  usage: core write <path-to-aiksi-program>"),
                    Some(path) => match crate::sysbox::read_blob(path) {
                        None => kprintln!("  no such file: {}", path),
                        Some(bytes) => {
                            let src = alloc::string::String::from_utf8_lossy(&bytes).into_owned();
                            let h = voter::store(&src);
                            match voter::load(&h) {
                                Ok(_) => {
                                    kprintln!("  stored {}", &voter::hex(&h)[..8]);
                                    kprintln!("  'core judge {}' before it goes anywhere near a decision", &voter::hex(&h)[..8]);
                                }
                                Err(e) => kprintln!("  stored, but it is not a core: {}", e),
                            }
                        }
                    },
                },
                "judge" | "install" => {
                    let install = rest.starts_with("install");
                    // With one candidate and no hash, mean that one. Addresses
                    // here are sixty-four characters and printed as eight, so
                    // requiring one to be retyped for the overwhelmingly
                    // common case -- a machine that has written exactly one
                    // core -- is ceremony that only ever produces typos.
                    let picked = match w.next() {
                        Some(want) => find_core(want),
                        None => {
                            let all: alloc::vec::Vec<alloc::string::String> =
                                crate::sysbox::children(voter::ROOT)
                                    .into_iter()
                                    .filter(|n| n.len() == 64)
                                    .collect();
                            if all.len() == 1 { voter::unhex(&all[0]) } else { None }
                        }
                    };
                    match picked {
                        None => {
                            kprintln!("  usage: core judge|install <hash>");
                            kprintln!("  'core list' shows them; the hash may be shortened");
                        }
                        Some(h) => harness::core_report(&h, install),
                    }
                }
                // What the producer has to write with, at a stated filter.
                //
                // Takes the setting as an argument so every candidate can be
                // measured in one boot against one corpus. Recompiling per
                // setting would compare numbers from different machines and
                // call the difference an effect.
                //
                // Train slice only, and no verdict is computed here: choosing
                // the filter by what scores best on validation would be
                // fitting the slice the judges measure on, which is the one
                // thing this whole module is arranged to prevent.
                "cues" => {
                    let purity: u32 = w.next().and_then(|s| s.parse().ok()).unwrap_or(100);
                    let min_uses: u32 = w.next().and_then(|s| s.parse().ok()).unwrap_or(2);
                    let names: Option<alloc::vec::Vec<alloc::string::String>> =
                        crate::ai::with_engine(|e| {
                            (0..e.head.len())
                                .map(|i| alloc::string::String::from(e.head.name(i)))
                                .collect()
                        });
                    match names {
                        None => kprintln!("  {}", crate::ai::engine_refusal()),
                        Some(names) => {
                            let t = voter::cue_table_at(&names, purity, min_uses);
                            let mut classes: alloc::vec::Vec<usize> = alloc::vec::Vec::new();
                            for (_, c, _) in &t {
                                if !classes.contains(c) {
                                    classes.push(*c);
                                }
                            }
                            kprintln!(
                                "  purity {}%, support {}: {} cue(s) over {} of {} class(es)",
                                purity,
                                min_uses,
                                t.len(),
                                classes.len(),
                                names.len()
                            );
                            // The cues themselves, because the number alone
                            // cannot say whether loosening bought signal or
                            // filler. A table full of "the" is a bigger table
                            // and a worse one.
                            for c in classes.iter().take(8) {
                                let mut line = alloc::string::String::new();
                                for (word, owner, n) in t.iter().filter(|(_, o, _)| o == c).take(6) {
                                    if !line.is_empty() {
                                        line.push(' ');
                                    }
                                    let _ = owner;
                                    line.push_str(word);
                                    line.push('/');
                                    line.push_str(&alloc::format!("{}", n));
                                }
                                kprintln!("    {:8} {}", names[*c], line);
                            }
                            if classes.len() > 8 {
                                kprintln!("    ... and {} more class(es)", classes.len() - 8);
                            }
                        }
                    }
                }
                // What the cue pool could achieve if the machine chose from it
                // perfectly. The producer's ceiling, beside the judge's.
                "oracle" => {
                    let first = w.next().unwrap_or("");
                    // `core oracle contested` measures the pool the producer
                    // actually draws on now; the numeric form measures the old
                    // class-exclusive pool, which is kept precisely so the two
                    // can be put side by side on one slice.
                    let contested = first == "contested";
                    let purity: u32 = first.parse().unwrap_or(100);
                    let min_uses: u32 = w.next().and_then(|s| s.parse().ok()).unwrap_or(2);
                    let names: Option<alloc::vec::Vec<alloc::string::String>> =
                        crate::ai::with_engine(|e| {
                            (0..e.head.len())
                                .map(|i| alloc::string::String::from(e.head.name(i)))
                                .collect()
                        });
                    let names_for_best = names.clone().unwrap_or_default();
                    let out = names.and_then(|names| {
                        crate::ai::with_engine(|e| {
                            if contested {
                                let t = harness::contested_cues(e, &names);
                                kprintln!("  contested pool: {} cue(s)", t.len());
                                harness::cue_oracle_on(e, &t)
                            } else {
                                harness::cue_oracle(e, &names, purity, min_uses)
                            }
                        })
                    });
                    match out {
                        None => kprintln!("  {}", crate::ai::engine_refusal()),
                        Some(Err(e)) => kprintln!("  {}", e),
                        Some(Ok(v)) => {
                            kprintln!(
                                "  purity {}%, support {}: {} cue(s)",
                                purity, min_uses, v.cues
                            );
                            kprintln!("  {} usable, {} harmful, {} inert", v.usable, v.harmful, v.inert);
                            kprintln!(
                                "  best single rule: '{}' -> {} fixes {} breaks {}",
                                v.best,
                                names_for_best
                                    .get(v.best_class)
                                    .map(|s| s.as_str())
                                    .unwrap_or("?"),
                                v.best_fixed,
                                v.best_broke
                            );
                            let need = crate::ai::godel::clean_fixes_needed();
                            console::set_color(if v.reach >= need { LTGREEN } else { YELLOW });
                            kprintln!(
                                "  {} item(s) repairable by some rule in the pool ({} needed)",
                                v.reach, need
                            );
                            console::set_color(LTGRAY);
                        }
                    }
                }
                // Where a routing decision's time actually goes.
                "bench" => {
                    console::set_color(YELLOW);
                    kprintln!("[aiksi]");
                    console::set_color(LTGRAY);
                    crate::aiksi::bench();
                    console::set_color(YELLOW);
                    kprintln!("[vote]");
                    console::set_color(LTGRAY);
                    voter::bench();
                }
                // How much room a core has here, asked without one.
                //
                // The first question, and until now an unaskable one. A core
                // only matters where the two counters disagree, so a slice
                // where they mostly agree has nothing for any core to win --
                // and that is a fact about the corpus and the judge, not about
                // anything the machine might write.
                "prize" | "room" => {
                    match crate::ai::with_engine(|e| {
                        harness::core_census(e, harness::VALIDATION)
                    }) {
                        None => kprintln!("  {}", crate::ai::engine_refusal()),
                        Some(Err(e)) => kprintln!("  {}", e),
                        Some(Ok(v)) => {
                            let need = crate::ai::godel::clean_fixes_needed();
                            kprintln!("  {} validation item(s) judged", v.n);
                            kprintln!("  {} contested -- the two counters disagree", v.contested);
                            kprintln!("  {} recoverable -- one of them is right", v.recoverable);
                            kprintln!("  {} within reach -- and the probe is wrong", v.prize);
                            console::set_color(if v.prize >= need { LTGREEN } else { YELLOW });
                            kprintln!("  J1 needs {} clean repair(s)", need);
                            if v.prize < need {
                                kprintln!("  so no core can pass on this slice, however well written");
                                console::set_color(LTGRAY);
                                kprintln!("  a core seconds one counter against the other; it cannot");
                                kprintln!("  answer where they already agree. more room comes from a");
                                kprintln!("  wider validation slice or a rule that lets a core speak");
                                kprintln!("  where they agree -- both are changes to the judged system");
                            }
                            console::set_color(LTGRAY);
                        }
                    }
                }
                // The machine writes one.
                //
                // Printed rather than judged, and deliberately two steps: the
                // thesis of this whole module is that a core is a rule a
                // person can argue with, and that is worth nothing if the
                // first time anybody sees it is in a ledger line saying it was
                // adopted. `core trial` is the next step and it is the
                // operator's to take -- the night loop takes it unattended,
                // which is what the judges are for.
                "author" => match crate::ai::godel::write_core() {
                    None => {
                        kprintln!("  nothing written");
                        kprintln!("  needs a model, a training corpus with cues to draw on,");
                        kprintln!("  and a decode that commits -- 'godel status' and 'model' say which is missing");
                    }
                    Some(h) => {
                        kprintln!("  wrote {}", &voter::hex(&h)[..8]);
                        if let Some(src) = crate::sysbox::read_blob(&{
                            let mut p = alloc::string::String::from(voter::ROOT);
                            p.push('/');
                            p.push_str(&voter::hex(&h));
                            p
                        }) {
                            console::set_color(LTGRAY);
                            for line in alloc::string::String::from_utf8_lossy(&src).lines() {
                                kprintln!("    {}", line);
                            }
                        }
                        console::set_color(YELLOW);
                        kprintln!("  'core trial {}' to judge it and record what happened", &voter::hex(&h)[..8]);
                        console::set_color(LTGRAY);
                    }
                },
                // Judge it *and* keep a record of what happened.
                //
                // `core judge` prints a verdict and forgets it; `core install`
                // changes the mind and leaves nothing to undo it with. This is
                // the same three judges through `godel`, so the core gets a
                // node in the lineage, a line in the ledger, and a
                // `godel rollback` that puts the previous one back.
                "trial" => {
                    let picked = match w.next() {
                        Some(want) => find_core(want),
                        None => {
                            let all: alloc::vec::Vec<alloc::string::String> =
                                crate::sysbox::children(voter::ROOT)
                                    .into_iter()
                                    .filter(|n| n.len() == 64)
                                    .collect();
                            if all.len() == 1 { voter::unhex(&all[0]) } else { None }
                        }
                    };
                    match picked {
                        None => kprintln!("  usage: core trial <hash>"),
                        Some(h) => {
                            // Through the dispatcher, so this leaves the same
                            // marker the night loop reads. Judging a core here
                            // and having the machine judge it again unprompted
                            // at 3am is the ledger recording one event twice.
                            let p = crate::ai::godel::Proposal::core(h);
                            let b = p.budget(0, 0);
                            match crate::ai::with_engine(|e| crate::ai::godel::run(e, &b, &p)) {
                                None => kprintln!("  {}", crate::ai::engine_refusal()),
                                Some(Err(why)) => kprintln!("  refused: {}", why.why()),
                                Some(Ok(c)) => {
                                    console::set_color(if c.adopted { LTGREEN } else { YELLOW });
                                    kprintln!(
                                        "  {} -- fixed {} broke {} chi {}",
                                        if c.adopted { "adopted" } else { "rejected" },
                                        c.fixed,
                                        c.broke,
                                        c.mcnemar
                                    );
                                    console::set_color(LTGRAY);
                                    kprintln!("  'godel ledger' for the line, 'godel rollback' to undo");
                                }
                            }
                        }
                    }
                }
                "off" => {
                    if voter::uninstall() {
                        kprintln!("  the written core is out of the decision path");
                    } else {
                        kprintln!("  none was installed");
                    }
                }
                other => kprintln!("  no such action: {}", other),
            }
        }
        // `redqueen [rounds] [budget]` -- one turn of the arms race.
        //
        // Neither half calls the engine, so this runs on a machine with no
        // model and holds nothing while it works.
        "redqueen" => {
            use crate::ai::redqueen;
            let mut rounds = 1usize;
            let mut budget = redqueen::BUDGET;
            let mut nth = 0usize;
            for w in rest.split_whitespace() {
                if let Ok(v) = w.parse::<usize>() {
                    if nth == 0 {
                        rounds = v.clamp(1, 64);
                    } else {
                        budget = v.clamp(1, 100_000);
                    }
                    nth += 1;
                }
            }
            // The library is read from the namespace rather than passed,
            // so a run picks up whatever the machine has already learned.
            let lib = redqueen::Lib::load();
            redqueen::report(rounds, &redqueen::Solver::with(budget, lib));
        }
        "godel" => {
            use crate::ai::godel;
            let mut words = rest.split_whitespace();
            match words.next().unwrap_or("") {
                "" | "status" => {
                    let (trials, adoptions, reads) = godel::counts();
                    let (used, cap, fresh) = godel::test_status();
                    console::set_color(YELLOW);
                    kprintln!("[godel]");
                    console::set_color(LTGRAY);
                    // The RTC hour is printed beside the window because they
                    // are compared directly and nothing here knows the offset
                    // between that clock and the wall. Under QEMU it is UTC;
                    // on a machine that dual-boots Windows it is usually local.
                    let (from, until) = godel::window();
                    kprintln!(
                        "  {}, quiet window {:02}:00-{:02}:00 by the rtc",
                        if godel::enabled() { "armed" } else { "off" },
                        from,
                        until
                    );
                    match godel::rtc_hour() {
                        Some(h) => kprintln!("  the rtc says hour {:02}  ('godel window <from> <until>' to align)", h),
                        None => kprintln!("  no rtc, so no window and no trials"),
                    }
                    match godel::quiet_now() {
                        Ok(h) => kprintln!("  eligible now (hour {}, no hardware input)", h),
                        Err(why) => kprintln!("  not eligible: {}", why),
                    }
                    kprintln!("  {} trial(s), {} adopted", trials, adoptions);
                    // The test slice is the one resource a self-improving loop
                    // spends without noticing, so its balance is status, not
                    // a footnote.
                    kprintln!(
                        "  test slice read {}/{} times{}",
                        used,
                        cap,
                        if fresh { "" } else { "  -- any test figure is now stale" }
                    );
                    let _ = reads;
                    let line = godel::lineage(8);
                    match godel::head() {
                        None => kprintln!("  head: none (the frozen model is the variant)"),
                        Some(_) => {
                            kprintln!("  lineage, newest first:");
                            for (h, a) in line.iter() {
                                kprintln!(
                                    "    {}  adapter {}",
                                    godel::short_hex(h),
                                    a.map(|x| godel::short_hex(&x))
                                        .unwrap_or(alloc::string::String::from("none"))
                                );
                            }
                        }
                    }
                }
                "now" => {
                    // Forced, so the quiet window does not apply: the operator
                    // asking for a trial *is* the consent the window stands in
                    // for the rest of the time.
                    let mut b = crate::ai::train::Budget::default();
                    for w in words.clone() {
                        if let Ok(v) = w.parse::<usize>() {
                            b.examples = v;
                        }
                    }
                    godel::report_trial(&b);
                }
                // `godel judge <bar>` -- drive the criterion axis by hand.
                // The one axis with no operator path until now, which is most
                // of why it went so long unable to adopt anything.
                "judge" => {
                    let mut bar = None;
                    let mut b = crate::ai::train::Budget::default();
                    let mut nth = 0usize;
                    for w in words.clone() {
                        if let Ok(v) = w.parse::<f32>() {
                            if nth == 0 {
                                bar = Some(v);
                                nth += 1;
                            } else if let Ok(n) = w.parse::<usize>() {
                                b.examples = n;
                            }
                        }
                    }
                    match bar {
                        Some(v) => godel::report_judge(v, &b),
                        None => kprintln!("  usage: godel judge <bar> [examples]"),
                    }
                }
                // `godel source` -- the next constant worth proposing, and
                // the patch it stands for.
                //
                // The one axis with no verdict on this side. The kernel cannot
                // compile, so this writes the patch and marks the point; what
                // says whether the change was any good is a rail comparison on
                // a machine that built both, which is `tools/rails.py`.
                "source" => match godel::next_source() {
                    None => kprintln!(
                        "  every declared constant has been proposed -- 'godel forget' walks them again"
                    ),
                    Some(p) => {
                        let crate::ai::godel::ProposalKind::Source(ki, vi) = p.kind else {
                            kprintln!("  not a source point");
                            return;
                        };
                        match crate::ai::knob::at(ki as usize, vi as usize) {
                            None => kprintln!("  this kernel does not have that knob"),
                            Some((k, v)) => {
                                console::set_color(YELLOW);
                                kprintln!("[godel] source");
                                console::set_color(LTGRAY);
                                kprintln!("  {} {} = {} (was {})", k.file, k.symbol, v, k.now);
                                kprintln!("  {}", k.about);
                                kprintln!("  claims to move {}", k.rail);
                                match godel::propose_source(&p) {
                                    Err(why) => kprintln!("  refused: {}", why),
                                    Ok(path) => {
                                        kprintln!("  {}", path);
                                        kprintln!("  nothing here can build it.");
                                        kprintln!("  'knob.py apply' does, and 'rails.py judge' says whether it helped");
                                    }
                                }
                            }
                        }
                    }
                },
                // `godel push [--dry]` -- carry a proposal out of the machine.
                //
                // **The outward half, and the one place a credential is the
                // only thing missing.** Everything before this point the
                // machine can do alone: it picks a point, writes a patch,
                // marks it. What it cannot do is reach anything that compiles.
                //
                // `--dry` prints exactly what would be sent and sends nothing,
                // which is not a courtesy -- it is how the whole loop is
                // testable on one machine with no account anywhere, and it is
                // the difference between a transport that was built and one
                // that was described. The body it prints is the body it would
                // put on the wire, from the same function.
                "push" => {
                    let dry = words.clone().any(|w| w == "--dry");
                    let Some(p) = godel::next_pushable() else {
                        kprintln!("  the outbox is empty -- 'godel source' writes one");
                        return;
                    };
                    let env = match godel::envelope(&p) {
                        Err(why) => {
                            kprintln!("  {}", why);
                            return;
                        }
                        Ok(e) => e,
                    };
                    console::set_color(YELLOW);
                    kprintln!("[godel] push{}", if dry { " --dry" } else { "" });
                    console::set_color(LTGRAY);
                    for line in env.lines() {
                        kprintln!("  | {}", line);
                    }
                    if dry {
                        kprintln!("  nothing was sent");
                        return;
                    }
                    let url = match crate::update::channel::outbox_endpoint() {
                        Err(e) => {
                            kprintln!("  {}", e);
                            kprintln!("  'godel push --dry' shows what would go, with no source set");
                            return;
                        }
                        Ok(u) => u,
                    };
                    let Some(code) = crate::update::channel::code() else {
                        kprintln!("  no device code -- 'update link <code>' first");
                        kprintln!("  'godel push --dry' shows what would go, without one");
                        return;
                    };
                    kprintln!("  telling {}{}", url.host, url.path);
                    match crate::update::fetch::post_with(
                        &url,
                        "the proposal",
                        30_000,
                        &code,
                        env.as_bytes(),
                    ) {
                        Err(e) => {
                            console::set_color(LTRED);
                            kprintln!("  {}", e);
                            console::set_color(LTGRAY);
                        }
                        Ok(body) => {
                            console::set_color(LTGREEN);
                            kprintln!(
                                "  accepted, {} B back: {}",
                                body.len(),
                                core::str::from_utf8(&body).unwrap_or("(not text)").trim()
                            );
                            console::set_color(LTGRAY);
                            godel::mark_pushed(&p);
                            kprintln!("  'godel verdicts' asks what came of it");
                        }
                    }
                }
                // `godel verdict <path>` -- file what came back.
                //
                // From the namespace rather than from the network, because
                // that is the half that can be driven on one machine: a
                // verdict signed with the update key, carried in by any of the
                // ways bytes get in, and filed. The network form is the same
                // call with a different source of the blob.
                // The verb `godel push`'s own output has named since the
                // day it shipped, existing at last. `--again` re-asks for
                // verdicts already served once -- the recovery for a fetch
                // that filed nothing because the boot died under it.
                "verdicts" => {
                    let again = words.clone().any(|w| w == "--again");
                    console::set_color(YELLOW);
                    kprintln!("[godel] verdicts{}", if again { " --again" } else { "" });
                    console::set_color(LTGRAY);
                    let (filed, skipped, stop) = godel::poll_verdicts(again);
                    if filed == 0 && skipped == 0 && stop.is_none() {
                        kprintln!("  the mailbox is empty");
                    }
                    if filed > 0 {
                        kprintln!("  filed {}, each verified before it was parsed", filed);
                    }
                    if skipped > 0 {
                        kprintln!("  skipped {} already in the inbox", skipped);
                    }
                    if let Some(why) = stop {
                        kprintln!("  stopped: {}", why);
                    }
                }

                "verdict" => {
                    // `words` is already past the sub-verb; `rest` is not.
                    let path = words.next().unwrap_or("").trim();
                    if path.is_empty() {
                        kprintln!("  usage: godel verdict <path to a signed verdict>");
                        return;
                    }
                    let Some(blob) = crate::sysbox::read_blob(path) else {
                        kprintln!("  no such blob: {}", path);
                        return;
                    };
                    match godel::file_verdict(&blob) {
                        Err(why) => {
                            console::set_color(LTRED);
                            kprintln!("  refused: {}", why);
                            console::set_color(LTGRAY);
                        }
                        Ok(v) => {
                            console::set_color(if v.adopted { LTGREEN } else { YELLOW });
                            kprintln!(
                                "  {} moved {} on {} -- {}",
                                godel::short_hex(&v.point),
                                v.moved,
                                v.rail,
                                v.why
                            );
                            console::set_color(LTGRAY);
                            kprintln!(
                                "  {}, and the ledger says so",
                                if v.adopted { "adopted upstream" } else { "not adopted" }
                            );
                        }
                    }
                }
                // `godel lib` -- judge the next queued library candidate.
                //
                // The operator path this axis never had, and the omission was
                // not cosmetic: it was reachable only from the nightly
                // rotation, which is four ranked axes away on most nights and
                // needs the quiet window, so `trial_lib` had never been driven
                // end to end by anybody. It was judging and then discarding
                // its own verdict -- no node, no head, no ledger line -- and
                // that survived precisely because nothing could run it and
                // look. The same argument `godel judge` made for itself.
                "lib" => {
                    match godel::next_lib() {
                        None => kprintln!(
                            "  nothing queued that has not been judged -- 'redqueen' offers more"
                        ),
                        Some(p) => {
                            // Through the dispatcher, so this leaves the same
                            // marker the night loop reads and the night does
                            // not re-judge what an operator has just judged.
                            let b = p.budget(0, 0);
                            match crate::ai::with_engine(|e| godel::run(e, &b, &p)) {
                                None => kprintln!("  {}", crate::ai::engine_refusal()),
                                Some(Err(why)) => kprintln!("  refused: {}", why.why()),
                                Some(Ok(c)) => {
                                    console::set_color(if c.adopted { LTGREEN } else { YELLOW });
                                    kprintln!(
                                        "  {} -- fixed {} broke {} chi {}",
                                        if c.adopted { "adopted" } else { "rejected" },
                                        c.fixed,
                                        c.broke,
                                        c.mcnemar
                                    );
                                    console::set_color(LTGRAY);
                                    kprintln!(
                                        "  'godel ledger' for the line, 'godel rollback' to undo"
                                    );
                                }
                            }
                        }
                    }
                }
                // `godel acquire` -- whether the ledger is long enough to fit
                // an acquisition function, and whether the fitted one beats
                // the heuristic it would replace.
                "acquire" => {
                    let r = crate::ai::acquire::replay_ledger();
                    console::set_color(YELLOW);
                    kprintln!("[godel] acquisition function");
                    console::set_color(LTGRAY);
                    kprintln!(
                        "  {} sample(s) in the ledger, {} needed before a fit",
                        r.samples,
                        crate::ai::acquire::MIN_SAMPLES
                    );
                    if r.judged == 0 {
                        kprintln!("  nothing judged yet -- the heuristic stands, and should");
                    } else {
                        let (won, why) = r.verdict();
                        kprintln!(
                            "  {} judged: fitted closer on {}, heuristic on {}",
                            r.judged,
                            r.learned_closer,
                            r.laplace_closer
                        );
                        kprintln!(
                            "  squared error {} against {}",
                            (r.learned_err * 100.0) as u32 as f32 / 100.0,
                            (r.laplace_err * 100.0) as u32 as f32 / 100.0
                        );
                        if won {
                            console::set_color(LTGREEN);
                            kprintln!("  the fitted estimator is better calibrated -- {}", why);
                        } else {
                            kprintln!("  keeping the heuristic -- {}", why);
                        }
                        console::set_color(LTGRAY);
                    }
                }
                // `godel drift` -- how far the current criterion has moved from
                // the one the machine started with, recomputed from the ledger
                // rather than from a second stream that could fall out of step.
                "drift" => {
                    let d = godel::drift();
                    let considered = d.agree + d.looser + d.stricter;
                    console::set_color(YELLOW);
                    kprintln!("[godel] criterion drift");
                    console::set_color(LTGRAY);
                    if considered == 0 {
                        kprintln!("  no judged variants in the ledger yet");
                    } else {
                        kprintln!(
                            "  founding bar {}, in force now {}",
                            (d.founding_bar * 100.0) as u32 as f32 / 100.0,
                            (d.current_bar * 100.0) as u32 as f32 / 100.0
                        );
                        kprintln!(
                            "  {} verdict(s): {} agree, {} looser, {} stricter",
                            considered,
                            d.agree,
                            d.looser,
                            d.stricter
                        );
                        if d.looser > 0 {
                            console::set_color(LTRED);
                            kprintln!(
                                "  {} adopted under the current bar the founding one refused",
                                d.looser
                            );
                            console::set_color(LTGRAY);
                        } else {
                            kprintln!("  nothing adopted now that the founding bar would refuse");
                        }
                    }
                    let pt = d.pred_total();
                    if pt > 0 {
                        kprintln!(
                            "  prediction: {} of {} outcomes matched training-set gain",
                            d.pred_right(),
                            pt
                        );
                    }
                }
                // The whole apparatus in one command: a generation trained
                // against one set of cached features, bred, filed, and the
                // best of it put in front of the same judge the nightly loop
                // uses.
                "storm" => {
                    // `godel storm [points] [examples]`. Examples is bounded
                    // and not "all" by default, which the first run of this
                    // command found the hard way: `prepare` over the whole
                    // corpus is about twenty-two minutes under WHPX, so a
                    // storm that defaulted to it could not finish inside any
                    // harness timeout and printed nothing at all. A command
                    // somebody types has to answer.
                    let mut b = crate::ai::train::Budget::default();
                    let mut points = 8usize;
                    let mut nth = 0usize;
                    for w in words.clone() {
                        if let Ok(v) = w.parse::<usize>() {
                            if nth == 0 {
                                points = v;
                            } else {
                                b.examples = v;
                            }
                            nth += 1;
                        }
                    }
                    if b.examples == 0 {
                        b.examples = 64;
                    }
                    kprintln!(
                        "  {} point(s) over {} example(s) -- one prepare, then no forward passes",
                        points, b.examples
                    );
                    match crate::ai::with_engine(|e| godel::storm(e, &b, points)) {
                        Some(Ok(r)) => {
                            console::set_color(YELLOW);
                            kprintln!(
                                "[storm]  {} trained, {} descendant(s) of the incumbent, {} chimera(s) bred",
                                r.trained, r.descendants, r.chimeras
                            );
                            console::set_color(LTGRAY);
                            kprintln!(
                                "         archive: {} cell(s) lit; best validation {}%",
                                r.lit,
                                (r.best * 100.0) as u32
                            );
                            // The elite's own address, read back from the cell
                            // that holds it -- the thing the archive stored all
                            // along and nothing ever asked for.
                            if let Some(e) = godel::best_elite() {
                                kprintln!(
                                    "         top elite {} at {}%",
                                    godel::short_hex(&e.variant),
                                    (e.score * 100.0) as u32
                                );
                            }
                            // **Said plainly, because this line claimed an
                            // adoption that never happened.** It read "the
                            // best was accepted" off a field `storm` computes
                            // and acts on nowhere: there is no `set_head`, no
                            // ledger line and no `TRIALS` increment in the
                            // whole function. A storm fills the archive; a
                            // trial is what takes something up.
                            kprintln!(
                                "         tribunal: the best {} the bar -- {}",
                                if r.cleared_bar { "would clear" } else { "does not clear" },
                                r.verdict
                            );
                            kprintln!(
                                "         nothing was adopted -- the archive is what a storm \
                                 produces; `godel now` is what adopts"
                            );
                        }
                        Some(Err(why)) => kprintln!("  no storm: {}", why.why()),
                        // The mind is mid-thought and holds the engine. Not an
                        // error, and not a storm either.
                        None => kprintln!("  the engine is claimed -- try again when the mind is idle"),
                    }
                }
                // What the loop has left to try, which is the question the
                // status line could not answer before there was a search.
                "space" => {
                    let (seen, all) = godel::explored();
                    kprintln!("  {} of {} point(s) tried", seen, all);
                    match godel::frontier() {
                        Some(p) => kprintln!(
                            "  next: lr {}, rank {}, alpha {}, epochs {}, rule {}",
                            p.lr, p.rank, p.alpha, p.epochs, p.rule
                        ),
                        None => {
                            kprintln!("  the grid is spent -- every point has been trained and judged");
                            kprintln!("  from here the night loop composes a core instead, which is");
                            kprintln!("  a space it writes rather than one it was given");
                            kprintln!("  'core author' to see one now; 'godel forget' re-walks the grid");
                        }
                    }
                }
                // Judge a routing rule on calibration.
                //
                // The one axis where accuracy is the wrong judge: what a rule
                // moves is how much better the council's confident answers are
                // than its unconfident ones, and J1 as written would veto a
                // trade of a point of accuracy for a much sharper signal.
                "rule" => {
                    let want = words.next().unwrap_or("");
                    let picked = match want {
                        "probe" => Some(0u8),
                        "majority" => Some(1),
                        "lexical" => Some(2),
                        "withcore" => Some(3),
                        _ => None,
                    };
                    match picked {
                        None => {
                            kprintln!("  usage: godel rule probe|majority|lexical|withcore");
                            kprintln!("  in force: {}", crate::ai::harness::rule_in_force().name());
                        }
                        Some(r) => {
                            let p = godel::Proposal::config(r);
                            let b = p.budget(0, 0);
                            match crate::ai::with_engine(|e| godel::run(e, &b, &p)) {
                                None => kprintln!("  {}", crate::ai::engine_refusal()),
                                Some(Err(why)) => kprintln!("  refused: {}", why.why()),
                                Some(Ok(c)) => {
                                    console::set_color(if c.adopted { LTGREEN } else { YELLOW });
                                    kprintln!(
                                        "  {} -- {}",
                                        if c.adopted { "adopted" } else { "rejected" },
                                        c.j1_why
                                    );
                                    console::set_color(LTGRAY);
                                    kprintln!(
                                        "  accuracy: fixed {} broke {} chi {}",
                                        c.fixed, c.broke, c.mcnemar
                                    );
                                    kprintln!(
                                        "  confident on {} item(s), was {}",
                                        c.goals_held, c.goals_total
                                    );
                                    kprintln!("  J2 calibration {}", if c.j2 { "pass" } else { "VETO" });
                                }
                            }
                        }
                    }
                }
                // What the loop would try tonight, without trying it.
                "next" => {
                    let (boundary, slots) = godel::rotation();
                    kprintln!(
                        "  {} verdict(s) recorded, so the bar is {}",
                        godel::ledger_len(),
                        if boundary { "open to question tonight" } else { "frozen for this epoch" }
                    );
                    // What this body of evidence has left to spend, which is
                    // the one thing that can refuse a trial before any judge
                    // is asked.
                    let spent = godel::tests_spent();
                    match godel::effective_bar() {
                        None => {
                            console::set_color(LTRED);
                            kprintln!(
                                "  {} test(s) against this corpus, and its evidence is spent",
                                spent
                            );
                            console::set_color(LTGRAY);
                            kprintln!("  'teach' it something and the budget starts again");
                        }
                        Some(bar) => kprintln!(
                            "  {} test(s) against this corpus; the bar it pays is {} and {} clean repairs",
                            spent,
                            (bar * 100.0) as u32 as f32 / 100.0,
                            godel::clean_fixes_needed()
                        ),
                    }
                    for (i, (name, unc, has)) in slots.iter().enumerate() {
                        let mark = if i == 0 { "->" } else { "  " };
                        kprintln!(
                            "  {} {:8} surprise {}  {}",
                            mark,
                            name,
                            (unc * 100.0) as u32,
                            if *has { "has work" } else { "spent" }
                        );
                    }
                    kprintln!("     core     composes on demand, and is last regardless");
                    kprintln!("  it takes the most surprising axis that still has work");
                }
                "forget" => {
                    let n = godel::forget();
                    kprintln!("  {} marker(s) cleared -- the grid will be walked again", n);
                    kprintln!("  the nodes and the ledger are untouched, so a rediscovered");
                    kprintln!("  point lands on the hash it landed on before");
                }
                "ledger" => {
                    let n = words.next().and_then(|w| w.parse().ok()).unwrap_or(12);
                    let tail = godel::ledger_tail(n);
                    if tail.is_empty() {
                        kprintln!("  nothing recorded yet");
                    }
                    for l in tail.iter() {
                        kprintln!("  {}", l);
                    }
                }
                // Where the loop would grow from tonight, and why. Read-only:
                // `godel reconsider` is what acts on it.
                "clade" => {
                    let (mv, arms) = godel::clade_now();
                    let lines = godel::ledger_tail(usize::MAX);
                    // A machine with no ledger has one arm, which is the root,
                    // reading `0 of 0` with a draw beside it. Every word of
                    // that is true and together they read as a lineage that
                    // exists and has done nothing, with a decision made about
                    // it. Say which it is and stop: a report that pads a "no"
                    // with the shape of a "yes" is one somebody skims.
                    if crate::ai::clade::steps(&lines).is_empty() {
                        kprintln!("  no lineage yet -- nothing judged, so nothing to choose between");
                        kprintln!("  the first adoption makes a node; the second makes a choice");
                        return;
                    }
                    let here = arms.first().map(|a| a.node).unwrap_or(0);
                    let seed = crate::ai::clade::seed_of(lines.len(), here);
                    for a in arms.iter() {
                        let d = (crate::ai::clade::draw_for(seed, a) * 1000.0) as u32;
                        kprintln!(
                            "  {}{:08x}  clade {} of {} adopted   draw 0.{:03}",
                            if a.back == 0 { "head " } else { "back " },
                            a.node,
                            a.adoptions,
                            a.trials,
                            d
                        );
                    }
                    match mv {
                        crate::ai::clade::Move::Stay => {
                            kprintln!("  the head won its own draw, so tonight grows from here")
                        }
                        crate::ai::clade::Move::Back(n) => kprintln!(
                            "  an ancestor {} back won -- 'godel reconsider' goes there",
                            n
                        ),
                    }
                    kprintln!(
                        "  the draw is seeded from the ledger's length and the head, so"
                    );
                    kprintln!("  a later reader with this ledger reaches the same node");
                }
                "reconsider" => match crate::ai::with_engine(|e| godel::reconsider(e)) {
                    None => kprintln!("  no engine, or another task holds it"),
                    Some(godel::Reconsidered::Stayed) => {
                        kprintln!("  staying -- the head's own clade won the draw")
                    }
                    Some(godel::Reconsidered::Rebased(h)) => {
                        kprintln!("  nothing was decided: the head did not describe the mind");
                        match h {
                            None => kprintln!("  that is running, so it now names the frozen model"),
                            Some(h) => kprintln!(
                                "  that is running, so it now names {}",
                                godel::short_hex(&h)
                            ),
                        }
                        kprintln!("  'godel clade' again to draw against what is actually here");
                    }
                    Some(godel::Reconsidered::Went(n, None)) => {
                        kprintln!("  went back {} to the frozen model", n)
                    }
                    Some(godel::Reconsidered::Went(n, Some(h))) => {
                        kprintln!("  went back {}, head is now {}", n, godel::short_hex(&h))
                    }
                    Some(godel::Reconsidered::Stuck(done, why)) => kprintln!(
                        "  went back {} and then stopped: {}",
                        done, why
                    ),
                },
                "rollback" => match crate::ai::with_engine(|e| godel::rollback(e)) {
                    None => kprintln!("  no engine, or another task holds it"),
                    Some(Err(why)) => kprintln!("  cannot roll back: {}", why),
                    Some(Ok(None)) => kprintln!("  back to the frozen model"),
                    Some(Ok(Some(h))) => kprintln!("  head is now {}", godel::short_hex(&h)),
                },
                "window" => {
                    let f = words.next().and_then(|w| w.parse::<u8>().ok());
                    let u = words.next().and_then(|w| w.parse::<u8>().ok());
                    match (f, u) {
                        (Some(f), Some(u)) if godel::set_window(f, u) => {
                            kprintln!("  quiet window is now {:02}:00-{:02}:00 by the rtc", f, u)
                        }
                        _ => kprintln!("  usage: godel window <from-hour> <until-hour>   (0-23)"),
                    }
                }
                "on" => {
                    godel::set_enabled(true);
                    kprintln!("  armed -- trials may run inside the quiet window");
                }
                "off" => {
                    godel::set_enabled(false);
                    kprintln!("  off -- nothing will change itself");
                }
                _ => kprintln!("  usage: godel [status|now [n]|ledger [n]|clade|reconsider|window <f> <u>|rollback|on|off]"),
            }
        }
        "adapter" => {
            const DEFAULT: &str = "/ai/adapter.bin";
            let mut words = rest.split_whitespace();
            let verb = words.next().unwrap_or("");
            let path = words.next().unwrap_or(DEFAULT);
            match verb {
                "save" => match crate::ai::with_engine(|e| e.model.save_adapters(path)) {
                    None => kprintln!("  no engine, or another task holds it"),
                    Some(None) => kprintln!("  nothing attached to save"),
                    Some(Some(n)) => {
                        kprintln!("  {} bytes -> {}", n, path);
                        kprintln!("  'snap' versions it like anything else here");
                    }
                },
                "load" => {
                    let blob = crate::sysbox::read_blob(path);
                    match blob {
                        None => kprintln!("  no such file: {}", path),
                        Some(b) => match crate::ai::with_engine(|e| e.model.load_adapters(&b)) {
                            None => kprintln!("  no engine, or another task holds it"),
                            Some(Err(e)) => {
                                kprintln!("  {}: {:?} -- nothing attached", path, e)
                            }
                            Some(Ok(n)) => {
                                kprintln!("  {} site(s) attached from {}", n, path);
                                // Addressable, even though nobody judged it.
                                //
                                // `deeptrain` used to be the other way an
                                // unrecorded adapter reached the live model
                                // and it goes through the judges now; this is
                                // the one that is left, and it has the same
                                // failure if left alone -- the lineage's
                                // account of the mind is silently wrong until
                                // some later trial notices, and `rollback` has
                                // nothing to step back to. The node carries
                                // the honest outside-arrival zeros.
                                let noted =
                                    crate::ai::with_engine(crate::ai::godel::record_current);
                                match noted.flatten() {
                                    Some(h) => kprintln!(
                                        "  unjudged, recorded as {} -- 'godel rollback' steps back over it",
                                        &crate::ai::godel::short_hex(&h)[..8]
                                    ),
                                    None => {}
                                }
                            }
                        },
                    }
                }
                "off" | "detach" => match crate::ai::with_engine(|e| e.model.detach_adapters()) {
                    None => kprintln!("  no engine, or another task holds it"),
                    Some(None) => kprintln!("  nothing was attached"),
                    Some(Some(_)) => kprintln!("  detached -- the frozen model is what runs now"),
                },
                "" | "status" => match crate::ai::with_engine(|e| {
                    e.model.adapters.as_ref().map(|a| {
                        let sites = a.qkv.iter().flatten().filter(|s| s.is_some()).count()
                            + a.cls.is_some() as usize;
                        (a.r, a.alpha, sites, a.resident_bytes())
                    })
                }) {
                    None => kprintln!("  no engine, or another task holds it"),
                    Some(None) => kprintln!("  none attached ('train adapter', or 'adapter load')"),
                    Some(Some((r, alpha, sites, bytes))) => {
                        kprintln!("  rank {}, alpha {}, {} site(s), {} KiB resident", r, alpha as u32, sites, bytes / 1024);
                    }
                },
                _ => kprintln!("  usage: adapter [status|save|load|off] [path]"),
            }
        }
        // The paired comparison the mix axis would rest on, over one prepare.
        "mixbench" => {
            let n: usize = rest.split_whitespace().next().and_then(|w| w.parse().ok()).unwrap_or(96);
            if !crate::ai::train::hardware_ok() {
                kprintln!("  the trainer needs AVX2 and FMA; add -cpu max under QEMU");
                return;
            }
            match crate::ai::with_engine(|e| {
                crate::ai::harness::mix_bench(e, n, &[0.25, 0.5, 0.75, 1.0])
            }) {
                Some(()) => {}
                None => kprintln!("  {}", crate::ai::engine_refusal()),
            }
        }
        "train" => {
            // Two trainers behind one verb, told apart by the first word.
            // `train [epochs]` is the linear probe's head, unchanged; `train
            // adapter ...` is the QDoRA run against the model's own
            // classifier. Dispatched inside the arm rather than as a second
            // guarded arm, because a guard placed after the arms it guards is
            // unreachable and this file has already paid for that once.
            let mut words = rest.split_whitespace();
            match words.next() {
                Some("adapter") => {
                    let mut b = crate::ai::train::Budget::default();
                    let mut bad: Option<&str> = None;
                    while let Some(flag) = words.next() {
                        let value = words.next().unwrap_or("");
                        match (flag, value.parse::<u64>()) {
                            ("-e", Ok(v)) => b.epochs = v as usize,
                            ("-n", Ok(v)) => b.examples = v as usize,
                            ("-ms", Ok(v)) => b.millis = v,
                            ("-r", Ok(v)) => b.rank = v as usize,
                            ("-lr", _) => match value.parse::<f32>() {
                                Ok(v) => b.lr = v,
                                Err(_) => bad = Some(value),
                            },
                            // How much of the objective the outcome reward
                            // carries. Zero is the default and takes the
                            // objective this trainer has always used.
                            ("-mix", _) => match value.parse::<f32>() {
                                Ok(v) if (0.0..=1.0).contains(&v) => b.mix = v,
                                _ => bad = Some(value),
                            },
                            _ => bad = Some(flag),
                        }
                    }
                    match bad {
                        Some(w) => {
                            kprintln!("  unrecognised: {}", w);
                            kprintln!("  usage: train adapter [-e epochs] [-n examples] [-ms budget] [-r rank] [-lr rate] [-mix lambda]");
                        }
                        None => crate::ai::harness::adapter_train_report(&b),
                    }
                }
                _ => {
                    let epochs: usize = rest.split_whitespace().next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(20);
                    crate::ai::harness::train_report(epochs);
                }
            }
        }
        "think" => {
            if rest.is_empty() {
                kprintln!("  usage: think <prompt>   (runs in the background)");
            } else if crate::ai::agent_busy() {
                kprintln!("  an agent episode is running -- 'think' waits");
            } else if crate::ai::think(rest) {
                kprintln!("  queued -- the shell stays yours while it runs");
            } else {
                kprintln!("  a request is already pending");
            }
        }
        "volume" | "vol" => volume_verb(rest.trim()),
        "voice" => match rest.trim() {
            "on" => {
                crate::voice::set_on(true);
                kprintln!("  replies are spoken now");
            }
            "off" => {
                crate::voice::set_on(false);
                kprintln!("  quiet");
            }
            "stop" | "hush" => crate::voice::hush(),
            r if r == "volume" || r.starts_with("volume ") => volume_verb(r[6..].trim()),
            "" => kprintln!("  {}", crate::voice::status()),
            "model" => kprintln!("  {}", crate::voice::neural::status()),
            r if r.starts_with("say ") => {
                // The headless way to hear it: the queue, as a reply would
                // take, whatever `voice on` says.
                let n = crate::voice::say(r[4..].trim());
                kprintln!("  {} sentence(s) queued", n);
            }
            r if r.starts_with("verify ") => {
                // The neural voice against the host's reference pass,
                // stage by stage; the path is a GLADOSV1 dump from
                // `tools/kokoro.py --dump`.
                for line in crate::voice::neural::verify(r[7..].trim()) {
                    kprintln!("  {}", line);
                }
            }
            _ => kprintln!("  usage: voice [on|off|stop|volume [0-100|up|down|mute]|model|say <text>|verify <dump>]"),
        },
        "brain" => {
            // The connectome: what it is, what it reads, and a way to drive
            // it by hand -- the headless test, for the reason `linux feed`
            // exists.
            let w: alloc::vec::Vec<&str> = rest.split_whitespace().collect();
            match w.as_slice() {
                [] => {
                    for line in crate::brain::report() {
                        kprintln!("{}", line);
                    }
                }
                ["pace", n] => match n.parse::<u64>() {
                    Ok(p) if (1..=100).contains(&p) => {
                        crate::brain::set_pace(p);
                        kprintln!("  the brain may use {}% of a core", p);
                    }
                    _ => kprintln!("  pace wants a percent of one core, 1..100"),
                },
                ["sleep"] => {
                    crate::brain::request_sleep(true);
                    kprintln!("  it will rest at the next second -- touch or speech wakes it");
                }
                ["wake"] => {
                    crate::brain::request_sleep(false);
                    kprintln!("  waking");
                }
                ["on"] => crate::brain::set_on(true),
                ["off"] => crate::brain::set_on(false),
                ["poke", sense] | ["poke", sense, _] => match crate::brain::Sense::parse(sense) {
                    Some(s) => {
                        let ms = w.get(2).and_then(|m| m.parse().ok()).unwrap_or(500u64).min(60_000);
                        crate::brain::stimulate(s, ms);
                        kprintln!("  driving {} for {} ms of brain time", s.name(), ms);
                    }
                    None => kprintln!("  senses: touch, hearing (voice), reward (food), pain (noxious), heat (thermal)"),
                },
                _ => kprintln!("  usage: brain [on|off|sleep|wake|pace <percent>|poke <sense> [ms]]"),
            }
        }
        "intent" => {
            // How far plain language typed at the prompt may reach.
            use crate::ai::intent::{self, Reach};
            match rest.split_whitespace().collect::<alloc::vec::Vec<_>>().as_slice() {
                [] => {
                    let r = match intent::reach() {
                        Reach::ReadOnly => "readonly -- tasks that would change things are described, not run",
                        Reach::Ask => "ask -- tasks that would change things are offered, and run on y",
                        Reach::Full => "full -- tasks run, mutating ones included",
                    };
                    kprintln!("  plain language: {}", r);
                    kprintln!("  operator-only commands are never reachable this way, at any setting");
                }
                ["trust", "readonly"] => intent::set_reach(Reach::ReadOnly),
                ["trust", "ask"] => intent::set_reach(Reach::Ask),
                ["trust", "full"] => intent::set_reach(Reach::Full),
                ["rescue", "on"] => intent::set_rescue(true),
                ["rescue", "off"] => intent::set_rescue(false),
                _ => kprintln!("  usage: intent [trust readonly|ask|full] [rescue on|off]"),
            }
        }
        "agent" => {
            // `agent [-n steps] [--trust full] goal words...` -- flags first,
            // the goal verbatim after them. Read-only by default: the grammar
            // the loop decodes under simply does not contain the mutating
            // applets unless full trust is asked for by name.
            if rest.trim() == "stop" {
                kprintln!("  {}", crate::ai::agent::request_abort());
                return;
            }
            if rest.trim() == "queue" {
                let q = crate::ai::agent::queued();
                if let Some(what) = crate::ai::agent::doing() {
                    kprintln!("  now: {}", what);
                }
                if q.is_empty() {
                    kprintln!("  nothing waiting");
                }
                for (i, line) in q.iter().enumerate() {
                    kprintln!("  {}. {}", i + 1, line);
                }
                return;
            }
            // What the machine watched its own episodes do. Validity and
            // progress, and never whether the goal was met, because nothing
            // here can observe that.
            if rest.trim_start().starts_with("outcomes") {
                use crate::gfx::console::{self, LTGRAY, YELLOW};
                let n = rest.split_whitespace().nth(1)
                    .and_then(|w| w.parse().ok())
                    .unwrap_or(16);
                let rows = crate::ai::agent::outcomes(n);
                console::set_color(YELLOW);
                kprintln!("[agent outcomes]");
                console::set_color(LTGRAY);
                if rows.is_empty() {
                    kprintln!("  none recorded this boot");
                }
                for r in rows.iter() {
                    kprintln!("  {}", r);
                }
                kprintln!("  score is a stated convention, and nothing acts on it yet");
                return;
            }
            if rest.trim() == "skills" {
                let skills = crate::sysbox::skills();
                if skills.is_empty() {
                    kprintln!("  no skills in /ai/tools -- write one and 'run' it");
                } else {
                    for (name, desc) in skills {
                        kprintln!("  {} -- {}", name, desc);
                    }
                }
                return;
            }
            if let Some(name) = rest.trim().strip_prefix("learn") {
                let n = name.trim();
                match crate::ai::agent::learn(if n.is_empty() { None } else { Some(n) }) {
                    Ok(path) => {
                        kprintln!("  learned -> {}", path);
                        kprintln!("  'run {}' replays the procedure", path);
                    }
                    Err(why) => kprintln!("  {}", why),
                }
                return;
            }
            let mut max_steps = 6usize;
            let mut trust = crate::ai::harness::Trust::ReadOnly;
            let mut parts = rest.trim();
            loop {
                let mut w = parts.splitn(3, ' ');
                let flag = w.next().unwrap_or("");
                match flag {
                    "-n" => {
                        let v = w.next().unwrap_or("");
                        let tail = w.next().unwrap_or("");
                        match v.parse::<usize>() {
                            Ok(n) if n > 0 && n <= 32 => max_steps = n,
                            _ => {
                                kprintln!("  -n wants 1..32");
                                return;
                            }
                        }
                        parts = tail;
                    }
                    "--trust" => {
                        let v = w.next().unwrap_or("");
                        let tail = w.next().unwrap_or("");
                        if v == "full" {
                            trust = crate::ai::harness::Trust::Full;
                        } else {
                            kprintln!("  --trust wants 'full' (default is read-only)");
                            return;
                        }
                        parts = tail;
                    }
                    _ => break,
                }
            }
            // No longer refused while the mind thinks: an episode runs in the
            // agent context, with its own cache and holder, so the two do not
            // share anything that could collide.
            if !crate::sysbox::is_ready() {
                kprintln!("  no namespace to act on");
                return;
            }
            if parts.is_empty() {
                kprintln!(
                    "  usage: agent [-n steps] [--trust full] <goal>   (read-only unless told otherwise)"
                );
                return;
            }
            crate::ai::agent_run(parts, trust, max_steps);
        }
        "gen" => {
            // `gen -t 0 once upon a time` -- flags first, everything after is
            // the prompt verbatim, so it can contain spaces without quoting.
            let mut opts = crate::ai::GenOpts::default();
            let mut prompt = rest;
            loop {
                let mut it = prompt.splitn(3, ' ');
                let flag = it.next().unwrap_or("");
                if !matches!(flag, "-t" | "-p" | "-n") {
                    break;
                }
                let Some(value) = it.next() else { break };
                let tail = it.next().unwrap_or("");
                match flag {
                    "-t" => opts.temperature = value.parse().unwrap_or(opts.temperature),
                    "-p" => opts.topp = value.parse().unwrap_or(opts.topp),
                    _ => opts.steps = value.parse().unwrap_or(opts.steps),
                }
                prompt = tail.trim_start();
            }
            if prompt.is_empty() {
                prompt = "Once upon a time";
            }
            crate::ai::generate(prompt, &opts);
        }
        // Grouped rather than alphabetical: the list is long enough now that
        // finding a command matters more than enumerating them. Each group is
        // one subsystem, in the order you would meet them.
        "help" => {
            console::set_color(YELLOW);
            kprintln!("machine");
            console::set_color(WHITE);
            kprintln!("  mem uptime tasks cpu acpi pci video date reboot shutdown");
            kprintln!("  devices       every device, what it is, and what drives it");
            kprintln!("  fault         deliberately dereference null");
            kprintln!("  clear refresh echo <text>");
            kprintln!("  log [all|save]  everything printed since power-on; the console keeps one screen");
            kprintln!("  paint write [path] mines oracle agentlog   desktop programs; todo   the checklist");
            kprintln!("  typewriter    output pacing, in us per character");
            kprintln!("  font          every glyph this machine can draw");
            kprintln!("  battery       charge, state and time remaining");
            kprintln!("  power         temperature, frequency and the governor");
            kprintln!("  usb [hid]     the USB bus; 'usb hid' for keyboards and mice");
            kprintln!("  gpu           the display controllers, and whether one answers");
            kprintln!("  abstract      what repeats across the skills, and what naming it would save");
            kprintln!("  study [n]     learn one field then another; what the second cost the first");
            kprintln!("  study seq [n] the same with an adapter carried through: real forgetting");

            console::set_color(YELLOW);
            kprintln!("\nstorage");
            console::set_color(WHITE);
            kprintln!("  nvme disk     controller and namespace state");
            kprintln!("  store         init/unlock/test/log/rollback -- 'store' for the list");
            kprintln!("  autosnap      snapshot the namespace on every write");
            kprintln!("  fat           read a FAT16/32 volume: fat ls|cat <path>");
            kprintln!("  pkg           list/info/add/remove content-addressed packages");
            kprintln!("  edit <path>   modal editor ('vi' works too)");
            kprintln!("  update        check, download and stage a signed kernel image");

            console::set_color(YELLOW);
            kprintln!("\nnetwork");
            console::set_color(WHITE);
            kprintln!("  net           link, addresses, ARP and resolver cache");
            kprintln!("  dhcp          ask the network for all of it");
            kprintln!("  net ip <addr> [gw]    or set it by hand");
            kprintln!("  dns <name>    resolve a name");
            kprintln!("  ping <host> [count]");
            kprintln!("  tcp           connection state");
            kprintln!("  tcp connect <host> <port> | send <text> | recv | close");
            kprintln!("  http <host>[:port] [/path]   fetch over HTTP/1.0");
            kprintln!("  https <host>[:port] [/path]  the same, over TLS 1.3");
            kprintln!("  wlan          what wireless hardware is present");
            kprintln!("  crypto        re-run the cipher test vectors");
            kprintln!("  rng [n]       random bytes, and what the pool thinks of itself");
            console::set_color(YELLOW);
            kprintln!("  <host> is a name or an address, anywhere one is taken");
            kprintln!("  https verifies the server against the roots.der on the ESP;");
            kprintln!("  with no roots it encrypts and authenticates nothing, and says so");
            console::set_color(WHITE);

            console::set_color(YELLOW);
            kprintln!("\nthe model");
            console::set_color(WHITE);
            // First, because it is the door to everything under it and it was
            // the one command in this section that appeared nowhere -- not
            // here, not on the wall, not in the Start menu, not in the Program
            // Manager. Four windows nobody could find.
            kprintln!("  mind open     the workspace: Workflows, Ask, Agent, Improve");
            kprintln!("  work ...      multi-agent runs      godel ...  self-modification");
            kprintln!("  author <name> <what it should do>   write an application");
            kprintln!("  gen <prompt>  generate text     ask <prompt>  chat turn");
            kprintln!("  think <p>     run it in the background, off the shell");
            kprintln!("  agent [-n n] [--trust full] <goal>   act-observe-repeat; 'agent stop' cancels");
            kprintln!("  agent outcomes [n]      what episodes did: dispatched, refused, circling");
            kprintln!("  act <task>    choose an applet by constrained decoding");
            kprintln!("  route <task>  choose one with the probe -- no transformer");
            kprintln!("  teach <applet> <task>   add an example ('teach file <path>' for many)");
            kprintln!("  teach bundle <path>     replace the whole corpus from one blob");
            kprintln!("  train adapter [-e N]    train the model's own decision layer (needs AVX2)");
            kprintln!("  adapter [save|load|off] what is attached, and moving it in and out");
            kprintln!("  godel [now|space|ledger|rollback]  the machine changing itself, on evidence");
            kprintln!("  core [list|judge|install]    a council voter the machine wrote");
            kprintln!("  deeptrain [-n N -e E -r R]   train q/k/v as well as the head");
            kprintln!("  simd                         what the CPU has, and what is enabled");
            kprintln!("  smp [bench]                  the other cores, and what they are worth");
            kprintln!("  (just type)                  one continuing conversation; 'start over' forgets");
            kprintln!("  about [text]                 what the model should know about you");
            kprintln!("  skill [trust <hash>]         which skills keep operator powers");
            kprintln!("  sandbox [keep] <path>        run a program, see what it touched, undo it");
            kprintln!("  version                      what this build is");
            kprintln!("  diag [all|<name>]            run the self-tests, remember the verdicts");
            kprintln!("  update <image> [sig]         is a staged image signed by the update key");
            kprintln!("  fit [lambda]  refit the probe and the council on what it knows");
            kprintln!("  gate search   how often agreement is right; the config search");
            kprintln!("  ctx cont window logits probe feature zeroshot train");
            console::set_color(YELLOW);
            kprintln!("  'act' and 'route' are read-only unless you type 'trusted' first");
            console::set_color(WHITE);

            console::set_color(YELLOW);
            kprintln!("\nsysbox owns the namespace -- type 'sysbox' for its applets");
            kprintln!("a command may be piped into a filter: <cmd> | grep|head|tail|sort|wc");
            console::set_color(WHITE);

            console::set_color(YELLOW);
            kprintln!("\nanything else is evaluated as code -- 'words' and 'vars' to look around");
            console::set_color(WHITE);
            kprintln!("  x = 6*7               println(\"hi\", x)");
            kprintln!("  i=0 while(i<8){{ rect(i*40,300,32,32,i+1) i=i+1 }}");
            kprintln!("  hex(peek32(0xfec00000))");
        }
        "mem" => {
            let (used, total) = mem::heap::HEAP.stats();
            kprintln!("  heap  {} B used / {} B total", used, total);
            kprintln!("  free  {} KiB", (total - used) / 1024);
            // The two caches that grow with use and are bounded by design,
            // so heap growth can be told apart from a leak by reading this.
            kprintln!(
                "  root image cache  {} MiB of 128, {} name(s) looked up",
                crate::store::erofs::cached_blocks() * 4096 >> 20,
                crate::store::erofs::cached_names()
            );
            // Where a fixed-address image may be placed, which the heap figures
            // above say nothing about: they describe one contiguous allocation
            // the kernel already owns, and this is everything it does not.
            // Printed here rather than behind its own verb because the question
            // "will this binary load" is a memory question and nobody would
            // think to look anywhere else.
            let (free, run) = mem::fixed::totals();
            kprintln!(
                "  placeable  {} MiB, largest run {} MiB",
                free / 1024 / 1024,
                run / 1024 / 1024
            );
            mem::fixed::report();
            // Where a 32-bit guest's private mappings could go: below 4 GiB,
            // with no memory and no device behind the addresses.
            if let Some(ecam) = acpi.as_ref().and_then(|a| a.mcfg) {
                let mut devs = crate::dev::pci::bars32(ecam);
                devs.push(ecam);
                match mem::fixed::hole32(&devs) {
                    Some((at, end)) => kprintln!(
                        "  32-bit hole  {:#x}..{:#x}  {} MiB, below {} device base(s)",
                        at, end, (end - at) >> 20, devs.len()
                    ),
                    None => kprintln!("  32-bit hole  none -- nothing below 4 GiB is free of memory and devices"),
                }
                if rest.trim() == "hole" {
                    devs.sort();
                    for d in &devs {
                        kprintln!("    device base {:#x}", d);
                    }
                    let mut last = (0u64, 0u64);
                    for (at, end) in mem::fixed::described32() {
                        if at > last.1 + 0x10_0000 || at < 0x0100_0000 && false {
                            kprintln!("    described {:#x}..{:#x}", last.0, last.1);
                            last = (at, end);
                        } else {
                            last.1 = last.1.max(end);
                        }
                    }
                    kprintln!("    described {:#x}..{:#x}", last.0, last.1);
                }
            }
        }
        // **The notice, readable from the machine that carries it.** The BSD arm
        // asks that a binary distribution reproduce it "in the documentation
        // and/or other materials provided with the distribution", and for a
        // kernel that ships as one file the machine itself is the material. A
        // verb, because `NOTICE.md` is not on the ISO and a doc comment is not in
        // the binary.
        "licence" | "license" => {
            console::set_color(YELLOW);
            kprintln!("[licence]");
            console::set_color(LTGRAY);
            kprintln!("  This kernel is this tree's own work. Rust `core` is linked in under");
            kprintln!("  Apache-2.0 OR MIT. Nothing here is under the GPL.");
            kprintln!();
            for line in crate::dev::iwx::ctxt::NOTICE.lines() {
                kprintln!("  {}", line);
            }
        }

        "uptime" => {
            let t = lapic::ticks();
            let hz = crate::TIMER_HZ as u64;
            kprintln!("  {} ticks  ({}.{:02} s at {} Hz)", t, t / hz, (t % hz) * 100 / hz, hz);
            kprintln!("  apic timer calibrated at {} Hz", lapic::timer_hz());
        }
        // What the firmware says this machine is -- SMBIOS + CPUID, read at
        // boot. The POST intro draws from the same source, so this is how to
        // see on any machine what that screen will show before rebooting into
        // it. An empty field is firmware that published nothing there, not a
        // bug: QEMU leaves the baseboard blank, the GF63 fills all four.
        "sysinfo" | "dmi" => {
            let show = |label: &str, v: &str| {
                if v.is_empty() {
                    kprintln!("  {:<10} (not reported)", label);
                } else {
                    kprintln!("  {:<10} {}", label, v);
                }
            };
            show("vendor", crate::dmi::vendor());
            show("product", crate::dmi::product());
            show("board", crate::dmi::board());
            show("cpu", crate::dmi::cpu());
        }
        "battery" | "batt" => crate::dev::battery::report(),
        "ec" => crate::dev::ec::report(),
        // The ACPI path on its own, so it can be exercised without the
        // firmware answering first and hiding it.
        "acpi" if rest.trim() == "off" => match acpi {
            Some(a) => {
                kprintln!("  powering off through ACPI, skipping the firmware");
                if let Err(e) = crate::acpi::power_off(a) {
                    console::set_color(LTRED);
                    kprintln!("  {}", e);
                    console::set_color(LTGRAY);
                }
            }
            None => kprintln!("  ACPI was not parsed"),
        },
        "acpi" if rest.trim() == "s5" => match acpi {
            Some(a) => crate::acpi::s5_report(a),
            None => kprintln!("  ACPI was not parsed"),
        },
        "acpi" if rest.trim() == "unlock" => {
            crate::acpi::eval::allow_writes(true);
            console::set_color(LTRED);
            kprintln!("  region writes are on. A stray write to an embedded controller");
            kprintln!("  is a fan that stops or a charge threshold that moves, on hardware.");
            console::set_color(LTGRAY);
        }
        "acpi" if rest.trim().starts_with("load") => {
            // A trailing '+' adds the table to the namespace already there,
            // which is how a machine's whole set of tables gets assembled from
            // dumps: one DSDT and, on this laptop, fourteen SSDTs.
            {
                let a = rest.trim()[4..].trim();
                let (p, add) = match a.strip_suffix('+') {
                    Some(h) => (h.trim(), true),
                    None => (a, false),
                };
                crate::acpi::load_report(p, add);
            }
        }
        "acpi" if rest.trim().starts_with("eval") => match acpi {
            Some(a) => crate::acpi::eval_report(a, rest.trim()[4..].trim()),
            None => kprintln!("  ACPI was not parsed"),
        },
        "acpi" if rest.trim().starts_with("ns") => match acpi {
            Some(a) => crate::acpi::ns_report(a, rest.trim()[2..].trim()),
            None => kprintln!("  ACPI was not parsed"),
        },
        // Why the namespace is not the whole table. Its own verb because
        // "53 undecided" is a number and this is the reason behind it.
        "acpi" if rest.trim() == "why" => crate::acpi::why_report(),
        "acpi" if rest.trim() == "tables" => match acpi {
            Some(a) => crate::acpi::report(a),
            None => {
                console::set_color(LTRED);
                kprintln!("  ACPI was not parsed");
                console::set_color(WHITE);
            }
        },
        "acpi" => match acpi {
            Some(a) => {
                kprintln!("  revision {}  cpus {}", a.revision, a.cpus);
                kprintln!("  lapic    {:#x}  (id {})", a.lapic_addr, lapic::id());
                for i in 0..a.ioapic_count {
                    let io = a.ioapics[i];
                    kprintln!("  ioapic {} {:#x}  gsi base {}", io.id, io.addr, io.gsi_base);
                }
                for i in 0..a.override_count {
                    let o = a.overrides[i];
                    kprintln!("  irq {} -> gsi {}  flags {:#06x}", o.source, o.gsi, o.flags);
                }
                kprintln!("  {} tables ('acpi tables' for the list)", a.table_count);
            }
            None => {
                console::set_color(LTRED);
                kprintln!("  ACPI was not parsed");
                console::set_color(WHITE);
            }
        },
        "tasks" => {
            kprintln!(
                "  {} tasks, {} switches total",
                crate::task::count(),
                crate::task::total_switches()
            );
            for i in 0..crate::task::count() {
                if let Some(t) = crate::task::snapshot(i) {
                    let marker = if i == crate::task::current() { '*' } else { ' ' };
                    // **The state, because a task that stopped running looks
                    // exactly like one that is merely quiet without it.**
                    //
                    // `resumed` says how often it has been picked and nothing
                    // about whether it still can be: a task stranded in
                    // `handoff` is unclaimable forever and reads here as a
                    // count that has stopped moving, which is also what an
                    // idle task reads as. `task::dump` has printed this since
                    // it was written and has never had a caller, so the one
                    // verb an operator actually types could not answer the
                    // question the field exists for.
                    kprintln!(
                        "  {}{} {:<8} {:<7} rsp {:#018x}  resumed {}",
                        marker,
                        i,
                        t.name,
                        t.state.name(),
                        t.rsp,
                        t.switches
                    );
                }
            }
            // Only advances while the clock task is actually on the CPU, so a
            // rising number here is proof of preemption rather than of a timer.
            kprintln!("  clock task iterations: {}", crate::clock_iterations());
            kprintln!(
                "  fpu state per task: {} B ({})",
                crate::task::fpu_area_bytes(),
                if crate::cpu::detected().avx_enabled { "xsave" } else { "fxsave" }
            );
            let checks = crate::ai::fpu_checks();
            let errs = crate::ai::fpu_errors();
            console::set_color(if errs == 0 { LTGREEN } else { LTRED });
            kprintln!("  ymm survived {} preemption checks, {} corrupted", checks, errs);
            console::set_color(WHITE);
        }
        "usb" => match acpi.as_ref().and_then(|a| a.mcfg) {
            Some(_) if rest.trim() == "hid reset" => {
                // Typed, so it needs no pointer: the way back when one dies.
                match crate::dev::usbhid::reset() {
                    Ok(n) => kprintln!("  {} input device(s) found again", n),
                    Err(e) => kprintln!("  {}", e),
                }
                crate::dev::usbhid::report();
            }
            Some(ecam) if rest.trim() == "hid" => {
                // Says nothing when it found nothing new, because the usual
                // reason for that is that boot already took them, and "0
                // configured" over a list of two working devices reads as a
                // failure.
                match crate::dev::usbhid::probe(ecam) {
                    Ok(0) => {}
                    Ok(n) => kprintln!("  {} newly configured", n),
                    Err(e) => kprintln!("  {}", e),
                }
                crate::dev::usbhid::report();
            }
            Some(ecam) => crate::dev::xhci::report(ecam),
            None => {
                console::set_color(LTRED);
                kprintln!("  no MCFG -- cannot reach PCI configuration space");
                console::set_color(WHITE);
            }
        },
        "gpu" => gpu_cmd(acpi, rest.trim()),
        // Installed programs, read off every disk's `apps/` and `/etc/apps`
        // -- see `apps`. `apps scan` looks again after a disk changes.
        "apps" => {
            if rest.trim() == "scan" {
                kprintln!("  {} program(s) found", crate::apps::scan());
            }
            let list = crate::apps::list();
            if list.is_empty() {
                kprintln!("  nothing installed -- an apps/*.app file on a FAT disk, or /etc/apps/<name>, adds one");
            }
            for a in list {
                kprintln!(
                    "  {:<20} {:?}{}  {}",
                    a.name,
                    a.runtime,
                    if a.gpu { ", gpu" } else { "" },
                    a.exec
                );
            }
        }
        // The model doing office work through LibreOffice -- see `office`.
        "office" => crate::office::command(rest),
        "colleague" if !rest.trim().is_empty() => crate::office::colleague(rest),
        // The package manager, from the machine's own shell: `orange install
        // figlet` runs the guest's `orange` (pacman underneath) the way a
        // Linux shell would.
        "orange" => {
            let line = alloc::format!("linux run /usr/bin/bash /usr/bin/orange {}", rest.trim());
            execute(&line, boot, acpi, interp);
        }
        "launch" => match crate::apps::launch(rest.trim()) {
            Ok(id) => kprintln!("  [job {}] {} started", id, rest.trim()),
            Err(why) => kprintln!("  {}", why),
        },
        "jobs" => jobs_cmd(),
        "kill" => match rest.trim().trim_start_matches('%').parse::<u32>() {
            Ok(id) => kprintln!("  [job {}] {}", id, crate::job::kill(id)),
            Err(_) => kprintln!("  usage: kill <job number>   ('jobs' lists them)"),
        },
        "abstract" => abstract_cmd(rest),
        "study" => study_cmd(rest),
        "work" => work_cmd(rest),
        // `pci` lists what is on the bus. This says what each thing *is* and
        // what would drive it, which is the question somebody actually has --
        // and it covers USB, which `pci` structurally cannot.
        // **The bring-up list, which answers as well as asks.**
        //
        // `design/gf63.md` is this in prose and cannot say what already happened.
        // Bare-metal testing takes the editor and the notes away with it, so the
        // list has to be on the machine -- and every status is derived from state
        // the kernel already holds rather than recorded, so it cannot go stale
        // against the machine it describes.
        "checklist" | "bringup" => crate::checklist::show(),

        // **The Intel radio, in three steps because they are three risks.**
        // `iwx` only scans the bus. `iwx probe` reads two registers, which needs
        // a BAR mapped and memory-space decoding enabled. `iwx up` *writes* --
        // reset, handshake, clock -- to a part whose firmware has never run.
        // Folding them into one verb would mean an operator who only wanted to
        // know whether the part exists had already written to it.
        "iwx" => {
            let step = rest.trim();
            // **The one step that needs no radio, so it is handled before the
            // bus is even swept.** Building the boot structures is parsing a file
            // and laying out memory: it is the only part of this bring-up that can
            // be driven anywhere but the GF63, and putting it behind the radio
            // enumeration made it unreachable under emulation -- which is the one
            // place it is useful. Its own step rather than part of a `boot`,
            // because a command that checks a firmware file must not also start a
            // radio with it.
            if step.starts_with("ctxt") {
                let path = step.trim_start_matches("ctxt").trim();
                if path.is_empty() {
                    kprintln!("  usage: iwx ctxt <a .ucode in the namespace, or a name `fw` lists>");
                    kprintln!("  builds the AX210 boot structures and prints them. Touches no");
                    kprintln!("  register, so it works under emulation and needs no radio.");
                    return;
                }
                // A namespace path, or the name of an image `dev::firmware` holds,
                // so the boot volume's copy can be checked without staging it.
                let bytes = match crate::sysbox::read_blob(path)
                    .or_else(|| crate::dev::firmware::get(path).map(|i| i.bytes().to_vec()))
                {
                    Some(b) => b,
                    None => {
                        kprintln!("  no such blob or firmware image: {}", path);
                        return;
                    }
                };
                let image = match crate::dev::iwx::fw::parse(&bytes) {
                    Ok(i) => i,
                    Err(e) => {
                        console::set_color(LTRED);
                        kprintln!("  {}", e.why());
                        console::set_color(LTGRAY);
                        crate::dev::iwx::note_ctxt(Err("the firmware file did not parse"));
                        return;
                    }
                };
                console::set_color(YELLOW);
                kprintln!("[iwx] {}", image.human);
                console::set_color(LTGRAY);
                kprintln!(
                    "  {} record(s), {} section(s), {} loadable, {} byte(s), {} cpu(s)",
                    image.records.len(),
                    image.sections.len(),
                    image.loadable().len(),
                    image.bytes(),
                    image.cpus.unwrap_or(0)
                );
                match image.iml {
                    Some((_, n)) => kprintln!("  image loader {} byte(s)", n),
                    None => kprintln!("  no image loader, so an AX210 part cannot boot this"),
                }
                // What the firmware says it can do, which gates three of the
                // configuration commands. Printed because a capability read wrongly
                // is a command sent that firmware rejects, and nothing else here
                // would say which.
                {
                    use crate::dev::iwx::fw::{api, capa};
                    kprintln!(
                        "  capabilities {:08x?}, api {:08x?}",
                        image.capa, image.api
                    );
                    kprintln!(
                        "  LAR {}  DQA {}  CT-kill {}  MLD {}  NVM-v4 {}  reduced-scan {}",
                        image.has_capa(capa::LAR_SUPPORT),
                        image.has_capa(capa::DQA_SUPPORT),
                        image.has_capa(capa::CT_KILL_BY_FW),
                        image.has_capa(capa::MLD_API_SUPPORT),
                        image.has_api(api::REGULATORY_NVM_INFO),
                        image.has_api(api::REDUCED_SCAN_CONFIG),
                    );
                    // The layouts this driver has to match, by the image's own say.
                    use crate::dev::iwx::config::{LONG_GROUP, SCAN_CFG_CMD};
                    let v = |g: u8, c: u8| image.cmd_ver(g, c).map(|n| n as i32).unwrap_or(-1);
                    kprintln!(
                        "  {} command versions: scan {} scan-config {} mcc {} (reply {})",
                        image.cmd_versions.len(),
                        v(LONG_GROUP, 0x0d),
                        v(LONG_GROUP, SCAN_CFG_CMD),
                        v(LONG_GROUP, crate::dev::iwx::reg::MCC_UPDATE_CMD),
                        image.notif_ver(LONG_GROUP, crate::dev::iwx::reg::MCC_UPDATE_CMD).map(|n| n as i32).unwrap_or(-1),
                    );
                }
                match crate::dev::iwx::ctxt::group(&image.sections) {
                    Err(e) => {
                        console::set_color(LTRED);
                        kprintln!("  {}", e.why());
                        console::set_color(LTGRAY);
                    }
                    Ok(placed) => {
                        use crate::dev::iwx::ctxt::Dest;
                        let n = |d: Dest| placed.iter().filter(|p| p.dest == d).count();
                        kprintln!(
                            "  LMAC {} section(s), UMAC {}, paged {}",
                            n(Dest::Lmac),
                            n(Dest::Umac),
                            n(Dest::Paging)
                        );
                        // 0x370 is the GF63's own CSR_HW_REV, which its Linux
                        // printed. Passed rather than read, because there is no
                        // radio here to read it from and the structure has to
                        // carry something the part would recognise.
                        match crate::dev::iwx::gen3::build(0x0000_0370, &image, &bytes) {
                            Err(e) => {
                                console::set_color(LTRED);
                                kprintln!("  {}", e.why());
                                console::set_color(LTGRAY);
                                crate::dev::iwx::note_ctxt(Err("the boot structures could not be built"));
                            }
                            Ok(b) => {
                                use crate::dev::iwx::gen3;
                                crate::dev::iwx::note_ctxt(Ok((
                                    b.sections.len(),
                                    b.sections.iter().map(|d| d.len()).sum::<usize>(),
                                )));
                                console::set_color(LTGREEN);
                                kprintln!("  built the AX210 boot structures");
                                console::set_color(LTGRAY);
                                kprintln!("    context info {:#012x}  {} B", b.info.pa(), b.info.len());
                                kprintln!(
                                    "    scratch      {:#012x}  {} B, control {:#x}",
                                    b.scratch.pa(),
                                    b.scratch.len(),
                                    gen3::control_flags()
                                );
                                kprintln!("    prph info    {:#012x}  {} B", b.prph_info.pa(), b.prph_info.len());
                                kprintln!("    image loader {:#012x}  {} B", b.iml.pa(), b.iml.len());
                                kprintln!(
                                    "    rings        free {} used {} stat {} cmd {} B",
                                    b.rings.free.len(),
                                    b.rings.used.len(),
                                    b.rings.stat.len(),
                                    b.rings.cmd.len()
                                );
                                kprintln!(
                                    "    {} firmware region(s), {} B copied",
                                    b.sections.len(),
                                    b.sections.iter().map(|d| d.len()).sum::<usize>()
                                );
                                // Read back through the bytes, because what
                                // firmware sees is the bytes and not what the
                                // builder meant.
                                let ok_scratch =
                                    gen3::get64(&b.info, gen3::at::PRPH_SCRATCH_BASE) == Some(b.scratch.pa());
                                let ok_info =
                                    gen3::get64(&b.info, gen3::at::PRPH_INFO_BASE) == Some(b.prph_info.pa());
                                let ok_free = gen3::get64(&b.scratch, gen3::scratch_at::FREE_RBD_ADDR)
                                    == Some(b.rings.free.pa());
                                console::set_color(if ok_scratch && ok_info && ok_free { LTGREEN } else { LTRED });
                                kprintln!(
                                    "    read back: scratch {} prph info {} free ring {}",
                                    ok_scratch, ok_info, ok_free
                                );
                                console::set_color(LTGRAY);
                            }
                        }
                    }
                }
                return;
            }
            // `rx` and `down` are about the part already held, not the bus,
            // so they answer before the sweep: a part that has dropped off the
            // bus -- all ones, or gone into D3 -- is exactly the one somebody
            // needs to be able to stop.
            if step == "rx" || step == "down" || step == "journal" {
                match step {
                    // What the join path did and what the part answered, newest
                    // last. The laptop has no serial line, so this is the trip's
                    // evidence about joining, the way `rx` is about scanning.
                    "journal" => {
                        crate::dev::iwx::service();
                        let shown = crate::dev::iwx::with_held(|h| {
                            match &h.link {
                                Some(l) => kprintln!(
                                    "  link to {:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} on channel {}, {}; queues mgmt {} data {}; {} frame(s) sent, {} response(s), {} said sent, last status {}",
                                    l.target.bssid[0], l.target.bssid[1], l.target.bssid[2], l.target.bssid[3], l.target.bssid[4], l.target.bssid[5],
                                    l.target.channel,
                                    match l.assoc { Some(a) => alloc::format!("associated as {}", a), None => "not associated".into() },
                                    l.mgmt.id.map(|q| alloc::format!("{}", q)).unwrap_or_else(|| "-".into()),
                                    l.data.id.map(|q| alloc::format!("{}", q)).unwrap_or_else(|| "-".into()),
                                    l.mgmt.sent + l.data.sent, l.tx_done, l.tx_ok,
                                    l.tx_last.map(|s| alloc::format!("{:#04x}", s)).unwrap_or_else(|| "-".into())
                                ),
                                None => kprintln!("  no link: nothing has been prepared for an access point"),
                            }
                            kprintln!("  versions: {:?}", h.facts.vers);
                            if h.journal.is_empty() {
                                kprintln!("  the journal is empty");
                            }
                            for line in h.journal.iter() {
                                kprintln!("    {}", line);
                            }
                        });
                        if shown.is_none() {
                            kprintln!("  nothing is held: `iwx boot` brings a part up");
                        }
                    }
                    // What the held part has said that nobody asked for. The first
                    // thing to read on the laptop after `iwx boot`: a part that is
                    // alive and silent and one that is talking into a full ring look
                    // the same from every other command.
                    "rx" => {
                        crate::dev::iwx::service();
                        let shown = crate::dev::iwx::with_held(|h| {
                            let ib = &h.inbox;
                            kprintln!(
                                "  {} frame(s), {} notification(s) waiting; {} frame(s) and {} notification(s) dropped for room, {} unreadable",
                                ib.frames.len(), ib.notifs.len(), ib.dropped, ib.dropped_notifs, ib.bad
                            );
                            kprintln!(
                                "  scan {}, {} abandoned for never saying it ended",
                                if h.scanning { "running" } else { "idle" },
                                h.scans_abandoned
                            );
                            for f in ib.frames.iter().rev().take(8) {
                                let ty = (f.frame[0] >> 2) & 3;
                                let sub = f.frame[0] >> 4;
                                let ssid = crate::net::ieee80211::parse_beacon(&f.frame)
                                    .map(|b| b.ssid)
                                    .unwrap_or_default();
                                kprintln!(
                                    "    type {} sub {:2}  ch {:3}  {:4} dBm  {} bytes  {}",
                                    ty, sub, f.channel, f.rssi, f.frame.len(), ssid
                                );
                            }
                            for n in ib.notifs.iter().rev().take(8) {
                                kprintln!("    notification group {:#04x} code {:#04x}, {} bytes", n.group, n.code, n.payload.len());
                            }
                        });
                        if shown.is_none() {
                            kprintln!("  nothing is held: `iwx boot` brings a part up");
                        }
                    }
                    "down" => match crate::dev::iwx::release() {
                        // wlan0 goes with the part, or it is a handle to nothing.
                        Some(st) if crate::net::wlan_name() == Some("iwx") => {
                            crate::net::detach_radio();
                            kprintln!("  {}; wlan0 is empty again", st.say());
                        }
                        Some(st) => kprintln!("  {}", st.say()),
                        None => kprintln!("  nothing is held: `iwx boot` brings a part up"),
                    },
                    _ => {}
                }
                return;
            }
            let Some(ecam) = acpi.as_ref().and_then(|a| a.mcfg) else {
                kprintln!("  no ECAM: configuration space is unreachable, so nothing can be asked");
                return;
            };
            let found = crate::dev::iwx::find(ecam);
            crate::dev::iwx::note_seen(found.len());
            console::set_color(YELLOW);
            kprintln!("[iwx] {} Intel wireless function(s)", found.len());
            console::set_color(LTGRAY);
            if found.is_empty() {
                kprintln!("  `devices` lists what is present and names what is missing");
                return;
            }
            for r in &found {
                match r.bar0 {
                    Some(b) if b != 0 => kprintln!(
                        "  {} at {:02x}:{:02x}.{}  aperture {:#012x}",
                        r.id(), r.dev.bus, r.dev.dev, r.dev.func, b
                    ),
                    _ => kprintln!(
                        "  {} at {:02x}:{:02x}.{}  no aperture assigned by firmware",
                        r.id(), r.dev.bus, r.dev.dev, r.dev.func
                    ),
                }
            }
            let r = &found[0];
            match step {
                "" => kprintln!("  `iwx probe` reads the revision; `iwx up` resets it and starts its clock"),
                "probe" => {
                    let got = r.hw_rev(ecam);
                    crate::dev::iwx::note_rev(got.map(|(rev, _)| rev));
                    match got {
                        Err(e) => {
                            console::set_color(LTRED);
                            kprintln!("  {}", e.why());
                            console::set_color(LTGRAY);
                        }
                        Ok((rev, rf)) => {
                            let r = crate::dev::iwx::rf_of(rf);
                            console::set_color(LTGREEN);
                            kprintln!(
                                "  {} step {}   radio {} step {}{}{}",
                                rev.mac.name(),
                                rev.step,
                                r.rf.name(),
                                r.step,
                                if r.cdb { ", two dies" } else { "" },
                                if r.jacket { ", on a jacket board" } else { "" },
                            );
                            // The pair is what names the part, and saying it is
                            // the point of reading both: one PCI id carries an
                            // AX201 and an AX211 and only the radio tells them
                            // apart.
                            match crate::dev::iwx::product_name(rev.mac, r.rf) {
                                Some(n) => kprintln!("  which is sold as an {}", n),
                                None => kprintln!("  no name is known for that controller and radio together"),
                            }
                            console::set_color(LTGRAY);
                            kprintln!(
                                "  family {}   CSR_HW_REV {:#010x}  RF_ID {:#010x}",
                                rev.mac.family().map(|f| f.name()).unwrap_or("unknown"),
                                rev.raw,
                                rf
                            );
                            if !rev.mac.known() {
                                kprintln!("  no firmware is named for that type, so `iwx up` will refuse");
                            }
                        }
                    }
                }
                "up" => {
                    // The revision first, and not as a courtesy: the offsets the
                    // sequence writes are family 22000's, and poking them at
                    // another family is a part that goes quiet or a machine
                    // check. The same rule `dev::power` applies to an MSR whose
                    // gate it cannot confirm.
                    match r.hw_rev(ecam) {
                        Err(e) => {
                            console::set_color(LTRED);
                            kprintln!("  nothing will be written: {}", e.why());
                            console::set_color(LTGRAY);
                        }
                        Ok((rev, _)) if !rev.mac.known() => {
                            console::set_color(LTRED);
                            kprintln!("  {} is not a family this kernel has offsets for; refusing", rev.mac.name());
                            console::set_color(LTGRAY);
                        }
                        Ok(_) => {
                            kprintln!("  resetting and powering up -- this writes to the radio");
                            let got = r.power_up(ecam);
                            crate::dev::iwx::note_power_up(got);
                            match got {
                                Ok(()) => {
                                    console::set_color(LTGREEN);
                                    kprintln!("  reset, handshake and clock accepted");
                                    console::set_color(LTGRAY);
                                    kprintln!("  no firmware is loaded, so nothing can be asked of it yet");
                                }
                                Err(f) => {
                                    console::set_color(LTRED);
                                    kprintln!("  {}", f.why());
                                    console::set_color(LTGRAY);
                                }
                            }
                        }
                    }
                }
                // **The whole sequence, and the only step that grants the part
                // DMA.** Separate from `up` in the `update stage` idiom: powering a
                // radio up reads registers and writes a handful, where this lets it
                // fetch a megabyte and a half out of host memory on its own
                // initiative. Somebody should have to ask for that by name.
                b if b.starts_with("boot") => {
                    // One part held at a time, and the old one is stopped before
                    // the new power-up touches the same registers.
                    if let Some(st) = crate::dev::iwx::release() {
                        kprintln!("  the part already up: {}", st.say());
                    }
                    let path = b.trim_start_matches("boot").trim();
                    // With no path the part names its own image: its registers
                    // give the base, and `dev::firmware` has whatever the boot
                    // volume or `/fw` provided. A path still wins, for trying a
                    // file under a name the rule would not pick.
                    let bytes = if path.is_empty() {
                        let chosen = r.hw_rev(ecam).ok().and_then(|(rev, rf)| {
                            crate::dev::iwx::firmware_base(r.dev.device, rev, crate::dev::iwx::rf_of(rf))
                        });
                        let Some(base) = chosen else {
                            kprintln!("  usage: iwx boot [path to a .ucode in the namespace]");
                            kprintln!("  this part did not name an image: read it with `iwx probe`.");
                            kprintln!("  Booting grants the radio bus-master DMA.");
                            return;
                        };
                        match crate::dev::iwx::firmware_for(&base) {
                            Some((name, img)) => {
                                kprintln!("  {} from the {}", name, img.source());
                                img.bytes().to_vec()
                            }
                            None => {
                                kprintln!(
                                    "  this part wants iwlwifi-{}-<api>.ucode, API {} to {}, and none is in {} or {}/",
                                    base,
                                    crate::dev::iwx::MIN_API,
                                    crate::dev::iwx::MAX_API,
                                    crate::dev::firmware::DIR,
                                    crate::dev::firmware::NS_DIR
                                );
                                return;
                            }
                        }
                    } else {
                        match crate::sysbox::read_blob(path) {
                            Some(b) => b,
                            None => {
                                kprintln!("  no such blob: {}", path);
                                return;
                            }
                        }
                    };
                    let image = match crate::dev::iwx::fw::parse(&bytes) {
                        Ok(i) => i,
                        Err(e) => {
                            console::set_color(LTRED);
                            kprintln!("  {}", e.why());
                            console::set_color(LTGRAY);
                            return;
                        }
                    };
                    kprintln!("  {} -- powering up and loading, this writes to the radio", image.human);
                    match r.boot(ecam, &image, &bytes, 5000) {
                        Ok(b) => {
                            crate::dev::iwx::note_alive(Ok(b.alive));
                            console::set_color(LTGREEN);
                            kprintln!("  the firmware is alive: {}", b.alive.say());
                            console::set_color(LTGRAY);
                            kprintln!(
                                "  error tables lmac {:#010x}/{:#010x} umac {:#010x}, log {:#010x}",
                                b.alive.lmac_error_table[0],
                                b.alive.lmac_error_table[1],
                                b.alive.umac_error_table,
                                b.alive.log_event_table
                            );
                            // Said plainly, because a radio that is alive and a
                            // radio that can carry a frame are a long way apart and
                            // the first reads like the second.
                            kprintln!("  {}", b.alive.say_sku());
                            kprintln!("  configuring, then asking it what it is");
                            // **And ask it what it is, while the firmware is
                            // still running.** The NVM is a command, so it needs a
                            // live part -- asking it in a separate verb would mean
                            // booting twice and sending the microcode twice, and
                            // the receive cursor from the first boot would be
                            // thrown away. So one verb does both and the second
                            // half is reported separately.
                            let mut b = b;
                            let mut regulatory = None;
                            let mut facts = None;
                            match r.nvm(&mut b, 2000) {
                                Ok(n) => {
                                    facts = Some(crate::dev::iwx::Facts::of(&image, &n));
                                    crate::dev::iwx::note_nvm(Ok(n));
                                    console::set_color(LTGREEN);
                                    kprintln!(
                                        "  address {:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
                                        n.mac[0], n.mac[1], n.mac[2], n.mac[3], n.mac[4], n.mac[5]
                                    );
                                    console::set_color(LTGRAY);
                                    kprintln!("  {}", n.say());
                                    kprintln!("  {}", n.channels());
                                    // And configure it, which needs the NVM: the
                                    // antenna mask is a value out of it.
                                    match r.configure(ecam, &mut b, &image, &n) {
                                        Ok(d) => {
                                            console::set_color(LTGREEN);
                                            kprintln!("  {}", d.say());
                                            console::set_color(LTGRAY);
                                            match &d.regulatory {
                                                Some(reg) => kprintln!("  {}", reg.say()),
                                                None => kprintln!("  the firmware does not own regulatory; the NVM's map stands"),
                                            }
                                            regulatory = d.regulatory;
                                        }
                                        Err(e) => {
                                            console::set_color(LTRED);
                                            kprintln!("  {}", e.why());
                                            console::set_color(LTGRAY);
                                        }
                                    }
                                }
                                Err(e) => {
                                    crate::dev::iwx::note_nvm(Err(e.why()));
                                    console::set_color(LTRED);
                                    kprintln!("  the NVM could not be read: {}", e.why());
                                    console::set_color(LTGRAY);
                                }
                            }
                            // **Kept, and that reverses a decision.** This dropped
                            // the regions on the argument that the part "goes back
                            // to quiet when its regions go away" -- and nothing
                            // told it to, so firmware went on writing its receive
                            // ring into freed heap. `Held` owns both and stops the
                            // part before releasing either; `iwx down` does that
                            // on request, and the next `iwx boot` does it first.
                            match crate::dev::iwx::Held::new(*r, b, ecam, crate::dev::iwx::Family::Ax210) {
                                Some(mut h) => {
                                    h.regulatory = regulatory;
                                    let scannable = facts.is_some();
                                    if let Some(f) = facts {
                                        h.facts = f;
                                    }
                                    crate::dev::iwx::hold(h);
                                    kprintln!("  held, running. `iwx down` stops it.");
                                    // wlan0, if nothing else is: a part that can
                                    // scan is worth a `wifi scan`, and the stack
                                    // above it has been waiting for one.
                                    // `Air` holds no state of its own, so a wlan0 that
                                    // is already this driver is already the new part.
                                    let on = crate::net::wlan_name();
                                    if scannable && on == Some("iwx") {
                                        // The station above it still remembers the
                                        // part it replaced: a scan in flight, a
                                        // prepared access point. Stood down, so the
                                        // new part starts from nothing.
                                        {
                                            let _c = crate::net::claim_wifi();
                                            if let Some(w) = crate::net::wlan() {
                                                w.leave_net();
                                            }
                                        }
                                        kprintln!("  wlan0 is this part again: `wifi scan` asks it what is in the air");
                                    } else if scannable && crate::net::ifaces()[crate::net::WLAN0].nic.is_none() {
                                        if crate::net::attach_radio(crate::dev::iwx::wlan::Air) {
                                            kprintln!("  attached as wlan0: `wifi scan` asks it what is in the air");
                                        }
                                    } else if scannable {
                                        kprintln!("  wlan0 already has a driver; `wifi rehearse off` frees it");
                                    }
                                }
                                None => kprintln!("  no aperture to stop it through; dropped"),
                            }
                        }
                        Err(f) => {
                            crate::dev::iwx::note_alive(Err(f.why()));
                            console::set_color(LTRED);
                            kprintln!("  {}", f.why());
                            console::set_color(LTGRAY);
                        }
                    }
                }
                other => kprintln!(
                    "  no such step '{}' -- try `iwx`, `iwx probe`, `iwx up`, `iwx ctxt <fw>`, `iwx boot [fw]` or `iwx down`",
                    other
                ),
            }
        }

        // **Sound.** `hda` lists the controllers and, once one is up, its
        // codecs and the path it plays through; `hda up` brings one up (it
        // grants the controller DMA, so it is asked for rather than done at
        // boot); `hda tone [hz] [ms]` plays a sine, a quarter of full scale.
        "hda" | "sound" => {
            let mut w = rest.split_whitespace();
            let sub = w.next().unwrap_or("");
            let Some(ecam) = acpi.as_ref().and_then(|a| a.mcfg) else {
                kprintln!("  no ECAM: the bus cannot be read");
                return;
            };
            let bring_up = |pick: Option<usize>| -> bool { crate::dev::hda::bring_up(ecam, pick, true) };
            match sub {
                "" => {
                    let found = crate::dev::hda::find(ecam);
                    kprintln!("[hda] {} controller(s)", found.len());
                    for (i, d) in found.iter().enumerate() {
                        kprintln!(
                            "  {} {:02x}:{:02x}.{} {:04x}:{:04x} class {:02x}/{:02x}",
                            i, d.bus, d.dev, d.func, d.vendor, d.device, d.class, d.subclass
                        );
                    }
                    let shown = crate::dev::hda::with(|h| {
                        for line in crate::dev::hda::describe(h) {
                            kprintln!("  {}", line);
                        }
                    });
                    if shown.is_none() && !found.is_empty() {
                        kprintln!("  'hda up' brings one up; 'hda tone' plays a test tone");
                    }
                }
                "up" => {
                    crate::dev::hda::release();
                    let pick = w.next().and_then(|n| n.parse::<usize>().ok());
                    bring_up(pick);
                }
                "tone" => {
                    let hz = w.next().and_then(|n| n.parse::<u32>().ok()).unwrap_or(440).clamp(20, 20_000);
                    let ms = w.next().and_then(|n| n.parse::<u64>().ok()).unwrap_or(1000).min(60_000);
                    if crate::dev::hda::with(|_| ()).is_none() && !bring_up(None) {
                        return;
                    }
                    let fmt = crate::dev::hda::verb::format(48_000, 16, 2).unwrap_or(0x11);
                    let pcm = crate::dev::hda::tone(hz, 0.25);
                    // Taken out first: a `match` on `with(..)` keeps its lock
                    // guard alive across every arm, and the arm below asks
                    // for the controller again.
                    let played = crate::dev::hda::with(|h| h.play(&pcm, fmt));
                    match played {
                        Some(Ok(())) => {
                            kprintln!("  {} Hz, 48 kHz 16-bit stereo, a quarter of full scale", hz);
                            if ms > 0 {
                                let end = crate::dev::lapic::ticks() + ms * crate::TIMER_HZ as u64 / 1000;
                                while crate::dev::lapic::ticks() < end {
                                    crate::task::yield_now();
                                }
                                let at = crate::dev::hda::with(|h| {
                                    let p = h.position();
                                    h.stop();
                                    p
                                })
                                .flatten();
                                kprintln!("  stopped after {} ms, {} byte(s) into the loop", ms, at.unwrap_or(0));
                            } else {
                                kprintln!("  looping until 'hda stop'");
                            }
                        }
                        Some(Err(f)) => kprintln!("  {}", f.why()),
                        None => {}
                    }
                }
                "stop" => {
                    crate::dev::hda::with(|h| h.stop());
                }
                "down" => {
                    kprintln!("  {}", if crate::dev::hda::release() { "stopped, and bus mastering taken away" } else { "nothing was up" });
                }
                other => kprintln!("  no such step '{}' -- hda [up [n] | tone [hz] [ms] | stop | down]", other),
            }
        }

        "fw" | "firmware" => {
            // What the boot volume provided, and what a driver would be handed.
            // `fw <name>` answers the second question for one name, because the
            // staged copy wins and a listing of the boot volume cannot show that.
            console::set_color(YELLOW);
            kprintln!("[firmware]");
            console::set_color(WHITE);
            let name = rest.trim();
            if !name.is_empty() {
                match crate::dev::firmware::get(name) {
                    Some(img) => {
                        let h = crate::store::sha256::hash(img.bytes());
                        kprintln!(
                            "  {}  {} bytes from the {}  sha256 {:02x}{:02x}{:02x}{:02x}",
                            name,
                            img.bytes().len(),
                            img.source(),
                            h[0], h[1], h[2], h[3]
                        );
                    }
                    None => kprintln!(
                        "  {} is neither in {}/ nor in {} on the boot volume",
                        name,
                        crate::dev::firmware::NS_DIR,
                        crate::dev::firmware::DIR
                    ),
                }
                return;
            }
            let all = crate::dev::firmware::list();
            if all.is_empty() {
                kprintln!("  nothing in {} on the boot volume", crate::dev::firmware::DIR);
            }
            for (n, len) in &all {
                kprintln!("  {:<40} {:>9} bytes", n, len);
            }
            let skipped = crate::dev::firmware::skipped();
            if skipped > 0 {
                kprintln!("  {} file(s) there were refused: too many, too large, or unreadable", skipped);
            }
            kprintln!("  a copy staged at {}/<name> is used in preference to these", crate::dev::firmware::NS_DIR);
        }
        "devices" => {
            console::set_color(YELLOW);
            kprintln!("[devices]");
            console::set_color(WHITE);
            match acpi.as_ref().and_then(|a| a.mcfg) {
                Some(ecam) => {
                    // Re-swept rather than reported from boot: config-space
                    // reads have no side effects, and a stale inventory is
                    // exactly the thing this command exists to replace.
                    crate::dev::registry::scan_pci(ecam);
                }
                None => kprintln!("  no MCFG, so nothing has swept PCI"),
            }
            if rest.trim() == "table" {
                crate::dev::registry::report();
            } else {
                crate::dev::manager::report();
            }
        }
        "pci" => match acpi.as_ref().and_then(|a| a.mcfg) {
            Some(ecam) => {
                console::set_color(YELLOW);
                kprintln!("  bb:dd.f  vendor device  class");
                console::set_color(WHITE);
                let mut n = 0usize;
                crate::dev::pci::scan(ecam, 255, |d| {
                    n += 1;
                    let vname = crate::dev::pci::vendor_name(d.vendor);
                    kprintln!(
                        "  {:02x}:{:02x}.{}  {:04x} {:04x}  {} {}",
                        d.bus,
                        d.dev,
                        d.func,
                        d.vendor,
                        d.device,
                        crate::dev::pci::class_name(d.class, d.subclass),
                        vname
                    );
                });
                kprintln!("  {} functions found via ecam at {:#x}", n, ecam);
            }
            None => {
                console::set_color(LTRED);
                kprintln!("  no MCFG table, so no ECAM base to scan");
                console::set_color(WHITE);
            }
        },
        "nvme" => {
            let Some(ecam) = acpi.as_ref().and_then(|a| a.mcfg) else {
                console::set_color(LTRED);
                kprintln!("  no MCFG, so no ECAM base");
                console::set_color(WHITE);
                return;
            };
            if !crate::dev::nvme::present() {
                kprintln!("  probing...");
                match crate::dev::nvme::init(ecam) {
                    Ok(()) => {}
                    Err(e) => {
                        console::set_color(LTRED);
                        kprintln!("  init failed: {:?}", e);
                        console::set_color(WHITE);
                        return;
                    }
                }
            }
            crate::dev::nvme::with(|n| {
                // A nested fn, not a closure: closure lifetime elision cannot
                // tie the returned &str back to the input slice.
                fn trim(b: &[u8]) -> &str {
                    let mut end = b.len();
                    while end > 0 && (b[end - 1] == b' ' || b[end - 1] == 0) {
                        end -= 1;
                    }
                    core::str::from_utf8(&b[..end]).unwrap_or("?")
                }
                console::set_color(YELLOW);
                kprintln!("[nvme]");
                console::set_color(WHITE);
                kprintln!("  model   {}", trim(&n.model));
                kprintln!("  serial  {}", trim(&n.serial));
                kprintln!(
                    "  ns {}  {} blocks x {} B = {} MiB",
                    n.nsid,
                    n.block_count,
                    n.block_size,
                    n.capacity_bytes() / (1024 * 1024)
                );
                console::set_color(if crate::dev::nvme::writes_unlocked() { LTRED } else { LTGREEN });
                kprintln!(
                    "  writes  {}",
                    if crate::dev::nvme::writes_unlocked() { "UNLOCKED" } else { "locked (read-only)" }
                );
                // Where, not just whether. "UNLOCKED" on its own reads as
                // "the disk is writable", and for a long time that was
                // exactly what it meant -- the gate held one bit and no
                // range. The window is the answer to the question an operator
                // is actually asking when they look at this line.
                for h in crate::dev::nvme::Holder::ALL {
                    if let Some((start, end)) = crate::dev::nvme::window(h) {
                        kprintln!(
                            "          {:<10} LBA {}..{} ({} block(s))",
                            h.name(),
                            start,
                            end,
                            end.saturating_sub(start)
                        );
                    }
                }
                if crate::dev::nvme::writes_unlocked() {
                    kprintln!("          everything outside those is refused");
                }
                console::set_color(WHITE);

                // A page-aligned DMA buffer, not a stack array. An unaligned
                // buffer can straddle a page boundary, and the tail of the
                // transfer then never arrives.
                let Some(dma) = crate::dev::nvme::alloc_dma(4096) else {
                    kprintln!("  could not allocate a DMA buffer");
                    return;
                };
                match n.read(0, 1, dma) {
                    Ok(()) => {
                        let buf = unsafe { core::slice::from_raw_parts(dma, 512) };
                        kprint!("  lba0   ");
                        for b in buf.iter().take(16) {
                            kprint!("{:02x} ", b);
                        }
                        kprintln!();
                        let sig = u16::from_le_bytes([buf[510], buf[511]]);
                        if sig == 0xAA55 {
                            console::set_color(LTGREEN);
                            kprintln!("  boot signature 0xAA55 present -- a real partition table");
                        } else {
                            kprintln!("  no 0xAA55 signature (sig {:#06x})", sig);
                        }
                        console::set_color(WHITE);
                    }
                    Err(e) => {
                        console::set_color(LTRED);
                        kprintln!("  read failed: status {:#x}", e);
                        console::set_color(WHITE);
                    }
                }
            });
        }
        "disk" => {
            if !crate::dev::nvme::present() {
                console::set_color(LTRED);
                kprintln!("  no NVMe controller initialised -- run 'nvme' first");
                console::set_color(WHITE);
                return;
            }
            match crate::store::block::scan() {
                Ok(layout) => {
                    let bs = crate::store::block::block_size() as u64;
                    let total = crate::store::block::block_count();
                    console::set_color(YELLOW);
                    kprintln!("[disk]  scheme {:?}", layout.scheme);
                    console::set_color(WHITE);
                    kprintln!("  {} blocks x {} B = {} MiB total", total, bs, total * bs / (1024 * 1024));
                    if layout.partitions.is_empty() {
                        kprintln!("  no partitions");
                    }
                    for p in &layout.partitions {
                        kprintln!(
                            "  {}: lba {:>12}..{:<12} {:>8} MiB  {}",
                            p.index,
                            p.start_lba,
                            p.end_lba(),
                            p.block_count * bs / (1024 * 1024),
                            p.kind()
                        );
                    }
                    let used = layout.highest_used_lba();
                    let free = total.saturating_sub(used);
                    console::set_color(LTCYAN);
                    kprintln!(
                        "  highest claimed lba {}, {} MiB beyond it",
                        used,
                        free * bs / (1024 * 1024)
                    );
                    console::set_color(WHITE);
                    // The whole point of this command: say plainly what would
                    // be destroyed, before anything can write.
                    console::set_color(LTRED);
                    kprintln!("  every range above is IN USE -- writing to it destroys data");
                    console::set_color(WHITE);
                }
                Err(e) => {
                    console::set_color(LTRED);
                    kprintln!("  scan failed: {:?}", e);
                    console::set_color(WHITE);
                }
            }
        }
        "store" => store_cmd(rest),
        "recovery" => {
            // Available from the shell too, but the boot-time path is the one
            // that matters -- this is a convenience, not the design.
            let _ = crate::recovery::console();
        }
        "cpu" => {
            let max_ext = crate::cpu::cpuid(0x8000_0000, 0)[0];
            if max_ext >= 0x8000_0004 {
                // The brand string is 48 bytes spread across three leaves,
                // each returning it in eax/ebx/ecx/edx little-endian.
                let mut brand = [0u8; 48];
                for (i, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004].iter().enumerate() {
                    let r = crate::cpu::cpuid(*leaf, 0);
                    for (j, v) in r.iter().enumerate() {
                        brand[i * 16 + j * 4..i * 16 + j * 4 + 4]
                            .copy_from_slice(&v.to_le_bytes());
                    }
                }
                let s = core::str::from_utf8(&brand).unwrap_or("?");
                kprintln!("  {}", s.trim_end_matches('\0').trim());
            }
            let v = crate::cpu::cpuid(0, 0);
            let mut vend = [0u8; 12];
            vend[0..4].copy_from_slice(&v[1].to_le_bytes());
            vend[4..8].copy_from_slice(&v[3].to_le_bytes());
            vend[8..12].copy_from_slice(&v[2].to_le_bytes());
            kprintln!("  vendor  {}", core::str::from_utf8(&vend).unwrap_or("?"));
            let f = crate::cpu::cpuid(1, 0);
            kprintln!("  family  {:#x}  apic id {}", f[0], f[1] >> 24);
            kprintln!("  lapic   {}", lapic::id());
            let s = crate::cpu::detected();
            kprintln!(
                "  simd    sse={} sse2={} sse4.1={} avx={} avx2={} fma={} f16c={} avx512f={}",
                s.sse as u8, s.sse2 as u8, s.sse41 as u8, s.avx as u8,
                s.avx2 as u8, s.fma as u8, s.f16c as u8, s.avx512f as u8
            );
            console::set_color(if s.avx_enabled { LTGREEN } else { LTRED });
            kprintln!("  avx state enabled by the OS: {}", s.avx_enabled);
            console::set_color(WHITE);
        }
        "reboot" => {
            console::set_color(YELLOW);
            // What changed since the last snapshot, kept before the power goes.
            match crate::sysbox::commit_now() {
                Ok(true) => kprintln!("  committed what changed since the last snapshot"),
                Ok(false) => {}
                Err(e) => kprintln!("  could not commit before going: {:?}", e),
            }
            kprintln!("  asking the firmware for a cold reset...");
            console::set_color(LTGRAY);
            crate::cpu::reboot();
        }
        "shutdown" | "poweroff" | "halt" => {
            console::set_color(YELLOW);
            // What changed since the last snapshot, kept before the power goes.
            match crate::sysbox::commit_now() {
                Ok(true) => kprintln!("  committed what changed since the last snapshot"),
                Ok(false) => {}
                Err(e) => kprintln!("  could not commit before going: {:?}", e),
            }
            kprintln!("  asking the firmware to power down...");
            console::set_color(LTGRAY);
            crate::cpu::shutdown();
        }
        "enternet" => {
            // Named for the dial-up software, and it browses about as much of
            // the web as that era did: no scripts, no images, no forms.
            crate::gfx::desk::open_browser(rest.trim());
        }
        "paint" => crate::gfx::desk::open_paint(),
        "oracle" | "godsays" => {
            // `-p` prints the machine's projected futures into the terminal,
            // which is how a serial run verifies it; bare, it opens the
            // timeline window. `godsays` is the ancestor's name and keeps
            // working.
            match rest.trim() {
                "-p" => crate::ai::futures_report(),
                _ => crate::gfx::desk::open_oracle(rest.trim()),
            }
        }
        "plan" => crate::ai::aixi::report(),
        // The OFL asks that the licence travel with every copy of the fonts,
        // and the kernel image is a copy. Printed whole, as written.
        "licences" | "licenses" => {
            kprintln!("{}", crate::gfx::text::OFL_NOTO);
            kprintln!("{}", crate::gfx::text::OFL_CASCADIA);
            kprintln!("  crates and their licences: NOTICE.md in the source tree");
        }
        "kbd" if rest.trim() == "trace" => {
            // The bytes through `pop_any`, oldest first, as a line per run of
            // one kind on one core and task.
            let t = crate::dev::kbd::TRACE.lock_irq().clone();
            let mut line = alloc::string::String::new();
            let mut last: Option<(u8, u8, u16)> = None;
            for (k, b, c, task) in t.iter() {
                if last != Some((*k, *c, *task)) {
                    if !line.is_empty() {
                        kprintln!("  {}", line);
                    }
                    line = alloc::format!("{} core {} task {}: ", *k as char, c, task);
                    last = Some((*k, *c, *task));
                }
                let ch = *b as char;
                if ch.is_ascii_graphic() || ch == ' ' { line.push(ch) } else { line.push_str(&alloc::format!("<{:02x}>", b)) }
            }
            if !line.is_empty() {
                kprintln!("  {}", line);
            }
        }
        "kbd" => {
            let (irqs, ring, shell, routed) = crate::dev::kbd::stats();
            kprintln!("  {} keyboard interrupt(s), {} routed by the compositor", irqs, routed);
            kprintln!("  {} byte(s) waiting in the ring, {} handed to the shell", ring, shell);
            match crate::dev::kbd::controller_config() {
                Some(c) => kprintln!(
                    "  controller config {:#04x}: irq1 {}  port-1 clock {}  irq12 {}  translate {}",
                    c,
                    if c & 0x01 != 0 { "on" } else { "OFF" },
                    if c & 0x10 == 0 { "on" } else { "OFF" },
                    if c & 0x02 != 0 { "on" } else { "off" },
                    if c & 0x40 != 0 { "on" } else { "off" },
                ),
                None => kprintln!("  the controller did not answer a config read"),
            }
        }
        // `rng` -- bytes from the kernel generator, and what it thinks of
        // itself. The status line is the interesting half: an estimate below
        // the threshold means `fill_secret` is refusing, which is what a TLS
        // handshake will report if one is attempted now.
        "rng" => {
            use crate::gfx::console::{self, LTGRAY, LTGREEN, YELLOW};
            let (deposits, bits, seeded) = crate::rng::status();
            match rest.trim().split_whitespace().next() {
                None | Some("") | Some("status") => {
                    console::set_color(YELLOW);
                    kprintln!("[rng]");
                    console::set_color(LTGRAY);
                    // Split by source, because a pool filled by a night of
                    // disk traffic is a different situation from one filled
                    // by somebody typing, and an operator deciding whether to
                    // trust a key wants to know which happened.
                    let dev = crate::rng::device_deposits();
                    kprintln!(
                        "  {} deposit(s): {} from input, {} from storage",
                        deposits,
                        deposits.saturating_sub(dev),
                        dev
                    );
                    kprintln!("  {} of {} bits credited", bits, crate::rng::SEEDED_BITS);
                    if seeded {
                        console::set_color(LTGREEN);
                        kprintln!("  seeded -- key material will be answered");
                    } else {
                        console::set_color(YELLOW);
                        kprintln!("  not seeded -- key material is refused, type at it");
                    }
                    console::set_color(LTGRAY);
                    kprintln!("  one bit credited per event, which is an assumption and not a measurement");
                }
                Some(w) => {
                    let n: usize = w.parse().unwrap_or(16).min(64);
                    let mut buf = [0u8; 64];
                    crate::rng::fill(&mut buf[..n]);
                    let mut hex = alloc::string::String::with_capacity(n * 2);
                    const D: &[u8; 16] = b"0123456789abcdef";
                    for b in buf.iter().take(n) {
                        hex.push(D[(b >> 4) as usize] as char);
                        hex.push(D[(b & 15) as usize] as char);
                    }
                    kprintln!("  {}", hex);
                    if !seeded {
                        console::set_color(YELLOW);
                        kprintln!("  unpredictable by timing, and below the bar for a secret");
                        console::set_color(LTGRAY);
                    }
                }
            }
        }
        // Why the desktop is fast or slow on this machine, in one screen.
        "perf" => crate::gfx::perf_report(),
        // The desktop's settings, the verb behind the Settings window's
        // Desktop page: bare lists them, `desk <key> <value>` sets one and
        // writes them all to /etc/desk.
        "desk" => {
            let rest = rest.trim();
            match rest.split_once(' ') {
                None if rest.is_empty() => {
                    for (k, takes, what) in crate::gfx::settings::KEYS {
                        let v = crate::gfx::settings::get(k).unwrap_or_default();
                        kprintln!("  {:<7} {:<10} {:<18} {}", k, v, takes, what);
                    }
                }
                None => kprintln!("  usage: desk [<key> <value>] -- bare lists them"),
                Some((k, v)) => match crate::gfx::settings::set(k, v.trim()) {
                    Ok(()) => kprintln!("  {} {}", k, crate::gfx::settings::get(k).unwrap_or_default()),
                    Err(e) => kprintln!("  {}: {}", k, e),
                },
            }
        }
        "wargame" => {
            // Global Thermonuclear War (src/ai/wargame.rs): the board here, and
            // a line from the model in its present character after each turn.
            use crate::ai::wargame::{self as wg, End, Game, Side};
            use crate::gfx::console::{self, LTGRAY, LTGREEN, WHITE};
            let game = unsafe { &mut *wg::GAME.get() };
            // The board (`Game`, `End`, `Side`) is pure; this arm is the screen.
            let say = |lines: &[&str]| {
                console::set_color(LTGREEN);
                for l in lines {
                    kprintln!("{}", l);
                }
                console::set_color(WHITE);
            };
            let board = |g: &Game| {
                console::set_color(LTGREEN);
                for l in g.board() {
                    kprintln!("{}", l);
                }
                console::set_color(WHITE);
            };
            // The machine's line for the turn, on screen and in its voice.
            let speak = |g: &Game, t: &wg::Turn| {
                let dark = crate::ai::companion::decay(crate::brain::now()) >= 250;
                let l = wg::line(g, t, dark);
                console::set_color(console::LTRED);
                kprintln!("  {}", l);
                console::set_color(WHITE);
                crate::voice::say(&l);
            };
            let words: Vec<&str> = rest.split_whitespace().collect();
            match words.as_slice() {
                [] if game.is_none() => {
                    say(&wg::GREETING);
                    console::set_color(LTGRAY);
                    kprintln!("  ('wargame 1' or 'wargame 2' to choose a side)");
                    console::set_color(WHITE);
                }
                [] => board(game.as_ref().unwrap()),
                ["1"] | ["2"] | ["us"] | ["ussr"] => {
                    let side = if matches!(words[0], "1" | "us") { Side::UnitedStates } else { Side::SovietUnion };
                    let g = Game::new(side);
                    say(&[&alloc::format!("YOU ARE THE {}. I AM THE {}.", side.name(), g.machine().name()), ""]);
                    board(&g);
                    console::set_color(LTGRAY);
                    kprintln!("  ('wargame strike <1-{}>' or 'wargame hold')", wg::MAX_STRIKE);
                    console::set_color(WHITE);
                    *game = Some(g);
                }
                ["strike", n] if game.is_some() => {
                    let g = game.as_mut().unwrap();
                    let t = g.play(n.parse().unwrap_or(0));
                    if t.fired > 0 {
                        say(&[&alloc::format!("LAUNCH DETECTED: {} WARHEADS.", t.fired), &alloc::format!("RETALIATION: {} WARHEADS.", t.answered)]);
                    } else {
                        say(&["NO LAUNCH DETECTED. HOLDING."]);
                    }
                    board(g);
                    match t.end {
                        Some(End::OnlyWinningMove) => {
                            say(&[""]);
                            say(&wg::STRANGE);
                        }
                        Some(End::NoWinner) => say(&["", "WINNER: NONE"]),
                        None => {}
                    }
                    speak(g, &t);
                    if t.end.is_some() {
                        *game = None;
                    }
                }
                ["hold"] if game.is_some() => {
                    let g = game.as_mut().unwrap();
                    let t = g.play(0);
                    say(&["NO LAUNCH DETECTED. HOLDING."]);
                    board(g);
                    match t.end {
                        Some(End::OnlyWinningMove) => {
                            say(&[""]);
                            say(&wg::STRANGE);
                        }
                        Some(End::NoWinner) => say(&["", "WINNER: NONE"]),
                        None => {}
                    }
                    speak(g, &t);
                    if t.end.is_some() {
                        *game = None;
                    }
                }
                ["quit"] => {
                    *game = None;
                    say(&["GAME ABANDONED."]);
                }
                _ => kprintln!("  usage: wargame [1|2|strike <1-{}>|hold|quit]", wg::MAX_STRIKE),
            }
        }
        "research" => {
            // The research loop's operator surface (src/ai/research.rs).
            use crate::ai::research as rs;
            let args: Vec<&str> = rest.split_whitespace().collect();
            match args.as_slice() {
                [] => {
                    kprintln!("  unattended research: {}", if rs::granted() { "granted" } else { "not granted ('research trust')" });
                    let l = rs::ledger();
                    let lines: Vec<&str> = l.lines().collect();
                    kprintln!("  ledger: {} line(s){}", lines.len(), if lines.is_empty() { "" } else { ", newest last:" });
                    for x in lines.iter().skip(lines.len().saturating_sub(12)) {
                        kprintln!("    {}", x);
                    }
                }
                ["exp"] => {
                    for e in rs::EXPERIMENTS {
                        kprintln!("  {:12} {:20} {}", e.name, e.shape, e.about);
                    }
                }
                ["trust"] => kprintln!("  {}", if rs::set_grant(true) { "the research job may run unattended" } else { "could not write the grant" }),
                ["untrust"] => kprintln!("  {}", if rs::set_grant(false) { "unattended research revoked" } else { "could not write the grant" }),
                ["show", id] => match rs::load(id) {
                    Some(h) => {
                        for l in h.render().lines() {
                            kprintln!("  {}", l);
                        }
                    }
                    None => kprintln!("  no hypothesis {}", id),
                },
                ["run", exp, ..] => {
                    // research run <exp> [args...] -- <pred>, <pred> ...
                    let (head, preds) = rest.split_once("--").unwrap_or((rest, ""));
                    let head: Vec<String> = head.split_whitespace().skip(2).map(String::from).collect();
                    let predicates: Option<Vec<rs::Pred>> =
                        preds.split(',').map(str::trim).filter(|p| !p.is_empty()).map(rs::Pred::parse).collect();
                    let (Some(e), Some(predicates)) = (rs::find(exp), predicates) else {
                        kprintln!("  usage: research run <experiment> [args] -- <metric> <op> <value>, ...  ('research exp' lists them)");
                        return;
                    };
                    let Some(cmd) = (e.line)(&head) else {
                        kprintln!("  {} takes: {}", e.name, e.shape);
                        return;
                    };
                    let h = rs::Hypothesis {
                        family: alloc::format!("operator.{}", e.name),
                        claim: alloc::format!("operator: {}", rest.trim()),
                        experiment: String::from(e.name),
                        args: head,
                        seed: crate::time::rdtsc() & 0xffff_ffff,
                        predicates,
                        parent: None,
                    };
                    let id = match rs::preregister(&h) {
                        Ok(id) => id,
                        Err(why) => {
                            kprintln!("  not preregistered: {}", why);
                            return;
                        }
                    };
                    kprintln!("  preregistered {}, running: {}", id, cmd.join(" ; "));
                    crate::gfx::console::begin_capture();
                    for c in cmd.iter() {
                        execute(c, boot, acpi, interp);
                    }
                    let out = crate::gfx::console::end_capture().unwrap_or_default();
                    for l in out.lines() {
                        kprintln!("{}", l);
                    }
                    let metrics = (e.parse)(&out);
                    let v = rs::judge(&h.predicates, &metrics);
                    match rs::record(&id, &v, &metrics) {
                        Ok(()) => kprintln!("  {} -- {} ({} metric(s) measured)", id, v.word(), metrics.len()),
                        Err(why) => kprintln!("  result not recorded: {}", why),
                    }
                    if let Some(n) = rs::narrow(&h, &v) {
                        kprintln!("  next, by narrowing: research run {} {} -- ...", n.experiment, n.args.join(" "));
                    }
                }
                _ => kprintln!("  usage: research [exp|trust|untrust|show <id>|run <experiment> [args] -- <predicates>]"),
            }
        }
        "mind" if rest.trim_start().starts_with("introspect") => {
            // The preregistered introspection test (design/indicators.md).
            // `calibrate` alone picks the strengths and touches no brain.
            let args: Vec<&str> = rest.split_whitespace().skip(1).collect();
            let mut out = Vec::new();
            if args.first() == Some(&"calibrate") {
                crate::mind::calibrate(&mut out);
            } else {
                let n = args.first().and_then(|v| v.parse().ok()).unwrap_or(125usize);
                let ms = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(500u64);
                let seed = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(20261012u64);
                crate::mind::introspect(n, ms, seed, &mut out);
            }
            for l in out {
                kprintln!("{}", l);
            }
        }
        "mind" if rest.trim() == "open" => {
            // The workspace. One command because the arrangement is the point:
            // a machine reporting on itself in four places at once reads as a
            // machine doing several things, which is what it is.
            crate::gfx::mindwin::open_workspace();
            kprintln!("  four windows, gridded -- Ask, Workflows, Agent, Improve");
        }
        "mind" => {
            use crate::gfx::console::{self, LTGRAY, YELLOW};
            let (ticks, acts, episodes, suppressed, enabled, seen, tenths) =
                crate::ai::initiative::status();
            console::set_color(YELLOW);
            kprintln!("[mind]");
            console::set_color(LTGRAY);
            kprintln!(
                "  initiative {} -- {} ticks: {} acted, {} episodes queued, {} remark(s), {} stood down",
                if enabled { "on" } else { "off" },
                ticks,
                acts,
                episodes,
                crate::ai::initiative::remarks(),
                suppressed
            );
            kprintln!(
                "  loop: {} iterations seen, timer at {}.{}s",
                seen,
                tenths / 10,
                tenths % 10
            );
            // `mind [n]` -- eight lines by default, because that is what fits
            // beside the counters above without pushing them off a terminal.
            // It is an argument because a night has several hourly jobs and
            // the tail of eight can hide the one being looked for: the
            // verdict poll fires once an hour, lands early in a long night,
            // and was invisible here while every other branch was visible.
            let want = rest.trim().parse::<usize>().unwrap_or(8).clamp(1, 48);
            let tail = crate::ai::initiative::journal_tail(want);
            if tail.is_empty() {
                kprintln!("  the journal is empty; 'initiative now' forces a tick");
            }
            for line in tail {
                kprintln!("  {}", line);
            }
        }
        "initiative" => match rest.trim() {
            "off" | "quiet" => {
                crate::ai::initiative::set_enabled(false);
                kprintln!("[initiative] off -- the machine will wait to be asked");
            }
            "on" => {
                crate::ai::initiative::set_enabled(true);
                kprintln!("[initiative] on -- resident mind active");
            }
            "now" => {
                // The headless handle: one full perceive-decide-act cycle,
                // past silence and cooldown but never past busy or disabled.
                crate::ai::initiative::force_tick();
                kprintln!("[initiative] ticked -- see 'mind'");
            }
            other => kprintln!("  usage: initiative on|off|now (got '{}')", other),
        },
        "mines" | "minesweeper" => crate::gfx::desk::open_mines(),
        "network" | "netman" => crate::gfx::desk::open_netman(),
        "agentlog" => crate::gfx::desk::open_agentlog(),
        "todo" => {
            // No args opens the runbook window -- what someone clicking the
            // icon wants. `-p` prints it to the terminal for a serial run;
            // `todo <n>` ticks a step; `todo reset` clears the ticks. One
            // list, shared with the window.
            use crate::gfx::todo;
            let arg = rest.trim();
            match arg {
                "" => {
                    crate::gfx::desk::open_todo();
                    return;
                }
                "reset" => todo::reset(),
                "-p" | "p" | "list" => {}
                n => match n.parse::<usize>() {
                    Ok(i) if todo::toggle(i) => {}
                    _ => {
                        kprintln!("  usage: todo [<n>|reset|-p]   (bare opens the window)");
                        return;
                    }
                },
            }
            console::set_color(YELLOW);
            kprintln!("[todo] hardware runbook");
            console::set_color(LTGRAY);
            for (i, s) in todo::STEPS.iter().enumerate() {
                kprintln!(
                    "  {:2}  {} [{:<6}] {}",
                    i,
                    if todo::is_done(i) { "x" } else { " " },
                    s.place.tag(),
                    s.title
                );
            }
            kprintln!(
                "  {} of {} done. 'todo <n>' details+ticks in the window; '-p' prints here.",
                todo::n_done(),
                todo::STEPS.len()
            );
        }
        // Hold a key down, or let it go.
        //
        // The typed equivalent of leaning on a key, and the only way anything
        // continuous is ever tested here: serial can send a keystroke but not
        // a *held* one -- there is no make without a break -- so a game that
        // reads held keys is a game no harness can drive. `win keys` sends
        // events; this sets state.
        //
        // Held keys survive across commands on purpose, and the point is that
        // where something ends up becomes arithmetic rather than an opinion
        // about a screenshot.
        //
        // **They do not survive into `doom play`, and this said they did.**
        // `play::run` clears the down-map on entry -- deliberately, because a
        // key the operator was leaning on is not a key the player pressed --
        // and then applies its own script. So `keys hold w` before it is
        // silently discarded; the keys go in the command instead,
        // `doom play 2000 w`, or with a time, `doom play 4000 w use@1500`.
        // The claim cost a run that reported a player who never moved.
        "keys" => {
            use crate::dev::kbd;
            let mut it = rest.split_whitespace();
            let verb = it.next().unwrap_or("");
            let named = |n: &str| -> Option<u8> {
                Some(match n {
                    "w" => kbd::SC_W,
                    "a" => kbd::SC_A,
                    "s" => kbd::SC_S,
                    "d" => kbd::SC_D,
                    "left" => kbd::SC_LEFT,
                    "right" => kbd::SC_RIGHT,
                    "up" => kbd::SC_UP,
                    "down" => kbd::SC_DOWN,
                    "shift" => kbd::SC_LSHIFT,
                    "ctrl" => kbd::SC_LCTRL,
                    "space" => kbd::SC_SPACE,
                    "esc" => kbd::SC_ESC,
                    _ => return None,
                })
            };
            match verb {
                "hold" | "release" => {
                    let down = verb == "hold";
                    let mut any = false;
                    for n in it {
                        match named(n) {
                            Some(c) => {
                                kbd::force_down(c, down);
                                any = true;
                                kprintln!("  {} {}", if down { "holding" } else { "released" }, n);
                            }
                            None => kprintln!("  no key called '{}'", n),
                        }
                    }
                    if !any {
                        kprintln!("  usage: keys hold|release w a s d left right up down shift ctrl space esc");
                    }
                }
                "clear" => {
                    kbd::clear_down();
                    kprintln!("  nothing held");
                }
                "" | "status" => {
                    let names = [
                        ("w", kbd::SC_W), ("a", kbd::SC_A), ("s", kbd::SC_S), ("d", kbd::SC_D),
                        ("left", kbd::SC_LEFT), ("right", kbd::SC_RIGHT),
                        ("up", kbd::SC_UP), ("down", kbd::SC_DOWN),
                        ("shift", kbd::SC_LSHIFT), ("ctrl", kbd::SC_LCTRL),
                        ("space", kbd::SC_SPACE), ("esc", kbd::SC_ESC),
                    ];
                    let mut held = alloc::string::String::new();
                    for (n, c) in names.iter() {
                        if kbd::is_down(*c) {
                            if !held.is_empty() {
                                held.push(' ');
                            }
                            held.push_str(n);
                        }
                    }
                    if held.is_empty() {
                        kprintln!("  nothing held");
                    } else {
                        kprintln!("  held: {}", held);
                    }
                }
                other => kprintln!("  no such action: {}  (try: hold, release, clear, status)", other),
            }
        }
        // Settings: the home grid, a page by name, or a search across every
        // setting, printed -- which is how a page is found without a screen.
        "settings" => {
            let arg = rest.trim();
            if let Some(q) = arg.strip_prefix("find ") {
                for it in crate::gfx::prefs::search(q).iter().take(12) {
                    let page = crate::gfx::prefs::page(it.page).map(|p| p.title).unwrap_or("");
                    kprintln!("  {:<28} {} > {}", it.label, page, it.group);
                }
            } else if arg == "quick" {
                crate::gfx::desk::toggle_quick();
            } else if arg == "list" {
                for p in crate::gfx::prefs::PAGES.iter() {
                    kprintln!("  {:<10} {:<24} {}", p.id, p.title, (p.summary)());
                }
            } else {
                crate::gfx::setapp::open(arg);
            }
        }
        "win" => {
            use crate::gfx::desk;
            let mut it = rest.split_whitespace();
            match it.next().unwrap_or("") {
                "" | "list" => {}
                "next" => desk::cycle(false),
                // Every gesture needs a typed equivalent: serial cannot hold
                // Alt and Shift, and a control with no typed form never gets
                // tested.
                "prev" => desk::cycle(true),
                // What tints the focused caption's glass, until the Settings
                // window owns it.
                "glass" => {
                    let want = it.next().unwrap_or("");
                    if want.is_empty() {
                        kprintln!("  caption glass: {} (of {})", crate::gfx::theme::caption_tint(), crate::gfx::theme::TINTS.join(", "));
                    } else if crate::gfx::settings::set("glass", want).is_ok() {
                        kprintln!("  caption glass: {}", want);
                    } else {
                        kprintln!("  no tint '{}' -- {}", want, crate::gfx::theme::TINTS.join(", "));
                    }
                }
                // The interface's scale, in per cent: 125 by default, which is
                // Windows' choice for this panel's density.
                "scale" => {
                    match it.next().and_then(|t| t.parse::<u32>().ok()) {
                        Some(p) => match crate::gfx::settings::set("scale", &alloc::format!("{}", p)) {
                            Ok(()) => kprintln!("  interface at {}%", crate::gfx::theme::scale() / 10),
                            Err(e) => kprintln!("  {} -- 75 to 250", e),
                        },
                        None => kprintln!("  interface at {}% -- win scale <percent>, 75 to 250", crate::gfx::theme::scale() / 10),
                    }
                }
                // How long motion takes, in per cent of Hyprland's durations:
                // 100 as configured, 2000 twenty times slower -- which is how
                // an arrival lasting 410 ms gets photographed by a harness
                // whose screenshot takes seconds -- and 0 for none at all.
                "anim" => {
                    match it.next().and_then(|t| t.parse::<u32>().ok()) {
                        // Not through `settings`: a test slowing motion down to
                        // photograph it must not write that into /etc/desk.
                        Some(p) => {
                            crate::gfx::anim::set_speed(p);
                            kprintln!("  motion at {}% of its configured duration", crate::gfx::anim::speed());
                        }
                        None => kprintln!("  motion at {}% of its configured duration -- win anim <percent>, 0 for none", crate::gfx::anim::speed()),
                    }
                }
                // The typed equivalent of the wheel over the terminal. Serial
                // cannot inject PS/2 packets, so a scrollback reachable only
                // by a wheel is a scrollback nothing ever checks -- the same
                // reason `win keys` exists at all.
                "scroll" => {
                    let arg = it.next().unwrap_or("");
                    let by: isize = match arg {
                        "end" | "" => -(crate::gfx::console::view_of(
                            crate::gfx::console::USER,
                        ) as isize),
                        n => n.parse().unwrap_or(0),
                    };
                    let moved = crate::gfx::console::scroll_view(
                        crate::gfx::console::USER,
                        by,
                    );
                    // Read *before* printing. `kprintln!` writes, and every
                    // write snaps the view back to the tail -- so a message
                    // that read the view while rendering itself would always
                    // report zero, which is exactly what it did.
                    let now = crate::gfx::console::view_of(crate::gfx::console::USER);
                    let kept = crate::gfx::console::history_of(crate::gfx::console::USER);
                    if moved {
                        crate::gfx::render::invalidate();
                    }
                    kprintln!("  {} row(s) back of {} kept", now, kept);
                }
                // Focus the terminal without reaching for the mouse.
                //
                // `open` leaves the new window focused on purpose, which is
                // right for a person and leaves a headless driver typing into
                // whatever it just opened: the next line goes to the panel and
                // its Enter presses whatever the panel had focused. That is
                // how the first test of an application deleted the item it had
                // just added.
                // Opens it as the desktop icon does -- creating it on a clean
                // desktop, restoring it if minimised -- because typing this is
                // asking for the terminal, and a verb that only raised one
                // that already showed left a headless driver no way to put a
                // terminal on screen at all.
                "term" => desk::open_terminal(),
                // Clearing the screen, and clearing the screen around one
                // thing. Neither is the other with an argument, so they are
                // two verbs. Minimised and not closed -- the terminal and the
                // Program Manager are `closable: false`, and a command that
                // destroyed the shell to tidy the screen would be one nobody
                // could come back from.
                "only" | "solo" => desk::minimise_others(),
                "min" | "hide" => {
                    if !desk::minimise_focused() {
                        kprintln!("  nothing focused");
                    }
                }
                "clear" | "none" => {
                    desk::minimise_all();
                    crate::gfx::render::invalidate();
                }
                // `win round [n]` -- the focused window's corner radius, 0 for
                // a plain rectangle. Exposed on the shell rather than settled
                // in the theme because whether rounded corners belong on a
                // desktop that otherwise looks like 98 is a taste question,
                // and the mechanism should not depend on the answer.
                // Tiling. The gesture an operator arriving from any modern
                // desktop tries first, and the one `snap_release` could only
                // half answer because a drag has no keyboard.
                "tile" => {
                    use desk::Tile;
                    let which = it.next().unwrap_or("grid");
                    let t = match which {
                        "left" | "l" => Some(Tile::Left),
                        "right" | "r" => Some(Tile::Right),
                        "tl" | "topleft" => Some(Tile::TopLeft),
                        "tr" | "topright" => Some(Tile::TopRight),
                        "bl" | "bottomleft" => Some(Tile::BottomLeft),
                        "br" | "bottomright" => Some(Tile::BottomRight),
                        "full" | "max" => Some(Tile::Full),
                        _ => None,
                    };
                    match t {
                        Some(t) => match desk::tile_focused(t) {
                            true => kprintln!("  tiled {}", which),
                            false => kprintln!("  no focused window"),
                        },
                        None if which == "grid" || which == "all" => {
                            match desk::tile_all() {
                                0 => kprintln!("  nothing to tile"),
                                n => kprintln!("  {} window(s) into a grid", n),
                            }
                        }
                        // The workbench, by name. Without this the only way
                        // back to it was `mind open`, which re-opens the four
                        // windows rather than re-placing them -- so the
                        // workspace's own "Grid" button was a one-way door out
                        // of the layout `tile_workspace`'s doc argues for.
                        None if which == "workspace" || which == "work" => {
                            match desk::tile_workspace("Workflows", "Ask", "Agent", "Improve") {
                                0 => kprintln!("  the workspace is not open -- 'mind open'"),
                                n => kprintln!("  {} window(s) back to the workbench", n),
                            }
                        }
                        None => kprintln!(
                            "  usage: win tile left|right|tl|tr|bl|br|full|grid|workspace"
                        ),
                    }
                }
                "round" => {
                    let r: u32 = it.next().and_then(|w| w.parse().ok()).unwrap_or(12);
                    match desk::set_round(r) {
                        true => kprintln!("  corner radius {}", r),
                        false => kprintln!("  no focused window"),
                    }
                }
                "open" => {
                    let what = it.next().unwrap_or("status");
                    // Every settings page is a page of the one Settings window.
                    if what == "settings" || what.starts_with("set:") {
                        crate::gfx::setapp::open(what.strip_prefix("set:").unwrap_or(""));
                        return;
                    }
                    match crate::gfx::ui::panel_named(what) {
                        // The panel names its own window. `win open wifi`
                        // asked for a page, not for a window called "wifi",
                        // and a title bar that echoes the command word tells
                        // the operator nothing they did not just type.
                        Some(p) => {
                            let title = p.title.clone();
                            let typing = p.wants_typing();
                            // A name that is a route keeps it, so the window
                            // can be rebuilt when what it shows changes.
                            if what.contains(':') {
                                desk::open_routed(&title, p, what);
                            } else if what == "search" {
                                // Asking for the search box twice should give
                                // the search box, not a second one beside it.
                                desk::show_routed(&title, p, what);
                            } else {
                                desk::open(&title, p);
                            }
                            // Opened from the prompt, so the operator is at
                            // the keyboard typing commands: leave them there --
                            // unless the panel is asking to be typed into, in
                            // which case that *is* where they are.
                            //
                            // `open` keeps focus on the new window, which is
                            // right when it was opened by a click on an icon
                            // or a menu -- attention is already on the window.
                            // It is wrong here, and not only for a headless
                            // driver: the desktop takes *every* key while a
                            // non-terminal window has focus, so the next line
                            // typed goes into the window that just appeared
                            // and its Enter presses whatever that window had
                            // focused. Opening a to-do list and typing the
                            // next command added the command as an item, and
                            // an earlier arrangement of the same panel deleted
                            // one instead.
                            if !typing {
                                desk::focus_terminal();
                            }
                        }
                        None => {
                            kprintln!("  no such panel: {}", what);
                            kprintln!("  try: status, programs");
                            return;
                        }
                    }
                }
                "keys" => {
                    // Feed keystrokes to the desktop as if typed. Alt-Tab,
                    // Alt-Space and the arrows have no wire representation over
                    // serial, so without this the window manager could only be
                    // driven by a person sitting at the machine -- and an
                    // interface that cannot be driven headlessly does not get
                    // tested.
                    for k in crate::gfx::ui::parse_keys(rest[4..].trim()) {
                        if let desk::Route::Shell(_) = desk::key(k) {
                            // The terminal had focus and would have typed it.
                        }
                    }
                }
                other => {
                    kprintln!("  no such action: {}", other);
                    kprintln!(
                        "  usage: win [list|next|prev|term|only|min|clear|scroll <n>|open <panel>|keys <spec>]"
                    );
                    return;
                }
            }
            desk::trace("windows");
        }
        "linux" => {
            use crate::linux;
            let mut words = rest.split_whitespace();
            match words.next().unwrap_or("") {
                "run" => {
                    // Split as a shell would, so `bash -c 'echo a b'` hands
                    // bash one argument rather than three fragments of quote.
                    let quoted = guest_words(rest.trim_start().strip_prefix("run").unwrap_or(""));
                    let mut words = quoted.iter().map(|w| w.as_str());
                    let Some(path) = words.next() else {
                        kprintln!("  usage: linux run <path to an ELF in the namespace>");
                        return;
                    };
                    let Some(bytes) = linux::disk::program_bytes(path) else {
                        kprintln!("  no such blob: {}", path);
                        return;
                    };
                    if let Some(why) = linux::busy() {
                        kprintln!("  {}", why);
                        return;
                    }
                    // Everything after the path is the guest's argv, with the
                    // path itself as argv[0], which is what a program expects
                    // and what busybox dispatches on.
                    let mut argv: alloc::vec::Vec<&str> = alloc::vec![path];
                    argv.extend(words.clone());
                    match linux::load::load(&bytes, &argv) {
                        Ok(mut g) => {
                            console::set_color(YELLOW);
                            kprintln!(
                                "[linux] {} byte(s), {} segment(s), {} byte span at {:#x}, entry {:#x}",
                                bytes.len(), g.segments, g.span, g.base, g.entry
                            );
                            console::set_color(LTGRAY);
                            // Which interpreter, and where it went. Said out
                            // loud because "it ran" and "it ran under the libc
                            // you meant" are different facts, and on a machine
                            // carrying two of them the second is the one
                            // nobody can check any other way.
                            if let Some(phys) = g.image_backing {
                                kprintln!(
                                    "  image mapped at {:#x}, backed by heap pages at {:#x}",
                                    g.base, phys
                                );
                            }
                            if let Some((path, base, entry)) = &g.interp {
                                kprintln!(
                                    "  interpreter {} at {:#x}, its entry {:#x}",
                                    path, base, entry
                                );
                            }
                            kprintln!(
                                "  ring 3, one address space -- only its own pages carry the U bit"
                            );
                            // Safety: the whole of stage 0 is this call. The
                            // guest's pages are armed, so a fault at least
                            // names them.
                            let r = unsafe { linux::load::run(&mut g, linux::syscall::limit()) };
                            let calls = linux::syscall::trace();
                            for c in &calls {
                                if let Some(p) = c.path() {
                                    kprintln!(
                                        "  {:>3} {:<16} {} -> {}",
                                        c.nr & !linux::i386::TAG, linux::syscall::name_of(c.nr), p, c.ret as i64
                                    );
                                    continue;
                                }
                                kprintln!(
                                    "  {:>3} {:<16} {:#x} {:#x} {:#x} -> {} {}",
                                    c.nr,
                                    linux::syscall::name_of(c.nr),
                                    c.args[0], c.args[1], c.args[2],
                                    c.ret as i64,
                                    if c.served { "" } else { "(unimplemented)" }
                                );
                            }
                            if r & linux::syscall::OVERRAN != 0 {
                                console::set_color(YELLOW);
                                kprintln!(
                                    "  killed for running too long after {} syscall(s), machine intact",
                                    calls.len()
                                );
                                console::set_color(LTGRAY);
                            } else if r & linux::syscall::FAULTED != 0 {
                                // Said before the summary line, because the
                                // address is the whole of what a person wants
                                // and the vector is what they already knew.
                                if let (Some(f), Some((at_rip, at_cr2, at_rsp))) =
                                    (linux::syscall::last_fault(), linux::syscall::fault_where())
                                {
                                    let g = f.regs;
                                    kprintln!("  rip {:#x} in {}", g.rip, at_rip);
                                    if g.vector == 14 {
                                        kprintln!(
                                            "  reached for {:#x}, which is {} (error {:#x})",
                                            f.cr2, at_cr2, g.err
                                        );
                                    }
                                    kprintln!("  rsp {:#x} in {}", g.rsp, at_rsp);
                                    // Every register, each said in words when
                                    // it points at something the guest owns.
                                    // Which one matters is not knowable in
                                    // advance -- the last one that did was
                                    // `rdi`, holding a null nobody had asked
                                    // about.
                                    for (name, v, what) in
                                        linux::syscall::fault_regs().unwrap_or_default()
                                    {
                                        if what.starts_with("nothing") {
                                            kprintln!("    {} {:#018x}", name, v);
                                        } else {
                                            kprintln!("    {} {:#018x}  {}", name, v, what);
                                        }
                                    }
                                    // Only the words that point at something
                                    // are printed. A stack is mostly saved
                                    // registers and small integers, and
                                    // listing those buries the one or two
                                    // that are addresses -- which are the
                                    // whole reason to look.
                                    if let Some(ws) = linux::syscall::fault_stack() {
                                        for (at, v, what) in ws {
                                            if !what.starts_with("nothing") {
                                                kprintln!(
                                                    "    [rsp+{:#04x}] {:#018x}  {}",
                                                    at - f.regs.rsp,
                                                    v,
                                                    what
                                                );
                                            }
                                        }
                                    }
                                }
                                console::set_color(YELLOW);
                                kprintln!(
                                    "  killed by fault {:#04x} after {} syscall(s), machine intact",
                                    r & 0xFFFF_FFFF, calls.len()
                                );
                                console::set_color(LTGRAY);
                            } else if r & linux::syscall::SIGNALED != 0 {
                                kprintln!(
                                    "  ended by signal {} after {} syscall(s), machine intact",
                                    r & 0x7F,
                                    calls.len()
                                );
                            } else if r & linux::syscall::EXITED != 0 {
                                kprintln!(
                                    "  exited {} after {} syscall(s)",
                                    r & 0xFFFF_FFFF, calls.len()
                                );
                            } else {
                                kprintln!("  returned without exiting -- {} syscall(s)", calls.len());
                            }
                        }
                        Err(why) => {
                            kprintln!("  will not run it: {}", why);
                            // Name the path it wanted. The refusal cannot: its
                            // error type is a `&'static str`, and a message
                            // about "the interpreter this binary names"
                            // without the name in it sends somebody looking
                            // for a file they cannot identify.
                            if let Some(want) = linux::load::wants(&bytes) {
                                let here = crate::sysbox::blob_len(&want).is_some();
                                kprintln!(
                                    "  it asks for {}, which is {}",
                                    want,
                                    if here { "here" } else { "not in the namespace" }
                                );
                                if !here {
                                    kprintln!("  'linux libc' lists what this machine has");
                                }
                            }
                        }
                    }
                }
                "bg" => {
                    let quoted = guest_words(rest.trim_start().strip_prefix("bg").unwrap_or(""));
                    let mut words = quoted.iter().map(|w| w.as_str());
                    let Some(path) = words.next() else {
                        kprintln!("  usage: linux bg <path> [args...]   -- runs beside the shell");
                        return;
                    };
                    let args: alloc::vec::Vec<&str> = words.collect();
                    match linux::start_job(path, &args) {
                        Ok(id) => kprintln!("  [job {}] started -- 'jobs' to see it, 'kill {}' to end it", id, id),
                        Err(why) => kprintln!("  {}", why),
                    }
                }
                "mount" => {
                    // linux mount <guest path> <partition>: a FAT volume or
                    // an EROFS image the next guests read in place, by range.
                    // An EROFS image at / is the guests' root filesystem.
                    match (words.next(), words.next().and_then(|n| n.parse::<u32>().ok())) {
                        (Some(at), Some(n)) => match linux::disk::mount(at, n) {
                            Ok(()) if at == "/" => {
                                kprintln!("  partition {} is the guests' root filesystem, under /proc, /dev, /run, /tmp and the namespace", n);
                                linux::services::begin_session();
                                kprintln!("  session: {} for runtime files, the session bus at {}", linux::services::RUNTIME_DIR, linux::services::SESSION_BUS);
                            }
                            Ok(()) => kprintln!("  partition {} is at {} for guests, read-only, read in place", n, at),
                            Err(e) => kprintln!("  {}", e),
                        },
                        _ => {
                            for (p, kind, bs) in linux::disk::mounts() {
                                kprintln!("  {}  {}, {} B blocks", p, kind, bs);
                            }
                            kprintln!("  usage: linux mount <path> <partition>   ('fat' lists partitions)");
                        }
                    }
                }
                "cwd" => {
                    if let Some(p) = words.next() {
                        linux::syscall::set_start_cwd(p);
                    }
                    kprintln!("  the next guest starts in {}", linux::syscall::start_cwd());
                }
                "env" => {
                    let rest: alloc::vec::Vec<&str> = words.collect();
                    for e in &rest {
                        linux::syscall::set_env(e);
                    }
                    console::set_color(YELLOW);
                    kprintln!("[env] what the next guest is handed");
                    console::set_color(LTGRAY);
                    for e in linux::syscall::environ() {
                        kprintln!("  {}", e);
                    }
                    if rest.is_empty() {
                        kprintln!("  'linux env K=V' sets one, 'linux env K=' removes it");
                        kprintln!("  'linux env LD_DEBUG=all' makes ld.so narrate its own work");
                    }
                }
                "space" => {
                    let arg = words.next().unwrap_or("");
                    console::set_color(YELLOW);
                    kprintln!("[space] whether a guest gets a page-table root of its own");
                    console::set_color(LTGRAY);
                    match arg {
                        "on" => linux::load::set_own_space(true),
                        "off" => linux::load::set_own_space(false),
                        "" => {}
                        _ => kprintln!("  'linux space [on|off]'"),
                    }
                    if linux::load::own_space() {
                        kprintln!("  on -- the next guest runs on a root of its own");
                        kprintln!("  It shares every mapping with the kernel's, so nothing");
                        kprintln!("  observable should change. That is the test: a fixture");
                        kprintln!("  behaving identically says the guest lifecycle survives a");
                        kprintln!("  non-kernel CR3, which has to hold before anything diverges.");
                    } else {
                        kprintln!("  off -- guests run on the kernel's root, as they always have");
                    }
                }
                "memlog" => {
                    let on = words.next() != Some("off");
                    linux::syscall::MEMLOG.store(on, core::sync::atomic::Ordering::Relaxed);
                    kprintln!("  memory-map calls are {} as they happen", if on { "printed" } else { "not printed" });
                }
                "snd" => linux::snd::report(),
                "waits" => linux::prof::inflight(),
                "feat" => {
                    use core::sync::atomic::Ordering::Relaxed;
                    let name = words.next().unwrap_or("");
                    let on = words.next() != Some("off");
                    let flags: [(&str, &core::sync::atomic::AtomicBool); 10] = [
                        ("kick", &linux::syscall::FEAT_KICK),
                        ("idle", &crate::sky::server::FEAT_IDLE),
                        ("desk", &crate::sky::server::FEAT_DESK),
                        ("big", &linux::syscall::FEAT_BIG),
                        ("shoot", &linux::syscall::FEAT_SHOOT),
                        ("nap", &linux::syscall::NAP),
                        ("spread", &linux::syscall::SPREAD),
                        ("lock", &crate::sky::server::FEAT_LOCK),
                        ("hover", &crate::sky::server::FEAT_HOVER),
                        ("netctl", &crate::sky::server::FEAT_NETCTL),
                    ];
                    for (n, f) in flags.iter() {
                        if name == "all" || name == *n {
                            f.store(on, Relaxed);
                        }
                    }
                    for (n, f) in flags.iter() {
                        kprintln!("  {:<8} {}", n, if f.load(Relaxed) { "on" } else { "off" });
                    }
                }
                "nap" => {
                    let on = words.next() != Some("off");
                    linux::syscall::NAP.store(on, core::sync::atomic::Ordering::Relaxed);
                    kprintln!("  a guest's waits {}", if on { "nap until woken or a tick passes" } else { "yield and come straight back" });
                }
                // The last calls of every live session, as they stand: what a
                // guest that has stopped making progress was last asking for.
                "tail" => {
                    let n = words.next().and_then(|w| w.parse::<usize>().ok()).unwrap_or(60);
                    for sid in 0..linux::session::MAX {
                        let calls = linux::session::take_tail(sid);
                        if calls.is_empty() {
                            continue;
                        }
                        kprintln!("  session {}: last {} of {}", sid, n.min(calls.len()), calls.len());
                        for c in calls.iter().rev().take(n).rev() {
                            kprintln!(
                                "  {:>3} {:<16} {:#x} {:#x} {:#x} {:#x} {:#x} -> {}",
                                c.nr & !linux::i386::TAG, linux::syscall::name_of(c.nr),
                                c.args[0], c.args[1], c.args[2], c.args[3], c.args[4], c.ret as i64
                            );
                        }
                    }
                }
                "cores" => {
                    match words.next() {
                        Some("one") => linux::syscall::SPREAD.store(false, core::sync::atomic::Ordering::Relaxed),
                        Some("all") => {
                            linux::syscall::SPREAD.store(true, core::sync::atomic::Ordering::Relaxed);
                            linux::syscall::SPARE_BSP.store(true, core::sync::atomic::Ordering::Relaxed);
                        }
                        Some("any") => {
                            linux::syscall::SPREAD.store(true, core::sync::atomic::Ordering::Relaxed);
                            linux::syscall::SPARE_BSP.store(false, core::sync::atomic::Ordering::Relaxed);
                        }
                        _ => {}
                    }
                    kprintln!(
                        "  guests run on {}",
                        if linux::syscall::SPREAD.load(core::sync::atomic::Ordering::Relaxed) { "every core" } else { "the core that started them" }
                    );
                }
                "prof" => match words.next() {
                    Some("on") => {
                        linux::prof::reset();
                        linux::prof::ON.store(true, core::sync::atomic::Ordering::Relaxed);
                        kprintln!("  profiling guests: kernel time per call, ring-3 samples per core");
                    }
                    Some("off") => linux::prof::ON.store(false, core::sync::atomic::Ordering::Relaxed),
                    _ => linux::prof::report(),
                },
                "fills" => {
                    let f = &linux::syscall::FILLS;
                    let n = f[0].load(core::sync::atomic::Ordering::Relaxed).max(1);
                    let mhz = crate::time::tsc_mhz().max(1);
                    kprintln!(
                        "  {} file page(s) filled: {} us waiting for the guest lock, {} us reading, each",
                        f[0].load(core::sync::atomic::Ordering::Relaxed),
                        f[1].load(core::sync::atomic::Ordering::Relaxed) / n / mhz,
                        f[2].load(core::sync::atomic::Ordering::Relaxed) / n / mhz
                    );
                    let c = &linux::fork::COPIED;
                    let ld = |i: usize| c[i].load(core::sync::atomic::Ordering::Relaxed);
                    kprintln!(
                        "  {} fork(s), {} us each: {} promise(s) carried, {} demand page(s) and {} other page(s) copied",
                        ld(3), ld(4) / ld(3).max(1) / mhz, ld(0), ld(1), ld(2)
                    );
                    let ph = &linux::fork::PHASES;
                    let pl = |i: usize| ph[i].load(core::sync::atomic::Ordering::Relaxed);
                    let pn = pl(3).max(1);
                    kprintln!(
                        "  {} child(ren) reaped: {} us fork to start, {} us start to finish, {} us finish to reaped, each",
                        pl(3), pl(0) / pn / mhz, pl(1) / pn / mhz, pl(2) / pn / mhz
                    );
                    let w = &linux::fork::WAITS;
                    kprintln!("  a reaping wait4: {} us inside it, {} round(s) of its loop, each",
                        w[0].load(core::sync::atomic::Ordering::Relaxed) / pn / mhz,
                        w[1].load(core::sync::atomic::Ordering::Relaxed) / pn);
                    let ff = &crate::cpu::idt::FILE_FAULTS;
                    let fl = &linux::syscall::FILL_FAIL;
                    let g = |a: &core::sync::atomic::AtomicU64| a.load(core::sync::atomic::Ordering::Relaxed);
                    kprintln!("  file faults: {} by trampoline, {} on the IST stack, {} refused; fills failed: {} no record, {} short image read, {} short other read",
                        g(&ff[0]), g(&ff[1]), g(&ff[2]), g(&fl[0]), g(&fl[1]), g(&fl[2]));
                    let r = &crate::store::block::READS;
                    let rn = r[0].load(core::sync::atomic::Ordering::Relaxed).max(1);
                    kprintln!(
                        "  {} disk read(s), {} sector(s) each, {} us each",
                        r[0].load(core::sync::atomic::Ordering::Relaxed),
                        r[1].load(core::sync::atomic::Ordering::Relaxed) / rn,
                        r[2].load(core::sync::atomic::Ordering::Relaxed) / rn / mhz
                    );
                }
                "unserved" => {
                    if words.next() == Some("clear") {
                        for n in linux::syscall::UNSERVED.iter().chain(linux::syscall::UNSERVED_32.iter()) {
                            n.store(0, core::sync::atomic::Ordering::Relaxed);
                        }
                        kprintln!("  forgotten");
                    } else {
                        let rows = linux::syscall::unserved();
                        if rows.is_empty() {
                            kprintln!("  no guest has been refused a call");
                        }
                        for (name, i386, n, nr) in rows {
                            kprintln!("  {:>8}  {:>3} {}{}", n, nr, name, if i386 { "  (i386)" } else { "" });
                        }
                    }
                }
                "misses" => {
                    let on = words.next() != Some("off");
                    linux::syscall::MISSES.store(on, core::sync::atomic::Ordering::Relaxed);
                    kprintln!("  refused paths are {} as they happen", if on { "printed" } else { "not printed" });
                }
                "deadline" => {
                    let arg = words.next().unwrap_or("");
                    console::set_color(YELLOW);
                    kprintln!("[deadline] how long the next guest may run");
                    console::set_color(LTGRAY);
                    let hz = crate::TIMER_HZ as u64;
                    match arg {
                        "" => {}
                        "off" => {
                            linux::syscall::set_limit(0);
                            kprintln!("  no limit -- a guest that does not return takes the");
                            kprintln!("  machine, and only a reboot gets it back. This is how");
                            kprintln!("  a rendered frame gets photographed and it is the only");
                            kprintln!("  reason it is offered.");
                        }
                        n => match n.parse::<u64>() {
                            Ok(secs) if secs > 0 && secs <= 3600 => {
                                linux::syscall::set_limit(secs * hz);
                            }
                            _ => kprintln!("  'linux deadline <seconds>' up to 3600, or 'off'"),
                        },
                    }
                    let t = linux::syscall::limit();
                    if t == 0 {
                        kprintln!("  currently: no limit");
                    } else {
                        kprintln!("  currently: {} s ({} ticks)", t / hz, t);
                    }
                }
                "feed" => {
                    // The only way an event reaches a *running* guest. A
                    // device opens at the present, so anything typed at the
                    // prompt beforehand is deliberately not delivered, and
                    // `drive.py` cannot type while a guest holds the machine.
                    let spec: alloc::vec::Vec<&str> = words.collect();
                    let spec = spec.join(" ");
                    console::set_color(YELLOW);
                    kprintln!("[feed] scheduled input for the next guest");
                    console::set_color(LTGRAY);
                    if spec.is_empty() {
                        kprintln!("  'linux feed shift@200 -shift@400' arms a script in");
                        kprintln!("  milliseconds from now, a leading minus being a release.");
                        kprintln!("  Keys: shift rshift ctrl rctrl up down left right.");
                        kprintln!("  The modifiers leave nothing in the shell's own input ring;");
                        kprintln!("  the arrows do, so a script using them costs one junk line.");
                        kprintln!("  {} still armed", linux::input::armed());
                        let (t, f, b) = linux::input::feed_stats();
                        kprintln!("  {} tick(s) seen, {} delivered, base {}", t, f, b);
                        kprintln!("  now {}", crate::dev::lapic::ticks());
                    } else {
                        match linux::input::arm(&spec) {
                            Ok(n) => kprintln!("  {} step(s) armed", n),
                            Err(e) => kprintln!("  {}", e),
                        }
                    }
                }
                "libc" => {
                    console::set_color(YELLOW);
                    kprintln!("[libc]");
                    console::set_color(LTGRAY);
                    kprintln!("  Nothing here chooses a libc. A binary names its interpreter and");
                    kprintln!("  the loader loads whatever is at that path, so both may be");
                    kprintln!("  installed and each program takes its own. What cannot happen is");
                    kprintln!("  two of them inside one process.");
                    let mut n = 0;
                    for (path, what, here) in linux::load::installed() {
                        if here {
                            n += 1;
                            console::set_color(LTGREEN);
                        } else {
                            console::set_color(LTGRAY);
                        }
                        kprintln!(
                            "  {:<30} {:<22} {}",
                            path,
                            what,
                            if here { "installed" } else { "absent" }
                        );
                    }
                    console::set_color(LTGRAY);
                    if n == 0 {
                        kprintln!("  none of them, so only static binaries run here");
                    }
                }
                "trace" => {
                    let calls = linux::syscall::trace();
                    kprintln!("  {} call(s) recorded", calls.len());
                    for c in &calls {
                        if let Some(p) = c.path() {
                            kprintln!(
                                "  {:>3} {:<16} {} -> {}",
                                c.nr & !linux::i386::TAG, linux::syscall::name_of(c.nr), p, c.ret as i64
                            );
                            continue;
                        }
                        kprintln!(
                            "  {:>3} {:<16} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x} -> {}",
                            c.nr & !linux::i386::TAG, linux::syscall::name_of(c.nr),
                            c.args[0], c.args[1], c.args[2], c.args[3], c.args[4], c.args[5],
                            c.ret as i64
                        );
                    }
                }
                _ => {
                    console::set_color(YELLOW);
                    kprintln!("[linux]");
                    console::set_color(LTGRAY);
                    kprintln!(
                        "  the syscall trap is {}",
                        if linux::syscall::armed() { "armed" } else { "not armed yet" }
                    );
                    for (path, what, here) in linux::load::installed() {
                        if here {
                            kprintln!("  {} is installed ({})", path, what);
                        }
                    }
                    kprintln!("  linux run <path>   load a binary and run it at ring 3");
                    kprintln!("  linux libc         which interpreters this machine has");
                    kprintln!("  linux env [K=V]    what the next guest is handed");
                    kprintln!("  linux trace        what the last guest asked for");
                }
            }
        }
        "tensor" => {
            let ok = crate::ai::selftest();
            if ok {
                console::set_color(LTGREEN);
                kprintln!("  all tensor selftests passed");
            } else {
                console::set_color(LTRED);
                kprintln!("  TENSOR SELFTESTS FAILED");
            }
            console::set_color(WHITE);
        }
        // `bench` alone is the matmul rail a person reads; `bench report`
        // is every rail in one block a program reads. Same measurements
        // underneath, because two of them is how two answers to "did this
        // regress" come to disagree.
        // The `ai.bpb` rail, taken on its own and broken into its parts.
        //
        // The rail reports one integer because a rail is a number two builds
        // are compared on. A person wants to know what was read, how much of
        // it, and whether the figure is a model that has learned something or
        // a window so short it is measuring its own first line.
        "bench" if rest.trim().starts_with("bpb") => {
            use crate::ai::progress;
            let arg = rest.trim()[3..].trim();
            let want = arg.parse::<usize>().unwrap_or(progress::RAIL_BYTES);
            console::set_color(YELLOW);
            kprintln!("[bpb] how well this machine predicts its own history");
            console::set_color(LTGRAY);
            let text = progress::own_history(want);
            kprintln!("  history    {} B of {}", text.len(), progress::SOURCES.join(", "));
            match if text.len() < 64 {
                Some(None)
            } else {
                crate::ai::with_engine(|e| progress::measure(e, &text, progress::RAIL_TOKENS))
            } {
                None => kprintln!("  no engine, or another task holds it"),
                Some(None) if text.len() < 64 => {
                    kprintln!("  too little history to read -- the journal fills as the mind runs")
                }
                Some(None) => kprintln!("  no checkpoint loaded, so there is nothing predicting"),
                Some(Some(b)) => {
                    kprintln!("  scored     {} token(s), {} byte(s)", b.tokens, b.bytes);
                    kprintln!("  bits       {:.1}", b.bits);
                    kprintln!("  per byte   {:.3}", b.per_byte());
                    kprintln!("  per token  {:.3}", b.per_token());
                    kprintln!("  lower is a better predictor. The 1991 signal is the *change*");
                    kprintln!("  between two builds, which 'bench report' hands to rails.py");
                }
            }
        }
        "bench" if rest.trim() == "report" => crate::bench::report(),
        "bench" => crate::ai::bench(),
        "model" => crate::ai::model_demo(),
        // The two pictures that come before a renderer: the WAD's own
        // palette, and its level seen from above. Both go through
        // `port::Surface`, which is the surface the renderer will draw into --
        // so the path being proven is the path that will be used, rather than
        // a convenient stand-in for it.
        "mouse" => {
            let mut it = rest.split_whitespace();
            match it.next() {
                None | Some("status") => {
                    let s = crate::dev::mouse::peek();
                    kprintln!(
                        "  pointer {}, at {},{}  buttons{}{}",
                        if crate::dev::mouse::present() { "present" } else { "absent" },
                        s.x,
                        s.y,
                        if s.left { " left" } else { "" },
                        if s.right { " right" } else { "" }
                    );
                    let (irqs, packets, resyncs, stale, rescued) = crate::dev::mouse::stats();
                    kprintln!(
                        "  ps/2    {} interrupt(s), {} packet(s), {} byte(s) dropped to resync, {} half-packet(s) abandoned, {} byte(s) rescued",
                        irqs, packets, resyncs, stale, rescued
                    );
                    let (ps2_wheel, down, up) = crate::dev::mouse::wheel_stats();
                    kprintln!(
                        "  wheel   ps/2 {}, {} notch(es) down and {} up seen",
                        if ps2_wheel { "enabled" } else { "not offered" },
                        down,
                        up
                    );
                    crate::dev::usbhid::report();
                }
                Some("move") => {
                    let dx = it.next().and_then(|t| t.parse::<i32>().ok());
                    let dy = it.next().and_then(|t| t.parse::<i32>().ok()).unwrap_or(0);
                    match dx {
                        None => kprintln!("  usage: mouse move <dx> [dy]"),
                        Some(dx) => {
                            let s = crate::dev::mouse::peek();
                            crate::dev::mouse::apply_exact(dx, dy, s.left, s.right, 0);
                            let now = crate::dev::mouse::peek();
                            kprintln!("  moved {},{} -- pointer now at {},{}", dx, dy, now.x, now.y);
                        }
                    }
                }
                Some(w @ ("down" | "up" | "click")) => {
                    let which = it.next().unwrap_or("left");
                    let right = which == "right";
                    let down = w != "up";
                    let s = crate::dev::mouse::peek();
                    let (l, r) = if right { (s.left, down) } else { (down, s.right) };
                    crate::dev::mouse::apply(0, 0, l, r, 0);
                    // A click is a press and a release, and the release has to
                    // happen: a button left down is a button every later
                    // command in the script is holding.
                    if w == "click" {
                        crate::dev::mouse::apply(0, 0, s.left, s.right, 0);
                    }
                    kprintln!("  {} {}", w, which);
                }
                Some(other) => kprintln!("  no idea what '{}' is (try: status, move, down, up, click)", other),
            }
        }
        // The seam a ported program reaches this machine through, and the
        // only way to look at it before there is a program.
        "port" => {
            match rest.trim() {
                "" | "status" => {
                    kprintln!("  files a ported program can reach:");
                    let names = crate::port::files::names();
                    if names.is_empty() {
                        kprintln!("    (none -- nothing was found on the boot volume)");
                    }
                    for n in names {
                        let len = crate::port::files::get(n).map(|b| b.len()).unwrap_or(0);
                        kprintln!("    {}  {} B", n, len);
                    }
                    kprintln!(
                        "  clock {}, screen {}",
                        if crate::port::clock::ready() { "calibrated" } else { "UNCALIBRATED" },
                        crate::gfx::lease::holder().map_or("free", |o| o.name())
                    );
                    kprintln!("  'port bars' draws a test frame through the surface");
                }
                // The whole indexed-frame path, with something a person can
                // check by looking. Every element of it is exercised -- the
                // 256-entry palette, the pre-encode into the screen's word
                // order, the row expansion, the integer scale and the blit --
                // and if any of them is wrong the picture is wrong in a way
                // that needs no debugger. A renderer put on top of an untested
                // present path is two unknowns at once.
                // `bars` waits for a key; `bars <ms>` returns on its own.
                //
                // The bounded form is not a convenience, it is the only way
                // this is ever tested. `drive.py` sends the next command when
                // it sees a prompt, and a program that owns the screen until
                // somebody presses a key never gives the prompt back -- so the
                // keystroke that would end it is the one command the harness
                // cannot deliver. The first run of this deadlocked exactly
                // there, with two commands unsent.
                //
                // Every full-screen program that follows needs the same thing.
                b if b == "bars" || b.starts_with("bars ") => {
                    let hold_ms: u64 = b
                        .strip_prefix("bars")
                        .map(|t| t.trim())
                        .filter(|t| !t.is_empty())
                        .and_then(|t| t.parse().ok())
                        .unwrap_or(0);
                    crate::port::with_screen(|| {
                        let Some(mut surf) = crate::port::Surface::new(320, 200) else {
                            kprintln!("  no framebuffer");
                            return;
                        };
                        // A palette that makes an index legible: sixteen hues
                        // by sixteen brightnesses, so a wrong byte lands in
                        // visibly the wrong place rather than merely the wrong
                        // shade.
                        for i in 0..256u32 {
                            let (hue, lev) = (i / 16, i % 16);
                            let v = (lev * 17) as u8;
                            let c = match hue {
                                0 => crate::gfx::Color::new(v, v, v),
                                1 => crate::gfx::Color::new(v, 0, 0),
                                2 => crate::gfx::Color::new(0, v, 0),
                                3 => crate::gfx::Color::new(0, 0, v),
                                4 => crate::gfx::Color::new(v, v, 0),
                                5 => crate::gfx::Color::new(0, v, v),
                                6 => crate::gfx::Color::new(v, 0, v),
                                7 => crate::gfx::Color::new(v, v / 2, 0),
                                _ => {
                                    let k = (hue - 8) as u8 * 32;
                                    crate::gfx::Color::new(v, k, 255u8.saturating_sub(v))
                                }
                            };
                            surf.set_colour(i as u8, c);
                        }
                        // Sixteen by sixteen blocks, one per palette entry, so
                        // the index at any point on screen is computable by
                        // eye from its position.
                        let (w, h) = (surf.width(), surf.height());
                        {
                            let px = surf.pixels();
                            for y in 0..h {
                                for x in 0..w {
                                    let cx = x * 16 / w;
                                    let cy = y * 16 / h;
                                    px[y * w + x] = (cy * 16 + cx) as u8;
                                }
                            }
                        }
                        surf.present();
                        let (ox, oy, sc) = surf.placement();
                        crate::serial_println!(
                            "[port] 320x200 at +{},{} scale {}",
                            ox,
                            oy,
                            sc
                        );
                        // Held until a key, so the clock has time to fail to
                        // paint over it -- ten seconds is a hundred chances at
                        // 10 Hz, and one digit would be visible.
                        crate::gfx::desk::trace("port bars");
                        let until = crate::port::clock::now_ms() + hold_ms;
                        loop {
                            if crate::dev::kbd::pop_any().is_some() {
                                break;
                            }
                            if hold_ms != 0 && crate::port::clock::now_ms() >= until {
                                break;
                            }
                            unsafe { core::arch::asm!("hlt", options(nomem, nostack)) };
                        }
                    });
                    kprintln!("  done");
                }
                other => kprintln!("  no such action: {}  (try: status, bars [ms])", other),
            }
        }
        "video" => {
            kprintln!(
                "  {}x{}  stride {}  {:?}",
                boot.fb.width(),
                boot.fb.height(),
                boot.fb.stride(),
                boot.fb.format()
            );
            if rest.trim() == "bench" {
                crate::gfx::bench();
                return;
            }
            if rest.trim() == "cache" {
                crate::gfx::cache_report();
                return;
            }
            // Switch the aperture's memory type for an A/B within one boot.
            // Shell-only, and it says what it changed rather than trusting it:
            // the report below re-reads the page tables and the MTRRs.
            if let Some(k) = rest.trim().strip_prefix("cache ") {
                use crate::cpu::mtrr::Kind;
                let kind = match k.trim() {
                    "wb" => Kind::Wb,
                    "wc" => Kind::Wc,
                    "uc" => Kind::Uc,
                    _ => {
                        kprintln!("  usage: video cache [wb|wc|uc]");
                        return;
                    }
                };
                // A live guest may hold a private copy of the aperture's page
                // directory, which this would leave on the old type -- the
                // alias `paging::set_cache` describes. Refused rather than
                // walked, since the only caller is this test verb.
                if crate::linux::syscall::live_guests() > 0 {
                    kprintln!("  a Linux guest is alive; its page tables may hold the old type -- end it first");
                    return;
                }
                let len = boot.fb_end - boot.fb_start;
                if !crate::mem::paging::set_cache(boot.fb_start, len, kind) {
                    kprintln!("  could not set {} -- is the PAT programmed? ('video cache' says)", kind.short());
                }
                crate::gfx::cache_report();
                return;
            }
            if let Some(k) = rest.trim().strip_prefix("stream") {
                use core::sync::atomic::Ordering;
                match k.trim() {
                    "on" => crate::gfx::STREAM.store(true, Ordering::Relaxed),
                    "off" => crate::gfx::STREAM.store(false, Ordering::Relaxed),
                    _ => {}
                }
                kprintln!("  non-temporal stores to the aperture: {}",
                    if crate::gfx::STREAM.load(Ordering::Relaxed) { "on" } else { "off" });
                return;
            }
            // The anti-aliased geometry, for the eye: drawn into memory and
            // shown under a lease for `ms` milliseconds, like `video bars`.
            let sheet = if let Some(ms) = rest.trim().strip_prefix("shapes") {
                Some((ms, crate::gfx::shape::proof as fn(&crate::gfx::Framebuffer), "shapes"))
            } else if let Some(ms) = rest.trim().strip_prefix("gradients") {
                Some((ms, crate::gfx::grad::proof as fn(&crate::gfx::Framebuffer), "gradients"))
            } else if let Some(ms) = rest.trim().strip_prefix("shadows") {
                Some((ms, crate::gfx::shadow::proof as fn(&crate::gfx::Framebuffer), "shadows"))
            } else if let Some(ms) = rest.trim().strip_prefix("glass") {
                Some((ms, crate::gfx::glass::proof as fn(&crate::gfx::Framebuffer), "glass"))
            } else if let Some(ms) = rest.trim().strip_prefix("scale") {
                Some((ms, crate::gfx::scale::proof as fn(&crate::gfx::Framebuffer), "scale"))
            } else if let Some(ms) = rest.trim().strip_prefix("wall") {
                Some((ms, crate::gfx::wall::proof as fn(&crate::gfx::Framebuffer), "wall"))
            } else if let Some(ms) = rest.trim().strip_prefix("icons") {
                Some((ms, crate::gfx::icons::proof as fn(&crate::gfx::Framebuffer), "icons"))
            } else if let Some(ms) = rest.trim().strip_prefix("text") {
                Some((ms, crate::gfx::text::proof as fn(&crate::gfx::Framebuffer), "text"))
            } else {
                None
            };
            if let Some((ms, draw, what)) = sheet {
                let ms: u64 = ms.trim().parse().unwrap_or(3000);
                let (w, h) = (boot.fb.width(), boot.fb.height());
                let mut px = alloc::vec![0u32; (w * h) as usize];
                let ram = unsafe {
                    crate::gfx::Framebuffer::over_ram(px.as_mut_ptr() as u64, w, h, w, boot.fb.format())
                };
                draw(&ram);
                let _screen = crate::gfx::lease::take(crate::gfx::lease::Owner::VideoTest);
                // Where the sheet is in memory, so the host can read the exact
                // pixels (QEMU `pmemsave`) rather than a photograph of a screen.
                kprintln!("  {} drawn, for {} ms; image at {:#x}, {}x{}, 4 bytes a pixel",
                    what, ms, px.as_ptr() as u64, w, h);
                // Re-laid every tenth of a second rather than once. Not for the
                // machine: QEMU's picture of its own video memory goes stale a
                // few seconds after the guest stops writing it -- measured, the
                // monitor's `xp` read the bars in memory while `screendump`
                // showed the desktop -- so a sheet drawn once cannot be
                // photographed. Real hardware scans the memory out.
                let mhz = crate::time::tsc_mhz().max(1) as u64;
                let until = crate::time::rdtsc() + ms * mhz * 1000;
                while crate::time::rdtsc() < until {
                    for y in 0..h {
                        boot.fb.blit_span(0, y, &px[(y * w) as usize..((y + 1) * w) as usize]);
                    }
                    let next = crate::time::rdtsc() + 100 * mhz * 1000;
                    while crate::time::rdtsc() < next.min(until) {
                        crate::task::yield_now();
                    }
                }
                return;
            }
            if let Some(ms) = rest.trim().strip_prefix("bars") {
                // Deferred from boot because the splash owned the screen.
                // Swapped red and blue mean the firmware's reported pixel
                // format is wrong, which is worth being able to re-check.
                //
                // Held for a bounded time, and under a lease: the bars used to
                // be drawn on the aperture with nothing told, so they lasted
                // until some unrelated row changed and then left fragments.
                // Now they stay `ms` milliseconds (3000 by default) and the
                // desktop comes back whole when the lease drops.
                let ms: u64 = ms.trim().parse().unwrap_or(3000);
                let _screen = crate::gfx::lease::take(crate::gfx::lease::Owner::VideoTest);
                let y = boot.fb.height().saturating_sub(80);
                let w = boot.fb.width() / 6;
                use crate::gfx::palette;
                boot.fb.rect(w, y, w, 40, palette::LTRED);
                boot.fb.rect(w * 2, y, w, 40, palette::LTGREEN);
                boot.fb.rect(w * 3, y, w, 40, palette::LTBLUE);
                kprintln!("  bars drawn: red green blue, left to right, for {} ms", ms);
                let mhz = crate::time::tsc_mhz().max(1) as u64;
                let until = crate::time::rdtsc() + ms * mhz * 1000;
                while crate::time::rdtsc() < until {
                    crate::task::yield_now();
                }
            } else {
                kprintln!("  'video bars' to check the pixel format");
            }
        }
        // `splash hold` leaves the boot screen up and returns to the prompt,
        // so a following `fault` lands while it owns the framebuffer. That is
        // the one path that cannot be checked by reading the code: the fault
        // reporter prints through the console, and if the console is still
        // hidden the diagnostic goes nowhere -- on the machine where the
        // framebuffer is the only output there is.
        "splash" if rest.trim() == "hold" => {
            crate::gfx::splash::begin();
            crate::gfx::splash::stage("held -- try 'fault'");
        }
        "splash" => {
            // The only way to look at the boot screen without rebooting, which
            // is how the clockwise reveal got laid out. `splash` animates the
            // iris forming then waits for a key; `splash <ms>` holds that long
            // and returns instead -- the bounded form `port bars` needs, since
            // the harness cannot deliver the key that would end it. `splash f
            // <step> [ms]` freezes one frame, for screenshotting the reveal
            // mid-forming. It runs under `with_screen` so the clock and cursor
            // stand down, the way any full-screen program here must.
            let labels = [
                "starting",
                "memory map and page tables",
                "interrupts and keyboard",
                "self-test",
                "scheduler",
                "network",
                "storage",
                "namespace",
                "loading the model",
                "fitting the router",
                "ready",
            ];
            let t = rest.trim();
            let a0 = t.split_whitespace().nth(0);
            let a1 = t.split_whitespace().nth(1);
            if a0 == Some("release") {
                // Give the screen back, for the frame-by-frame capture below.
                // Dropping the lease forgets the shadow and asks for a frame.
                let held = SPLASH_LEASE.lock_irq().take();
                drop(held);
                kprintln!("  released");
            } else if a0 == Some("glide") {
                // One frame of the hand-off to the wallpaper, held like
                // `hold`, and where its pixels are -- QEMU's picture of a held
                // screen goes stale, so the frame is judged from `pmemsave`.
                let f: u32 = a1.and_then(|s| s.parse().ok()).unwrap_or(0);
                {
                    let mut l = SPLASH_LEASE.lock_irq();
                    if l.is_none() {
                        *l = crate::gfx::lease::take(crate::gfx::lease::Owner::Splash);
                    }
                }
                crate::gfx::compose::invalidate();
                match crate::gfx::splash::demo_glide(f) {
                    Some(fb) => kprintln!("  glide frame {} of 48; image at {:#x}, {}x{}", f, fb.addr(), fb.width(), fb.height()),
                    None => kprintln!("  no canvas to glide on"),
                }
            } else if a0 == Some("hold") {
                // Draw one frame and keep the framebuffer held, returning to
                // the prompt at once -- so a driver can shoot the sequence
                // frame by frame in a single boot, `@shot` between the holds,
                // and `splash release` at the end. Exclusive is set so the
                // clock and cursor do not paint over the held frame.
                let step: u32 = a1.and_then(|s| s.parse().ok()).unwrap_or(0);
                {
                    let mut l = SPLASH_LEASE.lock_irq();
                    if l.is_none() {
                        *l = crate::gfx::lease::take(crate::gfx::lease::Owner::Splash);
                    }
                }
                crate::gfx::compose::invalidate();
                let label = labels.get(step as usize).copied().unwrap_or("ready");
                crate::gfx::splash::demo_frame(step, label);
                kprintln!("  frame {}", step);
            } else {
                let freeze = if a0 == Some("f") {
                    a1.and_then(|s| s.parse::<u32>().ok())
                } else {
                    None
                };
                let hold_ms: u64 = if a0 == Some("f") {
                    t.split_whitespace().nth(2)
                } else {
                    a0
                }
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
                {
                    // A `Splash` lease rather than `port::with_screen`: the
                    // splash composes through the compositor, and the lease a
                    // ported program takes keeps the compositor off the screen
                    // entirely, which would hide every frame. The shadow is
                    // forgotten so the first frame writes every row.
                    let _screen = crate::gfx::lease::take(crate::gfx::lease::Owner::Splash);
                    crate::gfx::compose::invalidate();
                    let stages = crate::gfx::splash::stages();
                    if let Some(step) = freeze {
                        let label = labels.get(step as usize).copied().unwrap_or("ready");
                        crate::gfx::splash::demo_frame(step, label);
                    } else {
                        for step in 0..=stages {
                            let label = labels.get(step as usize).copied().unwrap_or("ready");
                            crate::gfx::splash::demo_frame(step, label);
                            let until = crate::port::clock::now_ms() + 320;
                            while crate::port::clock::now_ms() < until {
                                unsafe { core::arch::asm!("hlt", options(nomem, nostack)) };
                            }
                        }
                    }
                    crate::gfx::desk::trace("splash");
                    let until = crate::port::clock::now_ms() + hold_ms;
                    loop {
                        if crate::dev::kbd::pop_any().is_some() {
                            break;
                        }
                        if hold_ms != 0 && crate::port::clock::now_ms() >= until {
                            break;
                        }
                        unsafe { core::arch::asm!("hlt", options(nomem, nostack)) };
                    }
                }
                kprintln!("  done");
            }
        }
        "echo" => kprintln!("  {}", rest),
        "clear" => console::with(|c| c.clear()),
        // `open`, not `find`: `find` is already a sysbox applet that searches
        // the namespace, and sysbox is dispatched before this match, so an arm
        // named `find` here is unreachable and says nothing about it. The same
        // trap `exec` fell into. Anything added to this match should be checked
        // against `sysbox::APPLETS` first.
        //
        // What a typed name means, in the order an operator expects.
        //
        // An application by that name opens. A command runs. Anything else is
        // not an error -- it is the interesting case, and the machine offers to
        // write it rather than doing so: writing holds the model for minutes,
        // and a keystroke that starts that silently is one that gets regretted.
        "open" => {
            let q = rest.trim();
            if q.is_empty() {
                kprintln!("  usage: open <name>");
                return;
            }
            let first = Words::new(q).word();
            if crate::app::exists(first) {
                kprintln!("  opening {}", first);
                let route = alloc::format!("app:{}", first);
                if let Some(p) = crate::gfx::ui::panel_named(&route) {
                    let title = p.title.clone();
                    crate::gfx::desk::open_routed(&title, p, &route);
                    crate::gfx::desk::focus_terminal();
                }
                return;
            }
            // A command, including every sysbox applet. Run verbatim, so
            // `find dhcp` does what typing `dhcp` does.
            if crate::sysbox::is_applet(first) || KNOWN_COMMANDS.contains(&first) {
                kprintln!("  running {}", q);
                crate::gfx::desk::queue_command(q);
                return;
            }
            // Nothing by that name. The offer goes into the same window the
            // query was typed into, which is what makes this a search box
            // rather than a window that spawns windows.
            let route = alloc::format!("search:{}", q);
            match crate::gfx::ui::panel_for_route(&route) {
                None => kprintln!("  nothing called '{}', and no way to offer one", q),
                Some((title, p)) => {
                    // Left in front, unlike everything else the shell opens.
                    //
                    // This one is a question, and its buttons are the answer.
                    // Handing focus back to the terminal raises the terminal
                    // over it -- the panel is wider than the gap to the right
                    // of the terminal, so the overlap covers exactly the left
                    // edge where the buttons are, and the operator is asked
                    // something they cannot see.
                    //
                    // The cost is the one this tree already knows: a headless
                    // driver typing blind after this sends its next line into
                    // the panel. `win term` is the way back.
                    crate::gfx::desk::show_routed(&title, p, &route);
                }
            }
        }
        // The machine writes an application.
        //
        // `author <name> <goal>` runs the loop and leaves a draft. Nothing is
        // adopted: `app try <name>` says what it managed and `app take <name>`
        // accepts it, which keeps a person between the machine's output and the
        // launcher.
        // Programs written from a sentence, checked by the tools that run them.
        "maker" => maker_cmd(rest),
        "author" if rest.split_whitespace().next().and_then(crate::ai::maker::Target::parse).is_some() => maker_cmd(rest),
        "author" => {
            let mut a = rest.splitn(2, ' ');
            let name = a.next().unwrap_or("").trim();
            let goal = a.next().unwrap_or("").trim();
            if name.is_empty() {
                kprintln!("  usage: author <name> <what it should do>");
                kprintln!("  author stop          ask a run to stop at its next step");
                kprintln!("  leaves a draft; 'app try' checks it, 'app take' adopts it");
                return;
            }
            // The keyboard half of the progress window's Stop button.
            //
            // Everything the pointer does here a keystroke must also do,
            // because serial cannot inject PS/2 packets and a control with no
            // typed equivalent never gets tested. `agent stop` is the same
            // thing and always was -- there is one queue and one abort flag --
            // so this is an alias that says so rather than a second mechanism.
            if name == "stop" {
                kprintln!("  {}", crate::ai::agent::request_abort());
                kprintln!("  ('agent stop' is the same thing)");
                return;
            }
            if !crate::ai::engine_ready() {
                kprintln!("  no model loaded, so there is nothing to ask");
                return;
            }
            let goal = if goal.is_empty() { name } else { goal };
            // Queued, not run here.
            //
            // It used to run inline, which held the shell for the minutes the
            // model took -- so the Stop button the run had just drawn could
            // not be reached from a keyboard that was busy waiting for the run
            // to end. Now the resident task does the work and the prompt comes
            // straight back, which is what `agent <goal>` has always done.
            if crate::ai::agent::queue_author(name, goal, AUTHOR_STEPS, false) {
                console::set_color(LTGREEN);
                kprintln!(
                    "  queued -- up to {} steps; the shell stays yours, 'agent stop' cancels",
                    AUTHOR_STEPS
                );
                console::set_color(LTGRAY);
                // Future tense: the draft does not exist yet. Printing the
                // path as though it did would send somebody to `app try` on
                // nothing, and read as the run having failed instantly.
                kprintln!("  it will leave /draft/{} -- then 'app try {}'", name, name);
            } else {
                console::set_color(YELLOW);
                kprintln!("  something is already pending or running");
                console::set_color(LTGRAY);
            }
        }
        // Applications. `app list`, `app show <name>`, and otherwise
        // `app <name> <fn> [args]`, which is the form a panel's own buttons
        // use -- so everything a stored panel can invoke is a function in its
        // own program and nothing in the shell's vocabulary.
        "app" => {
            let mut w = Words::new(rest);
            match w.next().unwrap_or("") {
                "" => {
                    kprintln!("  app list             applications on this machine");
                    kprintln!("  app show <name>      its panel document, rows filled in");
                    kprintln!("  app check <name>     what can be known without running it");
                    kprintln!("  app fix [name]       repair what can be repaired, or all of them");
                    kprintln!("  app draft <n> <kind> start one from a skeleton");
                    kprintln!("  app try <name>       check a draft, running it too");
                    kprintln!("  app take <name>      adopt a draft into /app");
                    kprintln!("  app drop <name>      throw a draft away");
                    kprintln!("  app info <name>      what it is, by hash, and what it may do");
                    kprintln!("  app trust <name> <h> approve exactly that version");
                    kprintln!("  app adopt <name>     record what is on disk as in use");
                    kprintln!("  app rollback <name>  back to what it replaced");
                    kprintln!("  app <name> <fn> [x]  call one of its functions");
                }
                "list" => {
                    let names = crate::app::names();
                    if names.is_empty() {
                        kprintln!("  none");
                    }
                    for n in names {
                        kprintln!("  {}", n);
                    }
                }
                // What this application is, by hash, and what it may do.
                "info" => match w.next() {
                    None => kprintln!("  usage: app info <name>"),
                    Some(name) => {
                        use crate::app::manifest as man;
                        match man::current(name) {
                            None => kprintln!("  no application '{}'", name),
                            Some(m) => {
                                let h = m.hash();
                                kprintln!("  manifest {}", man::hex32(&h));
                                match m.parent {
                                    None => kprintln!("  parent   none"),
                                    Some(p) => kprintln!("  parent   {}", man::hex32(&p)),
                                }
                                kprintln!("  panel    {}", man::hex32(&m.panel));
                                kprintln!("  code     {}", man::hex32(&m.code));
                                kprintln!(
                                    "  asks raw {}   granted {}",
                                    if m.raw { "yes" } else { "no" },
                                    if man::granted(&h) { "yes" } else { "no" }
                                );
                                match man::head(name) {
                                    None => kprintln!("  adopted  never"),
                                    Some(hd) => kprintln!(
                                        "  adopted  {}{}",
                                        man::hex32(&hd),
                                        if hd == h { "  (this one)" } else { "  (a different version)" }
                                    ),
                                }
                            }
                        }
                    }
                },
                // Approve one manifest to run with the operator's capabilities.
                //
                // The hash has to be typed back. An approval that could be
                // given without naming what is being approved would be given
                // to whatever happened to be on disk at the time, which is the
                // one thing a grant must not be -- the point is that it names
                // a specific artifact and stops applying the moment that
                // artifact changes.
                "trust" => {
                    use crate::app::manifest as man;
                    // `rest` was already split three ways, so the name and the
                    // hash are the next two pieces -- splitting again here
                    // would look at the name and find no hash in it.
                    let name = w.word();
                    let typed = w.word();
                    match man::current(name) {
                        None => kprintln!("  no application '{}'", name),
                        Some(m) => {
                            let h = m.hash();
                            let full = man::hex32(&h);
                            if typed.len() < 8 || !full.starts_with(typed) {
                                kprintln!("  this application is {}", full);
                                kprintln!("  asks for raw access: {}", if m.raw { "yes" } else { "no" });
                                kprintln!("  to approve exactly this version:");
                                kprintln!("    app trust {} {}", name, &full[..12]);
                                if !m.raw {
                                    kprintln!("  (it is not asking for anything, so this would do nothing)");
                                }
                            } else {
                                m.store();
                                let g = man::grant(name, &h);
                                let ad = man::adopt(name, &h);
                                kprintln!(
                                    "  {} trusted: grant {}, adopted {}",
                                    name,
                                    if g { "yes" } else { "failed" },
                                    if ad { "yes" } else { "failed" }
                                );
                            }
                        }
                    }
                }
                // Record what is on disk as the version in use, without
                // approving anything. This is how a change is accepted when it
                // asks for nothing.
                "adopt" => match w.next() {
                    None => kprintln!("  usage: app adopt <name>"),
                    Some(name) => {
                        use crate::app::manifest as man;
                        match man::current(name) {
                            None => kprintln!("  no application '{}'", name),
                            Some(m) => {
                                let h = m.store();
                                kprintln!(
                                    "  {} now at {}",
                                    name,
                                    if man::adopt(name, &h) { man::hex32(&h) } else { String::from("(failed)") }
                                );
                            }
                        }
                    }
                },
                "rollback" => match w.next() {
                    None => kprintln!("  usage: app rollback <name>"),
                    Some(name) => {
                        use crate::app::manifest as man;
                        match man::rollback(name) {
                            None => kprintln!("  nothing to roll back to"),
                            Some(p) => kprintln!("  {} back to {}", name, man::hex32(&p)),
                        }
                    }
                },
                // Drafts: an application being written, before anybody agrees
                // to run it. `app draft <name> <kind> [title]` starts one from
                // a skeleton, `app draft` alone lists the skeletons.
                "draft" => {
                    use crate::app::{draft, skel};
                    // `rest` was already split three ways, so the name is the
                    // next piece and everything after it is the third. Splitting
                    // the name again finds no kind in it.
                    let name = w.word();
                    let kind = w.word();
                    let title = w.rest();
                    if name.is_empty() {
                        kprintln!("  usage: app draft <name> <kind> [title]");
                        kprintln!("  skeletons:");
                        for sk in skel::SKELETONS {
                            kprintln!("    {:<9} {}", sk.kind, sk.what);
                        }
                        let d = draft::names();
                        if !d.is_empty() {
                            kprintln!("  drafts in progress: {}", d.join(", "));
                        }
                    } else if kind.is_empty() {
                        kprintln!("  usage: app draft {} <kind> [title]", name);
                    } else {
                        let title = if title.is_empty() { name } else { title };
                        match draft::create(name, kind, title, "Items") {
                            Err(e) => kprintln!("  {}", e),
                            Ok(()) => {
                                kprintln!("  drafted {}/{} from {}",
                                    draft::ROOT, name, kind);
                                kprintln!("  'app try {}' to check it, 'app take {}' to adopt",
                                    name, name);
                            }
                        }
                    }
                }
                // Everything that can be known about a draft, including the
                // parts that need running it. Safe here and nowhere else: smoke
                // testing writes state, and a draft's state is scratch.
                "try" => match w.next() {
                    None => kprintln!("  usage: app try <name>"),
                    Some(name) => {
                        use crate::gfx::console::{LTGREEN, LTRED};
                        let v = crate::app::draft::verdicts(name);
                        let mut bad = 0;
                        for r in &v {
                            console::set_color(if r.ok { LTGREEN } else { LTRED });
                            match r.line {
                                Some(l) => kprintln!("  {}  line {}: {}",
                                    if r.ok { "ok  " } else { "FAIL" }, l, r.why),
                                None => kprintln!("  {}  {}",
                                    if r.ok { "ok  " } else { "FAIL" }, r.why),
                            }
                            if !r.ok { bad += 1; }
                        }
                        console::set_color(LTGRAY);
                        kprintln!("  {} of {} checks failed", bad, v.len());
                    }
                },
                // Adopt a draft into /app. Refuses unless every check passes.
                "take" => match w.next() {
                    None => kprintln!("  usage: app take <name>"),
                    Some(name) => match crate::app::draft::adopt(name) {
                        Err(e) => kprintln!("  {}", e),
                        Ok(h) => {
                            kprintln!("  {} adopted as {}",
                                name, crate::app::manifest::hex32(&h));
                            kprintln!("  'win open app:{}' to use it", name);
                        }
                    },
                },
                "drop" => match w.next() {
                    None => kprintln!("  usage: app drop <name>"),
                    Some(name) => {
                        if crate::app::draft::abandon(name) {
                            kprintln!("  draft {} thrown away", name);
                            kprintln!("  anything ever adopted is addressed by hash and untouched");
                        } else {
                            kprintln!("  no draft called '{}'", name);
                        }
                    }
                },
                // Put right what can be put right, rather than describing it.
                //
                // `app fix` with no name sweeps everything, which is the shape
                // an operator actually wants: they know something is wrong and
                // not which application it is in.
                "fix" => {
                    use crate::gfx::console::{LTGREEN, LTRED, YELLOW};
                    let one = w.word();
                    let names: Vec<String> = if one.is_empty() {
                        crate::app::names()
                    } else {
                        alloc::vec![String::from(one)]
                    };
                    if names.is_empty() {
                        kprintln!("  no applications to look at");
                        return;
                    }
                    let mut touched = 0;
                    let mut left = 0;
                    for n in &names {
                        let o = crate::app::fix::fix(n);
                        if o.repairs.is_empty() && o.before == 0 {
                            continue;
                        }
                        kprintln!("  {}", n);
                        for r in &o.repairs {
                            console::set_color(if r.done { LTGREEN } else { YELLOW });
                            kprintln!("    {} {}", if r.done { "fixed " } else { "left  " }, r.what);
                        }
                        console::set_color(if o.after == 0 { LTGREEN } else { LTRED });
                        kprintln!("    {} fault(s) before, {} after", o.before, o.after);
                        console::set_color(LTGRAY);
                        if let Some(h) = o.adopted {
                            touched += 1;
                            kprintln!(
                                "    now {}  ('app rollback {}' undoes this)",
                                &crate::app::manifest::hex32(&h)[..12],
                                n
                            );
                        }
                        left += o.after;
                    }
                    if touched == 0 && left == 0 {
                        kprintln!("  nothing to repair in {} application(s)", names.len());
                    } else if left > 0 {
                        kprintln!("  {} fault(s) need a person: only removals are automatic,", left);
                        kprintln!("  because writing a function or repointing an action would");
                        kprintln!("  change what the application does rather than tidy it.");
                    }
                }
                // Everything that can be known about an application without
                // being told what it is for.
                "check" => match w.next() {
                    None => kprintln!("  usage: app check <name>"),
                    Some(name) => {
                        use crate::gfx::console::{LTGREEN, LTRED};
                        let v = crate::app::check::check_all("/app", name);
                        let mut bad = 0;
                        for r in &v {
                            console::set_color(if r.ok { LTGREEN } else { LTRED });
                            match r.line {
                                Some(l) => kprintln!("  {}  line {}: {}",
                                    if r.ok { "ok  " } else { "FAIL" }, l, r.why),
                                None => kprintln!("  {}  {}",
                                    if r.ok { "ok  " } else { "FAIL" }, r.why),
                            }
                            if !r.ok { bad += 1; }
                        }
                        console::set_color(LTGRAY);
                        if bad == 0 {
                            kprintln!("  nothing wrong with its form.");
                            kprintln!("  form is not function: these cannot tell whether it does");
                            kprintln!("  anything, only that what it does is well shaped.");
                        }
                    }
                },
                "show" => match w.next() {
                    None => kprintln!("  usage: app show <name>"),
                    Some(name) => match crate::app::document(name) {
                        None => kprintln!("  no application '{}'", name),
                        Some(d) => kprint!("{}", d),
                    },
                },
                name => {
                    let Some(func) = w.next() else {
                        kprintln!("  usage: app {} <fn> [args]", name);
                        return;
                    };
                    // The rest, not one word: `app todo add buy milk` has to
                    // keep its spaces, and the parent no longer glues them on.
                    let arg = w.rest();
                    print_app_call(name, func, arg);
                }
            }
        }
        // Whether the serial port is delivering by interrupt, and what it has
        // lost. Exists because the last attempt at interrupt-driven receive
        // could not be told apart from a port that was simply quiet, and a
        // guess was made instead of a measurement.
        "serial" => {
            let (held, irqs, overruns, spills) = crate::serial::rx_stats();
            kprintln!(
                "  {}  {} handler runs  {} waiting",
                if crate::serial::irq_live() { "interrupt-driven" } else { "polled" },
                irqs,
                held
            );
            kprintln!("  {} hardware overruns, {} ring spills", overruns, spills);
        }
        // The executive console, from the operator's. It is an output grid
        // with no prompt of its own, so the only way to act on it is from
        // here.
        "exec" => {
            let mut w = rest.split_whitespace();
            match w.next().unwrap_or("") {
                "clear" => {
                    console::with_ch(console::EXEC, |c| c.clear());
                    kprintln!("  executive console cleared");
                }
                "show" => {
                    crate::gfx::desk::show_executive();
                    kprintln!("  executive console raised");
                }
                _ => {
                    kprintln!("  exec clear   empty the executive console");
                    kprintln!("  exec show    raise its window");
                    kprintln!("  the boot log and anything the machine runs on");
                    kprintln!("  its own land there rather than here");
                }
            }
        }
        // Which single-core assumptions are actually shared.
        "racy" => {
            match rest.trim() {
                "on" => {
                    crate::sync::audit::start();
                    kprintln!("  watching. use the machine, then 'racy' to read it back");
                }
                "off" => {
                    crate::sync::audit::stop();
                    kprintln!("  stopped");
                }
                _ => crate::sync::audit::report(),
            }
        }
        // Who is using the memory.
        "census" => {
            if rest.trim() == "reset" {
                crate::mem::census::reset();
                kprintln!("  census cleared");
            } else {
                crate::mem::census::report();
            }
        }
        // Temperature, frequency, and the policy over both.
        "power" => {
            let mut w = rest.split_whitespace();
            match w.next().unwrap_or("") {
                "" | "status" => crate::dev::power::report(),
                "force" => {
                    let on = w.next() != Some("off");
                    crate::dev::power::force(on);
                    console::set_color(LTRED);
                    kprintln!("  forced {}. A register the part does not implement halts this machine.", on);
                    console::set_color(LTGRAY);
                    crate::dev::power::report();
                }
                "turbo" => match w.next() {
                    Some(v) => {
                        let want = v != "off";
                        if crate::dev::power::set_turbo(want) {
                            kprintln!("  turbo {}", if want { "on" } else { "off" });
                        } else {
                            kprintln!("  unavailable: {}", crate::dev::power::why());
                        }
                    }
                    None => match crate::dev::power::turbo() {
                        Some(t) => kprintln!("  turbo {}", if t { "on" } else { "off" }),
                        None => kprintln!("  unavailable: {}", crate::dev::power::why()),
                    },
                },
                g => match crate::dev::power::Governor::parse(g) {
                    Some(gov) => {
                        if crate::dev::power::set_governor(gov) {
                            kprintln!("  governor {}", gov.name());
                        } else {
                            kprintln!("  unavailable: {}", crate::dev::power::why());
                        }
                    }
                    None => {
                        kprintln!("  power                 what the part reports");
                        kprintln!("  power performance|balanced|powersave");
                        kprintln!("  power turbo [on|off]");
                        kprintln!("  power force [on|off]  permit MSRs under a hypervisor");
                    }
                },
            }
        }
        // Every glyph, to be looked at.
        "font" => {
            crate::gfx::font::report();
        }
        // What a file is, and what is in it.
        "file" => {
            let path = rest.trim();
            if path.is_empty() {
                kprintln!("  file <path>   what it is, and an outline of it");
            } else if let Some(bytes) = crate::sysbox::read_blob(path) {
                let name = path.rsplit('/').next().unwrap_or(path);
                let kind = crate::fmt::detect(name, &bytes);
                kprintln!("  {}  {} byte(s)", kind.name(), bytes.len());
                if kind.is_text() {
                    match core::str::from_utf8(&bytes) {
                        Ok(s) => {
                            let o = crate::fmt::outline::of(kind, s);
                            if o.is_empty() {
                                kprintln!("  no structure to report");
                            }
                            for e in o.iter().take(40) {
                                let pad = "  ".repeat(e.depth.min(6) as usize);
                                kprintln!("  {:>5}  {}{} {}", e.line, pad, e.kind, e.name);
                            }
                            if o.len() > 40 {
                                kprintln!("  ... {} more", o.len() - 40);
                            }
                        }
                        // The kind said text and the bytes disagree, which is
                        // worth saying rather than showing replacement
                        // characters and letting somebody wonder.
                        Err(e) => kprintln!("  not valid UTF-8 at byte {}", e.valid_up_to()),
                    }
                }
            } else {
                kprintln!("  no such file");
            }
        }
        // Walk every page table entry and report the first the processor
        // would refuse, plus the four entries governing an address. Exists
        // because two confident hypotheses about a reserved-bit fault were
        // both measured and both wrong, and nobody had read the entry.
        "pagemap" => {
            let a = rest.trim();
            let at = if a.is_empty() {
                None
            } else {
                u64::from_str_radix(a.strip_prefix("0x").unwrap_or(a), 16).ok()
            };
            mem::paging::report(at);
        }
        "fault" => {
            console::set_color(LTRED);
            kprintln!("  this will halt the machine.");
            console::set_color(LTGRAY);
            // `fault code` takes the same fault from a heap buffer instead of
            // from the image, which is the only way to see the reporter name
            // a generated range. Both halt; they differ in what gets printed
            // on the way down.
            // Guarded: the same dereference, inside a guard, so it is caught
            // and the machine carries on. This is the live-system version of
            // what `diag recover` asserts, and it is worth having separately
            // because a suite runs with the desktop quiet and this does not.
            if rest.split_whitespace().next() == Some("guarded") {
                let r = crate::cpu::recover::guard(|| unsafe {
                    core::ptr::read_volatile(0x0 as *const u64);
                });
                console::set_color(LTGREEN);
                match r {
                    Err(what) => kprintln!("  caught: {}. still here.", what),
                    Ok(()) => kprintln!("  no fault happened, which is itself wrong"),
                }
                console::set_color(LTGRAY);
                kprintln!("  {} fault(s) caught since boot", crate::cpu::recover::caught());
                return;
            }
            if rest.split_whitespace().next() == Some("code") {
                crate::cpu::code::trigger_generated_fault();
            }
            idt::trigger_page_fault();
        }
        // What the CPU offers and what the kernel turned on.
        //
        // Printed at boot and then twenty selftest sections scroll it away,
        // which on hardware means it is gone -- and it is the line that decides
        // whether every kernel in the system is the vectorised one or the
        // scalar fallback. Worth being able to ask for.
        "simd" => {
            let f = crate::cpu::detected();
            kprintln!(
                "  sse2={} sse4.1={} avx={} avx2={} fma={} f16c={} avx512f={}",
                f.sse2, f.sse41, f.avx, f.avx2, f.fma, f.f16c, f.avx512f
            );
            console::set_color(if f.avx_enabled { LTGREEN } else { LTRED });
            kprintln!("  xsave={}  avx enabled={}", f.xsave, f.avx_enabled);
            console::set_color(LTGRAY);
            if !f.avx_enabled {
                kprintln!("  the OS has not enabled the state, so every avx kernel");
                kprintln!("  falls back to scalar -- this is a ~10x factor, not a rounding one");
            }
        }
        // The other cores: how many answered, and what they are worth.
        "smp" => {
            let n = crate::smp::online();
            kprintln!("  {} core(s) online", n);
            // **Online and scheduling are different questions.** A core answers
            // the startup handshake before it tries to adopt an idle task, and it
            // only joins the scheduler if that succeeded -- so a core can be
            // counted here and still never run anything, with a task pinned to it
            // sitting `Ready` for good. That is invisible from `tasks`, which
            // shows such a task as healthy, and it is what a slice that reports as
            // spawned and never hashes looks like.
            // **Hybrid topology, because on such a part the cores are not
            // interchangeable and nothing said so.** A slice on an efficiency
            // core is worth about half one on a performance core -- 1700 MHz
            // against 2300 on this part, and narrower -- so `mine slices` places
            // performance cores first. `None` means not hybrid, where every core
            // is the same kind and there is nothing to prefer.
            match crate::smp::performance_cores() {
                Some(pmask) => {
                    let p = pmask.count_ones() as usize;
                    kprintln!(
                        "  hybrid: {} performance core(s) (mask {:#x}), {} efficiency",
                        p,
                        pmask,
                        n.saturating_sub(p)
                    );
                }
                None => kprintln!("  not a hybrid part, or too old to say -- every core alike"),
            }
            let mask = crate::task::joined_mask();
            let idle = crate::task::idle_count();
            kprintln!(
                "  {} scheduling (mask {:#x}), {} idle task(s) -- {} of {} cores took a slot",
                mask.count_ones(),
                mask,
                idle,
                idle + 1,
                n
            );
            if mask.count_ones() as usize != n {
                console::set_color(YELLOW);
                kprintln!("  {} core(s) answered at boot and never joined the scheduler", n - mask.count_ones() as usize);
                kprintln!("  a task pinned to one of those will stay 'ready' for ever");
                console::set_color(LTGRAY);
            }
            if rest.starts_with("bench") {
                // Runs on one core too, and reports the same number twice.
                // That is the measurement worth having on its own: a machine
                // with no helpers gives the honest serial figure, which is the
                // baseline the parallel one has to be judged against.
                crate::smp::bench();
            } else if n > 1 {
                kprintln!("  'smp bench' to time a 16 MiB matvec on one core against all of them");
            }
        }
        // What the model is told about the person it is talking to.
        //
        // A file rather than a setting, because it is prose and because the
        // operator has to be able to correct it. It is read at the start of
        // every conversation, so an edit takes effect when the operator next
        // says "start over".
        "about" => {
            let path = crate::ai::companion::ABOUT;
            if rest.is_empty() {
                match crate::sysbox::read_blob(path) {
                    Some(b) if !b.is_empty() => {
                        kprintln!("{}", alloc::string::String::from_utf8_lossy(&b))
                    }
                    _ => {
                        kprintln!("  nothing recorded. 'about <text>' to add a line.");
                        kprintln!("  it is read into the system turn of every new conversation.");
                    }
                }
            } else if rest == "clear" {
                if crate::sysbox::write_blob(path, alloc::vec::Vec::new()) {
                    kprintln!("  cleared");
                }
            } else {
                // Append. Facts accumulate; a setter that overwrote would make
                // every new fact cost the operator the old ones.
                let mut buf = crate::sysbox::read_blob(path).unwrap_or_default();
                if !buf.is_empty() && !buf.ends_with(b"\n") {
                    buf.push(b'\n');
                }
                buf.extend_from_slice(rest.as_bytes());
                buf.push(b'\n');
                let n = buf.len();
                if crate::sysbox::write_blob(path, buf) {
                    kprintln!("  {} B at {}", n, path);
                    kprintln!("  takes effect on the next new conversation ('start over')");
                } else {
                    kprintln!("  could not write {}", path);
                }
            }
        }
        // Which skills may keep operator powers.
        //
        // Shell-only and never an applet, for the same reason `app trust` is:
        // a model that could grant itself trust would have defeated the gate
        // by using it. The hash has to be typed back, so approving one is a
        // deliberate act about specific bytes.
        "skill" => {
            let mut it = rest.splitn(2, ' ');
            match (it.next().unwrap_or(""), it.next().unwrap_or("").trim()) {
                ("trust", p) if !p.is_empty() => match crate::sysbox::skill_trust(p) {
                    Some(h) => {
                        kprintln!("  trusted {}", &h[..16]);
                        kprintln!("  it keeps operator powers until its bytes change");
                    }
                    None => kprintln!("  no single skill matches '{}' -- refusing", p),
                },
                ("untrust", _) => {
                    if crate::sysbox::skill_untrust_all() {
                        kprintln!("  every skill is sandboxed again");
                    }
                }
                // Judge a program and adopt it into the toolkit if it passes.
                //
                // `agent learn` used to be the whole of adoption: the file
                // appeared under /ai/tools and `run` would execute it, with
                // nothing having asked whether it was any good. This is the
                // same route every other change the machine makes to itself
                // takes -- judges, a node, a ledger line, and a rollback.
                ("judge", p) if !p.is_empty() => match crate::sysbox::read_blob(p) {
                    None => kprintln!("  no such file: {}", p),
                    Some(bytes) => {
                        let src = alloc::string::String::from_utf8_lossy(&bytes).into_owned();
                        let h = crate::ai::skill::store(&src);
                        let prop = crate::ai::godel::Proposal::skill(h);
                        let b = prop.budget(0, 0);
                        match crate::ai::with_engine(|e| crate::ai::godel::run(e, &b, &prop)) {
                            None => kprintln!("  {}", crate::ai::engine_refusal()),
                            Some(Err(why)) => kprintln!("  refused: {}", why.why()),
                            Some(Ok(c)) => {
                                let v = crate::ai::skill::bench(&h);
                                console::set_color(if c.adopted { LTGREEN } else { YELLOW });
                                kprintln!(
                                    "  {} {}",
                                    if c.adopted { "adopted" } else { "rejected" },
                                    &crate::ai::voter::hex(&h)[..8]
                                );
                                console::set_color(LTGRAY);
                                kprintln!("  J1 {} | J2 {} | J3 {} | J4 {} step(s)", v.j1_why, v.j2_why, v.j3_why, v.steps);
                                if c.adopted {
                                    kprintln!("  at {}", crate::ai::skill::adopted_path(&h));
                                    kprintln!("  'godel rollback' takes it back out");
                                }
                            }
                        }
                    }
                },
                _ => {
                    let all = crate::sysbox::skill_list();
                    if all.is_empty() {
                        kprintln!("  no skills in /ai/tools");
                    }
                    for (name, h, trusted) in all {
                        console::set_color(if trusted { YELLOW } else { LTGRAY });
                        kprintln!(
                            "  {}  {}  {}",
                            &h[..8],
                            if trusted { "operator " } else { "sandboxed" },
                            name
                        );
                    }
                    console::set_color(LTGRAY);
                    kprintln!("  'skill trust <hash>' to grant operator powers, 'skill untrust' to revoke all");
                }
            }
        }
        // Run a program and find out what it would do, without keeping it.
        //
        // The step the self-improvement loop needs before adopting anything a
        // model wrote: run it, see precisely which objects moved, decide. The
        // program runs sandboxed like any other stored program, and the
        // namespace is put back unless `keep` is asked for.
        "sandbox" => {
            let mut w = Words::new(rest);
            let (verb, path) = (w.next().unwrap_or(""), w.next().unwrap_or(""));
            let (keep, path) = match verb {
                "keep" => (true, path),
                _ => (false, if verb.is_empty() { "" } else { verb }),
            };
            if path.is_empty() {
                kprintln!("  usage: sandbox [keep] <path>");
                kprintln!("  runs it, reports every object it touched, then puts the tree back");
                return;
            }
            let owned = alloc::string::String::from(path);
            match crate::sysbox::shadow(|| { crate::sysbox::dispatch("run", &owned); }) {
                None => kprintln!("  no namespace"),
                Some(sh) => {
                    if sh.changes == 0 {
                        kprintln!("  touched nothing");
                    } else {
                        console::set_color(YELLOW);
                        kprintln!("  {} object(s) touched:", sh.changes);
                        console::set_color(LTGRAY);
                        for line in sh.touched.iter().take(24) {
                            kprintln!("    {}", line);
                        }
                        if sh.touched.len() > 24 {
                            kprintln!("    ... and {} more", sh.touched.len() - 24);
                        }
                    }
                    if keep {
                        sh.keep();
                        kprintln!("  kept");
                    } else {
                        sh.discard();
                        kprintln!("  discarded -- 'sandbox keep <path>' to let it stand");
                    }
                }
            }
        }
        "version" | "uname" => {
            console::set_color(LTCYAN);
            kprintln!("  glados {}", crate::VERSION);
            console::set_color(LTGRAY);
            // It said "for MSI MS-16R8, one address space, no syscalls", and
            // all three stopped being true: it is an OS rather than one
            // laptop's, guests get their own roots, and those guests trap.
            kprintln!("  a ring-0 kernel written from scratch in Rust, with a language model inside it");
            kprintln!("  Linux programs run as guests at ring 3; every syscall they make is answered here");
            // The formats an update has to stay compatible with. Each is
            // refused rather than guessed at when its version does not match,
            // so this is the map of what a new image may not silently change.
            kprintln!("  formats: checkpoint v2/v3/v4, app 1, GLADOSPK 1, GLADOSTR, GLADOSA1, GLADOSC1");
        }
        // Run the self-tests on demand and remember what they said.
        //
        // They all ran at boot and scrolled away. The question afterwards is
        // whether the machine is still correct, which is a different question
        // and needs a different surface.
        "diag" => {
            use crate::diag;
            let want = rest.trim();
            let run = |i: usize| {
                let s = &diag::SUITES[i];
                console::set_color(YELLOW);
                kprintln!("[{}] {}", s.name, s.about);
                console::set_color(LTGRAY);
                match diag::run_one(i) {
                    Some(true) => {
                        console::set_color(LTGREEN);
                        kprintln!("  {} passed", s.name);
                    }
                    _ => {
                        console::set_color(LTRED);
                        kprintln!("  {} FAILED", s.name);
                    }
                }
                console::set_color(LTGRAY);
            };
            if want.is_empty() {
                let (p, f, u) = diag::tally();
                for (i, s) in diag::SUITES.iter().enumerate() {
                    let (mark, col) = match diag::verdict(i) {
                        diag::Verdict::Pass => ("pass", LTGREEN),
                        diag::Verdict::Fail => ("FAIL", LTRED),
                        diag::Verdict::Unknown => ("  - ", LTGRAY),
                    };
                    console::set_color(col);
                    kprintln!("  {}  {:<8} {}", mark, s.name, s.about);
                }
                console::set_color(LTGRAY);
                kprintln!("  {} passed, {} failed, {} not run", p, f, u);
                kprintln!("  'diag all' runs everything, 'diag <name>' runs one");
            } else if want == "all" {
                for i in 0..diag::SUITES.len() {
                    run(i);
                }
                let (p, f, _) = diag::tally();
                console::set_color(if f == 0 { LTGREEN } else { LTRED });
                kprintln!("  {} passed, {} failed", p, f);
                console::set_color(LTGRAY);
            } else {
                match diag::find(want) {
                    Some(i) => run(i),
                    None => kprintln!("  no suite called '{}' -- 'diag' lists them", want),
                }
            }
        }
        // Is the staged image one this machine will run?
        //
        // Verification only. Applying it is a pre-ExitBootServices step that
        // does not exist yet, and a command that verified and then did nothing
        // while sounding like it installed something would be worse than no
        // command.
        "repair" => repair_cmd(rest),
        "update" => update_cmd(rest),
        "install" => crate::install::cmd(rest),
        "boot" => crate::install::menu::cmd(rest),
        "words" => {
            console::set_color(YELLOW);
            kprintln!("builtins");
            console::set_color(WHITE);
            // Grouped by what each one touches, because that is the fact an
            // operator needs before writing anything a stored program will
            // run: the three classes on top are the ones the sandbox allows,
            // and the rest need `app trust`.
            use crate::aiksi::eval::Touch;
            for (label, want) in [
                ("values", Touch::Pure),
                ("reads the machine", Touch::Read),
                ("writes", Touch::Write),
                ("network", Touch::Net),
                ("the model", Touch::Model),
                ("draws", Touch::Draw),
                ("the machine itself", Touch::Raw),
            ] {
                let names: alloc::vec::Vec<&str> = aiksi::eval::BUILTINS
                    .iter()
                    .filter(|(_, t, ..)| *t == want)
                    .map(|(n, ..)| *n)
                    .collect();
                if names.is_empty() {
                    continue;
                }
                console::set_color(YELLOW);
                kprintln!("  {}", label);
                console::set_color(WHITE);
                let mut col = 0;
                for w in names {
                    kprint!("  {:<11}", w);
                    col += 1;
                    if col % 5 == 0 {
                        kprintln!();
                    }
                }
                if col % 5 != 0 {
                    kprintln!();
                }
            }
        }
        "vars" => {
            if interp.var_count() == 0 {
                kprintln!("  none yet");
            } else {
                for (k, v) in interp.vars() {
                    kprintln!("  {} = {}", k, v.render());
                }
            }
        }
        _ => {
            // Not a command. Code if it parses, and language if it does not --
            // `ai::intent` says why the parser decides and not a guess.
            if let Some(d) = crate::ai::intent::answer(line) {
                run_decision(d, boot, acpi, interp);
                return;
            }
            if let crate::ai::intent::Class::Prose = crate::ai::intent::classify(line, |n| interp.has_var(n)) {
                if let Some(v) = crate::ai::intent::near_miss(line) {
                    console::set_color(YELLOW);
                    kprintln!("  not a command -- did you mean '{}'?", v);
                    console::set_color(WHITE);
                    return;
                }
                run_decision(crate::ai::intent::decide(line), boot, acpi, interp);
                return;
            }
            // Code. This is the point of the whole exercise: there is no
            // boundary between using the machine and programming it.
            match aiksi::eval_line(interp, line) {
                Ok(aiksi::Value::Nil) => {}
                Ok(v) => {
                    console::set_color(LTCYAN);
                    kprintln!("  {}", v.render());
                    console::set_color(WHITE);
                }
                Err(e) => {
                    console::set_color(LTRED);
                    kprintln!("  {}", e);
                    console::set_color(WHITE);
                }
            }
        }
    }
}

/// Set while a command `ai::intent` composed is running, so `learn` does not
/// take it for the operator's own hand.
static FROM_INTENT: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Carry out what `ai::intent` decided about a line of language, saying so.
fn run_decision(d: crate::ai::intent::Decision, boot: &BootInfo, acpi: &Option<Acpi>, interp: &mut aiksi::Interp) {
    match d {
        crate::ai::intent::Decision::Run(cmd, why) => {
            console::set_color(LTGRAY);
            kprintln!("  ({})", why);
            console::set_color(WHITE);
            FROM_INTENT.store(true, core::sync::atomic::Ordering::Relaxed);
            execute(&cmd, boot, acpi, interp);
            FROM_INTENT.store(false, core::sync::atomic::Ordering::Relaxed);
        }
        crate::ai::intent::Decision::Chat(text, why) => {
            console::set_color(LTGRAY);
            kprintln!("  ({})", why);
            console::set_color(WHITE);
            chat(&text);
        }
        crate::ai::intent::Decision::Grounded(question, cmd, why) => {
            console::set_color(LTGRAY);
            kprintln!("  ({})", why);
            console::set_color(WHITE);
            console::begin_capture();
            FROM_INTENT.store(true, core::sync::atomic::Ordering::Relaxed);
            execute(&cmd, boot, acpi, interp);
            FROM_INTENT.store(false, core::sync::atomic::Ordering::Relaxed);
            let shown = console::end_capture().unwrap_or_default();
            // Shown to the operator as well: the answer is only as good as
            // what it was read from, and that should be on screen beside it.
            kprint!("{}", shown);
            // Bounded, because it goes into the prompt: a long listing would
            // spend the context the question needs.
            // A listing reshaped for reading: `ls` prints an address, a size
            // and a name, and asked which file in /lib was biggest the 0.6B
            // answered with an address. So the address goes, the size is
            // labelled, and the biggest comes first.
            let shown_for_model = readable_listing(&shown).unwrap_or_else(|| shown.clone());
            let mut seen: alloc::string::String = shown_for_model.chars().take(1500).collect();
            if seen.len() < shown_for_model.len() {
                seen.push_str("\n...");
            }
            let framed = alloc::format!("(The machine shows, from `{}`:\n{})\n{}", cmd, seen.trim_end(), question);
            chat(&framed);
        }
        crate::ai::intent::Decision::Forget => {
            crate::ai::companion::reset();
            kprintln!("  forgotten -- the next thing you say starts a new conversation");
        }
        crate::ai::intent::Decision::Say(what) => {
            if !what.is_empty() {
                console::set_color(YELLOW);
                kprintln!("  {}", what);
                console::set_color(WHITE);
            }
        }
    }
}

/// A turn of the one continuing conversation. This was the `ask` command,
/// and now nothing is typed in front of it: whatever the operator says that
/// is not a command or code reaches here through `ai::intent`.
///
/// The cache already holds what was said, so a turn costs the tokens of that
/// turn and not of the whole exchange. It is **not** parked per turn:
/// parking writes the whole KV cache, the store is append-only, and two
/// turns of a 512-slot cache once took half a 27 MiB region -- so carrying a
/// conversation past a reboot is `ctx save live`, on request.
fn chat(q: &str) {
    let opts = crate::ai::GenOpts { steps: 96, temperature: 0.3, ..Default::default() };
    let n = crate::ai::companion::turns();
    crate::ai::companion::turn(q, &opts);
    if n == 0 {
        kprintln!("  ('ctx save live' to carry this conversation past the reboot)");
    }
}

// --- composition --------------------------------------------------------
//
// `cmd > /path` sends what a command printed into the namespace, and
// `cmd | filter` runs it through a text filter. Both work by capturing the
// console rather than by changing any applet, which is what makes them
// available to every command at once -- including the ones that existed long
// before this did.
//
// Filters take text and give text. They are not applets: an applet acts on the
// namespace, and these only ever look at a string that has already been
// produced.

fn strip_ansi_free(s: &str) -> alloc::string::String {
    // Console colour is set through a side channel rather than escape codes,
    // so captured text is already plain. This exists so that stays true by
    // intent rather than by accident.
    alloc::string::String::from(s)
}

fn apply_filter(text: &str, spec: &str) -> alloc::string::String {
    let mut it = spec.trim().splitn(2, ' ');
    let verb = it.next().unwrap_or("");
    let arg = it.next().unwrap_or("").trim();
    let lines: Vec<&str> = text.lines().collect();

    let mut out = alloc::string::String::new();
    match verb {
        "grep" => {
            for l in lines.iter().filter(|l| l.contains(arg)) {
                out.push_str(l);
                out.push('\n');
            }
        }
        "head" => {
            let n: usize = arg.parse().unwrap_or(10);
            for l in lines.iter().take(n) {
                out.push_str(l);
                out.push('\n');
            }
        }
        "tail" => {
            let n: usize = arg.parse().unwrap_or(10);
            let skip = lines.len().saturating_sub(n);
            for l in lines.iter().skip(skip) {
                out.push_str(l);
                out.push('\n');
            }
        }
        "sort" => {
            let mut v = lines.clone();
            v.sort_unstable();
            for l in v {
                out.push_str(l);
                out.push('\n');
            }
        }
        "count" | "wc" => {
            let words = text.split_whitespace().count();
            out = alloc::format!(
                "  {} lines, {} words, {} bytes\n",
                lines.len(),
                words,
                text.len()
            );
        }
        other => {
            out = alloc::format!("  not a filter: {}\n", other);
        }
    }
    out
}

/// Split a command line on the *last* unquoted `|` or `>`.
///
/// Last rather than first, so `grep >` reads as a filter argument rather than
/// as a redirection -- the trailing operator is the one that applies to
/// everything before it.
/// A command line taken one word at a time, with the remainder still available.
///
/// Exists because the obvious thing went wrong three times in a row. An arm
/// would do `rest.splitn(3, ' ')`, a sub-arm would take one of those pieces and
/// split it again, and the second split looked at a piece whose shape the first
/// had already fixed -- so `app trust <name> <hash>` found no hash and
/// `app draft <name> <kind>` found no kind. Both failed by doing nothing and
/// saying nothing, which is the worst way to fail an operator.
///
/// The fix is not to count more carefully, it is to stop counting. A sub-arm
/// asks for the next word, asks for the rest when it wants free text, and never
/// needs to know how many pieces anything above it made. There is no argument
/// count anywhere for a later arm to disagree with.
///
/// `next` keeps the `Option` shape so that arms which already read well as a
/// `match` do not have to be rewritten to gain the property.
pub struct Words<'a> {
    s: &'a str,
}

impl<'a> Words<'a> {
    pub fn new(s: &'a str) -> Words<'a> {
        Words { s: s.trim_start() }
    }

    /// The next word, or `None` when the line is spent.
    pub fn next(&mut self) -> Option<&'a str> {
        if self.s.is_empty() {
            return None;
        }
        Some(self.word())
    }

    /// The next word, or `""` when the line is spent.
    pub fn word(&mut self) -> &'a str {
        let s = self.s;
        match s.find(' ') {
            None => {
                self.s = "";
                s
            }
            Some(i) => {
                self.s = s[i + 1..].trim_start();
                &s[..i]
            }
        }
    }

    /// Everything not yet taken, verbatim. Free text keeps its spaces.
    pub fn rest(&self) -> &'a str {
        self.s
    }

    pub fn is_empty(&self) -> bool {
        self.s.is_empty()
    }
}

pub fn words_selftest() -> bool {
    let mut w = Words::new("  trust todo abc123 ");
    if w.word() != "trust" || w.word() != "todo" || w.word() != "abc123" {
        return false;
    }
    if !w.is_empty() {
        return false;
    }
    // Running off the end answers empty for ever rather than repeating the last
    // word, which is what would let an arm act on a stale argument.
    let mut e = Words::new("");
    if e.next().is_some() || !e.word().is_empty() {
        return false;
    }
    // Free text keeps its spaces, so `app todo add buy milk` still adds two
    // words and not one.
    let mut g = Words::new("todo add buy milk");
    if g.word() != "todo" || g.word() != "add" || g.rest() != "buy milk" {
        return false;
    }
    // Runs of spaces do not produce empty words.
    let mut m = Words::new("a    b");
    if m.word() != "a" || m.word() != "b" || !m.is_empty() {
        return false;
    }
    // And the two shapes agree about where they are.
    let mut n = Words::new("one two");
    if !(n.next() == Some("one") && n.rest() == "two") {
        return false;
    }

    // Redirection, against the expressions that used to be eaten by it.
    // A comparison is not a redirect, at any depth or spacing.
    for src in [
        "if (len(x) > 0) { println(1) }",
        "uptime() > 5",
        "a >= b",
        "x <> y",
        "count() > 0",
        // Inside a string, where the old version happily split.
        "println(\"a > b\")",
        "split(t, \"|\")",
        // Aiksi's or, not a pipe.
        "a || b",
    ] {
        if split_pipeline(src).is_some() {
            return false;
        }
    }
    // ...and the real thing still works, including with an expression in front
    // of it that contains both characters.
    match split_pipeline("mem > /sys/boot.log") {
        Some((h, '>', t)) if h == "mem" && t == "/sys/boot.log" => {}
        _ => return false,
    }
    match split_pipeline("log | grep boot") {
        Some((h, '|', t)) if h == "log" && t == "grep boot" => {}
        _ => return false,
    }
    match split_pipeline("if (a > b) { println(2) } > /tmp/out") {
        Some((_, '>', t)) if t == "/tmp/out" => {}
        _ => return false,
    }
    true
}

/// Find the redirection or pipe in a command line, if there is one.
///
/// This used to take the last `|` or `>` anywhere in the string, which was
/// fine while the prompt was mostly commands and became untenable when Aiksi
/// grew into the language everything is written in. `>` is comparison and `||`
/// is or, so `if (len(x) > 0)` typed at the prompt was silently redirected --
/// the head ran, and 26 bytes went into a file named `0) { ... }`. Nothing
/// failed and nothing said so.
///
/// Three rules, and each one exists because the naive version broke on it:
///
/// * **Not inside a string or brackets.** `split(t, "|")` is an argument, and
///   `get(f, i) > 0` inside a call is a comparison.
/// * **Not part of a longer operator.** `>=`, `>>`, `->` and `||` are all
///   things Aiksi or the shell spells with these characters.
/// * **A redirect target is an absolute path.** This is what actually
///   separates `mem > /sys/boot.log` from `uptime() > 5`, because both are a
///   bare `>` at depth zero with a one-word tail. Every redirect this system
///   has ever documented writes into the namespace, so requiring the `/` costs
///   nothing and makes the comparison unambiguous.
///
/// A pipe needs no such rule: Aiksi has no single `|` operator, so a bare one
/// outside a string can only be a pipe.
fn split_pipeline(line: &str) -> Option<(&str, char, &str)> {
    let b = line.as_bytes();
    let mut found: Option<(usize, char)> = None;
    let mut depth: i32 = 0;
    let mut in_str = false;
    let mut esc = false;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match c {
            b'"' => in_str = true,
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'|' if depth == 0 => {
                if b.get(i + 1) == Some(&b'|') {
                    i += 2;
                    continue;
                }
                found = Some((i, '|'));
            }
            b'>' if depth == 0 => {
                let prev = if i > 0 { b[i - 1] } else { 0 };
                let next = b.get(i + 1).copied().unwrap_or(0);
                let part_of_operator =
                    next == b'=' || next == b'>' || prev == b'-' || prev == b'>' || prev == b'<';
                if !part_of_operator && line[i + 1..].trim().starts_with('/') {
                    found = Some((i, '>'));
                }
            }
            _ => {}
        }
        i += 1;
    }
    let (i, c) = found?;
    Some((line[..i].trim(), c, line[i + 1..].trim()))
}

/// Run `cmd`, capturing everything it prints.
fn capture(
    cmd: &str,
    boot: &BootInfo,
    acpi: &Option<Acpi>,
    interp: &mut aiksi::Interp,
) -> alloc::string::String {
    console::begin_capture();
    execute(cmd, boot, acpi, interp);
    console::end_capture().unwrap_or_default()
}

/// Handle a line containing `|` or `>`. Returns false if there was neither.
pub fn run_pipeline(
    line: &str,
    boot: &BootInfo,
    acpi: &Option<Acpi>,
    interp: &mut aiksi::Interp,
) -> bool {
    let Some((head, op, tail)) = split_pipeline(line) else {
        return false;
    };
    if head.is_empty() || tail.is_empty() {
        return false;
    }

    let text = strip_ansi_free(&capture(head, boot, acpi, interp));

    match op {
        '|' => {
            let out = apply_filter(&text, tail);
            kprint!("{}", out);
        }
        '>' => {
            if crate::sysbox::write_text(tail, &text) {
                kprintln!("  {} bytes -> {}", text.len(), tail);
            } else {
                kprintln!("  could not write {}", tail);
            }
        }
        _ => return false,
    }
    true
}

/// Browse a real filesystem on the disk.
///
/// The firmware could read files and no longer exists; this is the kernel
/// doing it for itself. Read-only on purpose -- a tool that can inspect a
/// broken disk is useful, one that can half-write it is worse than nothing.
/// Turn a command-line host into an address, reporting why if it cannot.
///
/// Every network command routes through this so that a name and a dotted quad
/// are interchangeable everywhere -- there is no separate "resolve first" step
/// to forget.
fn host_to_ip(host: &str) -> Option<crate::net::Ipv4> {
    match crate::net::dns::lookup(host) {
        Ok(ip) => Some(ip),
        Err(e) => {
            kprintln!("  {}: {}", host, e.name());
            None
        }
    }
}

fn fat_cmd(rest: &str) {
    use crate::store::{block, fat};

    let mut it = rest.split_whitespace();
    let verb = it.next().unwrap_or("");
    let arg = it.next().unwrap_or("");
    let arg2 = rest.splitn(3, ' ').nth(2).unwrap_or("").trim();

    // Which partition. Named by index from `disk`, or "auto" for the first one
    // that actually parses as FAT -- which is the useful default, since the
    // partition type byte is a claim and mounting is a check.
    let layout = match block::scan() {
        Ok(l) => l,
        Err(e) => {
            kprintln!("  cannot read the partition table: {:?}", e);
            return;
        }
    };

    let pick_auto = || -> Option<(u32, fat::Volume)> {
        for p in layout.partitions.iter() {
            if let Ok(v) = fat::Volume::mount(p.start_lba) {
                return Some((p.index, v));
            }
        }
        None
    };

    match verb {
        "" | "list" if arg.is_empty() => {
            console::set_color(YELLOW);
            kprintln!("[fat]");
            console::set_color(LTGRAY);
            let mut any = false;
            for p in layout.partitions.iter() {
                if let Ok(v) = fat::Volume::mount(p.start_lba) {
                    any = true;
                    kprintln!(
                        "  partition {}  {:?}  {} clusters of {} B  ({})",
                        p.index,
                        v.kind(),
                        v.total_clusters(),
                        v.cluster_bytes(),
                        p.kind()
                    );
                }
            }
            if !any {
                kprintln!("  no FAT filesystem found on this disk");
            } else {
                kprintln!("  'fat ls <path>', 'fat cat <path>', 'fat get <path> <namespace-path>'");
            }
        }
        // Claim this partition's range so it can be written.
        //
        // Separate from `store unlock`, which claims the object store's
        // region: these are different ranges and conflating them would let a
        // claim for one authorise writes to the other, which is the whole
        // failure the ranged gate exists to prevent.
        "unlock" => {
            let Some(p) = layout.partitions.iter().find(|p| {
                arg.is_empty() || arg.parse::<u32>().ok() == Some(p.index)
            }) else {
                kprintln!("  no such partition");
                return;
            };
            if crate::dev::nvme::claim(crate::dev::nvme::CONFIRM, crate::dev::nvme::Holder::Volume, p.start_lba, p.block_count) {
                console::set_color(LTRED);
                kprintln!(
                    "  partition {} is writable: lba {}..{}",
                    p.index,
                    p.start_lba,
                    p.start_lba + p.block_count
                );
                console::set_color(WHITE);
                kprintln!("  nothing outside that range can be written, including the table");
                console::set_color(LTGRAY);
            } else {
                kprintln!("  refused -- that range overlaps a window another holder has open");
            }
        }
        // The way back from `unlock`. There was none short of a reboot, and
        // a window held open blocks every other holder that overlaps it --
        // the slot record's own write to the ESP among them.
        "lock" => {
            crate::dev::nvme::release(crate::dev::nvme::Holder::Volume);
            kprintln!("  FAT writes locked again");
        }
        // Writing. Refused unless the operator has claimed a range covering
        // this partition, because that gate is the only thing standing between
        // a file write and the Windows volume next to it.
        "put" | "rm" => {
            let Some((idx, vol)) = pick_auto() else {
                kprintln!("  no FAT filesystem found");
                return;
            };
            if !crate::dev::nvme::holds(crate::dev::nvme::Holder::Volume) {
                console::set_color(YELLOW);
                kprintln!("  writes are locked. 'fat unlock [partition]' claims its range first.");
                console::set_color(LTGRAY);
                return;
            }
            if verb == "rm" {
                match crate::store::fatw::remove(&vol, arg) {
                    Ok(()) => kprintln!("  removed {} from partition {}", arg, idx),
                    Err(e) => kprintln!("  {}", e),
                }
                return;
            }
            // `fat put <path> <text>`. Text rather than bytes, because the
            // thing somebody wants to carry off this machine on a stick is
            // almost always something they can read at the other end.
            if arg2.is_empty() {
                kprintln!("  fat put <path> <text>");
                return;
            }
            match crate::store::fatw::put(&vol, arg, arg2.as_bytes()) {
                Ok(()) => kprintln!("  wrote {} byte(s) to {} on partition {}", arg2.len(), arg, idx),
                Err(e) => kprintln!("  {}", e),
            }
        }
        "ls" | "cat" | "get" => {
            let Some((idx, vol)) = pick_auto() else {
                kprintln!("  no FAT filesystem found");
                return;
            };
            let path = if verb == "get" { arg } else { rest[verb.len()..].trim() };
            match vol.find(path) {
                Err(e) => kprintln!("  {}: {:?}", path, e),
                Ok(entry) => match verb {
                    "ls" => {
                        if !entry.is_dir {
                            kprintln!("  {:>10}  {}", entry.size, entry.name);
                            return;
                        }
                        match vol.list(entry.cluster) {
                            Err(e) => kprintln!("  {:?}", e),
                            Ok(items) => {
                                kprintln!("  partition {}, {} entries", idx, items.len());
                                for e in items {
                                    if e.is_dir {
                                        console::set_color(LTCYAN);
                                        kprintln!("  {:>10}  {}/", "", e.name);
                                    } else {
                                        console::set_color(WHITE);
                                        kprintln!("  {:>10}  {}", e.size, e.name);
                                    }
                                }
                                console::set_color(LTGRAY);
                            }
                        }
                    }
                    "cat" => match vol.read_file(&entry) {
                        Err(e) => kprintln!("  {:?}", e),
                        Ok(bytes) => {
                            for line in bytes.split(|c| *c == b'\n') {
                                kprintln!(
                                    "  {}",
                                    core::str::from_utf8(line).unwrap_or("<binary>")
                                );
                            }
                        }
                    },
                    _ => match vol.read_file(&entry) {
                        Err(e) => kprintln!("  {:?}", e),
                        Ok(bytes) => {
                            let dest = if arg2.is_empty() { "/tmp/imported" } else { arg2 };
                            let n = bytes.len();
                            if crate::sysbox::write_blob(dest, bytes) {
                                kprintln!("  {} bytes -> {}", n, dest);
                            } else {
                                kprintln!("  could not write {}", dest);
                            }
                        }
                    },
                },
            }
        }
        other => kprintln!("  not a fat subcommand: {}", other),
    }
}

/// `mine` -- the pool connection.
///
/// A bare verb reports, subverbs act, and an unrecognised subverb says so by
/// name rather than falling through to the report, which would look like the
/// command had worked.
///
/// `mine on` with no pool set refuses **and names the verb that sets one**. The
/// alternative is connecting to nothing and reporting "down", which is a state
/// an operator then has to distinguish from a pool that is genuinely refusing.
/// The algorithm spelling, shared by `mine algo` and `mine coin`.
///
/// One parser rather than two, because the second copy is the one that gets a
/// new algorithm added to it a release late -- and a slot whose parameters were
/// parsed differently from the pool slot's hashes a different function
/// perfectly correctly, which is the failure `Algo` refuses to clamp its way
/// into.
fn parse_algo<'a>(w: &mut impl Iterator<Item = &'a str>) -> Option<crate::mine::algo::Algo> {
    use crate::mine::algo::Algo;
    match w.next().unwrap_or("") {
        "sha256d" => Some(Algo::Sha256d),
        "blake2s" => Some(Algo::Blake2s),
        // No parameters, deliberately: N, r and the round count *are* the
        // profile, so a chain that changed them would be a different proof of
        // work rather than this one configured differently.
        "neoscrypt" => Some(Algo::Neoscrypt),
        // **The four names the world calls "yescrypt", which are all this.**
        //
        // The comment below refuses presets because one would be "a number this
        // tree would be asserting about somebody else's network without having
        // read their source". These four are the exception that satisfies it
        // rather than overrides it: the parameters are read straight out of
        // cpuminer-opt's `register_yescrypt*_algo`, whose own comment reads
        // "Legacy Yescrypt (yespower v0.5)", and every one is checked against
        // upstream yespower's published vectors in `TESTS-OK` by
        // `glados-pool --selftest`. So the source was read and the bytes agree.
        //
        // They are input spellings only. `algo_spec` still renders the
        // canonical `yespower-05-2048-8-<pers hex>`, so nothing stored ever
        // depends on this table and a record cannot be invalidated by editing
        // it.
        "yescrypt" => Some(Algo::Yespower { v10: false, n: 2048, r: 8, pers: None }),
        "yescryptr8" => Some(Algo::Yespower {
            v10: false, n: 2048, r: 8, pers: Some(b"Client Key".to_vec()),
        }),
        "yescryptr16" => Some(Algo::Yespower {
            v10: false, n: 4096, r: 16, pers: Some(b"Client Key".to_vec()),
        }),
        "yescryptr32" => Some(Algo::Yespower {
            v10: false, n: 4096, r: 32, pers: Some(b"WaviBanana".to_vec()),
        }),
        "yespower" => {
            // Explicit parameters and no per-coin preset table. A preset is a
            // number this tree would be asserting about somebody else's network
            // without having read their source, and a wrong one hashes a
            // different function perfectly correctly and has every share
            // rejected.
            let v = w.next().unwrap_or("");
            let n = w.next().and_then(|x| x.parse::<u32>().ok());
            let r = w.next().and_then(|x| x.parse::<u32>().ok());
            let pers = w.next().map(|p| p.as_bytes().to_vec());
            match (v, n, r) {
                ("10", Some(n), Some(r)) => Some(Algo::Yespower { v10: true, n, r, pers }),
                ("05", Some(n), Some(r)) => Some(Algo::Yespower { v10: false, n, r, pers }),
                _ => {
                    kprintln!("  usage: yespower <10|05> <N> <r> [pers]");
                    None
                }
            }
        }
        other => {
            kprintln!(
                "  no such algorithm '{}' -- try sha256d, blake2s, neoscrypt, yespower,",
                other
            );
            kprintln!("  yescrypt, yescryptr8, yescryptr16 or yescryptr32");
            None
        }
    }
}

/// The coin table: one row per slot, with its own rate.
///
/// A rate per coin and never a total. Two slices on different algorithms differ
/// by three orders of magnitude in hashes per second, so a sum across them is
/// dominated by whichever is cheap and describes neither -- the reason
/// `mine::work` keeps a counter per slot at all.
fn mine_coins() {
    use crate::mine::work::{self, MAX_COINS};
    if work::occupied() == 0 {
        kprintln!("  no coins. `mine coin <n> <label> <algo...>`, or `mine on` for the pool's");
        return;
    }
    console::set_color(YELLOW);
    kprintln!("  slot  label       slices  source   rate            algorithm");
    console::set_color(LTGRAY);
    let mut any_unverified = false;
    for i in 0..MAX_COINS {
        let g = work::coin(i);
        let Some(c) = g.as_ref() else { continue };
        let (label, detail, src, job, verified, value) = (
            c.label.clone(),
            c.algo.detail(),
            c.source.name(),
            c.template.is_some(),
            c.template.as_ref().map(|t| t.verified).unwrap_or(false),
            c.template.as_ref().and_then(|t| t.coin_value),
        );
        drop(g);
        if job && !verified {
            any_unverified = true;
        }
        let on = work::slices_on(i);
        let (h, ms, found) = work::rate(i);
        let rate = if !job {
            String::from("no job yet")
        } else if on == 0 {
            String::from("no slice on it")
        } else if h == 0 || ms == 0 {
            String::from("nothing yet")
        } else {
            let mut r = String::new();
            push_num(&mut r, h * 1000 / ms);
            r.push_str(" H/s");
            if ms < 5_000 {
                r.push('*');
            }
            r
        };
        kprintln!(
            "  {:<4}  {:<10}  {:<6}  {:<7}  {:<14}  {}",
            i, crate::gfx::theme::head_chars(&label, 10), on, src, rate, detail
        );
        if found > 0 {
            kprintln!("        {} share(s) found", found);
        }
        // Only for a job that came with working. Saying "unverified" on every
        // row would make the word noise; saying it on the rows that are is what
        // makes it mean something.
        if job && verified {
            match value {
                Some(v) => kprintln!(
                    "        checked: the coinbase it committed to pays {}.{:08}",
                    v / 100_000_000,
                    v % 100_000_000
                ),
                None => kprintln!("        checked: the header matches the coinbase shown"),
            }
        }
    }
    kprintln!(
        "  {} slice(s) over {} coin(s); a starred rate is a sample under five seconds",
        crate::mine::client::slices(),
        work::occupied()
    );
    if any_unverified {
        // Stated rather than left blank, because "no line" and "checked" are
        // easy to read as the same thing at a glance.
        kprintln!("  note     a coin above sent no proof of what it pays. That is what a");
        kprintln!("           fixture looks like, and also what an unwilling pool looks like.");
    }
    virtual_caveat();
}

fn push_num(s: &mut String, mut v: u64) {
    if v == 0 {
        s.push('0');
        return;
    }
    let mut b = [0u8; 20];
    let mut i = b.len();
    while v > 0 {
        i -= 1;
        b[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    for &c in &b[i..] {
        s.push(c as char);
    }
}

/// `wifi`, and the four things an operator can do with a radio.
///
/// The passphrase is typed here and **is not stored anywhere**: it goes into
/// `wpa2::pmk`, which is 4096 rounds of PBKDF2 over it, and the passphrase
/// itself is dropped when `join` returns. There is no saved-network list on
/// purpose -- writing one means writing a passphrase into a content-addressed
/// store where every past root hash still names it.
fn wifi_cmd(rest: &str) {
    // The whole verb under one claim: the clock task polls the same station,
    // and every arm below takes a `&mut` to it.
    let _claim = crate::net::claim_wifi();
    let mut it = rest.splitn(3, ' ');
    let sub = it.next().unwrap_or("").trim();
    let a = it.next().unwrap_or("").trim();
    let b = it.next().unwrap_or("").trim();

    match sub {
        "" | "status" => {
            match crate::net::wlan() {
                None => crate::net::wifi::report(),
                Some(w) => {
                    let (state, secure) = w.status();
                    kprintln!("  wlan0  {}", state);
                    // Only about a link that carries traffic. "NOT encrypted"
                    // under "idle" or a failure read as a warning about a
                    // connection there was none of.
                    if state == "running" {
                        kprintln!(
                            "         {}",
                            if secure {
                                "encrypted with a key from the handshake"
                            } else {
                                "NOT encrypted -- anything sent is readable in the room"
                            }
                        );
                    }
                    let seen = w.networks();
                    if !seen.is_empty() {
                        kprintln!("  {} network(s) heard in the last scan:", seen.len());
                        for n in seen.iter() {
                            kprintln!(
                                "    {:<20} {} bars  {}",
                                n.ssid,
                                crate::net::wifi::bars(n.rssi),
                                if n.secured { "secured" } else { "OPEN" }
                            );
                        }
                    }
                }
            }
        }
        "scan" => match crate::net::wlan() {
            None => match crate::net::wifi::scan() {
                Ok(_) => {}
                Err(why) => kprintln!("  {}", why),
            },
            Some(w) => {
                // A scan is the first half of joining, so it is `join` with no
                // network named rather than a second path through the same
                // state machine -- two ways to sweep the channels is two
                // things to keep agreeing about dwell times and DFS.
                w.join("", "", crate::net::now_ms());
                kprintln!("  scanning. 'wifi' in a few seconds to see what answered.");
            }
        },
        "join" => {
            if a.is_empty() {
                kprintln!("  usage: wifi join <ssid> [passphrase]");
                kprintln!("  no passphrase means an open network, and saying so is");
                kprintln!("  deliberate: a network that turns out to be encrypted is");
                kprintln!("  refused rather than joined in the clear.");
                return;
            }
            match crate::net::wlan() {
                None => kprintln!("  no wireless driver. 'wifi' says what is fitted."),
                Some(w) => {
                    w.join(a, b, crate::net::now_ms());
                    kprintln!("  joining {}. 'wifi' to watch it.", a);
                }
            }
        }
        // A radio with no chip behind it, so the manager and everything under
        // it can be looked at on a machine with no wireless part. Loud about
        // what it is, here and in the window, because a list of networks that
        // do not exist shown the way a real list is shown is the one thing
        // this must not do.
        "rehearse" | "rehearsal" => {
            if a == "off" {
                let had = crate::net::detach_radio();
                kprintln!(
                    "  {}",
                    if had { "wlan0 is empty again" } else { "wlan0 was already empty" }
                );
                return;
            }
            if crate::net::ifaces()[crate::net::WLAN0].nic.is_some() {
                kprintln!("  wlan0 already has a driver. 'wifi rehearse off' first.");
                return;
            }
            let mac = [0x02, 0x47, 0x4C, 0x41, 0x44, 0x53];
            // `offload` plays a part that scans in firmware and must be told
            // about an access point before it will send to one, which is the
            // shape the Intel driver has -- so the hooks it will use can be
            // driven end to end before it can.
            let r = if a == "offload" {
                crate::net::rehearsal::Rehearsal::offloading(mac)
            } else {
                crate::net::rehearsal::Rehearsal::new(mac)
            };
            if !crate::net::attach_radio(r) {
                kprintln!("  refused, which should not happen: a rehearsal radio is SoftMAC");
                return;
            }
            console::set_color(YELLOW);
            kprintln!("  NOT REAL HARDWARE. A synthetic room, so the stack above the");
            kprintln!("  radio can be driven on a machine that has no radio.");
            console::set_color(LTGRAY);
            for line in crate::net::rehearsal::Rehearsal::room() {
                kprintln!("    {}", line);
            }
            kprintln!("  'network' opens the manager. 'wifi scan' from here, then 'wifi'.");
        }
        "frames" => {
            // Not an operator command so much as a tap for the host-side
            // checker, and printed rather than returned because a serial line
            // is the only thing that reaches out of this machine.
            crate::net::ieee80211::dump();
            crate::net::ccmp::dump();
            crate::net::wpa2::dump();
        }
        // The record both managers read: the kernel's own auto-join and
        // `netd` at ring 3 (see `linux::netctl`).
        "remember" => {
            if a.is_empty() {
                kprintln!("  usage: wifi remember <ssid> [passphrase]");
            } else if crate::linux::netctl::remember(a, b) {
                kprintln!("  remembered {} -- joined on its own whenever it is heard", a);
            } else {
                kprintln!("  could not write {}", crate::linux::netctl::KNOWN);
            }
        }
        "forget" => {
            if crate::linux::netctl::forget(a) {
                kprintln!("  forgot {}", a);
            } else {
                kprintln!("  {} was not known", a);
            }
        }
        "known" => {
            let k = crate::linux::netctl::known();
            if k.is_empty() {
                kprintln!("  no known networks. 'wifi remember <ssid> [pass]'");
            }
            for (ssid, pass) in k {
                kprintln!("  {}  {}", ssid, if pass.is_empty() { "open" } else { "with a passphrase" });
            }
            kprintln!(
                "  {}",
                if crate::linux::netctl::managed() { "netd is deciding (ring 3)" } else { "the kernel decides on its own" }
            );
        }
        "leave" => match crate::net::wlan() {
            None => kprintln!("  no wireless driver."),
            Some(w) => {
                w.leave_net();
                kprintln!("  left, and the access point was told rather than left guessing.");
            }
        },
        _ => {
            kprintln!("  usage: wifi [status] | scan | join <ssid> [pass] | leave");
            kprintln!("         wifi remember <ssid> [pass] | forget <ssid> | known");
            kprintln!("         wifi rehearse [off]   a synthetic room, for when there is no radio");
            kprintln!("         wifi frames           every frame as hex, for tools/dot11check.py");
        }
    }
}

fn mine_cmd(rest: &str) {
    use crate::mine::client;
    let mut it = rest.splitn(2, ' ');
    let sub = it.next().unwrap_or("").trim();
    let arg = it.next().unwrap_or("").trim();

    match sub {
        "" => mine_report(),
        // The payout address this PC keeps in its firmware for a miner image.
        "forget" => {
            if crate::mine::boot::forget() {
                kprintln!("  forgotten: the next boot asks for an address");
            } else {
                kprintln!("  nothing was saved, or the firmware refused to delete it");
            }
        }
        "pool" => {
            if arg.is_empty() {
                kprintln!("  usage: mine pool <host>[:port] [glados]");
                kprintln!("  the trailing word picks the dialect. Without it this speaks");
                kprintln!("  Stratum V1, which is what somebody else's pool speaks.");
                return;
            }
            // A `wss://` pool goes through the boot file's own parser, so the
            // typed form and MINER.TXT cannot disagree about what a URL means.
            if arg.starts_with("wss://") {
                let probe = alloc::format!("pool {}\nworker -\n", arg);
                let Some(p) = crate::mine::boot::parse(probe.as_bytes()) else {
                    kprintln!("  '{}' is not a pool address", arg);
                    return;
                };
                let mut g = client::CONFIG.lock_irq();
                let (user, pass) = match g.as_ref() {
                    Some(c) => (c.user.clone(), c.pass.clone()),
                    None => (String::new(), String::from("x")),
                };
                kprintln!("  pool wss://{}:{}{}  speaking glados", p.host, p.port, p.ws.as_deref().unwrap_or(""));
                *g = Some(client::Config {
                    host: p.host,
                    port: p.port,
                    user,
                    pass,
                    proto: client::Protocol::Glados,
                    ws: p.ws,
                });
                return;
            }
            // stratum+tls is refused by name rather than connected in the
            // clear. `tls::connect` is welded to the single-connection API, so
            // a TLS pool session would tear down whatever the shell or the
            // updater had open. See mine/client.rs.
            if arg.starts_with("stratum+tls://") || arg.starts_with("stratums://") {
                kprintln!("  TLS pools are not supported: this kernel has one TLS session and");
                kprintln!("  the updater owns it. Use the plain stratum port.");
                return;
            }
            // The dialect is a trailing word rather than a scheme, because a
            // scheme would have to be invented and `stratum+tcp://` is one
            // people already paste in from a pool's own page.
            let (a, proto) = match arg.rsplit_once(' ') {
                Some((rest, "glados")) => (rest.trim(), client::Protocol::Glados),
                Some((rest, "stratum")) => (rest.trim(), client::Protocol::StratumV1),
                _ => (arg, client::Protocol::StratumV1),
            };
            let a = a.trim_start_matches("stratum+tcp://");
            let (host, port) = match a.rsplit_once(':') {
                Some((h, p)) => match p.parse::<u16>() {
                    Ok(n) => (h, n),
                    Err(_) => {
                        kprintln!("  '{}' is not a port", p);
                        return;
                    }
                },
                None => (a, 3333u16),
            };
            let mut g = client::CONFIG.lock_irq();
            let (user, pass) = match g.as_ref() {
                Some(c) => (c.user.clone(), c.pass.clone()),
                None => (String::new(), String::from("x")),
            };
            *g = Some(client::Config {
                host: String::from(host),
                port,
                user,
                pass,
                proto,
                ws: None,
            });
            kprintln!("  pool {}:{}  speaking {}", host, port, proto.name());
        }
        "user" => {
            if arg.is_empty() {
                kprintln!("  usage: mine user <worker> [password]");
                return;
            }
            let (u, p) = match arg.split_once(' ') {
                Some((u, p)) => (u.trim(), p.trim()),
                None => (arg, "x"),
            };
            let mut g = client::CONFIG.lock_irq();
            match g.as_mut() {
                Some(c) => {
                    c.user = String::from(u);
                    c.pass = String::from(p);
                }
                None => {
                    kprintln!("  set a pool first: mine pool <host>[:port]");
                    return;
                }
            }
            kprintln!("  worker {}", u);
        }
        "on" => match client::start() {
            Ok(()) => kprintln!("  connecting"),
            Err(e) => kprintln!("  {}", e),
        },
        "off" => {
            client::stop();
            kprintln!("  stopping");
        }
        "algo" => {
            if arg.is_empty() {
                kprintln!("  {}", client::algo_in_force().detail());
                kprintln!("  usage: mine algo sha256d | blake2s");
                kprintln!("         mine algo yespower <10|05> <N> <r> [personalisation]");
                return;
            }
            let mut w = arg.split_whitespace();
            let Some(a) = parse_algo(&mut w) else { return };

            // Built once here so bad parameters are refused at the prompt
            // rather than by the miner task, where the only place to say so
            // is a journal nobody is looking at.
            let probe: [u8; 80] = core::array::from_fn(|i| (i as u32 * 3) as u8);
            if crate::mine::algo::Hasher::new(&a, &probe).is_none() {
                kprintln!("  those parameters are refused by the algorithm");
                return;
            }
            kprintln!("  {}", a.detail());
            // The pool slot's, not a global. `mine coin <n> ...` is how the
            // other slots get theirs, which is the whole point of the table.
            client::set_pool_algo(a);
        }
        // **Measuring hybrid placement where the machine cannot see it.** No
        // hypervisor exposes CPUID leaf 0x1A, correctly -- a vCPU has no core
        // type, the host moves it. Pin the vCPU threads one to a host CPU and the
        // mapping becomes fixed and knowable from outside, so the operator can
        // supply it. `mine cores 0xffe` then places slices on guest cores 1..11,
        // and `mine cores 0xf000` on 12..15, which on a pinned run are the
        // performance and efficiency halves of this part.
        "cores" => {
            let a = arg.trim();
            if a.is_empty() {
                match client::core_override() {
                    Some(m) => kprintln!("  forced performance mask {:#x}", m),
                    None => kprintln!("  no override; CPUID decides, and under a hypervisor it cannot"),
                }
                return;
            }
            if a == "off" {
                client::set_core_override(0);
                kprintln!("  override cleared");
                return;
            }
            let hex = a.trim_start_matches("0x");
            match u32::from_str_radix(hex, 16) {
                Ok(0) => kprintln!("  zero is not a mask; use 'off' to clear"),
                Ok(m) => {
                    client::set_core_override(m);
                    kprintln!("  performance cores forced to {:#x} ({} core(s))", m, m.count_ones());
                    kprintln!("  takes effect for slices spawned after this; 'mine slices 0' first");
                }
                Err(_) => kprintln!("  not hex: {}", a),
            }
        }
        "bench" => {
            let ms: u64 = arg.parse().unwrap_or(3000);
            if ms < 500 {
                kprintln!("  under half a second measures the clock, not the machine");
                return;
            }
            let a = client::algo_in_force();
            console::set_color(YELLOW);
            kprintln!("[mine bench] {}", a.detail());
            console::set_color(LTGRAY);
            match client::bench(&a, ms) {
                Some((n, took, foot)) if took > 0 => {
                    // Kept for `checklist`, which otherwise cannot tell that
                    // anything was measured: this path never touches `HASHES`.
                    client::note_bench(n * 1000 / took, (foot / 1024) as u64);
                    kprintln!(
                        "  {} H/s over {} hashes in {} ms, sharing the core with {} task(s)",
                        n * 1000 / took,
                        n,
                        took,
                        crate::task::count()
                    );
                    if foot > 0 {
                        kprintln!("  {} KiB of working set", foot / 1024);
                    }
                    if took < 5_000 {
                        kprintln!("  short sample -- not a quotable rate");
                    }
                    virtual_caveat();
                }
                _ => kprintln!("  could not build a hasher for those parameters"),
            }
        }
        "coins" => mine_coins(),
        "coin" => {
            use crate::mine::work::{self, Source, MAX_COINS};
            let mut w = arg.split_whitespace();
            let Some(n) = w.next().and_then(|x| x.parse::<usize>().ok()) else {
                kprintln!("  usage: mine coin <0..{}> <label> <algo...>", MAX_COINS - 1);
                kprintln!("         mine coin <n> off");
                kprintln!("  the algorithm spelling is `mine algo`'s: sha256d, or");
                kprintln!("  yespower <10|05> <N> <r> [pers]");
                return;
            };
            if n >= MAX_COINS {
                kprintln!("  slots are 0 to {}", MAX_COINS - 1);
                return;
            }
            let label = w.next().unwrap_or("");
            if label.is_empty() || label == "off" {
                if work::clear(n) && label == "off" {
                    kprintln!("  slot {} cleared", n);
                } else {
                    kprintln!("  usage: mine coin {} <label> <algo...>", n);
                }
                return;
            }
            let Some(a) = parse_algo(&mut w) else { return };
            let probe: [u8; 80] = core::array::from_fn(|i| (i as u32 * 3) as u8);
            if crate::mine::algo::Hasher::new(&a, &probe).is_none() {
                kprintln!("  those parameters are refused by the algorithm");
                return;
            }
            // Slot 0 is the connection's, and installing over it as a fixture
            // would leave the socket task writing jobs into a slot whose shares
            // are dropped -- a miner that looks perfectly healthy and submits
            // nothing. Named rather than silently corrected.
            let src = if n == crate::mine::client::POOL_SLOT {
                kprintln!("  slot {} is the pool's: this coin takes the connection's work", n);
                Source::Pool
            } else {
                Source::Fixture
            };
            work::install(n, label, a.clone(), src);
            if src == Source::Fixture {
                // Without a job the slice assigned here would idle, and an idle
                // slice reads from `mine coins` exactly like a slow one. There
                // is no second pool connection to fill it from, so the honest
                // filling is a fixture, and the row says so.
                work::set_template(n, work::fixture_template(n as u8));
            }
            kprintln!("  slot {}  {}  {}  ({})", n, label, a.detail(), src.name());
            mine_coins();
        }
        // Whether mining stands down while the model is working.
        //
        // A verb rather than a constant because it is a policy about what this
        // machine is for, and the two defensible answers differ by which of the
        // two jobs somebody thinks is the point. The default says the model is.
        "yield" => {
            let on = match arg.trim() {
                "" => {
                    kprintln!(
                        "  mining {} to the model",
                        if client::yield_to_model() { "yields" } else { "does not yield" }
                    );
                    kprintln!(
                        "  {} batch(es) stood down so far",
                        client::YIELDED.load(core::sync::atomic::Ordering::Relaxed)
                    );
                    kprintln!("  usage: mine yield on|off");
                    return;
                }
                "on" => true,
                "off" => false,
                _ => {
                    kprintln!("  usage: mine yield on|off");
                    return;
                }
            };
            client::set_yield_to_model(on);
            if on {
                kprintln!("  mining yields to the model");
            } else {
                // Said plainly, because the number it costs is measured and
                // the operator turning this off should see it here rather
                // than find it in a design document.
                kprintln!("  mining no longer yields to the model");
                kprintln!("  measured: four slices cost about a third of this");
                kprintln!("  machine's arithmetic while they run");
            }
        }
        "slices" => {
            use crate::mine::client::MAX_SLICES;
            if arg.is_empty() {
                kprintln!(
                    "  {} slice(s) wanted, {} spawned, {} is the ceiling",
                    client::slices(),
                    client::spawned_slices(),
                    MAX_SLICES
                );
                // Where the ceiling comes from, because it is not the obvious
                // place. It is the task table and never the core count: every
                // application processor adopts an idle task and no slot is ever
                // reclaimed, so a machine with *more* cores has *fewer* slices
                // available, which is exactly backwards from what anybody
                // typing this expects.
                kprintln!(
                    "  {} task slot(s) of {}, and every core holds one -- that is what caps a slice",
                    crate::task::count(),
                    crate::task::MAX_TASKS
                );
                // **The other ceiling, and the one nobody could see.** Slices
                // run at once, so their working sets are resident at once, and
                // a memory-bound algorithm is built to exceed a core's private
                // cache. `design/mining.md` planned against 12 MB of L3 for a
                // year because the wrong processor was written down; the
                // machine has 24. Printing what was read, rather than what was
                // assumed, is what stops that happening twice.
                match crate::cpu::last_level_cache() {
                    None => kprintln!("  the processor will not say how large its last cache is"),
                    Some(c) => {
                        kprintln!("  last-level cache {} KiB", c / 1024);
                        for i in 0..crate::mine::work::MAX_COINS {
                            if let Some(a) = crate::mine::work::algo(i) {
                                let w = a.working_set();
                                if w > 4096 {
                                    kprintln!(
                                        "    slot {} wants {} KiB a slice, so {} fit",
                                        i,
                                        w / 1024,
                                        (c / w).max(1)
                                    );
                                }
                            }
                        }
                    }
                }
                return;
            }
            match arg.parse::<u32>() {
                Ok(n) => {
                    let have = client::set_slices(n);
                    kprintln!("  {} slice(s)", have);
                    if have < n {
                        // Said rather than swallowed: a sweep whose slices were
                        // never created reports a flat curve and looks like a
                        // finding.
                        kprintln!("  asked for {}, and the task table would not give more", n);
                    }
                }
                Err(_) => kprintln!("  usage: mine slices <1..{}>", MAX_SLICES),
            }
        }
        "sweep" => {
            use crate::mine::client::MAX_SLICES;
            let mut w = arg.split_whitespace();
            let max: u32 = w.next().and_then(|x| x.parse().ok()).unwrap_or(MAX_SLICES as u32);
            let ms: u64 = w.next().and_then(|x| x.parse().ok()).unwrap_or(5000);
            // **Said rather than clamped in silence.** `mine sweep 16` on a
            // sixteen-thread machine is an entirely reasonable thing to type,
            // and it used to answer with a four-point curve and nothing saying
            // why -- which reads as a machine that ignored you, or worse, as a
            // curve that flattened at four because of contention. The ceiling
            // is a task-table fact rather than a hardware one and it is worth
            // one line to say so, for the reason `godel` refuses to clamp a
            // stored bar: a number quietly moved to the nearest legal one is a
            // number nobody can check against what they asked for.
            let asked = max;
            let max = max.clamp(1, MAX_SLICES as u32);
            if asked > max {
                console::set_color(LTGRAY);
                kprintln!(
                    "  {} asked for, {} is the ceiling -- `mine slices` says what sets it",
                    asked,
                    max
                );
                console::set_color(WHITE);
            }
            if ms < 2000 {
                kprintln!("  under two seconds a slice barely starts; not a measurement");
                return;
            }
            let a = client::algo_in_force();
            console::set_color(YELLOW);
            kprintln!("[mine sweep] {}", a.detail());
            console::set_color(LTGRAY);
            kprintln!("  no pool: a fixture job, and a target nothing will meet");
            kprintln!("  the coin table is set aside for the sweep and put back after");
            let saved = client::sweep_begin(a.clone());

            // **A discarded point first, because the machine is cold.** The
            // control proved this rather than suggesting it: one slice read 117
            // H/s at the start of a sweep and 163 at the end, +39%, so an
            // ascending curve credited the last points with a warming host and
            // called it scaling. `video bench` and `core bench` both discard a
            // first reading; the sweep measured its coldest point first and
            // normalised everything to it, which is the same mistake inverted.
            //
            // Not printed, so the curve below starts at a figure taken on a warm
            // machine and the control at the end has something fair to compare
            // against.
            // **At `max`, not at one, and the difference is what was drifting.**
            // Warming with a single slice left the other fifteen to allocate and
            // first-touch a 2 MiB working set each *during the measurement*, so
            // every new point paid a page-population cost the points before it
            // had not. That reads as the curve flattening out and is nothing of
            // the kind. Warming at the top spawns every slice and faults in every
            // working set before the first figure is taken.
            //
            // It cut the control's drift from 39% to 23% when it warmed one
            // slice; the remaining 23% is what this line is for.
            kprintln!("  warming up at {} slice(s), discarded", max);
            let _ = client::sweep_point(max, ms);
            let mut first = 0u64;
            for n in 1..=max {
                let (have, cores, hashes, took) = client::sweep_point(n, ms);
                let hs = if took > 0 { hashes * 1000 / took } else { 0 };
                if n == 1 {
                    first = hs;
                }
                // The ratio against one slice is the whole point. Linear means
                // the slices are not fighting; anything less is where they are.
                let scale = if first > 0 { hs * 100 / first } else { 0 };
                kprintln!(
                    "  {} slice(s) on {} core(s)  {} H/s  ({}% of one)  over {} hashes in {} ms",
                    have, cores, hs, scale, hashes, took
                );
                if have < n {
                    kprintln!("    only {} could be spawned; the rest of the curve is not real", have);
                    break;
                }
                // **The line this curve was missing.** A point where the slices
                // did not reach that many cores is not a slow point, it is a
                // measurement of something else -- and the number it produces
                // is indistinguishable from cache contention, which is the one
                // thing the curve is for. Said per point, because it is a fact
                // about that interval and the next one may be fine.
                if cores < have {
                    console::set_color(YELLOW);
                    kprintln!(
                        "    {} slice(s) shared {} core(s) -- this point measures scheduling, not cache",
                        have, cores
                    );
                    console::set_color(LTGRAY);
                }
            }
            // **The control, and the sweep had none.** Every ratio above is
            // normalised to the one-slice point, so that point's noise becomes
            // the curve's shape -- and it is noisy: two consecutive runs of this
            // command on one build read 181 and 101 H/s for one slice, a factor
            // of 1.8, which turned 375% at seven slices into 569% from *lower*
            // absolute throughput. A lower baseline reads as better scaling.
            //
            // So the first point is taken again at the end. It is the same
            // measurement of the same thing, so anything it moved by is drift --
            // the host, the clocks, a warming cache -- and it bounds what the
            // rest of the curve can be trusted to mean. This is `video bench`'s
            // rule arriving where it was missing: read the control first and the
            // figures second.
            let (_, _, h2, t2) = client::sweep_point(1, ms);
            let again = if t2 > 0 { h2 * 1000 / t2 } else { 0 };
            client::sweep_end(saved);
            if first > 0 && again > 0 {
                let drift = if again > first {
                    (again - first) * 100 / first
                } else {
                    (first - again) * 100 / first
                };
                let hot = again < first;
                kprintln!(
                    "  control  one slice again: {} H/s against {} at the start, {}{}%",
                    again,
                    first,
                    if hot { "-" } else { "+" },
                    drift
                );
                if drift > 10 {
                    console::set_color(YELLOW);
                    kprintln!("  the control moved {}%, so the curve above is not a measurement of", drift);
                    kprintln!("  slice count -- it is that drift with a slice count printed beside it");
                    console::set_color(LTGRAY);
                } else {
                    console::set_color(LTGREEN);
                    kprintln!("  the control held to {}%, so the shape above is about slices", drift);
                    console::set_color(LTGRAY);
                }
            }
            virtual_caveat();
            kprintln!("  the number this is for is L3 contention, which an emulator does not");
            kprintln!("  model faithfully. Run it on the GF63 before believing the shape.");
        }
        "ev" => mine_ev(),
        "log" => {
            let j = client::journal();
            if j.is_empty() {
                kprintln!("  nothing logged yet");
            }
            for line in j {
                kprintln!("  {}", line);
            }
        }
        // Bounded, and that is not a nicety: `drive.py` sends the next command
        // when it sees a prompt, so an unbounded listen would leave the harness
        // with commands unsent. The lesson `port bars <ms>` records.
        "probe" => {
            if arg.is_empty() {
                kprintln!("  usage: mine probe <host>[:port] [worker]");
                kprintln!("  connects, subscribes, prints one job and disconnects. No hashing.");
                return;
            }
            let mut w = arg.splitn(2, ' ');
            let target = w.next().unwrap_or("").trim();
            let worker = w.next().unwrap_or("").trim();
            let (host, port) = match target.rsplit_once(':') {
                Some((h, p)) => match p.parse::<u16>() {
                    Ok(n) => (h, n),
                    Err(_) => {
                        kprintln!("  '{}' is not a port", p);
                        return;
                    }
                },
                None => (target, 3333u16),
            };
            console::set_color(YELLOW);
            kprintln!("[mine probe] {}:{}", host, port);
            console::set_color(LTGRAY);
            client::probe(host, port, worker, 12);
        }
        other => {
            kprintln!(
                "  no such subverb '{}' -- try pool, user, algo, slices, on, off, bench, sweep, ev, log, probe",
                other
            )
        }
    }
}

fn mine_report() {
    use crate::mine::client;
    console::set_color(YELLOW);
    kprintln!("[mine]");
    console::set_color(LTGRAY);
    {
        let g = client::CONFIG.lock_irq();
        match g.as_ref() {
            Some(c) => {
                kprintln!("  pool     {}:{}", c.host, c.port);
                kprintln!(
                    "  worker   {}",
                    if c.user.is_empty() { "(unset)" } else { c.user.as_str() }
                );
            }
            None => kprintln!("  pool     (unset) -- mine pool <host>[:port]"),
        }
    }
    kprintln!("  state    {}", client::phase().name());
    // What the full-screen view costs, measured on every frame it has drawn.
    // At one frame a second, the share of one core is simply the mean frame
    // time over a million microseconds.
    if let Some((n, draw, present, worst)) = crate::mine::screen::cost() {
        let (w, h) = crate::gfx::primary().map(|f| (f.width(), f.height())).unwrap_or((0, 0));
        let per = draw + present;
        kprintln!(
            "  screen   {}x{}, {} frame(s): {} us each ({} draw + {} present), worst {} us -- {}.{:02}% of one core at 1/s",
            w, h, n, per, draw, present, worst, per / 10_000, (per / 100) % 100
        );
    }
    let (m, s) = client::difficulty();
    // Printed as the pool sent it rather than as a float, because there are no
    // floats here and rounding one for display would be a second number.
    if s == 0 {
        kprintln!("  share    difficulty {}", m);
    } else {
        kprintln!("  share    difficulty {} / 10^{}", m, s);
    }
    let g = crate::mine::work::coin(client::POOL_SLOT);
    match g.as_ref().and_then(|c| c.template.as_ref()) {
        Some(t) => {
            kprintln!("  job      {} (template {})", t.job_id, t.serial);
            let tgt = t.target.to_be_bytes();
            kprintln!(
                "  target   {:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}..",
                tgt[0], tgt[1], tgt[2], tgt[3], tgt[4], tgt[5], tgt[6], tgt[7]
            );
        }
        None => kprintln!("  job      none"),
    }
    drop(g);

    use core::sync::atomic::Ordering;
    let hashes = client::HASHES.load(Ordering::Relaxed);
    let ms = client::hash_ms();
    if hashes == 0 {
        kprintln!("  hashing  nothing hashed yet");
    } else {
        // The rate, the sample it came from, and how many tasks were sharing
        // the core. CLAUDE.md requires the sample size wherever a figure
        // appears, and the task count is here because this loop gets a
        // round-robin share rather than a core: quoting a rate without it
        // invites comparing it against a flat-out figure this machine never
        // delivers.
        let hs = if ms > 0 { hashes * 1000 / ms } else { 0 };
        kprintln!(
            "  hashing  {} H/s over {} hashes in {} ms, sharing the core with {} task(s)",
            hs,
            hashes,
            ms,
            crate::task::count()
        );
        if ms < 5_000 {
            kprintln!("           short sample -- not a quotable rate");
        }
    }
    kprintln!(
        "  shares   {} found, {} accepted, {} rejected",
        client::FOUND.load(Ordering::Relaxed),
        client::ACCEPTED.load(Ordering::Relaxed),
        client::REJECTED.load(Ordering::Relaxed)
    );
    kprintln!(
        "  best     {} leading zero bits (a display figure, never a decision)",
        client::BEST.load(Ordering::Relaxed)
    );
    // Every run, as promised. Not behind a subverb somebody has to know about.
    mine_ev();
}

/// The expected-value block.
///
/// `out/release/ROADMAP.md` promised the miner would print "its own terrible
/// expected value on every run". Every line names where its number came from,
/// and a line whose input is missing is absent rather than defaulted -- a
/// guessed subsidy or an assumed difficulty produces a number that is
/// confidently wrong, which is worse than a gap.
fn mine_ev() {
    use crate::mine::{client, ev};
    use core::sync::atomic::Ordering;

    console::set_color(YELLOW);
    kprintln!("[mine ev]");
    console::set_color(LTGRAY);

    let hashes = client::HASHES.load(Ordering::Relaxed);
    let ms = client::hash_ms();
    if hashes == 0 || ms == 0 {
        // Without a rate there is no expected value at all, and every line
        // below divides by it. Nothing else is printed.
        kprintln!("  nothing has been hashed, so there is no rate to reason from");
        return;
    }
    let hs = (hashes as f64) * 1000.0 / (ms as f64);
    kprintln!(
        "  hashrate     {} H/s                measured, {} hashes in {} ms",
        hs as u64,
        hashes,
        ms
    );
    if ms < 5_000 {
        kprintln!("               short sample -- not a quotable rate");
    }
    kprintln!("  sharing      the core with {} task(s)", crate::task::count());

    let (m, sc) = client::difficulty();
    if m == 0 {
        kprintln!("  share diff   not set by the pool yet");
    } else {
        kprintln!("  share diff   {} / 10^{}                on the wire", m, sc);
        let per = ev::share_hashes(m, sc);
        if per > 0.0 {
            let hr = hs * 3600.0 / per;
            kprintln!("  shares       {:.3} per hour             derived", hr);
        }
    }

    let g = crate::mine::work::coin(client::POOL_SLOT);
    let Some(t) = g.as_ref().and_then(|c| c.template.as_ref()) else {
        kprintln!("  network      no job, so nothing below can be said");
        return;
    };
    // A glados job is an assembled header, an algorithm and a target, and
    // carries no nbits and no coinbase -- the pool holds the chain and the
    // miner never sees one. Saying so is `src/linux/proc.rs`'s rule applied
    // here: a field this machine does not know means the answer does not
    // exist. Printing `nbits 00000000` and a failed parse of a zero-byte
    // coinbase, which is what this did, reads as three things being broken.
    if t.nbits == 0 && t.coinbase_len == 0 {
        kprintln!("  network      not carried by this protocol -- the pool holds the chain");
        kprintln!("  block pays   likewise, so no expected value follows from it");
        virtual_caveat();
        return;
    }
    kprintln!("  network      nbits {:08x}              on the wire", t.nbits);

    match t.coin_value {
        Some(v) => kprintln!(
            "  block pays   {}.{:08}              summed from the coinbase outputs",
            v / 100_000_000,
            v % 100_000_000
        ),
        // Not a guess and not a constant. The subsidy is not a Stratum field
        // and a hardcoded one goes stale across a halving.
        None => {
            kprintln!(
                "  block pays   could not read the {}-byte coinbase, starting {:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                t.coinbase_len,
                t.coinbase_head[0], t.coinbase_head[1], t.coinbase_head[2], t.coinbase_head[3],
                t.coinbase_head[4], t.coinbase_head[5], t.coinbase_head[6], t.coinbase_head[7]
            )
        }
    }

    match crate::mine::u256::U256::from_nbits(t.nbits).and_then(|n| ev::expected_hashes(&n)) {
        Some(need) => {
            let secs = need / hs;
            let (v, unit) = ev::render_seconds(secs);
            kprintln!("  solo block   {:.1} {}                derived", v, unit);
            let per_day = need / (hs * 86_400.0);
            kprintln!("  odds         1 in {:.3e} on any given day", per_day);
        }
        None => kprintln!("  solo block   nbits does not give a target this can reason about"),
    }

    // Power, and only when it is a reading. QEMU models no embedded
    // controller, so under emulation every battery figure is the firmware's
    // fallback branch rather than a measurement -- which is why this says
    // where the number came from rather than printing a watt count bare.
    match crate::dev::battery::status() {
        Some(c) if c.on_ac == Some(true) => {
            kprintln!("  power        not measurable on mains -- no energy counter on this machine")
        }
        Some(c) => match c.rate_mw {
            Some(mw) if mw > 0 => {
                kprintln!("  power        {} mW total system draw, not this task's share", mw);
                kprintln!("               a marginal figure needs an idle baseline to subtract");
            }
            _ => kprintln!("  power        the battery reports no rate"),
        },
        None => kprintln!("  power        no battery, so nothing here can measure energy"),
    }

    kprintln!("  price        unknown here, so every figure above is coins and not money");
    virtual_caveat();
}

/// Say what a rate measured under emulation is worth.
///
/// The machine says it rather than a person remembering it. Every figure this
/// tree has ever taken under QEMU is about the host's scheduler and the host's
/// caches as much as about the guest -- `smp bench` records one core reading
/// 4570 MB/s alone and 3526 MB/s with seven cores *merely idling* beside it --
/// and a rate printed without that gets quoted as though it were hardware.
fn virtual_caveat() {
    if crate::dev::power::virtualised() {
        console::set_color(YELLOW);
        kprintln!("  note     a hypervisor is present, so this is a figure about the host");
        kprintln!("           as much as about this machine. The real one comes off the GF63.");
        console::set_color(LTGRAY);
    }
}

/// `volume [0-100|up|down|mute]`: how loud the voice is. Also on the laptop's
/// own volume keys, which go through the same setter.
fn volume_verb(arg: &str) {
    match arg {
        "" => {}
        "up" | "+" => crate::voice::nudge_volume(10),
        "down" | "-" => crate::voice::nudge_volume(-10),
        "mute" | "off" => {
            crate::voice::set_volume(0);
            crate::voice::hush();
        }
        n => match n.trim_end_matches('%').parse::<usize>() {
            Ok(v) if v <= 100 => crate::voice::set_volume(v),
            _ => {
                kprintln!("  usage: volume [0-100|up|down|mute]");
                return;
            }
        },
    }
    kprintln!("  volume {}", crate::voice::volume());
}

/// `ls` output as a model can read it: `name (N bytes)`, biggest first, with
/// directories marked. `None` when the text is not an `ls` listing.
fn readable_listing(text: &str) -> Option<alloc::string::String> {
    let mut rows: alloc::vec::Vec<(u64, alloc::string::String)> = alloc::vec::Vec::new();
    for line in text.lines() {
        let w: alloc::vec::Vec<&str> = line.split_whitespace().collect();
        if w.len() != 3 || w[0].len() != 12 || !w[0].chars().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        let n: u64 = w[1].parse().ok()?;
        let name = if w[2].ends_with('/') {
            alloc::format!("{} (a directory of {} entries)", w[2], n)
        } else {
            alloc::format!("{} ({} bytes)", w[2], n)
        };
        rows.push((if w[2].ends_with('/') { 0 } else { n }, name));
    }
    if rows.is_empty() {
        return None;
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0));
    let mut out = alloc::format!("{} entries, largest first:\n", rows.len());
    for (_, r) in rows {
        out.push_str(&r);
        out.push('\n');
    }
    Some(out)
}

/// A guest's argv from a typed line: words split on whitespace, with single
/// quotes taken literally, double quotes grouping, and a backslash escaping
/// the next character outside single quotes. What a POSIX shell does for the
/// cases a person types; no expansion of any kind, since there is nothing here
/// to expand against.
pub fn guest_words(line: &str) -> alloc::vec::Vec<alloc::string::String> {
    let mut out = alloc::vec::Vec::new();
    let mut cur = alloc::string::String::new();
    let mut started = false;
    let mut chars = line.chars();
    let (mut single, mut double) = (false, false);
    while let Some(c) = chars.next() {
        match c {
            '\'' if !double => {
                single = !single;
                started = true;
            }
            '"' if !single => {
                double = !double;
                started = true;
            }
            '\\' if !single => {
                if let Some(n) = chars.next() {
                    cur.push(n);
                    started = true;
                }
            }
            c if c.is_whitespace() && !single && !double => {
                if started {
                    out.push(core::mem::take(&mut cur));
                    started = false;
                }
            }
            c => {
                cur.push(c);
                started = true;
            }
        }
    }
    if started {
        out.push(cur);
    }
    out
}


/// `maker`: write a program from a sentence, list and read what was written,
/// run it, and say who writes.
fn maker_cmd(rest: &str) {
    use crate::ai::maker::{self, Target};
    let rest = rest.trim();
    let (verb, tail) = rest.split_once(' ').map(|(a, b)| (a, b.trim())).unwrap_or((rest, ""));
    match verb {
        "" | "help" => {
            let b = maker::brain();
            kprintln!("  maker <app|web|python|c|aiksi> <name> <what it should do>");
            kprintln!("      app is a window on this desktop; aiksi a script; web one HTML file");
            kprintln!("      writes it, checks it with the real tools, and rewrites it until they accept it");
            kprintln!("  maker list               what has been written, in {}", maker::projects_dir());
            kprintln!("  maker show <name>        its log: every round, and what the checks said");
            kprintln!("  maker code <name>        the program itself");
            kprintln!("  maker change <name> <what to change>   grow it a step, checked the same way");
            kprintln!("  maker edit <name>        open it in the editor");
            kprintln!("  maker run <name>         run it here");
            kprintln!("  maker stop               stop the run at its next step");
            kprintln!("  maker cloud [on|off|url <u>|model <m>|key <k>]   an optional cloud brain");
            kprintln!("  written by: {}", b.describe());
        }
        "stop" => kprintln!("  {}", crate::ai::agent::request_abort()),
        "change" => {
            let (name, req) = tail.split_once(' ').map(|(a, b)| (a, b.trim())).unwrap_or((tail, ""));
            if req.is_empty() || !maker::list().iter().any(|(n, t)| n == name && t.is_some()) {
                kprintln!("  maker change <name> <what to change> -- 'maker list' says what exists");
                return;
            }
            if crate::ai::agent::queue_change(name, req) {
                kprintln!("  queued -- the change is checked like a new program; 'maker show {}' follows it", name);
            } else {
                kprintln!("  something is already pending or running -- 'agent stop' cancels it");
            }
        }
        "edit" => {
            let Some((_, Some(t))) = maker::list().into_iter().find(|(n, _)| n == tail) else {
                kprintln!("  no project called '{}' -- 'maker list'", tail);
                return;
            };
            // The editor works on the kernel's namespace; with a root image
            // mounted a guest path lives under the guest's own layer.
            let guest = alloc::format!("{}/{}", maker::project_dir(tail), t.file());
            let ns = if crate::linux::disk::root_mounted() { alloc::format!("{}{}", crate::linux::ns::UPPER, guest) } else { guest };
            // Queued as the command a person would type, so the editor opens
            // the way it always does.
            crate::gfx::desk::queue_command(&alloc::format!("edit {}", ns));
        }
        "list" => {
            let all = maker::list();
            if all.is_empty() {
                kprintln!("  nothing written yet");
            }
            for (n, t) in all {
                kprintln!("  {:<24} {}", n, t.map(|t| t.name()).unwrap_or("-"));
            }
        }
        "code" => {
            let Some((_, Some(t))) = maker::list().into_iter().find(|(n, _)| n == tail) else {
                kprintln!("  no project called '{}' -- 'maker list'", tail);
                return;
            };
            match crate::linux::ns::read_blob(&alloc::format!("{}/{}", maker::project_dir(tail), t.file())) {
                Some(b) => {
                    for (i, l) in alloc::string::String::from_utf8_lossy(&b).lines().enumerate() {
                        kprintln!("  {:>3}  {}", i + 1, l);
                    }
                }
                None => kprintln!("  nothing written yet"),
            }
        }
        "show" => {
            let dir = maker::project_dir(tail);
            match crate::linux::ns::read_blob(&alloc::format!("{}/log.txt", dir)) {
                Some(b) => {
                    for l in alloc::string::String::from_utf8_lossy(&b).lines() {
                        kprintln!("  {}", l);
                    }
                    if let Some(o) = crate::linux::ns::read_blob(&alloc::format!("{}/run-output.txt", dir)) {
                        kprintln!("  -- what it printed --");
                        for l in alloc::string::String::from_utf8_lossy(&o).lines().take(20) {
                            kprintln!("  {}", l);
                        }
                    }
                }
                None => kprintln!("  no project called '{}' -- 'maker list'", tail),
            }
        }
        "run" => {
            let Some((_, Some(t))) = maker::list().into_iter().find(|(n, _)| n == tail) else {
                kprintln!("  no project called '{}' -- 'maker list'", tail);
                return;
            };
            let d = maker::project_dir(tail);
            match t {
                Target::Python => {
                    let p = alloc::format!("{}/main.py", d);
                    match crate::linux::start_job("/usr/bin/python3", &[&p]) {
                        Ok(id) => kprintln!("  running as job {} -- 'jobs' and 'kill {}'", id, id),
                        Err(e) => kprintln!("  {}", e),
                    }
                }
                Target::C => {
                    let script = alloc::format!("cd {} && gcc -std=c11 -O2 -o /tmp/{} main.c -lm && exec /tmp/{}", d, tail, tail);
                    match crate::linux::start_job("/usr/bin/bash", &["-c", &script]) {
                        Ok(id) => kprintln!("  running as job {} -- 'jobs' and 'kill {}'", id, id),
                        Err(e) => kprintln!("  {}", e),
                    }
                }
                Target::App => {
                    let p = alloc::format!("{}/{}", d, t.file());
                    match crate::linux::ns::read_blob(&p) {
                        Some(b) => {
                            let src = alloc::string::String::from_utf8_lossy(&b).into_owned();
                            crate::gfx::aiksiapp::open(tail, &src, &alloc::format!("/tmp/maker/{}", tail));
                        }
                        None => kprintln!("  {} is missing", p),
                    }
                }
                other => kprintln!("  {}", maker::how_to_run(other, tail)),
            }
        }
        "cloud" => {
            let (w, v) = tail.split_once(' ').map(|(a, b)| (a, b.trim())).unwrap_or((tail, ""));
            match w {
                "on" => maker::set_cloud(None, None, Some(true)),
                "off" => maker::set_cloud(None, None, Some(false)),
                "url" if !v.is_empty() => maker::set_cloud(Some(v), None, None),
                "model" if !v.is_empty() => maker::set_cloud(None, Some(v), None),
                "key" if !v.is_empty() => {
                    maker::set_key(v);
                    kprintln!("  key kept in {} and never printed", maker::CLOUD_KEY);
                }
                "" => {}
                _ => {
                    kprintln!("  maker cloud [on|off|url <https://.../v1>|model <name>|key <key>]");
                    return;
                }
            }
            let (u, m, on) = maker::brain_cfg();
            kprintln!("  cloud   {}", if on { "on" } else { "off -- the local model writes" });
            kprintln!("  url     {}", if u.is_empty() { "-" } else { &u });
            kprintln!("  model   {}", if m.is_empty() { "-" } else { &m });
            kprintln!("  key     {}", if maker::has_key() { "set" } else { "not set" });
            kprintln!("  in use  {}", maker::brain().describe());
        }
        _ => {
            let Some(t) = Target::parse(verb) else {
                kprintln!("  '{}' is not a kind of program -- app, web, python, c or aiksi", verb);
                return;
            };
            let (name, desc) = tail.split_once(' ').map(|(a, b)| (a, b.trim())).unwrap_or((tail, ""));
            if !maker::valid_name(name) {
                kprintln!("  a name is letters, digits, '-' and '_', up to 40 of them");
                return;
            }
            let desc = if desc.is_empty() { name } else { desc };
            if maker::brain() == maker::Brain::Local && !crate::ai::engine_ready() {
                kprintln!("  no model loaded, and the cloud brain is off -- nothing can write it");
                return;
            }
            if crate::ai::agent::queue_make(t, name, desc) {
                console::set_color(LTGREEN);
                kprintln!("  queued -- {} writes it, the tools check it; the shell stays yours", maker::brain().describe());
                console::set_color(LTGRAY);
                kprintln!("  it will be in {} -- 'maker show {}' follows it", maker::project_dir(name), name);
            } else {
                kprintln!("  something is already pending or running -- 'agent stop' cancels it");
            }
        }
    }
}
