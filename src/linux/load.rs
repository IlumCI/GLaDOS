//! Getting a parsed image into memory it can run from.
//!
//! The whole loader is "allocate the span, copy the segments, jump", and the
//! two interesting decisions are both refusals.
//!
//! **Fixed-address executables are placed where they insist, when the machine
//! can promise the range.** An `ET_EXEC` demands the addresses in its own
//! headers -- classically `0x400000` -- and this kernel is identity-mapped with
//! one address space, so those addresses are real physical RAM. That was
//! refused for a long time under a reason that was true of what the kernel
//! *knew* rather than of the machine: nothing here could answer "does anything
//! own four megabytes at four megabytes", so declining was the only honest
//! answer available.
//!
//! `mem::fixed` answers it now, from the firmware's map less what boot took,
//! and the refusal became a measurement. It matters more than it sounds:
//! nearly every prebuilt static binary in the world is non-PIE, busybox's own
//! included, so this was not a corner case but most of the software this
//! loader exists to run.
//!
//! The claim is exclusive and released at teardown. One at a time, which is
//! the same one-guest assumption the syscall stack and `SPACE` already rest
//! on -- and unlike them it is a real constraint rather than a simplification,
//! because two binaries both insisting on `0x400000` cannot coexist in one
//! address space however clever the loader is.
//!
//! **A dynamically linked binary gets its interpreter placed beside it.**
//! This was the second refusal, and the reason given was correct: the entry in
//! the header is not where execution starts, `ld.so` is, and loading one as
//! though it were static jumps into a PLT stub nobody has filled in. The
//! answer is not to implement linking, it is to load the linker -- `PT_INTERP`
//! names a path, the path is a file in the namespace, and a second image at a
//! second base is the whole of it.
//!
//! Three numbers have to be right and all three are silent when wrong.
//! `AT_ENTRY` is the *program's* entry, not the interpreter's, or `ld.so`
//! relocates everything correctly and jumps back into itself. `AT_BASE` is
//! where the interpreter landed, and it is the only way an unrelocated
//! `ET_DYN` can find its own `_DYNAMIC`. And the address jumped to is the
//! interpreter's, which is the one thing that is obviously wrong when wrong.
//!
//! What is still missing before a real `ld.so` gets anywhere: `mmap` with
//! `MAP_FIXED` and file-backed mappings, which is how it lays out everything
//! it loads afterwards. Refused today, and the next rung.

use alloc::string::String;
use super::{elf, syscall};
use crate::cpu::code::Exec;
use alloc::vec::Vec;

/// A mebibyte of guest stack.
///
/// **It was sixteen KiB, under a comment saying the number was chosen so that
/// overflowing it is a bug in the guest rather than a limit of the harness.
/// A real interpreter falsified that.** QuickJS is not a buggy guest: it
/// recurses in its parser and again in its own interpreter loop, and at 16 KiB
/// it died of `#PF` with `rsp` about 5.6 KiB *below* the region -- error 0x6, a
/// user write to a page nothing owns, after 165 syscalls of perfectly healthy
/// start-up. The old figure was right for a hand-assembled fixture and for
/// busybox, which is what had been run.
///
/// The size is chosen against the *guest's* own guard rather than picked for
/// roundness. An engine that tracks its own depth -- QuickJS defaults to about
/// 256 KiB through `JS_SetMaxStackSize` -- should hit that limit and throw
/// where a script recurses too far, because a `RangeError` the program can
/// catch is worth incomparably more than a page fault that ends it. Four times
/// its ceiling leaves the engine's guard strictly in front of the kernel's.
///
/// `prlimit64` reports this honestly as `RLIMIT_STACK`, so a guest that asks
/// is told what it really has.
///
/// **The stack still does not grow**, which Linux's does. That is the next
/// thing to want here and it is a fault handler rather than a constant: a
/// write just below the region would have to be recognised as growth instead
/// of as a violation, and nothing distinguishes the two today.
const GUEST_STACK: usize = 1024 * 1024;

/// What `brk` may grow into.
///
/// A separate region rather than the bytes after the image, because in an
/// identity map those bytes belong to whatever the frame allocator gave them
/// to. 256 KiB is enough for any allocator's first few arenas and small
/// enough that a guest which runs away hits the ceiling instead of the heap.
const GUEST_BRK: usize = 256 * 1024;

/// How much of the top of a guest's stack is backed at load rather than
/// promised: room for the arguments, the environment and the aux vector,
/// which are written there before the guest runs.
const STACK_BACKED: usize = 128 * 1024;

/// Where a guest's own memory lives when it has a space, and why it is here.
///
/// **Every guest gets the same two addresses, and that is the whole point.**
/// `fork` hands a child its parent's memory at the *same* virtual addresses,
/// which is impossible while a region's address is wherever the heap happened
/// to put it. A fixed layout makes two guests interchangeable in the only way
/// that matters.
///
/// Above `space::WINDOW`, because `build_identity_map` hangs everything off
/// PML4 entry 0 and one entry spans 512 GiB -- so every address the kernel
/// maps has a top-level index of zero, and nothing up here can collide with
/// kernel memory. That is also why `map_page` needs no `is_free` check for
/// these, where a fixed image at `0x400000` does: down there the question
/// "is the kernel using this" is a real one, and up here it cannot be.
///
/// Far apart rather than adjacent so a region that overruns lands on nothing
/// instead of on its neighbour, which is a fault rather than a corruption.
/// The image's slot is 1 GiB against a `MAX_SPAN` of 768 MiB, so an image at
/// the cap still has a quarter of a gigabyte of nothing before the
/// interpreter. It was 256 MiB against 64 "so the spacing does not have to be
/// revisited the first time somebody raises that cap" -- and the first
/// program to need it raised was Discord, whose Electron binary is 218 MB and
/// would not have fitted the slot either.
const GUEST_IMAGE_AT: u64 = crate::mem::space::WINDOW + 0x1000_0000;

/// Where each of a guest's regions goes. Fixed per ABI rather than chosen, for
/// the reason the 64-bit constants give: `fork` hands a child its parent's
/// memory at the same addresses.
#[derive(Clone, Copy)]
pub struct Layout {
    pub image: u64,
    pub interp: u64,
    pub brk: u64,
    pub stack: u64,
    /// The `mmap` arena, and where it must stop.
    pub mmap: u64,
    pub mmap_end: u64,
    /// Further holes, handed to the arena's free list as they are.
    pub extra: [(u64, u64); 7],
}

const LAYOUT64: Layout = Layout {
    image: GUEST_IMAGE_AT,
    interp: GUEST_INTERP_AT,
    brk: GUEST_BRK_AT,
    stack: GUEST_STACK_AT,
    mmap: syscall::GUEST_MMAP_AT,
    mmap_end: crate::mem::space::WINDOW * 2,
    extra: [(0, 0); 7],
};

/// A 32-bit guest's layout, inside the hole below 4 GiB.
///
/// **Everything a 32-bit program can name is below 4 GiB, and in this kernel
/// those addresses are physical memory.** So it lives where `fixed::hole32`
/// found nothing at all -- no RAM of any kind, no device -- and its own tables
/// map heap pages there. The hole is measured on every load rather than once,
/// because the bus can change (a device woken by `gpu wake` brings BARs).
///
/// Image, interpreter and break at the bottom, the stack at the top with a
/// megabyte of nothing above and below it, and the arena between them.
fn layout32() -> Result<Layout, &'static str> {
    let ecam = crate::net::ecam().ok_or("no PCI configuration space, so devices cannot be avoided")?;
    let mut devs = crate::dev::pci::bars32_ranges(ecam);
    // Configuration space, a megabyte a bus.
    devs.push((ecam, ecam + 256 * 0x10_0000));
    if let Some((base, _, _, len, _, _)) = super::dev::fb() {
        devs.push((base, base + len as u64));
    }
    let holes = crate::mem::fixed::holes32(&devs);
    crate::mem::fixed::set_holes32(&holes);
    let total: u64 = holes.iter().map(|(a, e)| e - a).sum();
    crate::kprintln!(
        "  32-bit address space: {} hole(s) below 4 GiB, {} MiB, largest {} MiB",
        holes.len(), total >> 20, holes.first().map(|(a, e)| (e - a) >> 20).unwrap_or(0)
    );
    let hole = holes.first().copied();
    let (lo, hi) = hole.ok_or(
        "nothing below 4 GiB is free of memory and devices -- under QEMU, \
         -machine max-ram-below-4g=1G leaves a hole a 32-bit guest can use",
    )?;
    if hi - lo < 0x2000_0000 {
        return Err("the hole below 4 GiB is under 512 MiB, too small for a 32-bit guest");
    }
    let stack = hi - 0x10_0000 - GUEST_STACK as u64;
    Ok(Layout {
        image: lo,
        interp: lo + 0x0400_0000,
        brk: lo + 0x0800_0000,
        stack,
        mmap: lo + 0x0900_0000,
        mmap_end: stack - 0x10_0000,
        extra: {
            let mut e = [(0u64, 0u64); 7];
            for (i, h) in holes.iter().skip(1).take(7).enumerate() {
                e[i] = *h;
            }
            e
        },
    })
}
const GUEST_INTERP_AT: u64 = crate::mem::space::WINDOW + 0x5000_0000;
const GUEST_BRK_AT: u64 = crate::mem::space::WINDOW + 0x6000_0000;
const GUEST_STACK_AT: u64 = crate::mem::space::WINDOW + 0x7000_0000;

/// The tag a guest's pages are registered under, so `cpu::code::locate` can
/// name them in a fault report. Reads as `LNX` in a hex dump, which is the
/// only reason a tag is a number rather than a pointer.
const TAG_GUEST: u64 = 0x4C4E_5800;

/// The largest image this will place.
///
/// A file is free to claim a segment at address 0 and another at 2^40, and the
/// span between them is what the allocation is sized from. `Exec::new` would
/// fail on it anyway, but failing with "no room for the image" describes the
/// machine when the truth is about the file.
///
/// 768 MiB: an Electron app's binary is a whole Chromium, Discord's 218 MB,
/// and the cap answered "Exec format error" for it. What the cap guards is a
/// file claiming an absurd span, and that is still refused.
const MAX_SPAN: usize = 768 * 1024 * 1024;

/// Where a guest's image came from, because the two are freed differently.
///
/// A PIE lives in an `Exec` taken from the heap and goes back when it drops. A
/// fixed image lives at an address the heap never owned, so what has to happen
/// is a `mem::fixed::release`. Keeping both in one enum means `Guest`'s drop
/// cannot forget which -- the alternative was two `Option`s and an invariant
/// that exactly one is set, which is the same thing written so it can be got
/// wrong.
enum Image {
    Placed(Exec),
    Fixed { at: u64, len: usize },
    /// A fixed-address image living on ordinary heap pages, mapped at the
    /// address its headers insist on inside the guest's own space.
    ///
    /// **This is what stops `0x400000` being a global resource.** `Fixed`
    /// takes the physical range through `mem::fixed::claim`, so the address a
    /// non-PIE binary demands can be held by exactly one guest on the whole
    /// machine, and the placeable run bounds how large it may be -- 6 MiB
    /// here. Backed by the heap and mapped per space, neither is true: two
    /// guests can each have their own, and the size is the heap's business.
    Mapped { backing: Exec, at: u64, len: usize },
}

impl Drop for Image {
    fn drop(&mut self) {
        if let Image::Fixed { at, len } = *self {
            // Put the rights back before the range leaves this guest's hands,
            // for the reason `syscall::teardown` gives about mappings: a page
            // left user-accessible or read-only is a page the next tenant
            // inherits, and the symptom lands somewhere else entirely.
            crate::mem::paging::protect(at, len, crate::mem::paging::Perm::RWX);
            crate::mem::fixed::release(at);
        }
    }
}

pub struct Guest {
    /// Every range handed to this guest, which is what bounds-checks its
    /// pointers once it is running.
    regions: syscall::Regions,
    /// The guest's own page-table root, when it has one.
    ///
    /// Held here rather than made in `run` because a `Mapped` image is mapped
    /// into it at load time and the mapping has to outlive the placement.
    /// Declared **before** the images it maps, so it drops first: the tables
    /// point at the backing's pages, and freeing those while a root still
    /// names them would leave the next translation reading the allocator's
    /// memory. Nothing is installed by then, so this is a tidiness argument
    /// rather than a live hazard -- but it is the same ordering `give_back`
    /// exists to get right, and it costs a field declaration.
    space: Option<crate::mem::space::Space>,
    /// Held because dropping it frees the pages the guest is running from.
    _image: Image,
    /// The interpreter's pages, held for exactly the same reason.
    _interp: Option<Image>,
    _stack: Exec,
    _brk: Exec,
    pub base: u64,
    /// Where execution starts, which is the interpreter's entry when there is
    /// one and the program's otherwise.
    pub entry: u64,
    /// The interpreter, when there is one: what it was called, where it went,
    /// and where its own entry landed. Reported rather than kept private,
    /// because "which ld.so did it find" is the first question when a
    /// dynamically linked program does nothing.
    pub interp: Option<(alloc::string::String, u64, u64)>,
    pub stack_top: u64,
    /// Where the image really lives when it is mapped rather than placed.
    ///
    /// Reported because the two are indistinguishable from the outside and
    /// they are not the same fact: a placed image *is* physical `0x400000`
    /// and holds it against the whole machine, a mapped one is heap pages the
    /// guest merely sees there. "It ran" says nothing about which happened.
    pub image_backing: Option<u64>,
    pub span: usize,
    pub segments: usize,
    /// What it was invoked as, kept for `/proc/self/cmdline` and for
    /// `/proc/self/exe`, neither of which is answerable once the stack the
    /// kernel built has been handed over.
    pub argv: Vec<alloc::string::String>,
    /// A 32-bit program, entered through the compatibility code segment and
    /// served by `int 0x80`.
    pub bits32: bool,
}

/// One image in memory: what it said about itself and where it went.
struct Placed {
    img: elf::Image,
    hold: Image,
    base: u64,
    lo: u64,
    span: usize,
}

/// An exclusive end at the boundary still leaves the last page inside it.
fn image_fits_guest(base: u64, span: usize) -> bool {
    use crate::mem::space::GUEST_END;
    base < GUEST_END && base.checked_add(span as u64).is_some_and(|end| end <= GUEST_END)
}

/// Put one image in memory. Shared by the program and its interpreter, because
/// the two differ in nothing a loader cares about: both are ELF, both may be
/// `ET_DYN` or `ET_EXEC`, and both are copied segment by segment relative to
/// their own lowest address.
fn place(bytes: &[u8], arena: Option<u64>) -> Result<Placed, &'static str> {
    let img = elf::parse(bytes)?;
    syscall::runnable(&img)?;
    let (lo, hi) = img.span().ok_or("nothing to load")?;
    let span = hi.checked_sub(lo).ok_or("the segments span a range that runs backwards")? as usize;
    if span > MAX_SPAN {
        return Err("the image claims a span larger than this will place");
    }
    // Check the actual destination of the whole image, including gaps and
    // zero-fill, before allocating backing or choosing a mapping path.
    let guest_base = if img.relocatable() { arena } else { Some(lo) };
    if guest_base.is_some_and(|base| !image_fits_guest(base, span)) {
        return Err("the image lies outside the guest address range");
    }

    // A PIE goes wherever the heap has room; a fixed image goes where its
    // headers insist or nowhere at all. `lo` is that address, and it is the
    // same number the segments are already written relative to, so the copy
    // loop below is identical for both.
    let (mut placed, base) = if img.relocatable() {
        // A PIE goes wherever it is told. Without a space that is the heap
        // address it landed on, which is what this always did; with one it is
        // the arena slot, so that two guests carry the same one. Relocation
        // does not care either way -- `ld.so` is handed whichever number this
        // returns and relocates against it.
        let e = Exec::new(span).ok_or("no room for the image")?;
        let at = match guest_base {
            Some(a) => a,
            None => e.addr(),
        };
        (Some(e), at)
    } else if arena.is_some() {
        // Heap pages, and the guest is told the address its headers wanted.
        // The segment copy below is unchanged, because it writes into the
        // allocation at offsets relative to `lo` either way -- the only thing
        // that differs is which address the guest will see them at, and that
        // is settled later by the mapping rather than here by the write.
        let e = Exec::new(span).ok_or("no room for the image")?;
        (Some(e), lo)
    } else {
        crate::mem::fixed::claim(lo, span)?;
        // Zeroed here because `Exec::new` zeroes and the `.bss` tail depends on
        // it. This range is whatever the last tenant left, and a program whose
        // globals start as somebody else's memory is one that works once.
        unsafe { core::ptr::write_bytes(lo as *mut u8, 0, span) };
        (None, lo)
    };
    for s in &img.segments {
        let at = s.vaddr.checked_sub(lo).ok_or("a segment sits below the image's own base")? as usize;
        let end = s.offset.checked_add(s.filesz).ok_or("a segment's file range overflows")?;
        let from = bytes.get(s.offset..end).ok_or("segment past the file")?;
        let fits = at.checked_add(from.len()).is_some_and(|e| e <= span);
        match placed.as_mut() {
            Some(e) => {
                if !e.write_at(at, from) {
                    return Err("a segment does not fit inside the span its own headers describe");
                }
            }
            None => {
                if !fits {
                    return Err("a segment does not fit inside the span its own headers describe");
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        from.as_ptr(),
                        (base + at as u64) as *mut u8,
                        from.len(),
                    )
                };
            }
        }
        // The `.bss` tail needs no work: `Exec::new` allocates zeroed, and the
        // span was sized from `memsz`. Worth stating rather than leaving to be
        // inferred, because a loader that stopped zeroing would produce a
        // program whose globals start as the previous tenant's heap -- correct
        // on the first run and wrong on the second.
    }

    // The entry has to land inside what was actually placed. A file is free to
    // name one outside its own segments, and jumping there would leave the
    // fault reporter naming a range this loader never armed.
    let off = img.entry.checked_sub(lo).ok_or("the entry point sits below the image")?;
    if off as usize >= span {
        return Err("the entry point is outside every segment the file loads");
    }

    let hold = match placed {
        Some(mut e) => {
            e.arm(TAG_GUEST);
            // Mapped whenever there is a space to map into, PIE or not.
            // `base` already says where: the arena slot for a PIE, and the
            // address the headers insist on for a fixed image.
            if arena.is_some() {
                Image::Mapped { backing: e, at: base, len: span }
            } else {
                Image::Placed(e)
            }
        }
        None => Image::Fixed { at: base, len: span },
    };
    Ok(Placed { img, hold, base, lo, span })
}

/// A region the guest owns ends on a page boundary, because rights are applied
/// and pages mapped a page at a time, so the tail of the last page past
/// `memsz` is the guest's as much as the rest of it. glibc's loader depends on
/// that: its start-up allocator carves out the remainder of the page after its
/// own `.bss` first, and keeps the `LD_PRELOAD` path and every error message's
/// pieces there -- so an exact span answered `EFAULT` to both.
fn whole_pages(n: usize) -> usize {
    (n + 4095) & !4095
}

/// The interpreter paths the world actually uses, and which libc each is.
///
/// **Not a list of what is supported.** Nothing in this loader is
/// libc-specific and it has never looked at these strings: `PT_INTERP` names a
/// path, the path is read out of the namespace, and whatever is there is
/// loaded. This is a list of what to *check for*, so an operator can be told
/// what is installed rather than guessing a path and finding out from a
/// refusal.
///
/// Both may be present at once and they do not interact, because a libc is
/// userspace and the choice was made by whoever built the binary. What cannot
/// happen is two of them in one process: two mallocs each certain it owns the
/// break, two thread-local layouts, two `errno`s. So "use whichever is faster"
/// is a per-program question and never a per-call one.
pub const INTERPRETERS: &[(&str, &str)] = &[
    ("/lib/ld-musl-x86_64.so.1", "musl"),
    ("/lib64/ld-linux-x86-64.so.2", "glibc"),
    // Some distributions put the same object here and symlink the other way
    // round, and a binary built on one of those names this path in its header.
    ("/lib/ld-linux-x86-64.so.2", "glibc, in /lib"),
];

/// Which of them this machine actually has.
pub fn installed() -> Vec<(&'static str, &'static str, bool)> {
    INTERPRETERS
        .iter()
        .map(|&(path, what)| (path, what, crate::sysbox::blob_len(path).is_some()))
        .collect()
}

/// What interpreter a file asks for, without loading anything.
///
/// Exists for the *refusal* rather than for the loading. "The interpreter this
/// binary names is not in the namespace" is true and useless without the name
/// in it, and the error type is a `&'static str` that cannot carry one.
pub fn wants(bytes: &[u8]) -> Option<alloc::string::String> {
    elf::parse(bytes).ok().and_then(|i| i.interp)
}

/// Map a heap-backed fixed image at the address its headers insist on.
///
/// Page at a time because `map_low` asks `mem::fixed::is_free` per page, and
/// that question is the guard: an image whose span reaches memory the kernel
/// is using is refused here rather than shadowing it. `user` and `writable`
/// are set at the leaf, so this region needs no `paging::protect` afterwards
/// -- and must not get one, since `protect` edits whatever CR3 names and
/// would set the U bit on the *identity* mapping of that address in the
/// kernel's own tables, which is a page the guest was never given.
fn map_image(s: &mut crate::mem::space::Space, im: &Image) -> Result<(), &'static str> {
    let Image::Mapped { backing, at, len } = im else {
        return Ok(());
    };
    let phys = backing.addr();
    let mut off = 0u64;
    while off < *len as u64 {
        // Two doors, and which one is a property of the address rather than a
        // choice. Inside the arena nothing can collide with the kernel, so
        // `map_page` is right and `map_low`'s `is_free` question would be
        // asked of physical memory that does not exist. Below it -- a fixed
        // image at `0x400000` -- the question is real and has to be asked.
        let ok = if at + off >= crate::mem::space::WINDOW
            || crate::mem::fixed::in_hole(at + off, 4096)
        {
            s.map_page(at + off, phys + off, true, true)
        } else {
            s.map_low(at + off, phys + off, true, true).is_ok()
        };
        if !ok {
            return Err("the guest's image cannot be mapped where it has to go");
        }
        off += 4096;
    }
    Ok(())
}

/// Place a program, its interpreter if it wants one, and build its stack.
pub fn load(bytes: &[u8], args: &[&str]) -> Result<Guest, &'static str> {
    // A space is needed *before* placement, because a fixed image backed by
    // heap pages has to be mapped into one and there is nowhere else to put
    // that mapping.
    let bits32 = elf::parse(bytes).map(|i| i.bits32).unwrap_or(false);
    let lay = if bits32 {
        // A 32-bit guest has nowhere to live without a space of its own: its
        // addresses are physical memory in the kernel's map.
        if !own_space() {
            return Err("a 32-bit guest needs a space of its own ('linux space on')");
        }
        if !crate::cpu::percpu::owns_gs_freely() {
            return Err("this processor has neither rdpid nor rdtscp, so a 32-bit guest's GS would be the kernel's");
        }
        layout32()?
    } else {
        LAYOUT64
    };
    let mut space = if own_space() {
        match crate::mem::space::Space::sharing_kernel() {
            Some(s) => Some(s),
            None => return Err("no room for a page-table root of the guest's own"),
        }
    } else {
        None
    };
    let virt = space.is_some();

    let prog = place(bytes, virt.then_some(lay.image))?;
    let (img, base, lo, span) = (&prog.img, prog.base, prog.lo, prog.span);

    // The interpreter, if the program named one. Read through `sysbox` rather
    // than through `fs::resolve`, because there is no guest yet to have a
    // working directory: `PT_INTERP` is always absolute, and a relative one
    // would be a file resolved against nothing.
    let interp = match img.interp.as_deref() {
        None => None,
        Some(path) => {
            let bytes = super::disk::program_bytes(path)
                .ok_or("the interpreter this binary names is not in the namespace")?;
            let p = place(&bytes, virt.then_some(lay.interp))?;
            // Both halves of one process speak one ABI.
            if p.img.bits32 != bits32 {
                return Err("the interpreter is not the same width as the program");
            }
            // An interpreter that itself wants an interpreter is refused
            // rather than followed. Nothing real does it, the recursion has no
            // natural bound, and a loader that chased it would run out of
            // stack in ring 0, which is a triple fault and not a message.
            if p.img.dynamic() {
                return Err("the interpreter names an interpreter of its own");
            }
            Some((alloc::string::String::from(path), p))
        }
    };

    if let Some(sp) = space.as_mut() {
        map_image(sp, &prog.hold)?;
        if let Some((_, p)) = interp.as_ref() {
            map_image(sp, &p.hold)?;
        }
    }

    let backing_of = match &prog.hold {
        Image::Mapped { backing, .. } => Some(backing.addr()),
        _ => None,
    };

    // **With a space, the stack and the break are promised, not allocated.**
    // Every page of both was backed and mapped at load, so every `fork`
    // copied all of them -- 320 pages of a 1 MiB stack and a 256 KiB break,
    // nearly none ever touched -- and every `exec` allocated them again.
    // Promised, a page is supplied zeroed when first touched and a fork
    // shares what has been (`paging::COW`). Only the top of the stack is
    // backed now, because the arguments, environment and aux vector are
    // written there before the guest has tables to fault through.
    let brk = Exec::new(if virt { 4096 } else { GUEST_BRK }).ok_or("no room for a break region")?;
    let stack_backed = if virt { STACK_BACKED } else { GUEST_STACK };
    let stack = Exec::new(stack_backed).ok_or("no room for a stack")?;

    // Where the guest will see them, which is where the kernel put them only
    // when there is no space to map them into.
    let (stack_at, brk_at) = match space.as_mut() {
        Some(sp) => {
            let rw = crate::mem::paging::Perm { present: true, write: true, exec: true, user: true };
            let promised = GUEST_STACK - stack_backed;
            for (at, len) in [(lay.stack, promised), (lay.brk, GUEST_BRK)] {
                let mut off = 0u64;
                while off < len as u64 {
                    if !sp.promise_page(at + off, rw) {
                        return Err("the guest's stack or break could not be mapped");
                    }
                    off += 4096;
                }
            }
            let top = lay.stack + promised as u64;
            let mut off = 0u64;
            while off < stack_backed as u64 {
                if !sp.map_page(top + off, stack.addr() + off, true, true) {
                    return Err("the guest's stack or break could not be mapped");
                }
                off += 4096;
            }
            (lay.stack, lay.brk)
        }
        None => (stack.addr(), brk.addr()),
    };
    let prog_entry = base + (img.entry - lo);

    // A fixed image is not registered with `cpu::code`, which addresses heap
    // ranges by tag and offset. Saying so rather than leaving a fault report
    // to name the wrong thing: an rip inside one reports as being in neither
    // the kernel image nor generated code, which is exactly true.

    // `AT_PHDR` is a runtime address, so it is the segment that contains the
    // header table plus the offset into it. `base + phoff` is the same number
    // only when the first segment starts at file offset zero, which is true of
    // every fixture here and is not a property of the format -- and a header
    // pointer that is wrong is worse than one that is absent, because
    // `dl_iterate_phdr` walks it either way.
    let table = img.phnum.checked_mul(img.phentsize).and_then(|n| n.checked_add(img.phoff));
    let phdr = table.and_then(|end| {
        img.segments
            .iter()
            .find(|s| img.phoff >= s.offset && end <= s.offset + s.filesz)
            .map(|s| base + (s.vaddr - lo) + (img.phoff - s.offset) as u64)
    });
    let build = if bits32 { syscall::build_stack32 } else { syscall::build_stack };
    // The backed part is the top of the region, so that is what is built in:
    // the same top address, a smaller span below it.
    let stack_top = build(
        stack.addr() as *mut u8,
        stack_at + (GUEST_STACK - stack_backed) as u64,
        stack_backed,
        args,
        syscall::Aux {
            phdr: phdr.unwrap_or(0),
            phent: img.phentsize as u64,
            phnum: phdr.map_or(0, |_| img.phnum as u64),
            // The program's entry even when the interpreter is what runs. This
            // is the field `ld.so` jumps to when it has finished, so swapping
            // the two gives a linker that relocates everything and then
            // re-enters itself.
            entry: prog_entry,
            base: interp.as_ref().map_or(0, |(_, p)| p.base),
        },
    )
    .ok_or("the stack is too small for the arguments")?;

    // Execution starts at the interpreter when there is one. Everything above
    // this line treats the two images identically and this is the one place
    // that does not, which is why it is a single expression rather than
    // threaded through `place`.
    let entry = interp.as_ref().map_or(prog_entry, |(_, p)| p.base + (p.img.entry - p.lo));
    let segments = img.segments.len() + interp.as_ref().map_or(0, |(_, p)| p.img.segments.len());
    let (interp_named, interp_hold, interp_region) = match interp {
        None => (None, None, None),
        Some((path, p)) => (
            Some((path, p.base, p.base + (p.img.entry - p.lo))),
            Some(p.hold),
            Some(syscall::Region { at: p.base, len: whole_pages(p.span) }),
        ),
    };

    Ok(Guest {
        argv: args.iter().map(|a| alloc::string::String::from(*a)).collect(),
        regions: syscall::Regions {
            image: syscall::Region { at: base, len: whole_pages(span) },
            stack: syscall::Region { at: stack_at, len: GUEST_STACK },
            brk: syscall::Region { at: brk_at, len: GUEST_BRK },
            interp: interp_region,
            image_mapped: matches!(prog.hold, Image::Mapped { .. }),
            interp_mapped: matches!(interp_hold, Some(Image::Mapped { .. })),
            stack_mapped: virt,
            brk_mapped: virt,
            bits32,
            mmap_at: lay.mmap,
            mmap_end: lay.mmap_end,
            arena_extra: lay.extra,
        },
        space,
        _image: prog.hold,
        _interp: interp_hold,
        _stack: stack,
        _brk: brk,
        base,
        entry,
        interp: interp_named,
        stack_top,
        image_backing: match &backing_of {
            Some(x) => Some(*x),
            None => None,
        },
        span,
        segments,
        bits32,
    })
}

/// Whether a guest gets a page-table root of its own.
///
/// **On by default, since 1.4.0.** It was off, deliberately, while a space was
/// new: one that shares every kernel mapping should be indistinguishable from
/// none, and proving that before anything diverged kept the first divergence
/// bug apart from the first "does this work at all" one. It has since carried
/// busybox under both libcs, the dynamic loaders, fixed-address images and
/// `fork` -- and with it off, `fork` and `posix_spawn` refuse, so no glibc
/// program could start another. `linux space off` remains, for telling a bug
/// in the space apart from a bug in a program.
static OWN_SPACE: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(true);

pub fn set_own_space(on: bool) {
    OWN_SPACE.store(on, core::sync::atomic::Ordering::Relaxed);
}

pub fn own_space() -> bool {
    OWN_SPACE.load(core::sync::atomic::Ordering::Relaxed)
}

/// Run it to completion.
///
/// # Safety
/// Jumps to an address derived from a file this kernel did not compile. Stage
/// 0 has no isolation of any kind: a guest that faults halts the machine, and
/// the fault report will at least name the guest's pages because `load` armed
/// them.
pub unsafe fn run(g: &mut Guest, limit: u64) -> u64 {
    syscall::clear_trace();
    // Open exactly the guest's own three regions to ring 3 and nothing else.
    // Every other page in the machine keeps a clear U bit, which is what makes
    // the guest unable to reach the kernel rather than merely discouraged from
    // trying.
    // The interpreter's pages are opened on exactly the same terms as the
    // program's. Forgetting it is not a subtle failure: `ld.so` takes a
    // protection violation on its first instruction, which reads as a bad
    // entry address rather than as a missing U bit.
    // **A mapped image is skipped here, and skipping it is required rather
    // than an optimisation.** Its U bit was set at the leaf when `map_low`
    // built the mapping, inside the guest's own tables. `protect` edits
    // whatever CR3 names, which at this point is still the kernel's, so
    // running it on that address would open the *identity* mapping of it --
    // a page the guest was never given and the kernel may be using.
    // **Read off `Regions` rather than recomputed here.** The first version of
    // this asked the `Image` enum whether the image was mapped and then wrote
    // `false` for the stack and the break, which was true right up until they
    // moved into the guest arena -- and then `protect` was called on
    // the interpreter's slot against the *kernel's* root, where nothing is
    // mapped at all. It failed, `run` returned 0, and the guest never started:
    // "returned without exiting -- 0 syscall(s)", with no fault and nothing
    // naming the region. Two facts about one thing in two places, and the copy
    // that was not updated is the one that decided.
    let regions = [
        (Some(g.regions.image), g.regions.image_mapped),
        (Some(g.regions.stack), g.regions.stack_mapped),
        (Some(g.regions.brk), g.regions.brk_mapped),
        (g.regions.interp, g.regions.interp_mapped),
    ];
    // Installed here rather than in `load`, so a guest that was loaded and
    // never run leaves nothing naming memory its `Guest` has since freed.
    // The tables go with it: from here on the guest table entry owns them, so
    // `mmap` can map into them and `teardown` frees them with everything else.
    syscall::install(g.regions, g.space.take());
    // After `install`, which clears the space these names describe.
    let argv: Vec<&str> = g.argv.iter().map(|s| s.as_str()).collect();
    syscall::name_guest(
        &argv,
        argv.first().copied().unwrap_or(""),
        g.interp.as_ref().map(|(p, _, _)| p.as_str()),
    );
    // **The root goes on before `protect`, and getting that backwards cost a
    // reproduction.** `paging::entry_for_user` opens the U bit on every level
    // down to the leaf, starting with `pml4[i4]` of whatever `read_cr3()`
    // names -- and `Space::sharing_kernel` *copies* the kernel's PML4 entries
    // when it is built. So protecting first set U on the kernel's entry 0 and
    // left the guest's copy of that entry with U clear, the bit is ANDed down
    // all four levels, and every page under it was unreachable from ring 3.
    //
    // What that looked like: the *first* guest of a boot died fetching its
    // interpreter's first instruction, `error 0x15` -- present, user, fetch
    // refused -- and the second identical command worked, because by then the
    // kernel's entry 0 carried U and the second space copied it. The same
    // binary passing and failing in one boot is what said the variable was
    // ordering rather than the command.
    //
    // Done under the guest's own root, the U bits land in the space's PML4
    // where they belong, and the kernel's own entry 0 is left alone -- which
    // is strictly tighter than before, since ring 3 can now only reach those
    // pages through the root the guest actually runs on.
    let me = crate::task::current();
    let root = syscall::guest_root();
    if root != 0 {
        crate::task::set_root(me, root);
    }
    for (r, already) in regions {
        let Some(r) = r else { continue };
        if already {
            continue;
        }
        if !crate::mem::paging::protect(r.at, r.len, crate::mem::paging::Perm::USER_RWX) {
            // The root has to come off before this returns, or the shell goes
            // on running under a space that is about to be dropped.
            if root != 0 {
                crate::task::set_root(me, 0);
            }
            return 0;
        }
    }

    let out = unsafe { syscall::run(g.entry, g.stack_top, limit, g.bits32) };

    // Clear the root *before* the space drops, and the order is the whole of
    // it: `set_root` puts the kernel's back immediately, and only then may the
    // tables be freed. Reversed, the allocator gets the page the processor is
    // walking. `syscall::run` returns on both paths that exist -- a guest that
    // exits and a guest killed by a fault both leave through the longjmp -- so
    // this runs in the case that matters as well as the ordinary one.
    if root != 0 {
        crate::task::set_root(me, 0);
    }
    out
}

/// Read a NULL-terminated array of C string pointers out of guest memory.
///
/// Bounded at `MAX_ARGS` rather than trusted, because the terminator is the
/// guest's to supply and a missing one is an unbounded walk through whatever
/// follows the array. `EFAULT` on anything unreachable, which is the answer
/// Linux gives and the one a libc knows how to report.
fn read_vec(at: u64) -> Result<Vec<alloc::string::String>, u64> {
    const MAX_ARGS: usize = 256;
    const EFAULT: u64 = (-14i64) as u64;
    const E2BIG: u64 = (-7i64) as u64;
    let mut out = Vec::new();
    if at == 0 {
        return Ok(out);
    }
    let mut p = at;
    loop {
        if out.len() >= MAX_ARGS {
            return Err(E2BIG);
        }
        if !syscall::reachable(p, 8, false) {
            return Err(EFAULT);
        }
        let entry = unsafe { core::ptr::read(p as *const u64) };
        if entry == 0 {
            return Ok(out);
        }
        out.push(syscall::read_cstr(entry)?);
        p += 8;
    }
}

/// The interpreter and its one optional argument, from a `#!` line.
///
/// Linux reads the first line only, and only so far (`BINPRM_BUF_SIZE`, 256
/// bytes); everything after the interpreter's name, spaces trimmed, is one
/// argument however many words it has, which is why `#!/usr/bin/env -S`
/// exists.
pub fn shebang(bytes: &[u8]) -> Option<(String, Option<String>)> {
    let line = bytes.get(2..)?;
    let line = &line[..line.len().min(254)];
    let end = line.iter().position(|&b| b == b'\n').unwrap_or(line.len());
    let line = core::str::from_utf8(&line[..end]).ok()?.trim_matches(|c| c == ' ' || c == '\t' || c == '\r');
    if line.is_empty() {
        return None;
    }
    let (interp, rest) = match line.find([' ', '\t']) {
        Some(i) => (&line[..i], line[i..].trim_matches(|c| c == ' ' || c == '\t')),
        None => (line, ""),
    };
    let arg = if rest.is_empty() { None } else { Some(String::from(rest)) };
    Some((String::from(interp), arg))
}

/// `execve`: become a different program, without returning.
///
/// **It returns like any other syscall and that is the trick.** The stub ends
/// `mov rsp, [GLADOS_GUEST_RSP]` then `sysretq`, and `sysretq` takes its
/// destination from `rcx` and its flags from `r11` -- both of which are fields
/// of the frame this was handed. So setting the frame's `rip` and the guest's
/// stack pointer *is* the jump: no second entry stub, no longjmp, and no
/// special case anywhere in the return path.
///
/// The ordering is the delicate part and every step of it is forced:
///
/// 1. Read the path and the vectors **first**, while the old image is still
///    mapped. They live in the memory this is about to replace.
/// 2. Load the new image, which can still fail -- and a failed `execve` must
///    leave the caller running, so nothing is torn down until this succeeds.
/// 3. Replace the guest entry, which frees the old pages and takes the new
///    tables.
/// 4. Install the new root, and only then apply page rights: `entry_for_user`
///    opens the U bit on whatever `read_cr3()` names, and doing it first would
///    open it on the *old* root the guest is about to stop using.
pub fn exec(f: &mut syscall::Frame) -> u64 {
    const EFAULT: u64 = (-14i64) as u64;
    const ENOENT: u64 = (-2i64) as u64;
    const ENOEXEC: u64 = (-8i64) as u64;
    const ENOMEM: u64 = (-12i64) as u64;

    let path = match syscall::read_cstr(f.rdi) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if path.is_empty() {
        return ENOENT;
    }
    let argv = match read_vec(f.rsi) {
        Ok(v) => v,
        Err(e) => return e,
    };
    // **The new program gets the environment it was handed**, as on Linux.
    // This read it and used the machine's own instead, on the argument that
    // the machine's five variables are facts and an inherited copy might not
    // be -- but a terminal sets TERM for its shell and a shell exports what
    // its user exported, and every one of those vanished at the first exec.
    // A null environment is the machine's, which is what Linux gives an
    // `execve` passed nothing.
    let envp = if f.rdx != 0 {
        match read_vec(f.rdx) {
            Ok(v) => Some(v),
            Err(_) => return EFAULT,
        }
    } else {
        None
    };

    // The program a link names is the one that runs -- `/usr/bin/vi` is often
    // a link to another editor, and `/bin` is `usr/bin` in an Arch root --
    // while argv[0] stays the name the caller used, which is what a program
    // that dispatches on its own name reads.
    let real = super::fs::resolve("/", &path).map(super::link::follow).unwrap_or_else(|| path.clone());
    let Some(mut bytes) = super::disk::program_bytes(&real) else { return ENOENT };
    let mut owned: Vec<String> = if argv.is_empty() { alloc::vec![path.clone()] } else { argv.clone() };
    // **A script names its interpreter, and that is the kernel's job to
    // read.** `#!/bin/bash` was `ENOEXEC` here, which a shell hides -- bash
    // runs a file it cannot exec as a script itself -- and nothing else does:
    // pacman's hooks are scripts started with `execv`, and every one failed
    // with "Exec format error". Linux's rule exactly: the rest of the first
    // line is the interpreter and at most one argument, the script's path
    // takes argv[0]'s place after them, and interpreters may chain four deep.
    let mut depth = 0;
    let mut script = path.clone();
    while bytes.starts_with(b"#!") {
        depth += 1;
        if depth > 4 {
            return (-40i64) as u64; // ELOOP
        }
        let Some((interp, arg)) = shebang(&bytes) else { return ENOEXEC };
        let mut next = alloc::vec![interp.clone()];
        next.extend(arg);
        next.push(script.clone());
        next.extend(owned.into_iter().skip(1));
        owned = next;
        let ireal = super::fs::resolve("/", &interp).map(super::link::follow).unwrap_or_else(|| interp.clone());
        let Some(b) = super::disk::program_bytes(&ireal) else { return ENOENT };
        bytes = b;
        script = interp;
    }
    let args: Vec<&str> = owned.iter().map(|a| a.as_str()).collect();
    // Everything that can fail happens before anything is destroyed. A failed
    // `execve` returns to a caller that is still whole, which is the one thing
    // every program using it relies on -- it is how a shell reports "command
    // not found" from the child rather than losing it.
    if let Some(e) = envp {
        syscall::set_exec_env(e);
    }
    let mut g = match load(&bytes, &args) {
        Ok(g) => g,
        Err(_) => return ENOEXEC,
    };

    // Every other thread of this process ends before its memory does, as
    // Linux's `execve` ends them. They are doomed, which lands at each one's
    // next safe point, and waited for: until the last has left, one of them
    // may be scheduled onto the old tables, and those are freed below. A
    // thread that will not stop in five seconds fails the call rather than
    // the machine -- the caller is still whole, which is what `execve`
    // promises on every failure.
    let guest = syscall::current_guest();
    let since = crate::dev::lapic::ticks();
    while super::thread::doom_guest(guest, 0) > 0 {
        if crate::dev::lapic::ticks().wrapping_sub(since) > 5 * crate::TIMER_HZ as u64 {
            return syscall::EAGAIN;
        }
        syscall::wait_turn();
    }

    // The point of no return: the new image is loaded, so the descriptors
    // marked close-on-exec go now, as Linux closes them.
    syscall::close_on_exec();
    let regions = g.regions;
    // Off the old root first, for the reason `run` clears its root before its
    // space drops: `replace_guest` frees those tables, and this task's record
    // still naming them means a preemption before the new root is set below
    // resumes it onto freed memory.
    let me = crate::task::current();
    crate::task::set_root(me, 0);
    if !syscall::replace_guest(regions, g.space.take()) {
        return ENOMEM;
    }
    syscall::name_guest(&args, &path, g.interp.as_ref().map(|(p, _, _)| p.as_str()));

    let root = syscall::guest_root();
    if root != 0 {
        crate::task::set_root(me, root);
    }
    for (r, mapped) in [
        (Some(regions.image), regions.image_mapped),
        (Some(regions.stack), regions.stack_mapped),
        (Some(regions.brk), regions.brk_mapped),
        (regions.interp, regions.interp_mapped),
    ] {
        let Some(r) = r else { continue };
        if mapped {
            continue;
        }
        if !crate::mem::paging::protect(r.at, r.len, crate::mem::paging::Perm::USER_RWX) {
            return ENOMEM;
        }
    }

    // Read out before the `Guest` is handed over, since moving it is what
    // keeps its pages alive and there is nothing left to ask afterwards.
    let (entry, stack_top) = (g.entry, g.stack_top);
    // The image's backing pages outlive this call and have no owner otherwise
    // -- the `Guest` the shell holds describes the program that just stopped
    // existing. Handed to the guest entry, which frees them with it.
    syscall::hold_guest(g);

    // And the jump. Every register the stub restores is cleared, because a
    // program entered at `_start` reads its arguments off the stack and a
    // libc that found something in `rbx` would be entitled to believe it.
    f.rip = entry;
    f.rflags = 0x202;
    f.rdi = 0;
    f.rsi = 0;
    f.rdx = 0;
    f.r10 = 0;
    f.r8 = 0;
    f.r9 = 0;
    f.rbx = 0;
    f.rbp = 0;
    f.r12 = 0;
    f.r13 = 0;
    f.r14 = 0;
    f.r15 = 0;
    unsafe { syscall::set_guest_rsp(stack_top) };
    0
}

/// What `diag linux` asks of the refusals.
///
/// The loader itself needs a heap and an image, so what is asserted here is
/// the gate in front of it -- which is the part that is dangerous when wrong,
/// because every one of these refusals is a fault somewhere unrecognisable if
/// it does not happen.
pub fn checks() -> Vec<(&'static str, bool)> {
    let mut out = Vec::new();
    let sb = |t: &str| shebang(t.as_bytes());
    out.push(("a #! line names its interpreter", sb("#!/bin/bash\nwhile") == Some((String::from("/bin/bash"), None))));
    out.push((
        "and the rest of the line is one argument, however many words",
        sb("#!/usr/bin/env -S python3 -u\n") == Some((String::from("/usr/bin/env"), Some(String::from("-S python3 -u")))),
    ));
    out.push(("spaces around the interpreter and a CR are not part of it", sb("#! /bin/sh \r\n") == Some((String::from("/bin/sh"), None))));
    out.push(("and a #! with nothing after it names nothing", sb("#!\n") == None && sb("#!   ") == None));
    let img = |kind: u16, interp: bool, segs: usize| elf::Image {
        entry: 0,
        kind,
        segments: (0..segs)
            .map(|i| elf::Segment {
                offset: 0,
                vaddr: i as u64 * 4096,
                filesz: 16,
                memsz: 4096,
                flags: elf::PF_R | elf::PF_X,
                align: 4096,
            })
            .collect(),
        phoff: 64,
        phentsize: 56,
        phnum: segs,
        bits32: false,
        interp: if interp { Some(alloc::string::String::from("/lib/ld.so")) } else { None },
    };

    out.push((
        "a position-independent static executable is accepted",
        syscall::runnable(&img(elf::ET_DYN, false, 1)).is_ok(),
    ));
    out.push((
        "a dynamically linked binary is no longer refused on sight either",
        syscall::runnable(&img(elf::ET_DYN, true, 1)).is_ok(),
    ));
    out.push((
        "and it is still recognised as wanting one, which is what decides the entry",
        img(elf::ET_DYN, true, 1).dynamic() && !img(elf::ET_DYN, false, 1).dynamic(),
    ));
    out.push((
        "a fixed-address executable is no longer refused on sight, since the map can answer",
        syscall::runnable(&img(elf::ET_EXEC, false, 1)).is_ok(),
    ));
    out.push((
        "an image with nothing loadable is refused rather than run at its entry",
        syscall::runnable(&img(elf::ET_DYN, false, 0)).is_err(),
    ));
    // The span is what the allocation is sized from, so a two-segment image
    // whose second segment sits a page up must reserve both pages and not just
    // the larger one.
    let two = img(elf::ET_DYN, false, 2);
    out.push((
        "the span of a gapped image covers both segments, not the larger one",
        two.span() == Some((0, 4096 + 4096)),
    ));
    let last_page = crate::mem::space::GUEST_END - 4096;
    out.push((
        "an image may fill the last guest page but cannot extend past it",
        image_fits_guest(last_page, 4096)
            && !image_fits_guest(last_page, 4097)
            && !image_fits_guest(last_page + 4096, 4096),
    ));

    // Two properties of the interpreter table, both of which would be silent.
    // A duplicate path reports one file twice and reads as two libcs
    // installed; a relative one resolves against a working directory that does
    // not exist yet, since `PT_INTERP` is read before there is a guest.
    out.push((
        "no interpreter path is listed twice, so two rows cannot mean one file",
        INTERPRETERS.iter().enumerate().all(|(i, (p, _))| {
            INTERPRETERS.iter().skip(i + 1).all(|(q, _)| p != q)
        }),
    ));
    out.push((
        "and every one of them is absolute, there being nothing to resolve against",
        INTERPRETERS.iter().all(|(p, _)| p.starts_with('/')),
    ));
    out
}
