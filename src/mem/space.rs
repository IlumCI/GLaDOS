//! A second address space, and the first thing in this kernel to move CR3
//! after boot.
//!
//! `paging::activate` had exactly one caller, `main.rs`, at the moment the
//! identity map replaces the firmware's tables. Everything since ran on that
//! one root, so "can this machine switch address spaces at all" had never been
//! asked here -- and it is the first question `fork` and `execve` depend on.
//! `syscall.rs` says `fork` is the one thing this system cannot grow into,
//! which is true of a kernel with one root and is a statement about the tables
//! rather than about the machine.
//!
//! Two things live here and the order between them is the design.
//!
//! **Sharing.** `sharing_kernel` copies the kernel's 512 top-level entries,
//! which are *pointers* to the PDPTs it already built, so both roots walk the
//! identical tables underneath. There is exactly one copy of every mapping, a
//! `protect` through one root is visible through the other because it is the
//! same entry, and nothing can drift. That is what makes the switch itself
//! safe to prove first, on its own, before anything depends on it.
//!
//! **Divergence.** `map_page` gives a space a mapping the kernel's root does
//! not have, which is the thing a process actually needs: two spaces naming
//! one virtual address and reaching different physical memory. It is confined
//! to `WINDOW` and above, and the confinement is the whole safety argument --
//! see `map_page`.
//!
//! What is still missing for `fork` is placement rather than mechanism: a
//! process wants its own `0x400000`, and that address is inside the identity
//! map's own subtree. Privatising it means giving a space its own page
//! directories for a region the kernel is also using, and that is the next
//! step.

use core::sync::atomic::{AtomicU64, Ordering};

use super::paging::{ADDR_MASK, HUGE, PRESENT, USER, WRITABLE};

const ENTRIES: usize = 512;

/// Where a space's private mappings begin: 512 GiB, which is PML4 entry 1.
///
/// **Chosen because the identity map provably cannot reach it.**
/// `build_identity_map` puts everything under a single PDPT hung off entry 0,
/// and one PML4 entry spans 512 GiB, so every address the kernel maps has a
/// top-level index of zero. Anything at or above this is unmapped in the
/// kernel's root and in every space that has not asked for it, which means a
/// mistake here faults on an address nothing owns instead of quietly landing
/// in the heap. `checks` asserts the kernel really does not map it rather than
/// taking the arithmetic on trust.
pub const WINDOW: u64 = 1 << 39;

/// Exclusive end of the lower canonical half with four levels of paging.
pub(crate) const GUEST_END: u64 = 1 << 47;

fn can_map_private(at: u64) -> bool {
    // Reject addresses outside the guest range before the page-table walk
    // drops upper bits. Below the window only recorded holes are safe.
    at < GUEST_END && (at >= WINDOW || super::fixed::in_hole(at, 4096))
}

/// The memory type a leaf selects, through the PAT slots `cpu::mtrr` programs:
/// slot 0 is write-back, slot 1 (PWT) write-combining, slot 3 (PWT|PCD)
/// uncached.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cache {
    WriteBack,
    WriteCombining,
    Uncached,
}

impl Cache {
    fn bits(self) -> u64 {
        const PWT: u64 = 1 << 3;
        const PCD: u64 = 1 << 4;
        match self {
            Cache::WriteBack => 0,
            // Slot 1 is WC only once the PAT is programmed; before that it is
            // write-through, which is still coherent with a device, just slower.
            Cache::WriteCombining => PWT,
            Cache::Uncached => PWT | PCD,
        }
    }
}

/// The root every kernel task runs on, sampled the first time one of these is
/// built.
///
/// Lazily rather than at boot because that needs a call in `main.rs` and this
/// can establish it truthfully on its own: `Space::sharing_kernel` is the only
/// producer, it records this before it can possibly have activated anything,
/// and nothing else in the tree moves CR3. A sample taken while a `Space` were
/// installed would record that space as the kernel's and every restore
/// afterwards would put back the wrong root, so the ordering inside
/// `sharing_kernel` is load-bearing rather than incidental.
static KERNEL_ROOT: AtomicU64 = AtomicU64::new(0);

fn page() -> Option<(*mut u8, u64)> {
    use alloc::alloc::{alloc_zeroed, Layout};
    let layout = Layout::from_size_align(4096, 4096).ok()?;
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        return None;
    }
    Some((ptr, ptr as u64))
}

fn give_back(ptr: *mut u8) {
    use alloc::alloc::{dealloc, Layout};
    if let Ok(layout) = Layout::from_size_align(4096, 4096) {
        unsafe { dealloc(ptr, layout) };
    }
}

/// A page-aligned PML4 of this kernel's own, and every table under it that
/// this space rather than the kernel owns.
pub struct Space {
    root: u64,
    ptr: *mut u8,
    /// Tables created by `map_page`. Freed on drop, and *only* these: the
    /// kernel's own tables are reachable from this root and must outlive it.
    owned: alloc::vec::Vec<*mut u8>,
}

impl Space {
    /// A root that maps everything the kernel's does, by sharing its entries.
    pub fn sharing_kernel() -> Option<Space> {
        // Before anything else, and see KERNEL_ROOT: this is the point at
        // which CR3 is known to be the kernel's.
        let kernel = kernel_root();

        // CR3 carries a physical address in bits 51:12, so the table has to
        // start on a page boundary; the low bits are flags and an unaligned
        // root would be read as a different address with attributes set.
        let (ptr, root) = page()?;

        // **The table has to be identity-mapped, and here it is checked rather
        // than assumed.** CR3 takes a physical address while every write to
        // the table below goes through a virtual one, so the two have to be
        // the same number. They are, because the heap lives inside the
        // identity map -- the same property `cpu::code` leans on to execute
        // from a heap allocation. Checked because the day that stops being
        // true, the failure is the processor walking whatever happens to live
        // at that physical address, which is not a diagnosable event.
        if super::paging::query(root).is_none() {
            give_back(ptr);
            return None;
        }

        // Copy the top level. These are pointers to the kernel's own PDPTs, so
        // this shares the whole tree rather than duplicating it: 512 words
        // against walking and cloning every table under them, and no second
        // copy of a mapping that could disagree with the first.
        unsafe {
            let from = &*(kernel as *const [u64; ENTRIES]);
            let to = &mut *(root as *mut [u64; ENTRIES]);
            to.copy_from_slice(from);
        }

        Some(Space { root, ptr, owned: alloc::vec::Vec::new() })
    }

    /// The physical address of this root, which is what CR3 wants.
    pub fn root(&self) -> u64 {
        self.root
    }

    /// True while the processor is walking this root.
    pub fn is_active(&self) -> bool {
        crate::cpu::read_cr3() & ADDR_MASK == self.root & ADDR_MASK
    }

    /// True if this space allocated `phys`, so writing to it changes nothing
    /// the kernel or another space can see.
    ///
    /// **This is the one invariant the low half rests on.** A table reached
    /// from this root is either one of ours or one we inherited by copying a
    /// pointer, and the two are indistinguishable from the entry alone. Every
    /// edit that could damage somebody else's map is gated on this answer
    /// rather than on where the address happens to be.
    fn owns_table(&self, phys: u64) -> bool {
        phys == self.root || self.owned.iter().any(|p| *p as u64 == phys)
    }

    /// Turn a 2 MiB entry in a table *we own* into a page table covering the
    /// same bytes with the same flags, and answer where it is.
    ///
    /// The 512 entries are written out rather than left absent, because the
    /// large page was mapping real memory and dropping it would unmap the
    /// other 2 MiB less a page. `paging::split_large` does this one level
    /// down for the kernel's own map; this is the same bargain against a
    /// table this space owns, which is what makes it safe to do at all.
    ///
    /// **Two sizes of large page, and they split differently.** A 2 MiB entry
    /// (in a PD) becomes 512 4 KiB entries; a 1 GiB entry (in a PDPT) becomes
    /// 512 2 MiB entries, still large. This assumed 2 MiB always, which was
    /// true while the identity map was built from 2 MiB pages and stopped
    /// being true when the machine started mapping 1 GiB at a time: a 1 GiB
    /// entry split as though it were 2 MiB became 512 directory entries
    /// pointing at page tables made of whatever the next 2 MiB of RAM held.
    /// The PAT bit moves too -- bit 12 of a large entry, bit 7 of a 4 KiB one.
    fn split(&mut self, table: u64, idx: usize, level: u8) -> Option<u64> {
        if !self.owns_table(table) {
            return None;
        }
        const PAT_LARGE: u64 = 1 << 12;
        const PAT_4K: u64 = 1 << 7;
        let t = unsafe { &mut *(table as *mut [u64; ENTRIES]) };
        let old = t[idx];
        // Everything but the address and the PAT bit, which is placed per level.
        let flags = old & 0xFFF0_0000_0000_0FFF & !HUGE;
        let pat = old & PAT_LARGE != 0;
        let (ptr, phys) = page()?;
        self.owned.push(ptr);
        let pt = unsafe { &mut *(phys as *mut [u64; ENTRIES]) };
        if level == 3 {
            let base = old & 0x000F_FFFF_C000_0000;
            for (i, slot) in pt.iter_mut().enumerate() {
                *slot = (base + (i as u64) * (2 << 20)) | flags | HUGE | if pat { PAT_LARGE } else { 0 };
            }
        } else {
            let base = old & 0x000F_FFFF_FFE0_0000;
            for (i, slot) in pt.iter_mut().enumerate() {
                *slot = (base + (i as u64) * 4096) | flags | if pat { PAT_4K } else { 0 };
            }
        }
        t[idx] = phys | PRESENT | WRITABLE | USER;
        Some(phys)
    }

    /// Take a private copy of a table this space is sharing, and point the
    /// parent's entry at it.
    ///
    /// Copy-on-write, one level at a time, and it is what makes a low mapping
    /// possible at all: the descent starts at the root, which this space
    /// always owns, so each step either finds a table it already owns or makes
    /// one. By the time a leaf is written, every table above it is this
    /// space's own and the kernel's are untouched. The parent must be owned or
    /// the rewrite would be visible to everybody, which is the same gate
    /// `split` applies and for the same reason.
    fn privatise(&mut self, parent: u64, idx: usize, shared: u64) -> Option<u64> {
        if !self.owns_table(parent) {
            return None;
        }
        let (ptr, mine) = page()?;
        self.owned.push(ptr);
        unsafe {
            let from = &*(shared as *const [u64; ENTRIES]);
            let to = &mut *(mine as *mut [u64; ENTRIES]);
            to.copy_from_slice(from);
            (&mut *(parent as *mut [u64; ENTRIES]))[idx] = mine | PRESENT | WRITABLE | USER;
        }
        Some(mine)
    }

    /// Find or create the next table down, and answer where it is.
    fn step(&mut self, table: u64, idx: usize, level: u8) -> Option<u64> {
        let e = unsafe { (&*(table as *const [u64; ENTRIES]))[idx] };
        if e & PRESENT != 0 {
            if e & HUGE != 0 {
                // A large page covers this. Splitting a table we *share* would
                // edit the kernel's own map through a root nobody thinks of as
                // the kernel's, so `split` refuses unless this space owns the
                // table. Refusing is the only answer that cannot damage
                // somebody else's mappings.
                // A 1 GiB page splits into 2 MiB ones, and the next step
                // down meets those and splits again: what is left is a
                // table, which is what the caller wants.
                let t = self.split(table, idx, level)?;
                return Some(t);
            }
            let next = e & ADDR_MASK;
            if self.owns_table(next) {
                return Some(next);
            }
            return self.privatise(table, idx, next);
        }
        let t = unsafe { &mut *(table as *mut [u64; ENTRIES]) };
        let (ptr, phys) = page()?;
        self.owned.push(ptr);
        // The U bit is ANDed down all four levels, so an intermediate without
        // it makes every leaf underneath unreachable from ring 3 however the
        // leaf is marked. Set here and gated at the leaf, which is the
        // arrangement `paging::protect` already uses and argues for.
        t[idx] = phys | PRESENT | WRITABLE | USER;
        Some(phys)
    }

    /// Map one 4 KiB page at `at`, privately to this space.
    ///
    /// **From `WINDOW` to `GUEST_END`, or inside a recorded low hole.**
    /// Other low addresses must go through `map_low`. Even though `step`
    /// copies tables before changing them, the kernel is identity
    /// mapped, so shadowing virtual `0x2c00000` in a space points the kernel's
    /// own heap pointer at somebody else's page for as long as that space is
    /// installed. The tables would be perfectly correct and the machine would
    /// be reading the wrong memory. Whether an address is safe to shadow is a
    /// question about what the kernel is using, and `map_low` is the entry
    /// point that asks it.
    pub fn map_page(&mut self, at: u64, phys: u64, writable: bool, user: bool) -> bool {
        self.map_page_typed(at, phys, writable, user, Cache::WriteBack)
    }

    /// `map_page` with a memory type, for pages whose owner says how they may
    /// be cached -- a GPU's host-visible window most of all. Mapping a page
    /// write-back that the device writes behind the cache's back leaves stale
    /// lines in it, and a program reads the value it wrote before the device
    /// did; nothing faults and a few hundred cache lines are simply wrong.
    pub fn map_page_typed(&mut self, at: u64, phys: u64, writable: bool, user: bool, cache: Cache) -> bool {
        if !can_map_private(at) {
            return false;
        }
        self.map_at(at, phys, writable, user, cache)
    }

    /// The physical page behind `at` in this space, if a 4 KiB leaf maps it.
    pub fn phys_of(&self, at: u64) -> Option<u64> {
        let walk = |t: u64, i: usize| -> Option<u64> {
            let e = unsafe { (&*(t as *const [u64; ENTRIES]))[i] };
            (e & PRESENT != 0 && e & HUGE == 0).then_some(e & ADDR_MASK)
        };
        let pdpt = walk(self.root, ((at >> 39) & 511) as usize)?;
        let pd = walk(pdpt, ((at >> 30) & 511) as usize)?;
        let pt = walk(pd, ((at >> 21) & 511) as usize)?;
        let e = unsafe { (&*(pt as *const [u64; ENTRIES]))[((at >> 12) & 511) as usize] };
        (e & PRESENT != 0).then_some(e & ADDR_MASK)
    }

    /// Remove one page's translation from this space, if it has one, and
    /// flush it.
    ///
    /// Only the leaf is cleared and only in a table this space owns -- the
    /// arena's tables are always its own, being built by `map_page` -- and
    /// the flush is unconditional, since this runs while the guest's root is
    /// the one installed and a stale entry would keep the old page reachable.
    pub fn unmap_page(&mut self, at: u64) {
        let walk = |t: u64, i: usize| -> Option<u64> {
            let e = unsafe { (&*(t as *const [u64; ENTRIES]))[i] };
            (e & PRESENT != 0 && e & HUGE == 0).then_some(e & ADDR_MASK)
        };
        let (i4, i3, i2, i1) = (
            ((at >> 39) & 511) as usize,
            ((at >> 30) & 511) as usize,
            ((at >> 21) & 511) as usize,
            ((at >> 12) & 511) as usize,
        );
        let Some(pdpt) = walk(self.root, i4) else { return };
        let Some(pd) = walk(pdpt, i3) else { return };
        let Some(pt) = walk(pd, i2) else { return };
        if !self.owns_table(pt) {
            return;
        }
        unsafe {
            (&mut *(pt as *mut [u64; ENTRIES]))[i1] = 0;
            core::arch::asm!("invlpg [{}]", in(reg) at, options(nostack, preserves_flags));
        }
    }

    /// Map one page at a *low* address, the way a process needs.
    ///
    /// This is the placement half of `fork`, and the guard is the whole of it.
    /// `mem::fixed::is_free` answers whether anything on this machine is using
    /// that physical memory, which -- the kernel being identity mapped -- is
    /// exactly the question "is it safe to shadow this virtual address". It is
    /// a *query* and deliberately not a `claim`: two spaces both wanting
    /// `0x400000` is the ordinary case for processes and reserving it would
    /// refuse the second for no reason. What stays global is the physical
    /// page each of them maps to, and those come from the allocator.
    pub fn map_low(&mut self, at: u64, phys: u64, writable: bool, user: bool)
        -> Result<(), &'static str>
    {
        if at >= GUEST_END {
            return Err("the address is outside the guest address range");
        }
        if at % 4096 != 0 {
            return Err("a low mapping has to start on a page boundary");
        }
        if !super::fixed::is_free(at, 4096) {
            return Err("the kernel is using that address, so shadowing it would move its own memory");
        }
        if self.map_at(at, phys, writable, user, Cache::WriteBack) {
            Ok(())
        } else {
            Err("the tables could not be built")
        }
    }

    /// Promise a page at `at` rather than map one: a leaf that is not present
    /// and carries the rights it will have, so the first touch supplies a
    /// zeroed frame (`paging::populate`). Same address rules as `map_page`.
    pub fn promise_page(&mut self, at: u64, perm: super::paging::Perm) -> bool {
        if !can_map_private(at) {
            return false;
        }
        self.leaf_slot(at).is_some_and(|slot| {
            *slot = super::paging::promise(perm);
            true
        })
    }

    /// Write a raw leaf, for `fork` copying a promise or a demand-supplied
    /// page exactly as the parent has it. Same address rules as `map_page`.
    pub fn put_leaf(&mut self, at: u64, raw: u64) -> bool {
        if !can_map_private(at) {
            return false;
        }
        self.leaf_slot(at).is_some_and(|slot| {
            *slot = raw;
            true
        })
    }

    /// The raw leaf for `at` in this space, present or not, or `None` when no
    /// page table reaches it. For a reader that has to tell a promise from a
    /// supplied page from nothing at all, which `phys_of` cannot.
    pub fn leaf(&self, at: u64) -> Option<u64> {
        let walk = |t: u64, i: usize| -> Option<u64> {
            let e = unsafe { (&*(t as *const [u64; ENTRIES]))[i] };
            (e & PRESENT != 0 && e & HUGE == 0).then_some(e & ADDR_MASK)
        };
        let pdpt = walk(self.root, ((at >> 39) & 511) as usize)?;
        let pd = walk(pdpt, ((at >> 30) & 511) as usize)?;
        let pt = walk(pd, ((at >> 21) & 511) as usize)?;
        Some(unsafe { (&*(pt as *const [u64; ENTRIES]))[((at >> 12) & 511) as usize] })
    }

    /// Clear the leaf for `at` and answer what it held, flushing the
    /// translation. Only in a table this space owns, as `unmap_page`.
    pub fn take_leaf(&mut self, at: u64) -> u64 {
        let walk = |t: u64, i: usize| -> Option<u64> {
            let e = unsafe { (&*(t as *const [u64; ENTRIES]))[i] };
            (e & PRESENT != 0 && e & HUGE == 0).then_some(e & ADDR_MASK)
        };
        let Some(pdpt) = walk(self.root, ((at >> 39) & 511) as usize) else { return 0 };
        let Some(pd) = walk(pdpt, ((at >> 30) & 511) as usize) else { return 0 };
        let Some(pt) = walk(pd, ((at >> 21) & 511) as usize) else { return 0 };
        if !self.owns_table(pt) {
            return 0;
        }
        let slot = unsafe { &mut (&mut *(pt as *mut [u64; ENTRIES]))[((at >> 12) & 511) as usize] };
        let old = core::mem::take(slot);
        unsafe { core::arch::asm!("invlpg [{}]", in(reg) at, options(nostack, preserves_flags)) };
        old
    }

    /// The leaf slot for `at`, building every table on the way down.
    fn leaf_slot(&mut self, at: u64) -> Option<&'static mut u64> {
        if at % 4096 != 0 {
            return None;
        }
        let root = self.root;
        let pdpt = self.step(root, ((at >> 39) & 511) as usize, 4)?;
        let pd = self.step(pdpt, ((at >> 30) & 511) as usize, 3)?;
        let pt = self.step(pd, ((at >> 21) & 511) as usize, 2)?;
        Some(unsafe { &mut (&mut *(pt as *mut [u64; ENTRIES]))[((at >> 12) & 511) as usize] })
    }

    fn map_at(&mut self, at: u64, phys: u64, writable: bool, user: bool, cache: Cache) -> bool {
        if at % 4096 != 0 || phys % 4096 != 0 {
            return false;
        }
        let i4 = ((at >> 39) & 511) as usize;
        let (i3, i2, i1) = (
            ((at >> 30) & 511) as usize,
            ((at >> 21) & 511) as usize,
            ((at >> 12) & 511) as usize,
        );
        let root = self.root;
        let pdpt = match self.step(root, i4, 4) {
            Some(p) => p,
            None => return false,
        };
        let pd = match self.step(pdpt, i3, 3) {
            Some(p) => p,
            None => return false,
        };
        let pt = match self.step(pd, i2, 2) {
            Some(p) => p,
            None => return false,
        };
        let mut flags = PRESENT;
        if writable {
            flags |= WRITABLE;
        }
        if user {
            flags |= USER;
        }
        flags |= cache.bits();
        unsafe { (&mut *(pt as *mut [u64; ENTRIES]))[i1] = (phys & ADDR_MASK) | flags };
        true
    }

    /// Run `f` with this space installed, and put the kernel's root back
    /// whatever happens.
    ///
    /// **Interrupts are off for the whole of it**, and not because the switch
    /// is delicate: `mov cr3` is one instruction and a shared root maps the
    /// same memory either side of it. It is off because a task switch here
    /// would leave *another* task running on this root, and with `map_page`
    /// that root now has mappings the kernel's does not -- which is exactly
    /// the thing that stops being harmless. Nothing inside may print: the
    /// console is a `Spin` taken with `lock_irq`, and taking it with
    /// interrupts already masked is fine, but a paint path that blocked would
    /// have no tick to be rescued by.
    pub fn with<R>(&self, f: impl FnOnce() -> R) -> R {
        crate::cpu::without_interrupts(|| {
            let prev = crate::cpu::read_cr3() & ADDR_MASK;
            unsafe { super::paging::activate(self.root) };
            let out = f();
            unsafe { super::paging::activate(prev) };
            out
        })
    }
}

impl Drop for Space {
    fn drop(&mut self) {
        // **Put the root back before giving the pages away.** Freeing a table
        // the processor is still walking hands the allocator memory that the
        // next translation will read, and the fault arrives somewhere with
        // nothing to do with page tables. This is the fourth place in this
        // tree that has had to say "restore before release" -- `munmap` and
        // the U bit, `teardown` and the interpreter's rights, `give_back` --
        // and it is written here rather than left to the caller because a
        // `Drop` is exactly where nobody remembers.
        if self.is_active() {
            unsafe { super::paging::activate(kernel_root()) };
        }
        for p in core::mem::take(&mut self.owned) {
            give_back(p);
        }
        give_back(self.ptr);
    }
}

/// The root the kernel booted on.
///
/// See `KERNEL_ROOT`: correct only because the first sample is taken by
/// `Space::sharing_kernel` before it activates anything.
pub fn kernel_root() -> u64 {
    let seen = KERNEL_ROOT.load(Ordering::Relaxed);
    if seen != 0 {
        return seen;
    }
    let now = crate::cpu::read_cr3() & ADDR_MASK;
    KERNEL_ROOT.store(now, Ordering::Relaxed);
    now
}

/// Claims. The ones that earn their place are the three that do real work
/// while a second root is installed, and the two that show divergence.
///
/// A switch asserted only by reading CR3 back proves the register accepted a
/// write. What has to be true is that the *machine* still works underneath it,
/// so the middle claims allocate, write and read through pointers taken
/// beforehand. Nothing inside `with` prints, for the reason `with` gives.
pub fn checks() -> alloc::vec::Vec<(&'static str, bool)> {
    use alloc::vec::Vec;
    let mut out: Vec<(&'static str, bool)> = Vec::new();

    let boot = crate::cpu::read_cr3() & ADDR_MASK;
    let mut space = match Space::sharing_kernel() {
        Some(s) => s,
        None => {
            out.push(("a second root could be built", false));
            return out;
        }
    };
    out.push(("a second root could be built", true));
    out.push((
        "and the kernel's own root was sampled before anything moved",
        kernel_root() == boot,
    ));
    out.push((
        "the table is page-aligned, as CR3 requires",
        space.root() % 4096 == 0,
    ));
    out.push((
        "and it is identity-mapped, so its physical and virtual addresses agree",
        super::paging::query(space.root()).is_some(),
    ));
    out.push(("it is a different root from the kernel's", space.root() != boot));

    let same = unsafe {
        let a = &*(boot as *const [u64; ENTRIES]);
        let b = &*(space.root() as *const [u64; ENTRIES]);
        a.iter().zip(b.iter()).all(|(x, y)| x == y)
    };
    out.push(("and it shares all 512 top-level entries with it", same));

    // The switch, and work done while it is installed.
    let probe: alloc::boxed::Box<u64> = alloc::boxed::Box::new(0x5541_4C55_4531_u64);
    let addr = &*probe as *const u64;
    let (switched, read_back, allocated) = space.with(|| {
        let on = crate::cpu::read_cr3() & ADDR_MASK == space.root();
        let seen = unsafe { core::ptr::read_volatile(addr) };
        let v: Vec<u64> = (0..512).collect();
        (on, seen, v.len() == 512 && v[511] == 511)
    });
    out.push(("CR3 moved to it", switched));
    out.push((
        "a pointer taken before the switch read the same value after it",
        read_back == 0x5541_4C55_4531_u64,
    ));
    out.push(("and the heap still answered while it was installed", allocated));
    out.push((
        "the kernel's root is back afterwards",
        crate::cpu::read_cr3() & ADDR_MASK == boot,
    ));

    // ---- divergence ----
    //
    // The window has to be unmapped in the kernel's root or none of the rest
    // means anything: a claim that two spaces disagree about an address the
    // kernel also maps would be reading the kernel's page either time.
    out.push((
        "the private window is unmapped in the kernel's own root",
        super::paging::query(WINDOW).is_none(),
    ));
    out.push((
        "a mapping below the window is refused, since entry 0 is the kernel's",
        !space.map_page(0x400000, 0x400000, true, false),
    ));
    out.push((
        "guest mappings stop at the end of the lower canonical half",
        can_map_private(GUEST_END - 4096)
            && !space.map_page(GUEST_END, 0x400000, true, false)
            && !space.promise_page(GUEST_END, super::paging::Perm::RWX)
            && !space.put_leaf(GUEST_END, 0),
    ));

    if let (Some((ap, aphys)), Some((bp, bphys)), Some(mut other)) =
        (page(), page(), Space::sharing_kernel())
    {
        // Distinct physical pages, distinguishable contents.
        unsafe {
            core::ptr::write_volatile(aphys as *mut u64, 0xAAAA_0000_1111_u64);
            core::ptr::write_volatile(bphys as *mut u64, 0xBBBB_0000_2222_u64);
        }
        let mapped_a = space.map_page(WINDOW, aphys, true, false);
        let mapped_b = other.map_page(WINDOW, bphys, true, false);
        out.push(("one virtual address maps in both spaces", mapped_a && mapped_b));
        out.push((
            "and to genuinely different physical pages",
            aphys != bphys,
        ));

        let seen_a = space.with(|| unsafe { core::ptr::read_volatile(WINDOW as *const u64) });
        let seen_b = other.with(|| unsafe { core::ptr::read_volatile(WINDOW as *const u64) });
        out.push((
            "the first space reads its own page through that address",
            seen_a == 0xAAAA_0000_1111_u64,
        ));
        out.push((
            "and the second reads a different one through the same address",
            seen_b == 0xBBBB_0000_2222_u64,
        ));

        // A write through the window must land in that space's page and
        // nowhere else. This is the claim that would catch a leaf pointing at
        // the wrong frame, which reads identically to a correct one until
        // something writes.
        space.with(|| unsafe {
            core::ptr::write_volatile(WINDOW as *mut u64, 0xCCCC_0000_3333_u64)
        });
        let a_changed = unsafe { core::ptr::read_volatile(aphys as *const u64) };
        let b_intact = unsafe { core::ptr::read_volatile(bphys as *const u64) };
        out.push((
            "a write through it lands in that space's page",
            a_changed == 0xCCCC_0000_3333_u64,
        ));
        out.push((
            "and leaves the other space's page alone",
            b_intact == 0xBBBB_0000_2222_u64,
        ));

        drop(other);
        give_back(ap);
        give_back(bp);
    } else {
        out.push(("a second space and two pages could be built", false));
    }

    out.push((
        "the window is still unmapped in the kernel's root",
        super::paging::query(WINDOW).is_none(),
    ));

    // ---- the low half, which is where a process actually lives ----
    //
    // 0x400000 is busybox's own base and every non-PIE binary's, and
    // `mem::fixed` reports it inside the placeable run. The claim that earns
    // its place is the refusal: shadowing an address the kernel is using
    // builds perfectly correct tables and points the kernel's own pointer at
    // somebody else's page, which is not a diagnosable failure.
    let heap_addr = (&*probe as *const u64 as u64) & !0xFFF;
    out.push((
        "an address the kernel is using is refused for a low mapping",
        Space::sharing_kernel()
            .map(|mut s| s.map_low(heap_addr, heap_addr, true, false).is_err())
            .unwrap_or(false),
    ));
    out.push((
        "and map_page still refuses the low half outright",
        Space::sharing_kernel()
            .map(|mut s| !s.map_page(0x400000, 0x400000, true, false))
            .unwrap_or(false),
    ));

    if let (Some((cp, cphys)), Some((dp, dphys)), Some(mut low_a), Some(mut low_b)) =
        (page(), page(), Space::sharing_kernel(), Space::sharing_kernel())
    {
        unsafe {
            core::ptr::write_volatile(cphys as *mut u64, 0x1111_2222_3333_u64);
            core::ptr::write_volatile(dphys as *mut u64, 0x4444_5555_6666_u64);
        }
        let ra = low_a.map_low(0x400000, cphys, true, false);
        let rb = low_b.map_low(0x400000, dphys, true, false);
        out.push((
            "two spaces each map 0x400000, the address a non-PIE binary insists on",
            ra.is_ok() && rb.is_ok(),
        ));
        let sa = low_a.with(|| unsafe { core::ptr::read_volatile(0x400000 as *const u64) });
        let sb = low_b.with(|| unsafe { core::ptr::read_volatile(0x400000 as *const u64) });
        out.push((
            "the first reads its own page through 0x400000",
            sa == 0x1111_2222_3333_u64,
        ));
        out.push((
            "and the second reads a different one through the same address",
            sb == 0x4444_5555_6666_u64,
        ));
        // The kernel's own map must be exactly as it was. This is what the
        // copy-on-write descent is for, and a failure here means a table was
        // edited in place that somebody else was sharing.
        out.push((
            "the kernel's own root still maps 0x400000 as it always did",
            super::paging::query(0x400000).is_some(),
        ));
        let heap_still: alloc::vec::Vec<u64> = (0..256).collect();
        out.push((
            "and the kernel's heap is unharmed by any of it",
            heap_still.len() == 256 && heap_still[255] == 255,
        ));
        drop(low_a);
        drop(low_b);
        give_back(cp);
        give_back(dp);
    } else {
        out.push(("two low spaces and two pages could be built", false));
    }

    // ---- the per-task root, carried across real context switches ----
    //
    // Everything above installs a root for the length of one call with
    // interrupts off. This is the other thing entirely: a task *running* on
    // its own root, preempted, and coming back on it.
    //
    // **Shaped so that a failure is a wrong value rather than a dead
    // machine.** The obvious test maps a page only the space has, and if
    // `schedule` failed to switch, the read faults at ring 0 with no
    // recovery -- a suite that halts instead of reporting. Here 0x400000 is
    // mapped in *both*: the kernel's identity map reaches the real physical
    // page, and the space reaches a private one. Whichever way the switch
    // goes the read is legal, and which value comes back says what happened.
    if let (Some((ep, ephys)), Some(mut mine)) = (page(), Space::sharing_kernel()) {
        const PRIVATE: u64 = 0x9999_1234_5678_u64;
        const KERNELS: u64 = 0x7777_8765_4321_u64;
        unsafe { core::ptr::write_volatile(ephys as *mut u64, PRIVATE) };
        // Physical 0x400000 is inside the placeable run, so nothing owns it
        // and writing a marker there is safe. It is what the read must find
        // if the switch did not happen.
        let identity_ok = super::fixed::is_free(0x400000, 4096);
        if identity_ok {
            unsafe { core::ptr::write_volatile(0x400000 as *mut u64, KERNELS) };
        }
        let mapped = mine.map_low(0x400000, ephys, true, false).is_ok();
        out.push(("a task root could be prepared over 0x400000", mapped && identity_ok));

        let me = crate::task::current();
        crate::task::set_root(me, mine.root());
        // Round trip through the scheduler: this task goes out, something
        // else runs on the kernel's root, and we come back.
        crate::task::yield_now();
        let on_mine = crate::cpu::read_cr3() & ADDR_MASK == mine.root();
        let seen = unsafe { core::ptr::read_volatile(0x400000 as *const u64) };
        crate::task::set_root(me, 0);
        crate::task::yield_now();
        let back = crate::cpu::read_cr3() & ADDR_MASK == boot;
        let after = unsafe { core::ptr::read_volatile(0x400000 as *const u64) };

        out.push(("schedule brought this task back on its own root", on_mine));
        out.push((
            "and 0x400000 read the space's page rather than the machine's",
            seen == PRIVATE,
        ));
        out.push(("clearing the root put the kernel's back", back));
        out.push((
            "and 0x400000 reads the real page again afterwards",
            after == KERNELS,
        ));
        drop(mine);
        give_back(ep);
    } else {
        out.push(("a task root could be prepared over 0x400000", false));
    }

    // Dropping a live space must restore before it frees. Installed through a
    // raw activate rather than `with`, then dropped: the failure this catches
    // is a root freed while the processor walks it, which does not produce a
    // diagnosable fault.
    if let Some(d) = Space::sharing_kernel() {
        crate::cpu::without_interrupts(|| {
            unsafe { super::paging::activate(d.root()) };
            drop(d);
        });
    }
    out.push((
        "and dropping a space that was still installed put it back",
        crate::cpu::read_cr3() & ADDR_MASK == boot,
    ));


    // ---- demand paging ----
    //
    // A promised page has to be supplied by a *real* fault, so the claim that
    // earns its place writes straight through a pointer to one: the fault,
    // `populate` and the stub's `iretq` back to the faulting instruction are
    // the only way that write can land. The rest pin what the leaf says
    // before, during and after.
    use super::paging::{self as pg, Perm};
    let rw = Perm::USER_RW;
    let none = Perm { present: false, write: false, exec: false, user: true };
    let base = WINDOW + 0x7000_0000;
    let (a, b, c) = (base, base + 4096, base + 8192);
    let promised = space.promise_page(a, rw) && space.promise_page(b, rw) && space.promise_page(c, rw);
    out.push(("three pages can be promised in the window", promised));
    let raw = space.leaf(a).unwrap_or(0);
    out.push((
        "a promise is a leaf that is not present and has no frame",
        pg::is_promise(raw) && raw & PRESENT == 0 && raw & ADDR_MASK == 0,
    ));
    let (asked, supplied, faulted, zero, peer) = space.with(|| {
        let asked = pg::promised(a, true);
        // Supplied by asking, as `reachable` does.
        let supplied = pg::populate(a, true) && unsafe {
            core::ptr::write_volatile(a as *mut u64, 0x4445_4D41_4E44);
            core::ptr::read_volatile(a as *const u64) == 0x4445_4D41_4E44
        };
        // Supplied by touching it: this write faults, and lands.
        let faulted = unsafe {
            core::ptr::write_volatile((b + 8) as *mut u64, 0x544F_5543_48);
            core::ptr::read_volatile((b + 8) as *const u64) == 0x544F_5543_48
        };
        // A supplied page comes zeroed apart from what was written.
        let zero = unsafe { core::ptr::read_volatile(b as *const u64) } == 0;
        // And the page beside it is still a promise.
        let peer = pg::promised(c, false);
        (asked, supplied, faulted, zero, peer)
    });
    out.push(("an untouched promise reports itself as one", asked));
    out.push(("asking for it supplies a page that holds what is written", supplied));
    out.push(("a write straight into a promise faults, is supplied, and lands", faulted));
    out.push(("a supplied page comes zeroed", zero));
    out.push(("and supplying one page leaves the next a promise", peer));
    let rb = space.leaf(b).unwrap_or(0);
    out.push((
        "a supplied leaf is present and still marked as demand memory, so its owner frees it",
        rb & PRESENT != 0 && rb & pg::DEMAND != 0 && rb & ADDR_MASK != 0,
    ));
    // `mprotect` on a promise changes its rights and nothing else -- written as
    // an ordinary entry it would map physical page 0.
    let (kept, refused) = space.with(|| {
        let ok = pg::protect(c, 4096, none);
        let kept = ok && pg::is_promise(pg::leaf(c).unwrap_or(0));
        let refused = !pg::promised(c, false) && !pg::populate(c, false);
        (kept, refused)
    });
    out.push(("protecting a promise keeps it a promise, with no frame", kept));
    out.push(("and a PROT_NONE promise is refused rather than supplied", refused));
    let mut freed = 0;
    for p in [a, b, c] {
        let e = space.take_leaf(p);
        let f = e & ADDR_MASK;
        if f != 0 {
            pg::release_to_heap(f, 4096);
            unsafe { alloc::alloc::dealloc(f as *mut u8, alloc::alloc::Layout::from_size_align_unchecked(4096, 4096)) };
            freed += 1;
        }
    }
    out.push(("the two supplied frames, and only those, come back off the leaves", freed == 2));
    out
}
