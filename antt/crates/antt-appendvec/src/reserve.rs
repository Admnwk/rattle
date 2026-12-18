// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0
// Modified: Windows support (VirtualAlloc reservations), the system calls gathered in `os`.

//! The reservation under an [`AppendVec`](crate::AppendVec): `cap` bytes of address space
//! mapped `PROT_NONE` — committed nowhere, charged against no overcommit limit in any Linux
//! mode or on macOS — and made readable-writable in chunks, by the writer, as the written
//! prefix approaches the writable frontier. A too-small
//! address-space limit (`ulimit -v`) shows HERE, at reservation, as an error the caller reports
//! and exits on; nothing faults later on that account.
//!
//! On Windows the same shape is `VirtualAlloc(MEM_RESERVE, PAGE_NOACCESS)` (address space only,
//! no commit charge), then `MEM_COMMIT` of each chunk. Commit there is always strict (charged
//! against RAM plus the paging file), so it is the commit, not the reservation, that can fail.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

/// How much of the reservation is made writable at a time: large enough that the system call
/// is rare (one per 64 MiB written), small enough that commit charge tracks use.
const CHUNK: usize = 64 << 20;

/// True only under Miri (`cargo miri` alone sets `cfg(miri)`), which checks the crate's `unsafe`
/// against Rust's aliasing and memory models (docs/parallelism.md, "Tested how"). Miri models an
/// anonymous mapping only as readable and writable, and has no `mprotect`; so under it a
/// reservation is mapped accessible at once and [`Region::ensure_writable`] only moves the
/// frontier. `false` in every other build, where its two uses fold away — and harmless were it
/// ever true of one.
const MIRI: bool = cfg!(miri);

/// Why a reservation failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReserveError {
    /// `mmap` refused: usually the process's address-space limit (`RLIMIT_AS`, `ulimit -v`) is
    /// below what was asked; `errno` says.
    Refused { bytes: usize, errno: i32 },
    /// `mprotect` refused to make an interner index's reservation writable (the index is
    /// committed whole when made): usually the system's commit limit under strict overcommit
    /// accounting, or a memory limit on the process; `errno` says.
    CommitRefused { bytes: usize, errno: i32 },
    /// the sizes asked for overflow the address computations
    TooLarge,
    /// the owner could not put in what it puts into every new reservation: a table was sized too
    /// small, the operating system would not commit the memory, or the owner met another limit of
    /// its own on the way. No function of this crate returns it: the owner does.
    NoRoom,
}

impl std::fmt::Display for ReserveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            ReserveError::Refused { bytes, errno } => {
                if bytes >= 1 << 30 {
                    write!(
                        f,
                        "cannot reserve {:.1} GiB",
                        bytes as f64 / (1u64 << 30) as f64
                    )?;
                } else {
                    write!(f, "cannot reserve {} MiB", bytes.div_ceil(1 << 20))?;
                }
                write!(
                    f,
                    " of address space: {}{}",
                    std::io::Error::from_raw_os_error(errno),
                    if errno == os::NO_MEMORY {
                        os::NO_MEMORY_HINT
                    } else {
                        ""
                    }
                )
            }
            ReserveError::CommitRefused { bytes, errno } => write!(
                f,
                "cannot commit {} MiB for an interner index: {} — the system's commit limit under \
                 strict overcommit accounting, or a memory limit on the process, is the usual cause",
                bytes.div_ceil(1 << 20),
                std::io::Error::from_raw_os_error(errno)
            ),
            ReserveError::TooLarge => write!(
                f,
                "a table size does not fit: more than 2147483647 entries (term ids and offsets \
                 are 32-bit), or a byte size that overflows"
            ),
            ReserveError::NoRoom => write!(
                f,
                "there is no room for the kernel's built-in definitions: a table is sized too small, \
                 the operating system would not commit its memory, or the thread's stack budget is \
                 all but spent"
            ),
        }
    }
}

impl std::error::Error for ReserveError {}

/// The process's address-space limit (`RLIMIT_AS`, what `ulimit -v` sets), in bytes, if it
/// has a finite one: what every reservation here counts against. For a caller sizing its
/// reservations to fit (antt's default arena under a limit).
pub fn address_space_limit() -> Option<usize> {
    os::address_space_limit()
}

/// The system calls under a [`Region`], one module per platform.
#[cfg(unix)]
mod os {
    use std::ptr::NonNull;

    pub(super) const NO_MEMORY: i32 = libc::ENOMEM;
    pub(super) const NO_MEMORY_HINT: &str =
        " — an address-space limit such as ulimit -v is the usual cause";

    pub(super) fn address_space_limit() -> Option<usize> {
        let mut rl = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: getrlimit only writes the rlimit struct passed to it; RLIMIT_AS exists on every
        // unix this builds for.
        let rc = unsafe { libc::getrlimit(libc::RLIMIT_AS, &mut rl) };
        if rc != 0 || rl.rlim_cur == libc::RLIM_INFINITY {
            return None;
        }
        usize::try_from(rl.rlim_cur).ok()
    }

    /// `len` bytes (whole pages) of fresh address space: inaccessible, or readable and writable
    /// at once when `accessible` (Miri). `Err(errno)` if refused.
    pub(super) fn reserve(len: usize, accessible: bool) -> Result<NonNull<u8>, i32> {
        let access = if accessible {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_NONE
        };
        // SAFETY: an anonymous private mapping at an address of the kernel's choosing, with no
        // access rights, so touching it before ensure_writable faults (which is the point) —
        // except under Miri, where it is accessible at once (see MIRI). It aliases nothing. The
        // arguments are valid for mmap(2).
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                access,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(super::errno());
        }
        Ok(NonNull::new(p.cast::<u8>()).expect("mmap returned null without MAP_FAILED"))
    }

    /// Make `[at, at + len)` readable and writable. `Err(errno)` if the system will not commit it.
    ///
    /// # Safety
    /// The range lies inside one reservation made by [`reserve`] and is page-aligned at both ends.
    pub(super) unsafe fn commit(at: *mut u8, len: usize) -> Result<(), i32> {
        // SAFETY: by the caller's contract; making our own anonymous pages accessible affects no
        // other memory.
        let r = unsafe { libc::mprotect(at.cast(), len, libc::PROT_READ | libc::PROT_WRITE) };
        if r != 0 { Err(super::errno()) } else { Ok(()) }
    }

    /// Give back a whole reservation.
    ///
    /// # Safety
    /// `start`/`len` are exactly what [`reserve`] returned and was asked for, released once.
    pub(super) unsafe fn release(start: *mut u8, len: usize) {
        // SAFETY: by the caller's contract.
        let r = unsafe { libc::munmap(start.cast(), len) };
        debug_assert_eq!(r, 0, "munmap failed: errno {}", super::errno());
    }

    pub(super) fn page_size() -> usize {
        // SAFETY: sysconf has no preconditions.
        let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(p).ok().filter(|&p| p > 0).unwrap_or(4096)
    }
}

/// The system calls under a [`Region`], one module per platform.
#[cfg(windows)]
mod os {
    use std::ptr::NonNull;
    use windows_sys::Win32::Foundation::ERROR_COMMITMENT_LIMIT;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

    /// What a refused commit reports (`GetLastError`): the system commit limit was reached.
    pub(super) const NO_MEMORY: i32 = ERROR_COMMITMENT_LIMIT as i32;
    pub(super) const NO_MEMORY_HINT: &str =
        " — the system's commit limit (RAM plus the paging file) is the usual cause";

    /// Windows has no per-process address-space limit like `RLIMIT_AS` (a job object's memory
    /// limit counts commit, not reservations), so there is never one to size reservations to.
    pub(super) fn address_space_limit() -> Option<usize> {
        None
    }

    /// `len` bytes (whole pages) of fresh address space, reserved but not committed: touching it
    /// faults until [`commit`]. When `accessible` (Miri) it is committed at once.
    /// `Err(GetLastError())` if refused.
    pub(super) fn reserve(len: usize, accessible: bool) -> Result<NonNull<u8>, i32> {
        let (kind, protect) = if accessible {
            (MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } else {
            (MEM_RESERVE, PAGE_NOACCESS)
        };
        // SAFETY: a fresh region at an address of the system's choosing (lpAddress null), aligned
        // to the allocation granularity; it aliases nothing. VirtualAlloc returns null on
        // failure, with GetLastError set.
        let p = unsafe { VirtualAlloc(std::ptr::null(), len, kind, protect) };
        NonNull::new(p.cast::<u8>()).ok_or_else(super::errno)
    }

    /// Commit `[at, at + len)` readable and writable. `Err(GetLastError())` if the system will
    /// not commit it.
    ///
    /// # Safety
    /// The range lies inside one reservation made by [`reserve`] and is page-aligned at both ends.
    pub(super) unsafe fn commit(at: *mut u8, len: usize) -> Result<(), i32> {
        // SAFETY: by the caller's contract; committing our own reserved pages affects no other
        // memory.
        let p = unsafe { VirtualAlloc(at.cast(), len, MEM_COMMIT, PAGE_READWRITE) };
        if p.is_null() {
            Err(super::errno())
        } else {
            Ok(())
        }
    }

    /// Give back a whole reservation.
    ///
    /// # Safety
    /// `start` is exactly what [`reserve`] returned, released once.
    pub(super) unsafe fn release(start: *mut u8, _len: usize) {
        // SAFETY: by the caller's contract; MEM_RELEASE takes size 0 and frees the whole region
        // VirtualAlloc reserved at `start`, committed pages included.
        let r = unsafe { VirtualFree(start.cast(), 0, MEM_RELEASE) };
        debug_assert_ne!(r, 0, "VirtualFree failed: error {}", super::errno());
    }

    pub(super) fn page_size() -> usize {
        // SAFETY: SYSTEM_INFO is plain data, valid all-zero; GetSystemInfo only writes it.
        let info = unsafe {
            let mut info: SYSTEM_INFO = std::mem::zeroed();
            GetSystemInfo(&mut info);
            info
        };
        usize::try_from(info.dwPageSize)
            .ok()
            .filter(|&p| p > 0)
            .unwrap_or(4096)
    }
}

/// One anonymous private mapping: `len` bytes (whole pages) from `start`, of which the first
/// `writable` (a multiple of `CHUNK`, or `len`) are `PROT_READ | PROT_WRITE` and the rest
/// `PROT_NONE` (under Miri all of it is accessible: see `MIRI`). Unmapped on drop.
pub(crate) struct Region {
    start: NonNull<u8>,
    len: usize,
    /// bytes from `start` that are readable and writable; only grows; advanced by the one
    /// writer (ensure_writable takes &self because the Region sits in the shared AppendVec, but
    /// only the Writer calls it — a relaxed atomic is enough for its own later reads, and
    /// readers never consult it: they stay below the published length, which is below it)
    writable: AtomicUsize,
}

impl Region {
    /// Reserve `bytes` (rounded up to whole pages) aligned to at least `align`.
    pub(crate) fn reserve(bytes: usize, align: usize) -> Result<Region, ReserveError> {
        let page = page_size();
        assert!(
            align <= page,
            "alignment {align} above the page size {page}: mmap cannot guarantee it"
        );
        // ensure_writable advances the frontier by whole CHUNKs and mprotect wants page-aligned
        // addresses (it returns EINVAL otherwise — every later push would be refused, no UB)
        assert_eq!(CHUNK % page, 0, "CHUNK is not a whole number of pages");
        // at least one page, a whole number of pages
        let len = bytes
            .max(1)
            .checked_add(page - 1)
            .ok_or(ReserveError::TooLarge)?
            / page
            * page;
        // offsets into one allocation must fit an isize (`ptr::add`, `slice::from_raw_parts`); a
        // 64-bit mmap refuses such a size anyway, a 32-bit one might not
        if len > isize::MAX as usize {
            return Err(ReserveError::TooLarge);
        }
        let start =
            os::reserve(len, MIRI).map_err(|errno| ReserveError::Refused { bytes: len, errno })?;
        Ok(Region {
            start,
            len,
            writable: AtomicUsize::new(0),
        })
    }

    pub(crate) fn start(&self) -> NonNull<u8> {
        self.start
    }

    /// Make at least the first `upto` bytes writable (no-op if they already are). Called by the
    /// one writer before it writes below `upto`. `Err(errno)` if the system will not commit
    /// more (strict overcommit accounting, or a resident-memory limit).
    #[inline]
    pub(crate) fn ensure_writable(&self, upto: usize) -> Result<(), i32> {
        let have = self.writable.load(Ordering::Relaxed);
        if upto <= have {
            return Ok(());
        }
        // (checked only past the early return, which most calls take; that return needs no check, since
        // `have` never exceeds `len`)
        assert!(
            upto <= self.len,
            "asked to make bytes writable past the reservation's end"
        );
        // advance by whole chunks, never past the reservation
        let want = upto.div_ceil(CHUNK).saturating_mul(CHUNK).min(self.len);
        if !MIRI {
            // SAFETY: [start + have, start + want) lies inside this mapping (want <= len) and is
            // page-aligned at both ends (have and want are multiples of CHUNK or equal len, all
            // multiples of the page size).
            unsafe { os::commit(self.start.as_ptr().add(have), want - have)? };
        }
        self.writable.store(want, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: start/len are exactly the mapping reserve made; it is unmapped once, here,
        // when the last owner (the AppendVec, dropped after every Reader and the Writer, which
        // hold Arcs to it) goes.
        unsafe { os::release(self.start.as_ptr(), self.len) };
    }
}

fn page_size() -> usize {
    os::page_size()
}

fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}
