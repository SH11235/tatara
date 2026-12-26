//! Page-locked index buffers that decode workers fill and the copy stream reads directly.

use std::io;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Once};

use gpu_runtime::{CudaEvent, CudaStream, DeviceBuffer};
use nnue_train::packed_indices::{IndexAllocator, IndexBuffer, PageableIndices};

use crate::trainer_common::{copy_host_to_device_async_i32, host_wait_event};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// No transfer reads the buffer.
const IDLE: u8 = 0;
/// `transferred` completes after the last transfer.
const RECORDED: u8 = 1;
/// A transfer may be queued without an event, so only the whole stream can be waited for.
const UNRECORDED: u8 = 2;

pub(crate) struct PinnedIndexBuffer {
    memory: NonNull<i32>,
    len: usize,
    stream: Arc<CudaStream>,
    transferred: CudaEvent,
    pending: AtomicU8,
}

// SAFETY: the buffer solely owns `memory`, which stays valid on every thread. The host writes it
// only through `&mut self`, and the CUDA handles may be used from any thread.
unsafe impl Send for PinnedIndexBuffer {}
// SAFETY: shared access only reads `memory`, as do the transfers it starts.
unsafe impl Sync for PinnedIndexBuffer {}

impl std::fmt::Debug for PinnedIndexBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedIndexBuffer")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl PinnedIndexBuffer {
    fn new(
        stream: &Arc<CudaStream>,
        len: usize,
        blocking_waits: bool,
    ) -> gpu_runtime::Result<Self> {
        // Allocation needs a current context, and workers have none.
        stream.context().bind_to_thread()?;
        let transferred = host_wait_event(stream.context(), blocking_waits)?;
        let bytes = len.max(1) * size_of::<i32>();
        // SAFETY: the returned buffer owns the allocation and frees it once in `drop`.
        let raw = unsafe { gpu_runtime::alloc_pinned_host(bytes)? };
        let memory = NonNull::new(raw.cast::<i32>()).expect("CUDA returned a null allocation");
        // SAFETY: the allocation covers `bytes`, and zero bytes are valid integers.
        unsafe { memory.cast::<u8>().write_bytes(0, bytes) };
        Ok(Self {
            memory,
            len,
            stream: Arc::clone(stream),
            transferred,
            pending: AtomicU8::new(IDLE),
        })
    }

    #[cfg(test)]
    pub(crate) fn waits_block(&self) -> bool {
        self.transferred.is_blocking()
    }

    pub(crate) fn uses(&self, stream: &Arc<CudaStream>) -> bool {
        Arc::ptr_eq(&self.stream, stream)
    }

    /// Queues a copy of the first `len` elements to `device`.
    pub(crate) fn upload(&self, device: &DeviceBuffer<i32>, len: usize) -> Result<()> {
        // Set before queueing so an error on the way still makes the next writer wait.
        self.pending.store(UNRECORDED, Ordering::Release);
        copy_host_to_device_async_i32(&self.stream, device, &self.as_slice()[..len])?;
        self.transferred.record(&self.stream)?;
        self.pending.store(RECORDED, Ordering::Release);
        Ok(())
    }

    fn wait(&self) -> gpu_runtime::Result<()> {
        match self.pending.load(Ordering::Acquire) {
            IDLE => return Ok(()),
            RECORDED => self.transferred.synchronize()?,
            _ => self.stream.synchronize()?,
        }
        self.pending.store(IDLE, Ordering::Release);
        Ok(())
    }
}

impl IndexBuffer for PinnedIndexBuffer {
    fn as_slice(&self) -> &[i32] {
        // SAFETY: the allocation holds `len` initialized elements, and writers need `&mut self`.
        unsafe { std::slice::from_raw_parts(self.memory.as_ptr(), self.len) }
    }

    fn writable(&mut self) -> io::Result<&mut [i32]> {
        self.wait().map_err(|error| {
            io::Error::other(format!("waiting for an input transfer failed: {error}"))
        })?;
        // SAFETY: as in `as_slice`; `&mut self` excludes host readers and the wait above
        // excludes the device.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.memory.as_ptr(), self.len) })
    }
}

impl Drop for PinnedIndexBuffer {
    fn drop(&mut self) {
        // If the wait fails the device may still read the memory, so leaking it is the safe way out.
        if self.wait().is_ok() && self.stream.context().bind_to_thread().is_ok() {
            // SAFETY: `new` allocated the memory, no transfer reads it, and this is its only release.
            let _ = unsafe { gpu_runtime::free_pinned_host(self.memory.as_ptr().cast()) };
        }
    }
}

/// Allocates page-locked buffers for one copy stream. When the system refuses, it warns once and
/// hands out pageable memory, which the upload copies through its own staging buffer.
pub(crate) struct PinnedIndexAllocator {
    stream: Arc<CudaStream>,
    /// Writers sleep instead of polling while a transfer reads their buffer.
    blocking_waits: bool,
    refused: AtomicBool,
    warning: Once,
}

impl PinnedIndexAllocator {
    pub(crate) fn new(stream: &Arc<CudaStream>, blocking_waits: bool) -> Self {
        Self {
            stream: Arc::clone(stream),
            blocking_waits,
            refused: AtomicBool::new(false),
            warning: Once::new(),
        }
    }
}

impl IndexAllocator for PinnedIndexAllocator {
    fn allocate(&self, len: usize) -> io::Result<Box<dyn IndexBuffer>> {
        if !self.refused.load(Ordering::Relaxed) {
            match PinnedIndexBuffer::new(&self.stream, len, self.blocking_waits) {
                Ok(buffer) => return Ok(Box::new(buffer)),
                Err(error) => {
                    self.refused.store(true, Ordering::Relaxed);
                    self.warning.call_once(|| {
                        eprintln!(
                            "[train] warning: cannot allocate page-locked memory for input batches \
                             ({error}); using ordinary memory, which costs CPU time per step"
                        );
                    });
                }
            }
        }
        PageableIndices.allocate(len)
    }
}
