//! Active feature indices stored without padding, ready to be copied to a device.
//!
//! Each perspective has one buffer: a table with one offset per position, followed by the
//! active indices of all positions back to back. Offsets count from the end of the table.
//! Decode workers write this form directly, so the training thread normally only queues the
//! transfer; it still rebuilds the batch when positions are thinned per bucket. The buffers
//! come from an [`IndexAllocator`], which lets a GPU backend supply page-locked memory without
//! this crate depending on it.

use std::any::Any;
use std::fmt;
use std::io;
use std::ops::Range;
use std::sync::Arc;

/// Host memory for the packed indices of one perspective.
pub trait IndexBuffer: Any + fmt::Debug + Send + Sync {
    fn as_slice(&self) -> &[i32];

    /// Grants write access. An implementation whose memory a device reads asynchronously must
    /// first wait for those reads, and do the same before it releases the memory.
    fn writable(&mut self) -> io::Result<&mut [i32]>;
}

impl IndexBuffer for Vec<i32> {
    fn as_slice(&self) -> &[i32] {
        self
    }

    fn writable(&mut self) -> io::Result<&mut [i32]> {
        Ok(self)
    }
}

/// Supplies the buffers. Workers call it again when a batch outgrows its buffer.
pub trait IndexAllocator: Send + Sync {
    /// Returns an initialized buffer of exactly `len` elements.
    fn allocate(&self, len: usize) -> io::Result<Box<dyn IndexBuffer>>;
}

/// Allocates ordinary pageable memory.
pub struct PageableIndices;

impl IndexAllocator for PageableIndices {
    fn allocate(&self, len: usize) -> io::Result<Box<dyn IndexBuffer>> {
        Ok(Box::new(vec![0_i32; len]))
    }
}

/// Packed indices of one batch for the side to move and the other side.
pub struct PackedIndices {
    /// Entries of the offset table, which is the batch capacity.
    rows: usize,
    max_active: usize,
    /// Used prefix of each buffer, including the offset table.
    len: usize,
    buffers: [Box<dyn IndexBuffer>; 2],
    allocator: Arc<dyn IndexAllocator>,
}

impl fmt::Debug for PackedIndices {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackedIndices")
            .field("rows", &self.rows)
            .field("max_active", &self.max_active)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl Clone for PackedIndices {
    /// The copy lives in pageable memory because cloning cannot report an allocation failure.
    fn clone(&self) -> Self {
        Self {
            buffers: [0, 1].map(|side| {
                Box::new(self.buffers[side].as_slice().to_vec()) as Box<dyn IndexBuffer>
            }),
            allocator: Arc::new(PageableIndices),
            ..*self
        }
    }
}

impl PackedIndices {
    pub(crate) fn new(
        rows: usize,
        max_active: usize,
        allocator: Arc<dyn IndexAllocator>,
    ) -> io::Result<Self> {
        i32::try_from(rows * max_active).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("batch size {rows} with {max_active} active features is too large"),
            )
        })?;
        // Ordinary positions average under a third of the `max_active` of the Threat features,
        // and page-locked memory is scarce, so start at 3/8 and let `reserve` grow the rest.
        let capacity = rows + (rows * max_active * 3 / 8).max(max_active);
        Ok(Self {
            rows,
            max_active,
            len: rows,
            buffers: [allocator.allocate(capacity)?, allocator.allocate(capacity)?],
            allocator,
        })
    }

    pub(crate) fn clear(&mut self) {
        self.len = self.rows;
    }

    fn reserve(&mut self, additional: usize) -> io::Result<()> {
        let needed = self.len + additional;
        let capacity = self.buffers[0].as_slice().len();
        if needed <= capacity {
            return Ok(());
        }
        let worst = self.rows * (self.max_active + 1);
        let capacity = (capacity + capacity / 4).min(worst).max(needed);
        let mut grown = [
            self.allocator.allocate(capacity)?,
            self.allocator.allocate(capacity)?,
        ];
        for (new, old) in grown.iter_mut().zip(&self.buffers) {
            new.writable()?[..self.len].copy_from_slice(&old.as_slice()[..self.len]);
        }
        self.buffers = grown;
        Ok(())
    }

    /// Space for the features of the next position: `max_active` slots per perspective.
    pub(crate) fn next_row(&mut self) -> io::Result<[&mut [i32]; 2]> {
        self.reserve(self.max_active)?;
        let row = self.len..self.len + self.max_active;
        let [stm, nstm] = &mut self.buffers;
        Ok([
            &mut stm.writable()?[row.clone()],
            &mut nstm.writable()?[row],
        ])
    }

    /// Keeps the first `active` slots of [`Self::next_row`] as the features of `position`.
    pub(crate) fn commit_row(&mut self, position: usize, active: usize) -> io::Result<()> {
        let offset = (self.len - self.rows) as i32;
        for buffer in &mut self.buffers {
            buffer.writable()?[..self.rows][position] = offset;
        }
        self.len += active;
        Ok(())
    }

    /// Appends the positions `source` of `other`, whose active counts are `nnz`, as the
    /// positions from `position` on.
    pub(crate) fn append(
        &mut self,
        position: usize,
        other: &Self,
        source: Range<usize>,
        nnz: &[i32],
    ) -> io::Result<()> {
        assert_eq!(source.len(), nnz.len());
        if source.is_empty() {
            return Ok(());
        }
        let active: usize = nnz.iter().map(|&n| n as usize).sum();
        self.reserve(active)?;
        let first = (self.len - self.rows) as i32;
        for (buffer, from) in self.buffers.iter_mut().zip(&other.buffers) {
            let (from_offsets, from_values) = from.as_slice().split_at(other.rows);
            let from_offsets = &from_offsets[source.clone()];
            let start = from_offsets[0];
            let (offsets, values) = buffer.writable()?.split_at_mut(self.rows);
            for (offset, &from) in offsets[position..].iter_mut().zip(from_offsets) {
                *offset = from - start + first;
            }
            values[first as usize..][..active]
                .copy_from_slice(&from_values[start as usize..][..active]);
        }
        self.len += active;
        Ok(())
    }

    /// Entries of the offset table.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Offset table and active indices of each perspective, without the unused tail.
    pub fn used(&self) -> [&[i32]; 2] {
        [0, 1].map(|side| &self.buffers[side].as_slice()[..self.len])
    }

    /// The buffers behind [`Self::used`], for a backend that recognizes its own allocations.
    pub fn buffers(&self) -> [&dyn IndexBuffer; 2] {
        [0, 1].map(|side| &*self.buffers[side])
    }
}

/// Active features of each position of one perspective, from `packed` when present and
/// otherwise from `padded` rows of `stride` slots.
pub fn active_rows<'a>(
    padded: &'a [i32],
    stride: usize,
    packed: Option<(&'a PackedIndices, usize)>,
    nnz: &'a [i32],
) -> impl Iterator<Item = &'a [i32]> {
    let packed = packed.map(|(indices, side)| indices.used()[side].split_at(indices.rows));
    nnz.iter().enumerate().map(move |(position, &active)| {
        let (start, values) = match packed {
            Some((offsets, values)) => (offsets[position] as usize, values),
            None => (position * stride, padded),
        };
        &values[start..][..active as usize]
    })
}
