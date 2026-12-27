//! Independent campaign units on a trusted shared filesystem. All workers
//! must see the same locks, atomic hard links and immutable result files.
//! The caller launches workers. Changing the worker count never renumbers units.
//! Coupled warmup or paired draws must stay within one unit.
mod partition;
pub mod placement;
mod reduction;

pub use partition::{ConditionalPoint, LikelihoodPartition, ScoreWorker};

use super::{Provenance, schema};
use crate::{
    diagnostics::modern,
    output::ChainId,
    session::{SessionBuilder, storage::DrawReader},
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn assignment(
    units: usize,
    rank: usize,
    workers: usize,
) -> io::Result<impl Iterator<Item = usize>> {
    if rank >= workers {
        return Err(invalid("invalid worker rank"));
    }
    Ok((rank..units).step_by(workers))
}

// Create the name only after the entire file is on disk. A process killed
// before publication may leave an unreferenced staging file, never a result.
fn publish(root: &Path, path: &Path, parts: &[&[u8]]) -> io::Result<()> {
    let mut index = 0u64;
    let (tmp, mut file) = loop {
        let tmp = root.join(format!(".stage-{}-{index}", std::process::id()));
        match File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => index += 1,
            Err(e) => return Err(e),
        }
    };
    let result = (|| {
        for part in parts {
            file.write_all(part)?;
        }
        file.sync_all()?;
        fs::hard_link(&tmp, path)?;
        #[cfg(unix)]
        File::open(path.parent().expect("campaign has a parent"))?.sync_all()?;
        Ok(())
    })();
    let _ = fs::remove_file(tmp);
    result
}

fn read(path: &Path, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take((limit as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(invalid("campaign record exceeds byte limit"));
    }
    Ok(bytes)
}

// Workers may arrive in any order. A competing first writer is accepted
// only if it installed exactly the same identity.
fn establish(root: &Path, name: &str, bytes: &[u8]) -> io::Result<()> {
    let path = root.join(name);
    if !path.try_exists()?
        && let Err(e) = publish(root, &path, &[bytes])
        && e.kind() != io::ErrorKind::AlreadyExists
    {
        return Err(e);
    }
    if read(&path, bytes.len())? != bytes {
        return Err(invalid("campaign identity mismatch"));
    }
    Ok(())
}

/// Immutable campaign identity, shared by every worker and the coordinator.
pub struct Campaign {
    root: PathBuf,
    hash: [u8; 32],
    seed: [u8; 32],
    units: usize,
    limit: usize,
}

/// Exclusive ownership of a logical unit. Dropping the claim releases the
/// filesystem lock. A retry uses the same workspace and stream.
pub struct Claim<'a> {
    campaign: &'a Campaign,
    id: ChainId,
    workspace: PathBuf,
    _lock: File,
}

impl Campaign {
    /// Create or verify a versioned manifest before accepting any work.
    /// Include the method, numerical policy, initializations and partition
    /// boundaries in provenance. The seed and unit count are fixed here.
    /// # Errors
    /// Rejects missing identities, changed manifests, zero counts or I/O errors.
    pub fn open(
        root: impl AsRef<Path>,
        provenance: &Provenance,
        seed: [u8; 32],
        units: usize,
        maximum_result_bytes: usize,
    ) -> io::Result<Self> {
        schema::validate_provenance(provenance)
            .map_err(|_| invalid("invalid campaign identity"))?;
        if units == 0
            || maximum_result_bytes == 0
            || maximum_result_bytes > isize::MAX as usize - 32
        {
            return Err(invalid("invalid campaign limits"));
        }
        let bytes = serde_json::to_vec(
            &serde_json::json!({"schema":"alkat-campaign/1","provenance":schema::provenance(provenance),"seed":seed,"units":units,"maximum_result_bytes":maximum_result_bytes}),
        )?;
        let root = root.as_ref().to_owned();
        fs::create_dir_all(&root)?;
        establish(&root, "manifest.json", &bytes)?;
        fs::create_dir_all(root.join("results"))?;
        Ok(Self {
            root,
            hash: Sha256::digest(&bytes).into(),
            seed,
            units,
            limit: maximum_result_bytes,
        })
    }

    /// Strided assignment by zero-based worker rank. Work and stream IDs are global.
    /// # Errors
    /// Rejects an invalid rank or worker count.
    pub fn shard(
        &self,
        rank: usize,
        workers: usize,
    ) -> io::Result<impl Iterator<Item = ChainId> + use<>> {
        Ok(assignment(self.units, rank, workers)?.map(|i| ChainId(i as u64)))
    }

    fn result(&self, id: ChainId) -> PathBuf {
        self.root.join("results").join(id.0.to_string())
    }
    fn tag(&self, id: ChainId, parts: &[&[u8]]) -> [u8; 32] {
        let mut hash = Sha256::new()
            .chain_update(self.hash)
            .chain_update(id.0.to_le_bytes());
        for part in parts {
            hash.update(part);
        }
        hash.finalize().into()
    }
    fn payload(&self, id: ChainId) -> io::Result<Vec<u8>> {
        let mut bytes = read(&self.result(id), self.limit + 32)?;
        let len = bytes
            .len()
            .checked_sub(32)
            .ok_or_else(|| invalid("truncated campaign record"))?;
        if len == 0 || self.tag(id, &[&bytes[..len]]) != bytes[len..] {
            return Err(invalid("corrupt or misplaced campaign record"));
        }
        bytes.truncate(len);
        Ok(bytes)
    }

    /// Acquire a unit without waiting. A verified completed result returns
    /// `None`. A busy unit gives [io::ErrorKind::WouldBlock].
    /// # Errors
    /// Invalid IDs, corrupt results and lock or filesystem errors fail closed.
    pub fn try_claim(&self, id: ChainId) -> io::Result<Option<Claim<'_>>> {
        if id.0 >= self.units as u64 {
            return Err(invalid("unit outside campaign"));
        }
        let workspace = self.root.join(format!("unit-{}", id.0));
        fs::create_dir_all(&workspace)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(workspace.join("owner"))?;
        lock.try_lock().map_err(io::Error::from)?;
        if self.result(id).try_exists()? {
            self.payload(id)?;
            return Ok(None);
        }
        Ok(Some(Claim {
            campaign: self,
            id,
            workspace,
            _lock: lock,
        }))
    }

    /// Verify the exact set of result names. Stream one checked payload per
    /// logical ID in canonical order. Treat the full reduction as provisional
    /// until all items have succeeded.
    /// # Errors
    /// Extra entries, missing units, corrupt records or visitor failures abort.
    pub fn visit(&self, mut visit: impl FnMut(ChainId, &[u8]) -> io::Result<()>) -> io::Result<()> {
        let mut count = 0;
        for entry in fs::read_dir(self.root.join("results"))? {
            let entry = entry?;
            let name = entry.file_name();
            let index = name
                .to_str()
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| invalid("unknown result name"))?;
            if !entry.file_type()?.is_file()
                || index >= self.units
                || name != index.to_string().as_str()
            {
                return Err(invalid("unexpected result entry"));
            }
            count += 1;
        }
        if count != self.units {
            return Err(invalid("incomplete campaign"));
        }
        for id in self.shard(0, 1)? {
            visit(id, &self.payload(id)?)?;
        }
        Ok(())
    }

    fn target(&self) -> String {
        format!("campaign/{:x}", Sha256::digest(self.hash))
    }

    /// Recompute diagnostics over complete durable single-chain streams.
    /// Each payload must contain one contiguous chain from draw zero.
    /// # Errors
    /// Rejects inconsistent provenance, indices, dimensions, incomplete
    /// chains and undefined diagnostics.
    pub fn summarize(&self, coordinate: usize, draws: usize) -> io::Result<modern::Summary> {
        let mut chains = Vec::new();
        let mut provenance = None;
        self.visit(|id, bytes| {
            let mut reader =
                DrawReader::new(bytes, self.limit).map_err(|_| invalid("invalid draw header"))?;
            let p = reader.provenance();
            if p.target_id != self.target()
                || p.seed != self.seed
                || coordinate >= p.dimension
                || provenance.get_or_insert_with(|| p.clone()) != p
            {
                return Err(invalid("foreign chain provenance"));
            }
            let mut column = Vec::new();
            while let Some(draw) = reader
                .next_draw()
                .map_err(|_| invalid("invalid draw record"))?
            {
                if draw.chain != id || draw.index != column.len() || draw.index >= draws {
                    return Err(invalid("chain ID or draw index mismatch"));
                }
                column.push(draw.position[coordinate]);
            }
            if column.len() != draws {
                return Err(invalid("incomplete chain"));
            }
            chains.push(column);
            Ok(())
        })?;
        modern::summarize(&chains.iter().map(Vec::as_slice).collect::<Vec<_>>())
            .map_err(|_| invalid("undefined campaign diagnostics"))
    }
}

impl Claim<'_> {
    /// Stable scratch and checkpoint directory. Only write while holding this claim.
    pub fn workspace(&self) -> &Path {
        &self.workspace
    }

    /// Set up a single independent chain with the global stream and identity.
    /// Supply the kernel, warmup and other settings recorded in provenance.
    pub fn session(&self, initial: Vec<f64>) -> SessionBuilder {
        SessionBuilder::new(self.campaign.target(), initial.len(), vec![initial])
            .seed(self.campaign.seed)
            .first_chain(self.id)
    }

    /// Atomically publish one immutable payload. For a chain use a finished
    /// durable draw stream after checking the session outcome.
    /// # Errors
    /// Rejects empty or oversized payloads and publication collisions or I/O errors.
    pub fn complete(self, payload: &[u8]) -> io::Result<()> {
        if payload.is_empty() || payload.len() > self.campaign.limit {
            return Err(invalid("invalid result length"));
        }
        let tag = self.campaign.tag(self.id, &[payload]);
        publish(
            &self.campaign.root,
            &self.campaign.result(self.id),
            &[payload, &tag],
        )
    }
}
