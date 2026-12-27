use alkat_mpi::TaskResult;
use std::fs;

pub fn pinned(cpu: usize) -> TaskResult<()> {
    let status = fs::read_to_string("/proc/self/status")?;
    let actual = status
        .lines()
        .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))
        .ok_or("missing process affinity")?
        .trim()
        .parse::<usize>()?;
    if actual != cpu {
        return Err("unexpected CPU binding".into());
    }
    Ok(())
}
