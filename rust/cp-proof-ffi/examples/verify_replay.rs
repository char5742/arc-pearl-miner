//! Check the loopback server's received gzip payloads with the vendored
//! zk-pow verifier, without going through the miner's FFI or its exit code.
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use flate2::read::GzDecoder;
use std::io::{self, BufRead, Read};
use zk_pow::api::{proof::IncompleteBlockHeader, verify::verify_plain_proof};
use zk_pow::ffi::plain_proof::{CertificateVersion, PlainProof};

fn main() -> Result<()> {
    let mut checked = 0;
    let seed = CertificateVersion::ZkV3.seed_derivation();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let (header, submission) = line.split_once(' ').context("missing submission")?;
        let block = IncompleteBlockHeader::from_bytes(&STANDARD.decode(header)?)?;
        let gzip = STANDARD.decode(submission)?;
        let mut bytes = Vec::new();
        GzDecoder::new(&gzip[..])
            .take(524289)
            .read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= 524288, "oversized proof");
        let proof = PlainProof::deserialize_compat(&bytes)?;
        // At rank 128 the penalized bound equals the stock verifier's bound.
        ensure!(proof.noise_rank == 128 && proof.k == 4096);
        verify_plain_proof(&block, &proof, None, seed)?;
        checked += 1;
    }
    ensure!(checked != 0, "no proofs received");
    println!("{checked}");
    Ok(())
}
