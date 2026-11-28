//! The page over HTTPS (--https ADDR), beside plain HTTP on --addr. A browser gives a page the
//! microphone (Record) and the clipboard only if it's secure, which, reached over a network as from a
//! phone, means HTTPS. The certificate is ROOT/https.crt and its key ROOT/https.key, made the first
//! time, self-signed, for ADDR's host, localhost and 127.0.0.1: a browser warns about it once and goes
//! on once told to; one of your own in their place it trusts without asking. Delete both to make new
//! ones, as for another host.

use rustls::{pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer}, ServerConfig};
use std::{io::Write, path::Path, sync::Arc};

/// The TLS to serve `addr` with: ROOT/https.crt and its key, made if either is missing.
pub fn config(root: &Path, addr: &str) -> Result<Arc<ServerConfig>, String> {
    let (cert, key) = (root.join("https.crt"), root.join("https.key"));
    if !cert.exists() || !key.exists() {
        let host = addr.rsplit_once(':').map_or(addr, |(host, _)| host).trim_matches(['[', ']']);
        let mut names = vec![host.to_string()];
        names.extend(["localhost", "127.0.0.1"].into_iter().filter(|n| *n != host).map(String::from));
        let made = rcgen::generate_simple_self_signed(names).map_err(|e| format!("making a certificate for {host}: {e}"))?;
        std::fs::write(&cert, made.cert.pem()).map_err(|e| format!("{}: {e}", cert.display()))?;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600); // only this user reads the key
        options.open(&key).and_then(|mut file| file.write_all(made.signing_key.serialize_pem().as_bytes())).map_err(|e| format!("{}: {e}", key.display()))?;
    }
    let certs = CertificateDer::pem_file_iter(&cert).and_then(Iterator::collect).map_err(|e| format!("{}: {e}", cert.display()))?;
    let secret = PrivateKeyDer::from_pem_file(&key).map_err(|e| format!("{}: {e}", key.display()))?;
    let tls = ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider())).with_safe_default_protocol_versions().map_err(|e| e.to_string())?;
    let tls = tls.with_no_client_auth().with_single_cert(certs, secret).map_err(|e| format!("{} and {}: {e}", cert.display(), key.display()))?;
    Ok(Arc::new(tls))
}
