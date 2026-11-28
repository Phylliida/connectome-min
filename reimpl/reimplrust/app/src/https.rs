//! The page over HTTPS (--https ADDR), beside plain HTTP on --addr. A browser gives a page the
//! microphone (Record) and the clipboard only if it's secure, which, reached over a network as from a
//! phone, means HTTPS. Each address's host has a certificate of its own, ROOT/https-HOST.crt with its
//! key ROOT/https-HOST.key, made the first time it's served, self-signed, for HOST, localhost and
//! 127.0.0.1, and kept: a browser warns about it once and goes on once told to; one of your own in
//! their place it trusts without asking. A plain HTTP request to ADDR (typed without https://) is
//! sent on to https://.

use crate::{api, App};
use rustls::{pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer}, ServerConfig, ServerConnection, StreamOwned};
use std::{io::{self, BufRead, BufReader, Write}, net::{TcpListener, TcpStream}, path::{Path, PathBuf}, sync::Arc};

/// Where the certificate for serving `addr` is, and its key: by its host, kept to letters, digits,
/// dots and dashes (an IPv6 address's colons can't be in a Windows file's name).
pub fn files(root: &Path, addr: &str) -> (PathBuf, PathBuf) {
    let file: String = host(addr).chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).collect();
    (root.join(format!("https-{file}.crt")), root.join(format!("https-{file}.key")))
}

fn host(addr: &str) -> &str {
    addr.rsplit_once(':').map_or(addr, |(host, _)| host).trim_matches(['[', ']'])
}

/// The TLS to serve `addr` with: its host's certificate and key (files), made if either is missing.
pub fn config(root: &Path, addr: &str) -> Result<Arc<ServerConfig>, String> {
    let ((cert, key), host) = (files(root, addr), host(addr));
    if !cert.exists() || !key.exists() {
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

/// Each connection to `listener` on a thread of its own: TLS, which starts with a handshake record
/// (0x16), handled as the page's other requests are; anything else, plain HTTP, sent on to https://.
pub fn serve(app: &'static App, listener: TcpListener, addr: &'static str, tls: Arc<ServerConfig>) {
    for stream in listener.incoming().flatten() {
        let tls = tls.clone();
        std::thread::spawn(move || {
            let peer = stream.peer_addr().map_or(String::new(), |p| p.to_string());
            let mut first = [0];
            let served = match stream.peek(&mut first) {
                Ok(1) if first[0] != 0x16 => redirect(stream, addr),
                Ok(_) => ServerConnection::new(tls).map_err(io::Error::other).and_then(|tls| api::handle(app, StreamOwned::new(tls, stream))),
                Err(e) => Err(e),
            };
            served.unwrap_or_else(|e| eprintln!("https from {peer}: {e}"));
        });
    }
}

/// A plain HTTP request sent on to the same path at https://`addr`, read whole first, since a socket
/// closed with a request unread resets, and the answer can be lost.
fn redirect(stream: TcpStream, addr: &str) -> io::Result<()> {
    let mut reader = BufReader::new(&stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let target = line.split_whitespace().nth(1).filter(|t| t.starts_with('/')).unwrap_or("/").to_string();
    for header in (&mut reader).lines() {
        if header?.is_empty() { break }
    }
    (&stream).write_all(format!("HTTP/1.1 301 Moved Permanently\r\nlocation: https://{addr}{target}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n").as_bytes())
}
