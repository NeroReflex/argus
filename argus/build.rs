//! Build script for argus.
//!
//! argus has NO embedded llama.cpp backend: it never links llama.cpp and never
//! spawns a server process. Every model profile in config.json points at a live
//! llama-server via `url`, and argus only health-checks it and talks HTTP.
fn main() {}
