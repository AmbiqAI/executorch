# NSX source pins

The NSX integration is based on ExecuTorch v1.3.0 at
`3a97429b0ce0c192861fc3e3729fb81432fd22cf`.

ExecuTorch selective kernel generation also requires `torchgen`. The
`torchgen/` directory is vendored from PyTorch v2.11.0 at
`70d99e998b4955e0049d13a98d77ae1b14db1f45`. Keeping this host-only source
in the project makes NSX configure and build deterministic and offline.
