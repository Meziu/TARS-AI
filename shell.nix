{ pkgs ? import <nixpkgs> { } }:

pkgs.mkShell {
  packages = [ pkgs.python311 pkgs.uv ];
  # lets prebuilt wheels (numpy, torch, ...) find libstdc++ and zlib
  env.LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
  env.UV_PYTHON_DOWNLOADS = "never";  # always use Nix's Python, not a downloaded one
  env.C_INCLUDE_PATH = "${pkgs.linuxHeaders}/include";
}
